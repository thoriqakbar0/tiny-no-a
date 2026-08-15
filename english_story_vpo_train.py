from __future__ import annotations

import copy
import json
import os
import random
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import modal

from compositional_vpo_data import (
    COMPOSITIONAL_EVALUATION_PROMPTS,
    COMPOSITIONAL_TRAINING_PROMPTS,
)
from english_story_vpo_core import (
    COMPOSITIONAL_REWARD_DIMENSIONS,
    REWARD_DIMENSIONS,
    compositional_story_reward_vector,
    english_story_reward_vector,
    mean_pairwise_reward_l1,
    vpo_advantages,
)
from wide_story_data import WIDE_EVALUATION_PROMPTS, WIDE_TRAINING_PROMPTS

APP_NAME = "tinystories-english-vpo"
VOLUME_NAME = "tinystories-token-compression"
VOLUME_PATH = Path("/compression")
TOKENIZER_PATH = VOLUME_PATH / "tokenizers" / "bpe-16k"
SOURCE_CHECKPOINT_PATH = (
    VOLUME_PATH / "runs" / "bpe-16k-english-positive-story" / "model.pt"
)
SMOKE_OUTPUT_PATH = VOLUME_PATH / "runs" / "bpe-16k-english-positive-story-vpo-smoke"
FULL_OUTPUT_PATH = VOLUME_PATH / "runs" / "bpe-16k-english-positive-story-vpo"
WIDE_SMOKE_SOURCE_CHECKPOINT_PATH = (
    VOLUME_PATH / "runs" / "bpe-16k-wide-subject-sft-smoke" / "model.pt"
)
WIDE_FULL_SOURCE_CHECKPOINT_PATH = (
    VOLUME_PATH / "runs" / "bpe-16k-wide-subject-sft" / "model.pt"
)
WIDE_SMOKE_OUTPUT_PATH = VOLUME_PATH / "runs" / "bpe-16k-wide-subject-vpo-smoke"
WIDE_FULL_OUTPUT_PATH = VOLUME_PATH / "runs" / "bpe-16k-wide-subject-vpo"
V2_SMOKE_OUTPUT_PATH = VOLUME_PATH / "runs" / "bpe-16k-compositional-vpo-smoke"
V2_FULL_OUTPUT_PATH = VOLUME_PATH / "runs" / "bpe-16k-compositional-vpo"
SEED = 20260814
SMOKE_STEPS = 2
FULL_STEPS = 100
ROLLOUTS_PER_PROMPT = 8
STORIES_PER_ROLLOUT = 3
EVALUATION_ROLLOUTS_PER_PROMPT = 4
MAX_NEW_TOKENS = 80
LEARNING_RATE = 1e-6
PPO_CLIP = 0.2
DUAL_CLIP = 3.0
KL_BETA = 1e-3
N_SCALARIZATIONS = 100
CHAIN_CONTINUATION = "\nUser: Write a different story for the same input.\nAssistant: "
TRAINING_PROMPTS = (
    "a robot loses one gift by the river",
    "a bird enjoys reading in the woods",
    "a dog finds one key in the city",
    "a queen protects one ring on the hill",
    "a fish finds one shell near the ship",
    "music brings one bee to the field",
    "growth helps one elf by the tree",
    "a ghost finds one coin in the room",
    "a king moves one stone by the bridge",
    "friendship brings one rope home",
)
EVALUATION_PROMPTS = (
    "write a joyful story about a bird with one book by the river",
    "tell a hopeful story about a dog, one key, and the woods",
    "friendship on a ship with one shell",
    "growth near the tree",
)
ENGLISH_STORY_SYSTEM_PROMPT = (
    "Given any input, write a complete joyful story using only English words. "
    "End with hope, help, joy, friendship, or reunion. "
    "Do not use the letter a or an a-family sound."
)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "accelerate==1.10.1",
        "cmudict==1.1.3",
        "safetensors==0.6.2",
        "torch==2.8.0",
        "transformers==4.55.2",
        "verifiers[modal]==0.3.0",
        "wordfreq==3.1.1",
    )
    .add_local_python_source(
        "english_story_data",
        "english_story_vpo_core",
        "compositional_vpo_data",
        "whoops_neologism_verifier",
        "wide_story_data",
    )
)

app = modal.App(APP_NAME, image=image)
volume = modal.Volume.from_name(VOLUME_NAME)


def format_prompt(prompt: str) -> str:
    return f"{ENGLISH_STORY_SYSTEM_PROMPT}\nUser: {prompt}\nAssistant: "


def build_model(tokenizer: Any) -> Any:
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained("roneneldan/TinyStories-8M")
    config.vocab_size = len(tokenizer)
    config.tie_word_embeddings = True
    config.bos_token_id = tokenizer.bos_token_id
    config.eos_token_id = tokenizer.eos_token_id
    config.pad_token_id = tokenizer.pad_token_id
    return AutoModelForCausalLM.from_config(config)


def load_tokenizer() -> Any:
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast.from_pretrained(TOKENIZER_PATH)


def response_mask(
    sequences: Any, prompt_length: int, pad_token_id: int, torch: Any
) -> Any:
    target_ids = sequences[:, 1:]
    target_positions = torch.arange(1, sequences.shape[1], device=sequences.device)
    generated_positions = target_positions.unsqueeze(0) >= prompt_length
    return generated_positions & target_ids.ne(pad_token_id)


def token_log_probabilities(
    model: Any, sequences: Any, attention_mask: Any, torch: Any
) -> Any:
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        logits = model(
            input_ids=sequences[:, :-1],
            attention_mask=attention_mask[:, :-1],
        ).logits
        log_probabilities = torch.log_softmax(logits.float(), dim=-1)
    return log_probabilities.gather(
        dim=-1,
        index=sequences[:, 1:].unsqueeze(-1),
    ).squeeze(-1)


def decode_responses(
    sequences: Any,
    prompt_length: int,
    tokenizer: Any,
) -> list[str]:
    responses: list[str] = []
    for sequence in sequences:
        token_ids = sequence[prompt_length:].tolist()
        if tokenizer.eos_token_id in token_ids:
            token_ids = token_ids[: token_ids.index(tokenizer.eos_token_id)]
        responses.append(
            " ".join(tokenizer.decode(token_ids, skip_special_tokens=True).split())
        )
    return responses


def sample_responses(
    model: Any,
    tokenizer: Any,
    prompt: str,
    sample_count: int,
    torch: Any,
) -> tuple[Any, Any, int, list[str]]:
    encoded = tokenizer(format_prompt(prompt), return_tensors="pt")
    prompt_ids = encoded["input_ids"].to("cuda")
    prompt_mask = encoded["attention_mask"].to("cuda")
    prompt_ids = prompt_ids.repeat(sample_count, 1)
    prompt_mask = prompt_mask.repeat(sample_count, 1)
    model.eval()
    with torch.inference_mode():
        sequences = model.generate(
            input_ids=prompt_ids,
            attention_mask=prompt_mask,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            max_new_tokens=MAX_NEW_TOKENS,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    # Backward must save these token IDs, which inference tensors forbid.
    sequences = sequences.clone()
    attention_mask = sequences.ne(tokenizer.pad_token_id)
    prompt_length = prompt_ids.shape[1]
    responses = decode_responses(sequences, prompt_length, tokenizer)
    return sequences, attention_mask, prompt_length, responses


def _sampled_story_tokens(
    generated_token_ids: list[int],
    *,
    eos_token_id: int,
    pad_token_id: int,
) -> tuple[list[int], list[int]]:
    """Split one generated suffix into chain tokens and visible story tokens."""

    if eos_token_id in generated_token_ids:
        stop = generated_token_ids.index(eos_token_id)
        return generated_token_ids[: stop + 1], generated_token_ids[:stop]
    story_tokens = list(generated_token_ids)
    while story_tokens and story_tokens[-1] == pad_token_id:
        story_tokens.pop()
    return story_tokens, story_tokens


def sample_response_chains(
    model: Any,
    tokenizer: Any,
    prompt: str,
    rollout_count: int,
    torch: Any,
) -> tuple[Any, Any, Any, list[list[str]]]:
    """Sample multi-answer chains where later stories see earlier stories."""

    encoded = tokenizer(format_prompt(prompt), return_tensors="pt")
    initial_ids = encoded["input_ids"][0].tolist()
    chain_token_ids = [list(initial_ids) for _ in range(rollout_count)]
    sampled_flags = [[False] * len(initial_ids) for _ in range(rollout_count)]
    response_sets = [[] for _ in range(rollout_count)]
    continuation_ids = tokenizer.encode(CHAIN_CONTINUATION, add_special_tokens=False)

    model.eval()
    for story_index in range(STORIES_PER_ROLLOUT):
        prefix_width = max(len(token_ids) for token_ids in chain_token_ids)
        prefix_ids = torch.full(
            (rollout_count, prefix_width),
            tokenizer.pad_token_id,
            dtype=torch.long,
            device="cuda",
        )
        prefix_mask = torch.zeros(
            (rollout_count, prefix_width),
            dtype=torch.long,
            device="cuda",
        )
        for rollout_index, token_ids in enumerate(chain_token_ids):
            offset = prefix_width - len(token_ids)
            prefix_ids[rollout_index, offset:] = torch.tensor(
                token_ids,
                dtype=torch.long,
                device="cuda",
            )
            prefix_mask[rollout_index, offset:] = 1

        with torch.inference_mode():
            generated = model.generate(
                input_ids=prefix_ids,
                attention_mask=prefix_mask,
                do_sample=True,
                temperature=1.0,
                top_p=1.0,
                max_new_tokens=MAX_NEW_TOKENS,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        for rollout_index in range(rollout_count):
            generated_suffix = generated[rollout_index, prefix_width:].tolist()
            sampled_ids, story_ids = _sampled_story_tokens(
                generated_suffix,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
            chain_token_ids[rollout_index].extend(sampled_ids)
            sampled_flags[rollout_index].extend([True] * len(sampled_ids))
            response_sets[rollout_index].append(
                " ".join(tokenizer.decode(story_ids, skip_special_tokens=True).split())
            )
            if story_index + 1 < STORIES_PER_ROLLOUT:
                chain_token_ids[rollout_index].extend(continuation_ids)
                sampled_flags[rollout_index].extend([False] * len(continuation_ids))

    sequence_width = max(len(token_ids) for token_ids in chain_token_ids)
    sequences = torch.full(
        (rollout_count, sequence_width),
        tokenizer.pad_token_id,
        dtype=torch.long,
        device="cuda",
    )
    attention_mask = torch.zeros_like(sequences, dtype=torch.bool)
    full_sampled_mask = torch.zeros_like(sequences, dtype=torch.bool)
    for rollout_index, (token_ids, flags) in enumerate(
        zip(chain_token_ids, sampled_flags, strict=True)
    ):
        length = len(token_ids)
        sequences[rollout_index, :length] = torch.tensor(
            token_ids,
            dtype=torch.long,
            device="cuda",
        )
        attention_mask[rollout_index, :length] = True
        full_sampled_mask[rollout_index, :length] = torch.tensor(
            flags,
            dtype=torch.bool,
            device="cuda",
        )
    return sequences, attention_mask, full_sampled_mask[:, 1:], response_sets


def score_response_sets(
    prompt: str,
    responses: list[str],
    stories_per_rollout: int = STORIES_PER_ROLLOUT,
    reward_vector_builder: Callable[..., tuple[float, ...]] = (
        english_story_reward_vector
    ),
) -> tuple[list[list[list[float]]], list[dict[str, Any]]]:
    from whoops_neologism_verifier import score_english_story

    if stories_per_rollout <= 0 or len(responses) % stories_per_rollout != 0:
        raise ValueError("responses must form complete rollout sets")

    verifier_results = [score_english_story(prompt, response) for response in responses]
    vectors = [
        reward_vector_builder(
            result,
            prompt=prompt,
            completion=response,
        )
        for result, response in zip(verifier_results, responses, strict=True)
    ]
    score_sets = [
        [list(vector) for vector in vectors[start : start + stories_per_rollout]]
        for start in range(0, len(vectors), stories_per_rollout)
    ]
    return score_sets, verifier_results


def masked_mean(values: Any, mask: Any) -> Any:
    return (values * mask).sum() / mask.sum().clamp_min(1)


def ppo_loss(
    current_log_probabilities: Any,
    old_log_probabilities: Any,
    reference_log_probabilities: Any,
    advantages: Any,
    mask: Any,
    torch: Any,
) -> tuple[Any, dict[str, float]]:
    log_ratio = torch.clamp(
        current_log_probabilities - old_log_probabilities,
        min=-20.0,
        max=20.0,
    )
    ratio = torch.exp(log_ratio)
    unclipped = -advantages * ratio
    clipped = -advantages * torch.clamp(ratio, 1 - PPO_CLIP, 1 + PPO_CLIP)
    clipped_policy = torch.maximum(unclipped, clipped)
    dual_clipped = torch.minimum(-advantages * DUAL_CLIP, clipped_policy)
    policy_losses = torch.where(advantages < 0, dual_clipped, clipped_policy)
    policy_loss = masked_mean(policy_losses, mask)

    reference_ratio = torch.clamp(
        reference_log_probabilities - current_log_probabilities,
        min=-20.0,
        max=20.0,
    )
    k3 = torch.clamp(
        torch.exp(reference_ratio) - reference_ratio - 1.0,
        min=-10.0,
        max=10.0,
    )
    kl_loss = masked_mean(k3, mask)
    total_loss = policy_loss + KL_BETA * kl_loss
    return total_loss, {
        "loss": float(total_loss.detach().cpu()),
        "policy_loss": float(policy_loss.detach().cpu()),
        "k3_kl": float(kl_loss.detach().cpu()),
    }


def contract_pass_count(verifier_results: list[dict[str, Any]]) -> int:
    return sum(
        int(result["metrics"]["valid_english_story_contract"])
        for result in verifier_results
    )


def reward_dimension_means(
    score_sets: list[list[list[float]]],
    reward_dimensions: tuple[str, ...] = REWARD_DIMENSIONS,
) -> dict[str, float]:
    vectors = [vector for score_set in score_sets for vector in score_set]
    return {
        name: sum(vector[index] for vector in vectors) / len(vectors)
        for index, name in enumerate(reward_dimensions)
    }


def mean_set_reward_diversity(score_sets: list[list[list[float]]]) -> float:
    return sum(mean_pairwise_reward_l1(score_set) for score_set in score_sets) / len(
        score_sets
    )


def uniform_reward_score(vector: list[float]) -> float:
    return sum(vector) / len(vector)


def evaluate_policy(
    model: Any,
    tokenizer: Any,
    torch: Any,
    prompts: tuple[str, ...] = EVALUATION_PROMPTS,
    *,
    reward_dimensions: tuple[str, ...] = REWARD_DIMENSIONS,
    reward_vector_builder: Callable[..., tuple[float, ...]] = (
        english_story_reward_vector
    ),
    multi_answer_chains: bool = False,
) -> dict[str, Any]:
    all_responses: list[str] = []
    all_verifier_results: list[dict[str, Any]] = []
    all_score_sets: list[list[list[float]]] = []
    expected_best_scores: list[float] = []
    best_of_three_passes = 0
    total_rollout_sets = 0
    previews: list[dict[str, Any]] = []
    reward_space_diversities: list[float] = []
    best_at_k_values = {1: [], 3: [], 6: [], 12: []}

    for prompt_index, prompt in enumerate(prompts):
        evaluation_seed = SEED + 10_000 + prompt_index
        torch.manual_seed(evaluation_seed)
        torch.cuda.manual_seed_all(evaluation_seed)
        sample_count = EVALUATION_ROLLOUTS_PER_PROMPT * STORIES_PER_ROLLOUT
        if multi_answer_chains:
            _, _, _, response_sets = sample_response_chains(
                model,
                tokenizer,
                prompt,
                EVALUATION_ROLLOUTS_PER_PROMPT,
                torch,
            )
            responses = [
                response for response_set in response_sets for response in response_set
            ]
        else:
            _, _, _, responses = sample_responses(
                model,
                tokenizer,
                prompt,
                sample_count,
                torch,
            )
        score_sets, verifier_results = score_response_sets(
            prompt,
            responses,
            reward_vector_builder=reward_vector_builder,
        )
        vpo = vpo_advantages(
            score_sets,
            n_scalarizations=N_SCALARIZATIONS,
            alpha=1.0,
            seed=evaluation_seed,
        )
        contract_flags = [
            int(result["metrics"]["valid_english_story_contract"])
            for result in verifier_results
        ]
        best_of_three_passes += sum(
            any(contract_flags[start : start + STORIES_PER_ROLLOUT])
            for start in range(0, len(contract_flags), STORIES_PER_ROLLOUT)
        )
        total_rollout_sets += len(score_sets)
        expected_best_scores.extend(vpo.raw_scores)
        prompt_vectors = [vector for score_set in score_sets for vector in score_set]
        reward_space_diversities.append(mean_pairwise_reward_l1(prompt_vectors))
        uniform_scores = [uniform_reward_score(vector) for vector in prompt_vectors]
        for candidate_count, values in best_at_k_values.items():
            values.append(max(uniform_scores[:candidate_count]))
        all_responses.extend(responses)
        all_verifier_results.extend(verifier_results)
        all_score_sets.extend(score_sets)
        if prompt_index == 0:
            previews = [
                {
                    "response": response,
                    "strict_pass": bool(contract_flag),
                    "verifier_reward": float(verifier_result["reward"]),
                }
                for response, contract_flag, verifier_result in zip(
                    responses[:STORIES_PER_ROLLOUT],
                    contract_flags[:STORIES_PER_ROLLOUT],
                    verifier_results[:STORIES_PER_ROLLOUT],
                    strict=True,
                )
            ]

    strict_passes = contract_pass_count(all_verifier_results)
    sample_count = len(all_responses)
    theme_indexes = tuple(
        index
        for index, name in enumerate(reward_dimensions)
        if name == "subject_theme_coverage" or name.startswith("prompt_theme_")
    )
    subject_theme_flags = [
        int(all(vector[index] == 1.0 for index in theme_indexes))
        for score_set in all_score_sets
        for vector in score_set
    ]
    subject_theme_best_of_three = sum(
        any(
            all(vector[index] == 1.0 for index in theme_indexes) for vector in score_set
        )
        for score_set in all_score_sets
    )
    dimension_means = reward_dimension_means(all_score_sets, reward_dimensions)
    best_at_k = {
        str(candidate_count): sum(values) / len(values)
        for candidate_count, values in best_at_k_values.items()
    }
    return {
        "prompts": len(prompts),
        "samples": sample_count,
        "strict_passes": strict_passes,
        "strict_pass_rate": strict_passes / sample_count,
        "subject_theme_passes": sum(subject_theme_flags),
        "subject_theme_pass_rate": sum(subject_theme_flags) / sample_count,
        "subject_theme_best_of_3_passes": subject_theme_best_of_three,
        "subject_theme_best_of_3_total": len(all_score_sets),
        "subject_theme_best_of_3_rate": subject_theme_best_of_three
        / len(all_score_sets),
        "best_of_3_passes": best_of_three_passes,
        "best_of_3_total": total_rollout_sets,
        "best_of_3_rate": best_of_three_passes / total_rollout_sets,
        "mean_verifier_reward": sum(
            float(result["reward"]) for result in all_verifier_results
        )
        / sample_count,
        "mean_vpo_expected_best": sum(expected_best_scores) / len(expected_best_scores),
        "unique_story_rate": len(set(all_responses)) / sample_count,
        "reward_space_diversity_l1": sum(reward_space_diversities)
        / len(reward_space_diversities),
        "best_at_k": best_at_k,
        "best_at_1": best_at_k["1"],
        "best_at_12": best_at_k["12"],
        "reward_dimension_means": dimension_means,
        "preview": previews,
    }


def comparison_delta(
    baseline: dict[str, Any],
    vpo_model: dict[str, Any],
) -> dict[str, float]:
    fields = (
        "strict_pass_rate",
        "subject_theme_pass_rate",
        "subject_theme_best_of_3_rate",
        "best_of_3_rate",
        "mean_verifier_reward",
        "mean_vpo_expected_best",
        "unique_story_rate",
        "reward_space_diversity_l1",
        "best_at_1",
        "best_at_12",
    )
    return {field: float(vpo_model[field]) - float(baseline[field]) for field in fields}


@app.function(gpu="L4", timeout=15 * 60, volumes={VOLUME_PATH: volume})
def train_vpo(
    steps: int = SMOKE_STEPS,
    profile: str = "legacy",
) -> dict[str, Any]:
    import torch

    if not 1 <= steps <= FULL_STEPS:
        raise ValueError(f"training steps must be between 1 and {FULL_STEPS}")
    if profile not in {"legacy", "wide", "v2"}:
        raise ValueError("profile must be 'legacy', 'wide', or 'v2'")

    run_kind = "smoke" if steps <= 5 else "full"
    if profile == "v2":
        source_checkpoint_path = WIDE_FULL_SOURCE_CHECKPOINT_PATH
        output_path = (
            V2_SMOKE_OUTPUT_PATH if run_kind == "smoke" else V2_FULL_OUTPUT_PATH
        )
        training_prompts = COMPOSITIONAL_TRAINING_PROMPTS
        evaluation_prompts = (
            COMPOSITIONAL_EVALUATION_PROMPTS
            if run_kind == "full"
            else COMPOSITIONAL_EVALUATION_PROMPTS[:4]
        )
        reward_dimensions = COMPOSITIONAL_REWARD_DIMENSIONS
        reward_vector_builder = compositional_story_reward_vector
        multi_answer_chains = True
    elif profile == "wide":
        source_checkpoint_path = (
            WIDE_SMOKE_SOURCE_CHECKPOINT_PATH
            if run_kind == "smoke"
            else WIDE_FULL_SOURCE_CHECKPOINT_PATH
        )
        output_path = (
            WIDE_SMOKE_OUTPUT_PATH if run_kind == "smoke" else WIDE_FULL_OUTPUT_PATH
        )
        training_prompts = WIDE_TRAINING_PROMPTS
        evaluation_prompts = (
            WIDE_EVALUATION_PROMPTS
            if run_kind == "full"
            else WIDE_EVALUATION_PROMPTS[:4]
        )
        reward_dimensions = REWARD_DIMENSIONS
        reward_vector_builder = english_story_reward_vector
        multi_answer_chains = False
    else:
        source_checkpoint_path = SOURCE_CHECKPOINT_PATH
        output_path = SMOKE_OUTPUT_PATH if run_kind == "smoke" else FULL_OUTPUT_PATH
        training_prompts = TRAINING_PROMPTS
        evaluation_prompts = EVALUATION_PROMPTS
        reward_dimensions = REWARD_DIMENSIONS
        reward_vector_builder = english_story_reward_vector
        multi_answer_chains = False

    started_at = time.monotonic()
    volume.reload()
    if not source_checkpoint_path.exists():
        raise FileNotFoundError(f"missing source checkpoint: {source_checkpoint_path}")

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_float32_matmul_precision("high")

    tokenizer = load_tokenizer()
    model = build_model(tokenizer)
    checkpoint = torch.load(
        source_checkpoint_path,
        map_location="cpu",
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model"])
    model.to("cuda")
    model.eval()

    reference_model = copy.deepcopy(model)
    reference_model.requires_grad_(False)
    reference_model.eval()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01,
    )

    baseline_evaluation = evaluate_policy(
        model,
        tokenizer,
        torch,
        evaluation_prompts,
        reward_dimensions=reward_dimensions,
        reward_vector_builder=reward_vector_builder,
        multi_answer_chains=multi_answer_chains,
    )

    step_results: list[dict[str, Any]] = []
    for step in range(steps):
        prompt = training_prompts[step % len(training_prompts)]
        sample_count = ROLLOUTS_PER_PROMPT * STORIES_PER_ROLLOUT
        training_seed = SEED + step
        torch.manual_seed(training_seed)
        torch.cuda.manual_seed_all(training_seed)
        if multi_answer_chains:
            sequences, attention_mask, mask, response_sets = sample_response_chains(
                model,
                tokenizer,
                prompt,
                ROLLOUTS_PER_PROMPT,
                torch,
            )
            responses = [
                response for response_set in response_sets for response in response_set
            ]
        else:
            sequences, attention_mask, prompt_length, responses = sample_responses(
                model,
                tokenizer,
                prompt,
                sample_count,
                torch,
            )
            mask = response_mask(
                sequences,
                prompt_length,
                tokenizer.pad_token_id,
                torch,
            )

        score_sets, verifier_results = score_response_sets(
            prompt,
            responses,
            reward_vector_builder=reward_vector_builder,
        )
        vpo = vpo_advantages(
            score_sets,
            n_scalarizations=N_SCALARIZATIONS,
            alpha=1.0,
            seed=SEED + step,
        )
        advantages = (
            list(vpo.advantages)
            if multi_answer_chains
            else [
                advantage
                for advantage in vpo.advantages
                for _ in range(STORIES_PER_ROLLOUT)
            ]
        )
        per_sequence_advantages = torch.tensor(
            advantages,
            dtype=torch.float32,
            device="cuda",
        )
        token_advantages = per_sequence_advantages.unsqueeze(1).expand_as(mask)

        with torch.no_grad():
            old_log_probabilities = token_log_probabilities(
                model,
                sequences,
                attention_mask,
                torch,
            )
            reference_log_probabilities = token_log_probabilities(
                reference_model,
                sequences,
                attention_mask,
                torch,
            )

        optimizer.zero_grad(set_to_none=True)
        current_log_probabilities = token_log_probabilities(
            model,
            sequences,
            attention_mask,
            torch,
        )
        loss, loss_metrics = ppo_loss(
            current_log_probabilities,
            old_log_probabilities,
            reference_log_probabilities,
            token_advantages,
            mask,
            torch,
        )
        loss.backward()
        gradient_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0,
        )
        optimizer.step()

        result = {
            "step": step + 1,
            "prompt": prompt,
            **loss_metrics,
            "gradient_norm": float(gradient_norm.detach().cpu()),
            "vpo_group_mean": vpo.group_mean,
            "vpo_group_std": vpo.group_std,
            "vpo_raw_scores": list(vpo.raw_scores),
            "vpo_advantages": list(vpo.advantages),
            "contract_passes": contract_pass_count(verifier_results),
            "sample_count": len(responses),
            "reward_space_diversity_l1": mean_set_reward_diversity(score_sets),
            "reward_dimension_means": reward_dimension_means(
                score_sets,
                reward_dimensions,
            ),
        }
        step_results.append(result)
        if step < 2 or (step + 1) % 10 == 0:
            print(json.dumps(result, sort_keys=True))

    vpo_evaluation = evaluate_policy(
        model,
        tokenizer,
        torch,
        evaluation_prompts,
        reward_dimensions=reward_dimensions,
        reward_vector_builder=reward_vector_builder,
        multi_answer_chains=multi_answer_chains,
    )

    parameter_delta_squared = torch.zeros((), device="cuda")
    with torch.inference_mode():
        for parameter, reference_parameter in zip(
            model.parameters(),
            reference_model.parameters(),
            strict=True,
        ):
            parameter_delta_squared += torch.sum(
                (parameter - reference_parameter).float().square()
            )

    parameter_delta_l2 = float(torch.sqrt(parameter_delta_squared).cpu())
    nonzero_advantage_steps = sum(step["vpo_group_std"] > 1e-6 for step in step_results)
    nonzero_gradient_steps = sum(step["gradient_norm"] > 1e-8 for step in step_results)
    smoke_signal = {
        "passed": bool(
            nonzero_advantage_steps
            and nonzero_gradient_steps
            and parameter_delta_l2 > 0.0
            and baseline_evaluation["reward_space_diversity_l1"] > 0.0
        ),
        "nonzero_advantage_steps": nonzero_advantage_steps,
        "nonzero_gradient_steps": nonzero_gradient_steps,
        "zero_advantage_rate": 1.0 - nonzero_advantage_steps / len(step_results),
        "mean_group_std": sum(step["vpo_group_std"] for step in step_results)
        / len(step_results),
        "baseline_reward_space_diversity_l1": baseline_evaluation[
            "reward_space_diversity_l1"
        ],
    }
    result = {
        "algorithm": "VPO set-level estimator with dual-clip PPO",
        "set_policy": (
            "three stories in one autoregressive multi-answer chain"
            if multi_answer_chains
            else "three independently sampled stories per rollout set"
        ),
        "profile": profile,
        "source_checkpoint": str(source_checkpoint_path),
        "source_steps": int(
            checkpoint.get(
                "training_steps",
                checkpoint.get("steps", checkpoint.get("step", 0)),
            )
        ),
        "run_kind": run_kind,
        "training_steps": steps,
        "training_prompts": len(training_prompts),
        "evaluation_prompts": len(evaluation_prompts),
        "rollouts_per_prompt": ROLLOUTS_PER_PROMPT,
        "stories_per_rollout": STORIES_PER_ROLLOUT,
        "evaluation_rollouts_per_prompt": EVALUATION_ROLLOUTS_PER_PROMPT,
        "samples_per_step": ROLLOUTS_PER_PROMPT * STORIES_PER_ROLLOUT,
        "reward_dimensions": list(reward_dimensions),
        "n_scalarizations": N_SCALARIZATIONS,
        "learning_rate": LEARNING_RATE,
        "ppo_clip": PPO_CLIP,
        "dual_clip": DUAL_CLIP,
        "kl_beta": KL_BETA,
        "runtime_seconds": time.monotonic() - started_at,
        "parameter_delta_l2": parameter_delta_l2,
        "smoke_signal": smoke_signal,
        "steps": step_results,
        "comparison": {
            "baseline_sft": baseline_evaluation,
            "trained_vpo": vpo_evaluation,
            "delta_vpo_minus_baseline": comparison_delta(
                baseline_evaluation,
                vpo_evaluation,
            ),
        },
    }

    output_path.mkdir(parents=True, exist_ok=True)
    temporary_checkpoint = output_path / "model.tmp"
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "source_checkpoint": str(source_checkpoint_path),
            "profile": profile,
            "run_kind": run_kind,
            "training_steps": steps,
            "algorithm": result["algorithm"],
        },
        temporary_checkpoint,
    )
    os.replace(temporary_checkpoint, output_path / "model.pt")
    hf_model_path = output_path / "hf-model"
    hf_model_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(hf_model_path, safe_serialization=True)
    tokenizer.save_pretrained(hf_model_path)
    (output_path / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    volume.commit()
    return result


@app.local_entrypoint()
def main(steps: int = SMOKE_STEPS, profile: str = "legacy") -> None:
    print(json.dumps(train_vpo.remote(steps, profile), indent=2))
