from __future__ import annotations

import copy
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import modal

from english_story_vpo_core import (
    REWARD_DIMENSIONS,
    english_story_reward_vector,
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


def score_response_sets(
    prompt: str,
    responses: list[str],
    stories_per_rollout: int = STORIES_PER_ROLLOUT,
) -> tuple[list[list[list[float]]], list[dict[str, Any]]]:
    from whoops_neologism_verifier import score_english_story

    if stories_per_rollout <= 0 or len(responses) % stories_per_rollout != 0:
        raise ValueError("responses must form complete rollout sets")

    verifier_results = [score_english_story(prompt, response) for response in responses]
    vectors = [
        english_story_reward_vector(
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


def reward_dimension_means(score_sets: list[list[list[float]]]) -> dict[str, float]:
    vectors = [vector for score_set in score_sets for vector in score_set]
    return {
        name: sum(vector[index] for vector in vectors) / len(vectors)
        for index, name in enumerate(REWARD_DIMENSIONS)
    }


def evaluate_policy(
    model: Any,
    tokenizer: Any,
    torch: Any,
    prompts: tuple[str, ...] = EVALUATION_PROMPTS,
) -> dict[str, Any]:
    all_responses: list[str] = []
    all_verifier_results: list[dict[str, Any]] = []
    all_score_sets: list[list[list[float]]] = []
    expected_best_scores: list[float] = []
    best_of_three_passes = 0
    total_rollout_sets = 0
    previews: list[dict[str, Any]] = []

    for prompt_index, prompt in enumerate(prompts):
        evaluation_seed = SEED + 10_000 + prompt_index
        torch.manual_seed(evaluation_seed)
        torch.cuda.manual_seed_all(evaluation_seed)
        sample_count = EVALUATION_ROLLOUTS_PER_PROMPT * STORIES_PER_ROLLOUT
        _, _, _, responses = sample_responses(
            model,
            tokenizer,
            prompt,
            sample_count,
            torch,
        )
        score_sets, verifier_results = score_response_sets(prompt, responses)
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
    subject_theme_index = REWARD_DIMENSIONS.index("subject_theme_coverage")
    subject_theme_flags = [
        int(vector[subject_theme_index] == 1.0)
        for score_set in all_score_sets
        for vector in score_set
    ]
    subject_theme_best_of_three = sum(
        any(vector[subject_theme_index] == 1.0 for vector in score_set)
        for score_set in all_score_sets
    )
    dimension_means = reward_dimension_means(all_score_sets)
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
    if profile not in {"legacy", "wide"}:
        raise ValueError("profile must be either 'legacy' or 'wide'")

    run_kind = "smoke" if steps <= 5 else "full"
    if profile == "wide":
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
    else:
        source_checkpoint_path = SOURCE_CHECKPOINT_PATH
        output_path = SMOKE_OUTPUT_PATH if run_kind == "smoke" else FULL_OUTPUT_PATH
        training_prompts = TRAINING_PROMPTS
        evaluation_prompts = EVALUATION_PROMPTS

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
    )

    step_results: list[dict[str, Any]] = []
    for step in range(steps):
        prompt = training_prompts[step % len(training_prompts)]
        sample_count = ROLLOUTS_PER_PROMPT * STORIES_PER_ROLLOUT
        training_seed = SEED + step
        torch.manual_seed(training_seed)
        torch.cuda.manual_seed_all(training_seed)
        sequences, attention_mask, prompt_length, responses = sample_responses(
            model,
            tokenizer,
            prompt,
            sample_count,
            torch,
        )

        score_sets, verifier_results = score_response_sets(prompt, responses)
        vpo = vpo_advantages(
            score_sets,
            n_scalarizations=N_SCALARIZATIONS,
            alpha=1.0,
            seed=SEED + step,
        )
        per_sequence_advantages = torch.tensor(
            [
                advantage
                for advantage in vpo.advantages
                for _ in range(STORIES_PER_ROLLOUT)
            ],
            dtype=torch.float32,
            device="cuda",
        )
        mask = response_mask(
            sequences,
            prompt_length,
            tokenizer.pad_token_id,
            torch,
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
            "reward_dimension_means": reward_dimension_means(score_sets),
        }
        step_results.append(result)
        if step < 2 or (step + 1) % 10 == 0:
            print(json.dumps(result, sort_keys=True))

    vpo_evaluation = evaluate_policy(
        model,
        tokenizer,
        torch,
        evaluation_prompts,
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

    result = {
        "algorithm": "VPO own-pool estimator with dual-clip PPO",
        "set_policy": "three independently sampled stories per rollout set",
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
        "reward_dimensions": list(REWARD_DIMENSIONS),
        "n_scalarizations": N_SCALARIZATIONS,
        "learning_rate": LEARNING_RATE,
        "ppo_clip": PPO_CLIP,
        "dual_clip": DUAL_CLIP,
        "kl_beta": KL_BETA,
        "runtime_seconds": time.monotonic() - started_at,
        "parameter_delta_l2": float(torch.sqrt(parameter_delta_squared).cpu()),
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
