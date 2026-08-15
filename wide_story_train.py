from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any

import modal

from english_story_data import SAFE_STORY_WORDS
from english_story_vpo_train import (
    build_model,
    comparison_delta,
    evaluate_policy,
    format_prompt,
    load_tokenizer,
)
from wide_story_data import (
    WIDE_EVALUATION_PROMPTS,
    WIDE_STORY_WORDS,
    make_wide_example,
)

APP_NAME = "tinystories-wide-subject-sft"
VOLUME_NAME = "tinystories-token-compression"
VOLUME_PATH = Path("/compression")
SOURCE_CHECKPOINT_PATH = (
    VOLUME_PATH / "runs" / "bpe-16k-english-positive-story-vpo" / "model.pt"
)
SMOKE_OUTPUT_PATH = VOLUME_PATH / "runs" / "bpe-16k-wide-subject-sft-smoke"
FULL_OUTPUT_PATH = VOLUME_PATH / "runs" / "bpe-16k-wide-subject-sft"
SEED = 20260815
SMOKE_STEPS = 20
FULL_STEPS = 1_000
BATCH_SIZE = 32
MAX_LENGTH = 192
LEARNING_RATE = 3e-5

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
        "english_story_vpo_train",
        "whoops_neologism_verifier",
        "wide_story_data",
    )
)

app = modal.App(APP_NAME, image=image)
volume = modal.Volume.from_name(VOLUME_NAME)


def make_batch(tokenizer: Any, rng: random.Random, torch: Any) -> dict[str, Any]:
    """Build one padded, answer-only-loss batch from widened subject examples."""

    encoded_examples: list[tuple[list[int], list[int]]] = []
    for _ in range(BATCH_SIZE):
        prompt, answer = make_wide_example(rng)
        prompt_ids = tokenizer.encode(format_prompt(prompt), add_special_tokens=False)
        answer_ids = tokenizer.encode(answer, add_special_tokens=False) + [
            tokenizer.eos_token_id
        ]
        input_ids = (prompt_ids + answer_ids)[:MAX_LENGTH]
        labels = ([-100] * len(prompt_ids) + answer_ids)[:MAX_LENGTH]
        encoded_examples.append((input_ids, labels))

    sequence_length = max(len(input_ids) for input_ids, _ in encoded_examples)
    padded_input_ids: list[list[int]] = []
    padded_labels: list[list[int]] = []
    attention_masks: list[list[int]] = []
    for input_ids, labels in encoded_examples:
        padding = sequence_length - len(input_ids)
        padded_input_ids.append(input_ids + [tokenizer.pad_token_id] * padding)
        padded_labels.append(labels + [-100] * padding)
        attention_masks.append([1] * len(input_ids) + [0] * padding)
    return {
        "input_ids": torch.tensor(padded_input_ids, dtype=torch.long),
        "labels": torch.tensor(padded_labels, dtype=torch.long),
        "attention_mask": torch.tensor(attention_masks, dtype=torch.long),
    }


def verify_training_catalog() -> None:
    """Fail before GPU training if any target word or sampled story is illegal."""

    from whoops_neologism_verifier import (
        is_positive_english_story,
        is_safe_english_word,
    )

    all_words = frozenset((*SAFE_STORY_WORDS, *WIDE_STORY_WORDS))
    unsafe_words = sorted(word for word in all_words if not is_safe_english_word(word))
    if unsafe_words:
        raise ValueError(f"unsafe widened story words: {unsafe_words}")

    rng = random.Random(SEED)
    for _ in range(512):
        _, story = make_wide_example(rng)
        if not is_positive_english_story(story):
            raise ValueError(f"invalid widened training story: {story}")


@app.function(gpu="L4", timeout=20 * 60, volumes={VOLUME_PATH: volume})
def train_wide(full: bool = False) -> dict[str, Any]:
    """Warm-start one isolated widened SFT checkpoint and evaluate it fairly."""

    import torch

    steps = FULL_STEPS if full else SMOKE_STEPS
    run_kind = "full" if full else "smoke"
    output_path = FULL_OUTPUT_PATH if full else SMOKE_OUTPUT_PATH
    evaluation_prompts = (
        WIDE_EVALUATION_PROMPTS if full else WIDE_EVALUATION_PROMPTS[:4]
    )

    started_at = time.monotonic()
    volume.reload()
    if not SOURCE_CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"missing source checkpoint: {SOURCE_CHECKPOINT_PATH}")
    verify_training_catalog()

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_float32_matmul_precision("high")

    tokenizer = load_tokenizer()
    model = build_model(tokenizer)
    checkpoint = torch.load(
        SOURCE_CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=False,
    )
    model.load_state_dict(checkpoint["model"])
    model.to("cuda")
    model.train()

    baseline_evaluation = evaluate_policy(
        model,
        tokenizer,
        torch,
        evaluation_prompts,
    )
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01,
    )
    rng = random.Random(SEED)
    losses: list[float] = []
    for step in range(steps):
        batch = {
            key: value.to("cuda")
            for key, value in make_batch(tokenizer, rng, torch).items()
        }
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = model(**batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if step < 2 or (step + 1) % 100 == 0:
            print(
                json.dumps(
                    {
                        "step": step + 1,
                        "steps": steps,
                        "loss": losses[-1],
                    },
                    sort_keys=True,
                )
            )

    trained_evaluation = evaluate_policy(
        model,
        tokenizer,
        torch,
        evaluation_prompts,
    )
    result = {
        "algorithm": "supervised fine-tuning",
        "profile": "wide-subject",
        "run_kind": run_kind,
        "source_checkpoint": str(SOURCE_CHECKPOINT_PATH),
        "training_steps": steps,
        "batch_size": BATCH_SIZE,
        "examples_seen": steps * BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "evaluation_prompts": len(evaluation_prompts),
        "final_loss_mean": sum(losses[-min(100, len(losses)) :])
        / min(100, len(losses)),
        "runtime_seconds": time.monotonic() - started_at,
        "comparison": {
            "source_vpo": baseline_evaluation,
            "trained_wide_sft": trained_evaluation,
            "delta_sft_minus_source": comparison_delta(
                baseline_evaluation,
                trained_evaluation,
            ),
        },
    }

    output_path.mkdir(parents=True, exist_ok=True)
    temporary_checkpoint = output_path / "model.tmp"
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "source_checkpoint": str(SOURCE_CHECKPOINT_PATH),
            "profile": "wide-subject",
            "run_kind": run_kind,
            "training_steps": steps,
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
def main(full: bool = False) -> None:
    """Run the cheap smoke by default; pass --full for the approved full run."""

    print(json.dumps(train_wide.remote(full), indent=2))
