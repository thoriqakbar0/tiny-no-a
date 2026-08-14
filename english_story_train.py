from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any

import modal

from english_constrained_decode import constrained_template_story
from english_story_data import make_example
from whoops_neologism_verifier import (
    ENGLISH_STORY_SYSTEM_PROMPT,
    score_english_story,
)


APP_NAME = "tinystories-english-positive-story"
VOLUME_NAME = "tinystories-token-compression"
VOLUME_PATH = Path("/compression")
TOKENIZER_PATH = VOLUME_PATH / "tokenizers" / "bpe-16k"
BASE_CHECKPOINT_PATH = VOLUME_PATH / "runs" / "bpe-16k" / "latest.pt"
OUTPUT_PATH = VOLUME_PATH / "runs" / "bpe-16k-english-positive-story"
SEED = 20260814
STEPS = 1_500
BATCH_SIZE = 32
MAX_LENGTH = 192
LEARNING_RATE = 1e-4
EVALUATION_PROMPTS = (
    "Write a complete positive story about a robot that loses one gift.",
    "Tell a joyful story about two friends in the woods.",
    "Write a hopeful story about a bird near a blue moon.",
    "Tell a gentle story about a dog that needs help.",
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
        "english_constrained_decode",
        "english_story_data",
        "whoops_neologism_verifier",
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


def make_batch(tokenizer: Any, rng: random.Random, torch: Any) -> dict[str, Any]:
    encoded_examples: list[tuple[list[int], list[int]]] = []
    for _ in range(BATCH_SIZE):
        prompt, answer = make_example(rng)
        prompt_ids = tokenizer.encode(format_prompt(prompt), add_special_tokens=False)
        answer_ids = tokenizer.encode(answer, add_special_tokens=False) + [tokenizer.eos_token_id]
        input_ids = (prompt_ids + answer_ids)[:MAX_LENGTH]
        labels = ([-100] * len(prompt_ids) + answer_ids)[:MAX_LENGTH]
        encoded_examples.append((input_ids, labels))

    sequence_length = max(len(input_ids) for input_ids, _ in encoded_examples)
    padded_input_ids = []
    padded_labels = []
    attention_masks = []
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


def evaluate(model: Any, tokenizer: Any, device: Any) -> list[dict[str, Any]]:
    import torch

    model.eval()
    results = []
    for prompt in EVALUATION_PROMPTS:
        encoded = tokenizer(format_prompt(prompt), return_tensors="pt").to(device)
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                do_sample=False,
                max_new_tokens=192,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        raw = " ".join(
            tokenizer.decode(
                generated[0, encoded["input_ids"].shape[1] :],
                skip_special_tokens=True,
            ).split()
        )
        constrained = constrained_template_story(
            model,
            tokenizer,
            encoded["input_ids"],
            torch,
        )
        results.append(
            {
                "prompt": prompt,
                "raw": raw,
                "constrained": constrained,
                "raw_verifier": score_english_story(prompt, raw),
                "constrained_verifier": score_english_story(prompt, constrained),
            }
        )
    model.train()
    return results


@app.function(gpu="L4", timeout=20 * 60, volumes={VOLUME_PATH: volume})
def train() -> dict[str, Any]:
    import torch

    started_at = time.monotonic()
    volume.reload()
    if not BASE_CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"missing base checkpoint: {BASE_CHECKPOINT_PATH}")

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_float32_matmul_precision("high")

    tokenizer = load_tokenizer()
    model = build_model(tokenizer)
    checkpoint = torch.load(BASE_CHECKPOINT_PATH, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    device = torch.device("cuda")
    model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    rng = random.Random(SEED)
    losses: list[float] = []
    for step in range(STEPS):
        batch = {key: value.to(device) for key, value in make_batch(tokenizer, rng, torch).items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = model(**batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
        if (step + 1) % 100 == 0:
            print(f"step={step + 1}/{STEPS} loss={sum(losses[-100:]) / 100:.4f}")

    samples = evaluate(model, tokenizer, device)
    result = {
        "base_checkpoint_step": int(checkpoint["step"]),
        "steps": STEPS,
        "batch_size": BATCH_SIZE,
        "examples_seen": STEPS * BATCH_SIZE,
        "final_loss_mean_100": sum(losses[-100:]) / 100,
        "runtime_seconds": time.monotonic() - started_at,
        "raw_mean_reward": sum(sample["raw_verifier"]["reward"] for sample in samples) / len(samples),
        "constrained_mean_reward": sum(sample["constrained_verifier"]["reward"] for sample in samples) / len(samples),
        "raw_contract_passes": sum(sample["raw_verifier"]["metrics"]["valid_english_story_contract"] for sample in samples),
        "constrained_contract_passes": sum(sample["constrained_verifier"]["metrics"]["valid_english_story_contract"] for sample in samples),
        "samples": samples,
    }

    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    temporary_checkpoint = OUTPUT_PATH / "model.tmp"
    torch.save(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "steps": STEPS,
            "losses": losses,
        },
        temporary_checkpoint,
    )
    os.replace(temporary_checkpoint, OUTPUT_PATH / "model.pt")
    hf_model_path = OUTPUT_PATH / "hf-model"
    hf_model_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(hf_model_path, safe_serialization=True)
    tokenizer.save_pretrained(hf_model_path)
    (OUTPUT_PATH / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    volume.commit()
    return result


@app.function(gpu="L4", timeout=10 * 60, volumes={VOLUME_PATH: volume})
def evaluate_saved() -> dict[str, Any]:
    import torch

    volume.reload()
    saved_checkpoint = OUTPUT_PATH / "model.pt"
    if not saved_checkpoint.exists():
        raise FileNotFoundError(f"missing trained checkpoint: {saved_checkpoint}")

    tokenizer = load_tokenizer()
    model = build_model(tokenizer)
    checkpoint = torch.load(saved_checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    device = torch.device("cuda")
    model.to(device)
    samples = evaluate(model, tokenizer, device)
    result = {
        "decoder": "positive English story grammar with model-selected slots",
        "raw_mean_reward": sum(sample["raw_verifier"]["reward"] for sample in samples) / len(samples),
        "constrained_mean_reward": sum(sample["constrained_verifier"]["reward"] for sample in samples) / len(samples),
        "raw_contract_passes": sum(sample["raw_verifier"]["metrics"]["valid_english_story_contract"] for sample in samples),
        "constrained_contract_passes": sum(sample["constrained_verifier"]["metrics"]["valid_english_story_contract"] for sample in samples),
        "samples": samples,
    }
    result_path = OUTPUT_PATH / "template-evaluation.json"
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    volume.commit()
    return result


@app.local_entrypoint()
def main(evaluate_only: bool = False) -> None:
    result = evaluate_saved.remote() if evaluate_only else train.remote()
    print(json.dumps(result, indent=2))
