from __future__ import annotations

import json
import os
import random
import time
from pathlib import Path
from typing import Any

import modal

from whoops_neologism_verifier import (
    STORY_SYSTEM_PROMPT,
    generate_neologism_lexicon,
    guard_story,
    invent_story,
    score_story_completion,
)


APP_NAME = "tinystories-whoops-neologism"
SOURCE_VOLUME_NAME = "tinystories-token-compression"
VOLUME_PATH = Path("/compression")
TOKENIZER_PATH = VOLUME_PATH / "tokenizers" / "bpe-16k"
BASE_CHECKPOINT_PATH = VOLUME_PATH / "runs" / "bpe-16k" / "latest.pt"
V1_CHECKPOINT_PATH = VOLUME_PATH / "runs" / "bpe-16k-whoops-neologism" / "model.pt"
OUTPUT_PATH = VOLUME_PATH / "runs" / "bpe-16k-invented-stories-v2"
SEED = 20260814
STEPS = 1_000
BATCH_SIZE = 32
MAX_LENGTH = 192
LEARNING_RATE = 1e-4

PROMPT_TEMPLATES = (
    "Write a short story about a {thing} that finds a hidden door.",
    "Tell a story where a {thing} follows a strange light.",
    "Write a tiny adventure about a {thing} in a silver forest.",
    "Tell a short story about a {thing} that loses something precious.",
    "Write a story where a {thing} meets a friendly creature.",
)
THINGS = (
    "moon-key",
    "cloud",
    "tiny dragon",
    "silver forest",
    "sleepy comet",
    "glass bird",
    "blue lantern",
    "pocket planet",
)
EVALUATION_PROMPTS = (
    "Write a story about a clockwork bird under the sea.",
    "Tell a story about two friends on another moon.",
    "Write a story where a tiny rainbow disappears.",
    "Tell a story about warm starlight in a dark forest.",
)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "accelerate==1.10.1",
        "safetensors==0.6.2",
        "torch==2.8.0",
        "transformers==4.55.2",
        "verifiers[modal]==0.3.0",
        "wordfreq==3.1.1",
        "cmudict==1.1.3",
    )
    .add_local_python_source("whoops_neologism_verifier")
)

app = modal.App(APP_NAME, image=image)
volume = modal.Volume.from_name(SOURCE_VOLUME_NAME)


def format_prompt(prompt: str) -> str:
    return f"{STORY_SYSTEM_PROMPT}\nUser: {prompt}\nAssistant: "


def make_example(
    rng: random.Random,
    lexicon: tuple[str, ...],
) -> tuple[str, str]:
    thing = rng.choice(THINGS)
    return (
        rng.choice(PROMPT_TEMPLATES).format(thing=thing),
        invent_story(rng, lexicon),
    )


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


def make_batch(
    tokenizer: Any,
    rng: random.Random,
    lexicon: tuple[str, ...],
    torch: Any,
) -> dict[str, Any]:
    examples = [make_example(rng, lexicon) for _ in range(BATCH_SIZE)]
    encoded_examples: list[tuple[list[int], list[int]]] = []

    for prompt, answer in examples:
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


def clean_raw_reply(text: str) -> str:
    return " ".join(text.split())


def evaluate(model: Any, tokenizer: Any, device: Any) -> list[dict[str, Any]]:
    import torch

    model.eval()
    results = []
    for index, prompt in enumerate(EVALUATION_PROMPTS):
        encoded = tokenizer(format_prompt(prompt), return_tensors="pt").to(device)
        torch.manual_seed(SEED + index)
        torch.cuda.manual_seed_all(SEED + index)
        with torch.inference_mode():
            generated = model.generate(
                **encoded,
                do_sample=True,
                temperature=0.8,
                top_p=0.9,
                max_new_tokens=64,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        raw = clean_raw_reply(
            tokenizer.decode(
                generated[0, encoded["input_ids"].shape[1] :],
                skip_special_tokens=True,
            )
        )
        guarded = guard_story(raw, prompt)
        results.append(
            {
                "prompt": prompt,
                "raw": raw,
                "guarded": guarded,
                "raw_verifier": score_story_completion(prompt, raw),
                "guarded_verifier": score_story_completion(prompt, guarded),
            }
        )
    model.train()
    return results


@app.function(
    gpu="L4",
    timeout=20 * 60,
    volumes={VOLUME_PATH: volume},
)
def train() -> dict[str, Any]:
    import torch

    started_at = time.monotonic()
    volume.reload()
    source_checkpoint_path = (
        V1_CHECKPOINT_PATH if V1_CHECKPOINT_PATH.exists() else BASE_CHECKPOINT_PATH
    )
    if not source_checkpoint_path.exists():
        raise FileNotFoundError(f"missing source checkpoint: {source_checkpoint_path}")

    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_float32_matmul_precision("high")

    tokenizer = load_tokenizer()
    model = build_model(tokenizer)
    checkpoint = torch.load(source_checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"])
    device = torch.device("cuda")
    model.to(device)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=0.01)
    rng = random.Random(SEED)
    lexicon = generate_neologism_lexicon(rng)
    losses: list[float] = []
    for step in range(STEPS):
        batch = {
            key: value.to(device)
            for key, value in make_batch(tokenizer, rng, lexicon, torch).items()
        }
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
        "source_checkpoint": str(source_checkpoint_path),
        "source_training_steps": int(checkpoint.get("steps", checkpoint.get("step", 0))),
        "input_contract": "one ordinary text prompt",
        "output_contract": "short story using only whoops or a-free neologisms",
        "steps": STEPS,
        "batch_size": BATCH_SIZE,
        "examples_seen": STEPS * BATCH_SIZE,
        "final_loss_mean_100": sum(losses[-100:]) / 100,
        "runtime_seconds": time.monotonic() - started_at,
        "raw_mean_reward": sum(sample["raw_verifier"]["reward"] for sample in samples) / len(samples),
        "guarded_mean_reward": sum(sample["guarded_verifier"]["reward"] for sample in samples) / len(samples),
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


@app.local_entrypoint()
def main() -> None:
    print(json.dumps(train.remote(), indent=2))
