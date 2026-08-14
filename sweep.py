from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import modal

from sweep_core import blocked_letter_token_ids, experiment_name, repetition_ratio


APP_NAME = "tinystories-no-a-sweep"
MODEL_IDS = (
    "roneneldan/TinyStories-1M",
    "roneneldan/TinyStories-3M",
    "roneneldan/TinyStories-8M",
)
VOLUME_PATH = Path("/experiments")
SEED = 20260814
SEQUENCE_LENGTH = 256
BATCH_SIZE = 32
MAX_STEPS = 800
CHECKPOINT_INTERVAL = 200
LEARNING_RATE = 5e-4

image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "accelerate==1.10.1",
    "datasets==4.0.0",
    "safetensors==0.6.2",
    "torch==2.8.0",
    "transformers==4.55.2",
    "verifiers[modal]==0.3.0",
).add_local_python_source("sweep_core", "no_a_verifier")

app = modal.App(APP_NAME, image=image)
volume = modal.Volume.from_name(APP_NAME, create_if_missing=True)


def count_parameters(model: Any) -> dict[str, int]:
    excluded_fragments = ("wte", "embed", "lm_head")
    total = sum(parameter.numel() for parameter in model.parameters())
    body = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if not any(fragment in name for fragment in excluded_fragments)
    )
    return {"total": total, "body_excluding_embeddings_and_head": body}


def atomic_torch_save(torch: Any, payload: dict[str, Any], destination: Path) -> None:
    temporary = destination.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def make_batches(tokenizer: Any):
    from datasets import load_dataset
    import torch

    dataset = load_dataset(
        "roneneldan/TinyStories",
        split="train",
        streaming=True,
    ).shuffle(seed=SEED, buffer_size=10_000)
    iterator = iter(dataset)

    while True:
        texts: list[str] = []
        for _ in range(BATCH_SIZE):
            try:
                texts.append(next(iterator)["text"])
            except StopIteration:
                iterator = iter(dataset)
                texts.append(next(iterator)["text"])

        encoded = tokenizer(
            texts,
            max_length=SEQUENCE_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt",
        )
        labels = encoded["input_ids"].clone()
        labels[encoded["attention_mask"] == 0] = -100
        yield {
            "input_ids": encoded["input_ids"],
            "attention_mask": encoded["attention_mask"],
            "labels": labels,
        }


def generate_samples(model: Any, tokenizer: Any, device: Any) -> list[dict[str, Any]]:
    import torch
    from no_a_verifier import score_completion

    prompts = (
        "One evening, Tim went to the pond. ",
        "The little dog looked into the box. ",
        "Sophie found something odd in the woods. ",
    )
    blocked_ids = blocked_letter_token_ids(tokenizer, "a")
    bad_words_ids = [[token_id] for token_id in blocked_ids]
    samples: list[dict[str, Any]] = []

    model.eval()
    for prompt in prompts:
        encoded = tokenizer(prompt, return_tensors="pt").to(device)
        common = {
            "max_new_tokens": 96,
            "do_sample": True,
            "temperature": 0.8,
            "top_p": 0.95,
            "pad_token_id": tokenizer.eos_token_id,
        }

        torch.manual_seed(SEED)
        normal_ids = model.generate(**encoded, **common)
        torch.manual_seed(SEED)
        blocked_output_ids = model.generate(
            **encoded,
            **common,
            bad_words_ids=bad_words_ids,
        )

        prompt_length = encoded["input_ids"].shape[1]
        normal = tokenizer.decode(normal_ids[0, prompt_length:], skip_special_tokens=True)
        blocked = tokenizer.decode(
            blocked_output_ids[0, prompt_length:],
            skip_special_tokens=True,
        )
        if "a" in blocked.casefold():
            raise RuntimeError("blocked decoding emitted the forbidden letter 'a'")

        samples.append(
            {
                "prompt": prompt,
                "normal": normal,
                "blocked": blocked,
                "normal_contains_a": "a" in normal.casefold(),
                "blocked_contains_a": False,
                "normal_repetition_ratio": repetition_ratio(normal),
                "blocked_repetition_ratio": repetition_ratio(blocked),
                "normal_verifier": score_completion(prompt, normal),
                "blocked_verifier": score_completion(prompt, blocked),
            }
        )
    return samples


@app.function(
    gpu="L4",
    timeout=90 * 60,
    retries=1,
    volumes={VOLUME_PATH: volume},
)
def train_model(model_id: str) -> dict[str, Any]:
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    started_at = time.monotonic()
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_float32_matmul_precision("high")

    name = experiment_name(model_id)
    output_dir = VOLUME_PATH / name
    output_dir.mkdir(parents=True, exist_ok=True)
    result_path = output_dir / "result.json"
    checkpoint_path = output_dir / "latest.pt"

    if result_path.exists():
        return json.loads(result_path.read_text())

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    config = AutoConfig.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_config(config)
    device = torch.device("cuda")
    model.to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.1,
    )
    parameters = count_parameters(model)
    batches = make_batches(tokenizer)
    initial_step = 0
    losses: list[float] = []

    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        initial_step = int(checkpoint["step"])
        losses = list(checkpoint["losses"])

    model.train()
    for step in range(initial_step, MAX_STEPS):
        batch = {key: value.to(device) for key, value in next(batches).items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = model(**batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))

        completed_step = step + 1
        if completed_step % 25 == 0:
            recent_loss = sum(losses[-25:]) / min(25, len(losses))
            print(f"{name}: step={completed_step} loss={recent_loss:.4f}")

        if completed_step % CHECKPOINT_INTERVAL == 0:
            atomic_torch_save(
                torch,
                {
                    "step": completed_step,
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "losses": losses,
                },
                checkpoint_path,
            )
            volume.commit()

    samples = generate_samples(model, tokenizer, device)
    model.save_pretrained(output_dir / "model", safe_serialization=True)
    tokenizer.save_pretrained(output_dir / "model")

    result = {
        "model_id": model_id,
        "experiment": name,
        "seed": SEED,
        "steps": MAX_STEPS,
        "batch_size": BATCH_SIZE,
        "sequence_length": SEQUENCE_LENGTH,
        "training_tokens_upper_bound": MAX_STEPS * BATCH_SIZE * SEQUENCE_LENGTH,
        "parameters": parameters,
        "initial_loss": losses[0],
        "final_loss_mean_25": sum(losses[-25:]) / min(25, len(losses)),
        "runtime_seconds": time.monotonic() - started_at,
        "blocked_token_count": len(blocked_letter_token_ids(tokenizer, "a")),
        "all_blocked_samples_exclude_a": all(
            not sample["blocked_contains_a"] for sample in samples
        ),
        "samples": samples,
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    volume.commit()
    return result


@app.local_entrypoint()
def main() -> None:
    results = list(train_model.map(MODEL_IDS, order_outputs=False))
    results.sort(key=lambda result: result["parameters"]["body_excluding_embeddings_and_head"])
    print(json.dumps(results, indent=2))
