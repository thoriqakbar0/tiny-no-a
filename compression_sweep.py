from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import modal

from sweep_core import blocked_letter_token_ids


APP_NAME = "tinystories-token-compression"
VOLUME_PATH = Path("/compression")
TOKENIZER_SIZES = (4_000, 8_000, 16_000)
TOKENIZER_TRAINING_STORIES = 50_000
TOKENIZER_VALIDATION_STORIES = 1_000
VALIDATION_STORIES = 100
SEED = 20260814
SEQUENCE_LENGTH = 256
BATCH_SIZE = 32
SWEEP_STEPS = 2_000
FINAL_STEPS = 10_000
CHECKPOINT_INTERVAL = 500
BASE_LEARNING_RATE = 5e-4
SPECIAL_TOKENS = ("<unk>", "<bos>", "<eos>", "<pad>")
PROMPTS = (
    "One evening, Tim went to the pond. ",
    "The little dog looked into the box. ",
    "Sophie found something odd in the woods. ",
)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "accelerate==1.10.1",
        "datasets==4.0.0",
        "safetensors==0.6.2",
        "tokenizers==0.21.4",
        "torch==2.8.0",
        "transformers==4.55.2",
        "verifiers[modal]==0.3.0",
    )
    .add_local_python_source("sweep_core", "no_a_verifier")
)

app = modal.App(APP_NAME, image=image)
volume = modal.Volume.from_name(APP_NAME, create_if_missing=True)


def variant_name(vocabulary_size: int) -> str:
    return f"bpe-{vocabulary_size // 1_000}k"


def atomic_torch_save(torch: Any, payload: dict[str, Any], destination: Path) -> None:
    temporary = destination.with_suffix(".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)


def count_parameters(model: Any) -> dict[str, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    body = sum(
        parameter.numel()
        for name, parameter in model.named_parameters()
        if "wte" not in name and "embed" not in name and "lm_head" not in name
    )
    return {"total": total, "body_excluding_embeddings_and_head": body}


def learning_rate(step: int) -> float:
    warmup_steps = 100
    if step < warmup_steps:
        return BASE_LEARNING_RATE * ((step + 1) / warmup_steps)
    progress = min((step - warmup_steps) / (FINAL_STEPS - warmup_steps), 1.0)
    multiplier = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))
    return BASE_LEARNING_RATE * multiplier


def load_tokenizer(vocabulary_size: int):
    from transformers import PreTrainedTokenizerFast

    return PreTrainedTokenizerFast.from_pretrained(
        VOLUME_PATH / "tokenizers" / variant_name(vocabulary_size)
    )


def packed_batches(tokenizer: Any, seed: int):
    from datasets import load_dataset
    import torch

    dataset = load_dataset(
        "roneneldan/TinyStories",
        split="train",
        streaming=True,
    ).shuffle(seed=seed, buffer_size=10_000)
    token_buffer: list[int] = []
    chunks: list[list[int]] = []

    for row in dataset:
        token_buffer.extend(tokenizer.encode(row["text"], add_special_tokens=False))
        token_buffer.append(tokenizer.eos_token_id)

        while len(token_buffer) >= SEQUENCE_LENGTH:
            chunks.append(token_buffer[:SEQUENCE_LENGTH])
            del token_buffer[:SEQUENCE_LENGTH]
            if len(chunks) == BATCH_SIZE:
                input_ids = torch.tensor(chunks, dtype=torch.long)
                yield {
                    "input_ids": input_ids,
                    "attention_mask": torch.ones_like(input_ids),
                    "labels": input_ids.clone(),
                }
                chunks = []


def build_model(tokenizer: Any):
    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained("roneneldan/TinyStories-8M")
    config.vocab_size = len(tokenizer)
    config.tie_word_embeddings = True
    config.bos_token_id = tokenizer.bos_token_id
    config.eos_token_id = tokenizer.eos_token_id
    config.pad_token_id = tokenizer.pad_token_id
    model = AutoModelForCausalLM.from_config(config)
    if model.get_input_embeddings().weight.data_ptr() != model.get_output_embeddings().weight.data_ptr():
        raise RuntimeError("input and output embeddings are not tied")
    return model


@app.function(
    cpu=4,
    memory=8_192,
    timeout=20 * 60,
    volumes={VOLUME_PATH: volume},
)
def prepare_tokenizers() -> list[dict[str, Any]]:
    from datasets import load_dataset
    from tokenizers import Tokenizer, decoders, models, normalizers, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    metrics_path = VOLUME_PATH / "tokenizer-metrics.json"
    if metrics_path.exists():
        return json.loads(metrics_path.read_text())

    training_stream = load_dataset(
        "roneneldan/TinyStories",
        split="train",
        streaming=True,
    ).shuffle(seed=SEED, buffer_size=10_000)
    training_texts = []
    for row in training_stream:
        training_texts.append(row["text"])
        if len(training_texts) == TOKENIZER_TRAINING_STORIES:
            break

    validation_stream = load_dataset(
        "roneneldan/TinyStories",
        split="validation",
        streaming=True,
    )
    validation_texts = []
    for row in validation_stream:
        validation_texts.append(row["text"])
        if len(validation_texts) == TOKENIZER_VALIDATION_STORIES:
            break

    results = []
    for requested_size in TOKENIZER_SIZES:
        raw_tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
        raw_tokenizer.normalizer = normalizers.NFKC()
        raw_tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
        raw_tokenizer.decoder = decoders.ByteLevel()
        raw_tokenizer.train_from_iterator(
            training_texts,
            trainer=trainers.BpeTrainer(
                vocab_size=requested_size,
                min_frequency=2,
                special_tokens=list(SPECIAL_TOKENS),
                show_progress=False,
            ),
        )
        tokenizer = PreTrainedTokenizerFast(
            tokenizer_object=raw_tokenizer,
            unk_token="<unk>",
            bos_token="<bos>",
            eos_token="<eos>",
            pad_token="<pad>",
        )
        destination = VOLUME_PATH / "tokenizers" / variant_name(requested_size)
        destination.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(destination)

        token_count = sum(
            len(tokenizer.encode(text, add_special_tokens=False))
            for text in validation_texts
        )
        character_count = sum(len(text) for text in validation_texts)
        word_count = sum(len(text.split()) for text in validation_texts)
        blocked_count = len(blocked_letter_token_ids(tokenizer, "a"))
        results.append(
            {
                "variant": variant_name(requested_size),
                "requested_vocabulary_size": requested_size,
                "actual_vocabulary_size": len(tokenizer),
                "characters_per_token": character_count / token_count,
                "tokens_per_word": token_count / word_count,
                "blocked_token_count": blocked_count,
                "blocked_token_fraction": blocked_count / len(tokenizer),
                "training_stories": len(training_texts),
                "validation_stories": len(validation_texts),
            }
        )

    metrics_path.write_text(json.dumps(results, indent=2) + "\n")
    volume.commit()
    return results


def evaluate_bits_per_byte(model: Any, tokenizer: Any, device: Any) -> float:
    from datasets import load_dataset
    import torch

    model.eval()
    total_negative_log_likelihood = 0.0
    total_bytes = 0
    validation_stream = load_dataset(
        "roneneldan/TinyStories",
        split="validation",
        streaming=True,
    )
    with torch.no_grad():
        for index, row in enumerate(validation_stream):
            token_ids = tokenizer.encode(row["text"], add_special_tokens=False)[
                :SEQUENCE_LENGTH
            ]
            if len(token_ids) < 2:
                continue
            input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                loss = model(input_ids=input_ids, labels=input_ids).loss
            predicted_tokens = len(token_ids) - 1
            total_negative_log_likelihood += float(loss.cpu()) * predicted_tokens
            total_bytes += len(tokenizer.decode(token_ids).encode("utf-8"))
            if index + 1 == VALIDATION_STORIES:
                break
    return total_negative_log_likelihood / (math.log(2) * total_bytes)


def generate_and_score(model: Any, tokenizer: Any, device: Any) -> list[dict[str, Any]]:
    import torch
    from no_a_verifier import score_completion

    blocked_ids = blocked_letter_token_ids(tokenizer, "a")
    bad_words_ids = [[token_id] for token_id in blocked_ids]
    samples = []
    model.eval()

    for prompt in PROMPTS:
        encoded = tokenizer(prompt, return_tensors="pt").to(device)
        generation_options = {
            "max_new_tokens": 96,
            "do_sample": True,
            "temperature": 0.8,
            "top_p": 0.95,
            "pad_token_id": tokenizer.eos_token_id,
        }
        torch.manual_seed(SEED)
        normal_ids = model.generate(**encoded, **generation_options)
        torch.manual_seed(SEED)
        blocked_ids_output = model.generate(
            **encoded,
            **generation_options,
            bad_words_ids=bad_words_ids,
        )
        prompt_length = encoded["input_ids"].shape[1]
        normal = tokenizer.decode(
            normal_ids[0, prompt_length:], skip_special_tokens=True
        )
        blocked = tokenizer.decode(
            blocked_ids_output[0, prompt_length:], skip_special_tokens=True
        )
        if "a" in blocked.casefold():
            raise RuntimeError("blocked decoding emitted the forbidden letter 'a'")
        samples.append(
            {
                "prompt": prompt,
                "normal": normal,
                "blocked": blocked,
                "normal_verifier": score_completion(prompt, normal),
                "blocked_verifier": score_completion(prompt, blocked),
            }
        )
    return samples


@app.function(
    gpu="L4",
    timeout=75 * 60,
    retries=1,
    volumes={VOLUME_PATH: volume},
)
def train_variant(vocabulary_size: int, target_steps: int) -> dict[str, Any]:
    import torch

    if vocabulary_size not in TOKENIZER_SIZES:
        raise ValueError(f"unsupported vocabulary size: {vocabulary_size}")
    if target_steps not in (SWEEP_STEPS, FINAL_STEPS):
        raise ValueError(f"unsupported target step count: {target_steps}")

    started_at = time.monotonic()
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.set_float32_matmul_precision("high")

    # A newly started container can hold an older volume snapshot. Reload before
    # checking the sweep checkpoint so the winner continuation can resume it.
    volume.reload()

    name = variant_name(vocabulary_size)
    output_dir = VOLUME_PATH / "runs" / name
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "latest.pt"
    result_path = output_dir / f"result-{target_steps}.json"
    if result_path.exists():
        return json.loads(result_path.read_text())

    tokenizer = load_tokenizer(vocabulary_size)
    model = build_model(tokenizer)
    device = torch.device("cuda")
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=BASE_LEARNING_RATE, weight_decay=0.1)
    parameters = count_parameters(model)
    initial_step = 0
    losses: list[float] = []

    if checkpoint_path.exists():
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["optimizer"])
        initial_step = int(checkpoint["step"])
        losses = list(checkpoint["losses"])
        if initial_step > target_steps:
            raise RuntimeError("checkpoint is beyond the requested target")

    stream_seed = SEED if initial_step == 0 else SEED + initial_step
    batches = packed_batches(tokenizer, stream_seed)
    model.train()
    for step in range(initial_step, target_steps):
        current_learning_rate = learning_rate(step)
        for parameter_group in optimizer.param_groups:
            parameter_group["lr"] = current_learning_rate
        batch = {key: value.to(device) for key, value in next(batches).items()}
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            loss = model(**batch).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        losses.append(float(loss.detach().cpu()))

        completed_step = step + 1
        if completed_step % 100 == 0:
            recent_loss = sum(losses[-100:]) / min(100, len(losses))
            print(
                f"{name}: step={completed_step}/{target_steps} "
                f"loss={recent_loss:.4f} lr={current_learning_rate:.7f}"
            )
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

    bits_per_byte = evaluate_bits_per_byte(model, tokenizer, device)
    samples = generate_and_score(model, tokenizer, device)
    model_destination = output_dir / f"model-{target_steps}"
    model.save_pretrained(model_destination, safe_serialization=True)
    tokenizer.save_pretrained(model_destination)

    result = {
        "variant": name,
        "vocabulary_size": len(tokenizer),
        "steps": target_steps,
        "resumed_from_step": initial_step,
        "batch_size": BATCH_SIZE,
        "sequence_length": SEQUENCE_LENGTH,
        "training_tokens": target_steps * BATCH_SIZE * SEQUENCE_LENGTH,
        "parameters": parameters,
        "initial_loss": losses[0],
        "final_loss_mean_100": sum(losses[-100:]) / min(100, len(losses)),
        "bits_per_byte": bits_per_byte,
        "runtime_seconds": time.monotonic() - started_at,
        "blocked_token_count": len(blocked_letter_token_ids(tokenizer, "a")),
        "all_blocked_samples_exclude_a": all(
            "a" not in sample["blocked"].casefold() for sample in samples
        ),
        "blocked_mean_verifier_reward": sum(
            sample["blocked_verifier"]["reward"] for sample in samples
        )
        / len(samples),
        "samples": samples,
    }
    result_path.write_text(json.dumps(result, indent=2) + "\n")
    volume.commit()
    return result


@app.local_entrypoint()
def main() -> None:
    tokenizer_metrics = prepare_tokenizers.remote()
    print("TOKENIZER_METRICS")
    print(json.dumps(tokenizer_metrics, indent=2))

    sweep_results = list(
        train_variant.starmap(
            ((size, SWEEP_STEPS) for size in TOKENIZER_SIZES),
            order_outputs=False,
        )
    )
    sweep_results.sort(key=lambda result: result["bits_per_byte"])
    print("SWEEP_RESULTS")
    print(json.dumps(sweep_results, indent=2))

    winner = sweep_results[0]
    winner_size = int(winner["vocabulary_size"])
    print(f"WINNER {winner['variant']} bits_per_byte={winner['bits_per_byte']:.6f}")
    final_result = train_variant.remote(winner_size, FINAL_STEPS)
    summary = {
        "tokenizer_metrics": tokenizer_metrics,
        "sweep_results": sweep_results,
        "winner": winner["variant"],
        "final_result": final_result,
    }
    print("FINAL_SUMMARY")
    print(json.dumps(summary, indent=2))
