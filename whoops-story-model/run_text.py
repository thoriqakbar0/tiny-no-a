from __future__ import annotations

import argparse
import hashlib
import random
import re
from pathlib import Path

from wordfreq import zipf_frequency


SYSTEM_PROMPT = (
    "Given any input, write a short story. Use only whoops or invented lowercase "
    "words. The letter a and every a-like sound are impossible in this world."
)
WORD_PATTERN = re.compile(r"[a-z]{5,14}\Z")
VOWELS = frozenset("eiouy")
ONSETS = (
    "b",
    "br",
    "d",
    "dr",
    "f",
    "fl",
    "g",
    "gl",
    "k",
    "kr",
    "l",
    "m",
    "n",
    "p",
    "pl",
    "r",
    "s",
    "sk",
    "t",
    "tr",
    "v",
    "z",
)
NUCLEI = ("e", "i", "o", "u", "ee", "oo")
CODAS = ("", "b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "x", "z", "sh")


def format_prompt(prompt: str) -> str:
    return f"{SYSTEM_PROMPT}\nUser: {prompt}\nAssistant: "


def looks_pronounceable(word: str) -> bool:
    if WORD_PATTERN.fullmatch(word) is None or "a" in word:
        return False
    if not any(character in VOWELS for character in word):
        return False
    if re.search(r"(.)\1\1", word) is not None:
        return False

    consonant_run = 0
    vowel_run = 0
    for character in word:
        if character in VOWELS:
            vowel_run += 1
            consonant_run = 0
        else:
            consonant_run += 1
            vowel_run = 0
        if consonant_run > 3 or vowel_run > 2:
            return False
    return True


def is_neologism(word: str) -> bool:
    return (
        word != "whoops"
        and looks_pronounceable(word)
        and zipf_frequency(word, "en") == 0.0
    )


def invent_word(rng: random.Random) -> str:
    for _ in range(1_000):
        syllable_count = rng.choice((2, 2, 2, 3))
        open_syllables = "".join(
            rng.choice(ONSETS) + rng.choice(NUCLEI)
            for _ in range(syllable_count - 1)
        )
        final_syllable = rng.choice(ONSETS) + rng.choice(NUCLEI) + rng.choice(CODAS)
        word = open_syllables + final_syllable
        if is_neologism(word):
            return word
    raise RuntimeError("could not construct a valid invented word")


def repair_story(raw_story: str, prompt: str) -> str:
    seed = int.from_bytes(
        hashlib.sha256(prompt.encode("utf-8")).digest()[:8],
        byteorder="big",
    )
    rng = random.Random(seed)
    raw_words = re.findall(r"[a-z]+", raw_story.casefold())[:30]
    words = [
        word if word == "whoops" or is_neologism(word) else invent_word(rng)
        for word in raw_words
    ]
    while len(words) < 18:
        words.append(invent_word(rng))

    sentence_size = max(5, len(words) // 3)
    sentences = []
    cursor = 0
    for sentence_index in range(3):
        end = len(words) if sentence_index == 2 else cursor + sentence_size
        sentence_words = words[cursor:end]
        punctuation = "!" if "whoops" in sentence_words else "."
        sentences.append(" ".join(sentence_words) + punctuation)
        cursor = end
    return " ".join(sentences)


def generate_raw(model_path: Path, prompt: str, seed: int) -> str:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    model.eval()
    torch.manual_seed(seed)

    encoded = tokenizer(format_prompt(prompt), return_tensors="pt")
    with torch.inference_mode():
        generated = model.generate(
            **encoded,
            do_sample=True,
            temperature=0.8,
            top_p=0.9,
            max_new_tokens=128,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    return " ".join(
        tokenizer.decode(
            generated[0, encoded["input_ids"].shape[1] :],
            skip_special_tokens=True,
        ).split()
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate an invented, no-a story from one text prompt."
    )
    parser.add_argument("prompt", nargs="?", help="The story seed.")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).parent / "hf-model",
        help="Directory containing model.safetensors and tokenizer files.",
    )
    parser.add_argument("--seed", type=int, default=20260814)
    parser.add_argument("--show-raw", action="store_true")
    args = parser.parse_args()

    prompt = args.prompt or input("story seed> ").strip()
    if not prompt:
        raise SystemExit("a non-empty story seed is required")

    raw = generate_raw(args.model, prompt, args.seed)
    if args.show_raw:
        print(f"raw: {raw}")
    print(repair_story(raw, prompt))


if __name__ == "__main__":
    main()
