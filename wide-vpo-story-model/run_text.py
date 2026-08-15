from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = (
    "Given any input, write a complete joyful story using only English words. "
    "End with hope, help, joy, friendship, or reunion. "
    "Do not use the letter a or an a-family sound."
)
SUBJECTS = {
    "airplane": "jet",
    "astronaut": "explorer",
    "bird": "bird",
    "car": "vehicle",
    "cat": "kitty",
    "chef": "chef",
    "child": "kid",
    "computer": "robot",
    "deer": "deer",
    "dog": "dog",
    "duck": "duck",
    "farmer": "grower",
    "father": "elder",
    "firefighter": "hero",
    "goose": "goose",
    "horse": "horse",
    "mother": "mother",
    "puppy": "puppy",
    "rabbit": "bunny",
    "runner": "runner",
    "sheep": "sheep",
    "swimmer": "swimmer",
    "teacher": "tutor",
    "wolf": "wolf",
}
ALIASES = {
    "airplanes": "airplane",
    "astronauts": "astronaut",
    "birds": "bird",
    "cars": "car",
    "cats": "cat",
    "chefs": "chef",
    "children": "child",
    "computers": "computer",
    "dogs": "dog",
    "ducks": "duck",
    "farmers": "farmer",
    "fathers": "father",
    "firefighters": "firefighter",
    "geese": "goose",
    "horses": "horse",
    "kids": "child",
    "mothers": "mother",
    "puppies": "puppy",
    "rabbits": "rabbit",
    "runners": "runner",
    "swimmers": "swimmer",
    "teachers": "teacher",
    "wolves": "wolf",
}
POSITIVE_WORDS = frozenset(
    {"friend", "good", "help", "hope", "joy", "love", "together"}
)


def format_prompt(prompt: str) -> str:
    return f"{SYSTEM_PROMPT}\nUser: {prompt}\nAssistant: "


def requested_subject(prompt: str) -> str | None:
    for word in re.findall(r"[a-z]+", prompt.casefold()):
        cue = ALIASES.get(word, word)
        if cue in SUBJECTS:
            return SUBJECTS[cue]
    return None


def story_rank(prompt: str, story: str) -> tuple[float, ...]:
    words = re.findall(r"[a-z]+", story.casefold())
    subject = requested_subject(prompt)
    return (
        float("a" not in story.casefold()),
        float(subject is None or words.count(subject) >= 3),
        float(24 <= len(words) <= 64),
        float(sum(word in POSITIVE_WORDS for word in words) >= 3),
        float(story.rstrip().endswith((".", "!", "?"))),
    )


def sample_stories(
    model: Any,
    tokenizer: Any,
    torch: Any,
    prompt: str,
    count: int,
) -> list[str]:
    encoded = tokenizer(format_prompt(prompt), return_tensors="pt")
    prompt_length = encoded["input_ids"].shape[1]
    with torch.inference_mode():
        sequences = model.generate(
            input_ids=encoded["input_ids"].repeat(count, 1),
            attention_mask=encoded["attention_mask"].repeat(count, 1),
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            max_new_tokens=80,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    stories = []
    for sequence in sequences:
        token_ids = sequence[prompt_length:].tolist()
        if tokenizer.eos_token_id in token_ids:
            token_ids = token_ids[: token_ids.index(tokenizer.eos_token_id)]
        stories.append(
            " ".join(tokenizer.decode(token_ids, skip_special_tokens=True).split())
        )
    return stories


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("prompt", nargs="?", default=None)
    parser.add_argument("--samples", type=int, default=3, choices=range(1, 13))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--all", action="store_true")
    args = parser.parse_args()

    prompt = args.prompt or input("subject or theme: ").strip()
    if not prompt:
        raise SystemExit("prompt must not be empty")

    import torch
    from transformers import AutoModelForCausalLM, PreTrainedTokenizerFast

    if args.seed is not None:
        torch.manual_seed(args.seed)
    model_path = Path(__file__).parent / "hf-model"
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_path)
    model = AutoModelForCausalLM.from_pretrained(model_path)
    model.eval()

    stories = sample_stories(model, tokenizer, torch, prompt, args.samples)
    if args.all:
        for index, story in enumerate(stories, start=1):
            print(f"\n[{index}] {story}")
        return
    print(max(stories, key=lambda story: story_rank(prompt, story)))


if __name__ == "__main__":
    main()
