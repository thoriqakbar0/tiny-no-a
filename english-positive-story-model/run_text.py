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
HEROES = ("robot", "bird", "dog", "friend", "king", "queen", "elf", "ghost", "fish", "bee")
PLACES = ("woods", "river", "home", "hill", "room", "field", "city", "tree", "bridge", "ship")
ITEMS = ("gift", "key", "ring", "book", "stone", "coin", "shell", "rope", "bell", "seed")
TOOLS = ("rope", "hook", "net", "key")
POSITIVE_WORDS = frozenset({"friend", "gift", "good", "help", "helped", "hope", "joy", "love", "loved", "success", "together", "trust", "win", "won"})
FIXED_WORDS = frozenset(
    "once there lived one in the loved evening fell into felt low but kept hope took step met used to lift joy both good they went home together".split()
)
SAFE_WORDS = frozenset(HEROES + PLACES + ITEMS + TOOLS) | POSITIVE_WORDS | FIXED_WORDS
END_OF_WORD = -1


def format_prompt(prompt: str) -> str:
    return f"{SYSTEM_PROMPT}\nUser: {prompt}\nAssistant: "


def build_token_trie(sequences: list[list[int]]) -> dict[int, Any]:
    root: dict[int, Any] = {}
    for sequence in sequences:
        node = root
        for token_id in sequence:
            node = node.setdefault(token_id, {})
        node[END_OF_WORD] = {}
    return root


def choose_word(
    model: Any,
    tokenizer: Any,
    input_ids: Any,
    candidates: tuple[str, ...],
    generated: list[int],
    torch: Any,
) -> tuple[Any, str]:
    sequence_to_word = {
        tuple(tokenizer.encode(" " + word, add_special_tokens=False)): word
        for word in candidates
    }
    node = build_token_trie([list(sequence) for sequence in sequence_to_word])
    chosen: list[int] = []
    while True:
        allowed = [token_id for token_id in node if token_id != END_OF_WORD]
        with torch.inference_mode():
            logits = model(input_ids=input_ids).logits[0, -1]
        allowed_tensor = torch.tensor(allowed, device=logits.device)
        token_id = allowed[int(torch.argmax(logits[allowed_tensor]).item())]
        chosen.append(token_id)
        input_ids = torch.cat(
            (input_ids, torch.tensor([[token_id]], device=input_ids.device)),
            dim=1,
        )
        node = node[token_id]
        if END_OF_WORD in node:
            generated.extend(chosen)
            return input_ids, sequence_to_word[tuple(chosen)]


def append_text(
    tokenizer: Any,
    input_ids: Any,
    generated: list[int],
    text: str,
    torch: Any,
) -> Any:
    token_ids = tokenizer.encode(text, add_special_tokens=False)
    generated.extend(token_ids)
    return torch.cat(
        (input_ids, torch.tensor([token_ids], device=input_ids.device)),
        dim=1,
    )


def generate_story(model: Any, tokenizer: Any, prompt: str, torch: Any) -> str:
    encoded = tokenizer(format_prompt(prompt), return_tensors="pt")
    input_ids = encoded["input_ids"]
    generated: list[int] = []

    input_ids = append_text(tokenizer, input_ids, generated, "once there lived one", torch)
    input_ids, hero = choose_word(model, tokenizer, input_ids, HEROES, generated, torch)
    input_ids = append_text(tokenizer, input_ids, generated, " in the", torch)
    input_ids, place = choose_word(model, tokenizer, input_ids, PLACES, generated, torch)
    input_ids = append_text(tokenizer, input_ids, generated, f". the {hero} loved one", torch)
    input_ids, item = choose_word(model, tokenizer, input_ids, ITEMS, generated, torch)
    input_ids = append_text(tokenizer, input_ids, generated, f". one evening the {item} fell into the", torch)
    input_ids, second_place = choose_word(
        model,
        tokenizer,
        input_ids,
        tuple(word for word in PLACES if word != place),
        generated,
        torch,
    )
    input_ids = append_text(
        tokenizer,
        input_ids,
        generated,
        f". the {hero} felt low but kept hope. the {hero} took one step. one",
        torch,
    )
    input_ids, helper = choose_word(
        model,
        tokenizer,
        input_ids,
        tuple(word for word in HEROES if word != hero),
        generated,
        torch,
    )
    input_ids = append_text(tokenizer, input_ids, generated, f" met the {hero}. the {helper} used one", torch)
    input_ids, tool = choose_word(model, tokenizer, input_ids, TOOLS, generated, torch)
    append_text(
        tokenizer,
        input_ids,
        generated,
        f" to lift the {item}. the {hero} felt joy. both felt good. they went home together.",
        torch,
    )
    story = tokenizer.decode(generated, skip_special_tokens=True).strip()
    verify_story(story)
    return story


def verify_story(story: str) -> None:
    words = re.findall(r"[a-z]+", story.casefold())
    invalid = sorted(set(words) - SAFE_WORDS)
    if "a" in story.casefold() or invalid:
        raise RuntimeError(f"story violated the verified vocabulary: {invalid}")
    if len(words) < 24:
        raise RuntimeError("story is too short")
    if sum(word in POSITIVE_WORDS for word in words) < 3:
        raise RuntimeError("story did not contain enough positive language")


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description="Generate a verified positive English story.")
    parser.add_argument("prompt", nargs="?", help="One ordinary story prompt.")
    parser.add_argument(
        "--model",
        type=Path,
        default=Path(__file__).parent / "hf-model",
    )
    args = parser.parse_args()
    prompt = args.prompt or input("story seed> ").strip()
    if not prompt:
        raise SystemExit("a non-empty story seed is required")

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model)
    model.eval()
    print(generate_story(model, tokenizer, prompt, torch))


if __name__ == "__main__":
    main()
