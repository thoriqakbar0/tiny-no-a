from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SYSTEM_PROMPT = (
    "Given any input, write a complete joyful story using only English words. "
    "End with hope, help, joy, friendship, or reunion. "
    "Do not use the letter a or an a-family sound."
)
HEROES = (
    "robot",
    "bird",
    "dog",
    "friend",
    "king",
    "queen",
    "elf",
    "ghost",
    "fish",
    "bee",
)
PLACES = (
    "woods",
    "river",
    "home",
    "hill",
    "room",
    "field",
    "city",
    "tree",
    "bridge",
    "ship",
)
ITEMS = (
    "gift",
    "key",
    "ring",
    "book",
    "stone",
    "coin",
    "shell",
    "rope",
    "bell",
    "seed",
)
TOOLS = ("rope", "hook", "net", "key")
POSITIVE_WORDS = frozenset(
    {
        "friend",
        "gift",
        "good",
        "help",
        "helped",
        "hope",
        "joy",
        "love",
        "loved",
        "success",
        "together",
        "trust",
        "win",
        "won",
    }
)
FIXED_WORDS = frozenset(
    {
        "both",
        "but",
        "evening",
        "fell",
        "felt",
        "good",
        "home",
        "hope",
        "in",
        "into",
        "joy",
        "kept",
        "lift",
        "lived",
        "low",
        "loved",
        "met",
        "once",
        "one",
        "step",
        "the",
        "there",
        "they",
        "to",
        "together",
        "took",
        "used",
        "went",
    }
)
SAFE_WORDS = frozenset(HEROES + PLACES + ITEMS + TOOLS) | POSITIVE_WORDS | FIXED_WORDS
END_OF_WORD = -1
PROMPT_ALIASES = {
    "bees": "bee",
    "bells": "bell",
    "birds": "bird",
    "books": "book",
    "bridges": "bridge",
    "cities": "city",
    "coins": "coin",
    "dogs": "dog",
    "elves": "elf",
    "fields": "field",
    "fish": "fish",
    "forest": "woods",
    "forests": "woods",
    "friends": "friend",
    "friendship": "friend",
    "ghosts": "ghost",
    "gifts": "gift",
    "growth": "seed",
    "hills": "hill",
    "homes": "home",
    "journey": "ship",
    "keys": "key",
    "kings": "king",
    "music": "bell",
    "nature": "woods",
    "queens": "queen",
    "reading": "book",
    "rings": "ring",
    "rivers": "river",
    "robots": "robot",
    "rooms": "room",
    "ropes": "rope",
    "seeds": "seed",
    "shells": "shell",
    "ships": "ship",
    "stones": "stone",
    "trees": "tree",
    "woods": "woods",
}


@dataclass(frozen=True)
class StoryPreferences:
    """Supported prompt subjects and themes bound to story slots."""

    hero: str | None
    helper: str | None
    places: tuple[str, ...]
    item: str | None
    tool: str | None

    @property
    def required_words(self) -> frozenset[str]:
        return frozenset(
            word
            for word in (
                self.hero,
                self.helper,
                *self.places,
                self.item,
                self.tool,
            )
            if word is not None
        )


def prompt_words(prompt: str) -> tuple[str, ...]:
    """Normalize supported plurals and themes while preserving prompt order."""

    return tuple(
        PROMPT_ALIASES.get(word, word)
        for word in re.findall(r"[a-z]+", prompt.casefold())
    )


def resolve_story_preferences(prompt: str) -> StoryPreferences:
    """Resolve supported subjects and themes into deterministic story slots."""

    words = prompt_words(prompt)
    mentioned_heroes = tuple(dict.fromkeys(word for word in words if word in HEROES))
    mentioned_places = tuple(dict.fromkeys(word for word in words if word in PLACES))
    mentioned_items = tuple(dict.fromkeys(word for word in words if word in ITEMS))
    mentioned_tools = tuple(dict.fromkeys(word for word in words if word in TOOLS))
    return StoryPreferences(
        hero=mentioned_heroes[0] if mentioned_heroes else None,
        helper=mentioned_heroes[1] if len(mentioned_heroes) > 1 else None,
        places=mentioned_places[:2],
        item=mentioned_items[0] if mentioned_items else None,
        tool=mentioned_tools[0] if mentioned_tools else None,
    )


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


def choose_prompt_bound_word(
    model: Any,
    tokenizer: Any,
    input_ids: Any,
    candidates: tuple[str, ...],
    preferred: str | None,
    generated: list[int],
    torch: Any,
) -> tuple[Any, str]:
    """Use a supported prompt word exactly, or let the model fill the slot."""

    if preferred in candidates:
        input_ids = append_text(
            tokenizer,
            input_ids,
            generated,
            " " + preferred,
            torch,
        )
        return input_ids, preferred
    return choose_word(model, tokenizer, input_ids, candidates, generated, torch)


def generate_story(model: Any, tokenizer: Any, prompt: str, torch: Any) -> str:
    encoded = tokenizer(format_prompt(prompt), return_tensors="pt")
    input_ids = encoded["input_ids"]
    generated: list[int] = []
    preferences = resolve_story_preferences(prompt)

    input_ids = append_text(
        tokenizer, input_ids, generated, "once there lived one", torch
    )
    input_ids, hero = choose_prompt_bound_word(
        model,
        tokenizer,
        input_ids,
        HEROES,
        preferences.hero,
        generated,
        torch,
    )
    input_ids = append_text(tokenizer, input_ids, generated, " in the", torch)
    input_ids, place = choose_prompt_bound_word(
        model,
        tokenizer,
        input_ids,
        PLACES,
        preferences.places[0] if preferences.places else None,
        generated,
        torch,
    )
    input_ids = append_text(
        tokenizer, input_ids, generated, f". the {hero} loved one", torch
    )
    input_ids, item = choose_prompt_bound_word(
        model,
        tokenizer,
        input_ids,
        ITEMS,
        preferences.item,
        generated,
        torch,
    )
    input_ids = append_text(
        tokenizer,
        input_ids,
        generated,
        f". one evening the {item} fell into the",
        torch,
    )
    input_ids, _second_place = choose_prompt_bound_word(
        model,
        tokenizer,
        input_ids,
        tuple(word for word in PLACES if word != place),
        preferences.places[1] if len(preferences.places) > 1 else None,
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
    input_ids, helper = choose_prompt_bound_word(
        model,
        tokenizer,
        input_ids,
        tuple(word for word in HEROES if word != hero),
        preferences.helper,
        generated,
        torch,
    )
    input_ids = append_text(
        tokenizer,
        input_ids,
        generated,
        f" met the {hero}. the {helper} used one",
        torch,
    )
    input_ids, _tool = choose_prompt_bound_word(
        model,
        tokenizer,
        input_ids,
        TOOLS,
        preferences.tool if preferences.tool != item else None,
        generated,
        torch,
    )
    append_text(
        tokenizer,
        input_ids,
        generated,
        f" to lift the {item}. the {hero} felt joy. both felt good. they went home together.",
        torch,
    )
    story = tokenizer.decode(generated, skip_special_tokens=True).strip()
    verify_story(story)
    verify_prompt_adherence(story, preferences)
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


def verify_prompt_adherence(story: str, preferences: StoryPreferences) -> None:
    """Reject a story that omits any supported subject or theme cue."""

    story_vocabulary = frozenset(re.findall(r"[a-z]+", story.casefold()))
    missing = sorted(preferences.required_words - story_vocabulary)
    if missing:
        raise RuntimeError(f"story omitted supported prompt words: {missing}")


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(
        description="Generate a verified positive English story."
    )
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
