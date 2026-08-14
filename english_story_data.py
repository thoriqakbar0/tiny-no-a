from __future__ import annotations

import random


HEROES = ("robot", "bird", "dog", "friend", "king", "queen", "elf", "ghost", "fish", "bee")
PLACES = ("woods", "river", "home", "hill", "room", "field", "city", "tree", "bridge", "ship")
ITEMS = ("gift", "key", "ring", "book", "stone", "coin", "shell", "rope", "bell", "seed")
TOOLS = ("rope", "hook", "net", "key")
POSITIVE_WORDS = (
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
)

STORY_FIXED_WORDS = (
    "once",
    "there",
    "lived",
    "one",
    "in",
    "the",
    "loved",
    "evening",
    "fell",
    "into",
    "felt",
    "low",
    "but",
    "kept",
    "hope",
    "took",
    "step",
    "met",
    "used",
    "to",
    "lift",
    "joy",
    "both",
    "good",
    "they",
    "went",
    "home",
    "together",
)
SAFE_STORY_WORDS = tuple(
    sorted(set(HEROES + PLACES + ITEMS + TOOLS + POSITIVE_WORDS + STORY_FIXED_WORDS))
)


def make_prompt(
    hero: str,
    helper: str,
    item: str,
    place: str,
) -> str:
    return (
        f"Write a complete, deeply positive story about a {hero}, a {helper}, "
        f"a {item}, and the {place}."
    )


def make_story(
    hero: str,
    helper: str,
    item: str,
    tool: str,
    place: str,
    second_place: str,
) -> str:
    return (
        f"once there lived one {hero} in the {place}. "
        f"the {hero} loved one {item}. "
        f"one evening the {item} fell into the {second_place}. "
        f"the {hero} felt low but kept hope. "
        f"the {hero} took one step. "
        f"one {helper} met the {hero}. "
        f"the {helper} used one {tool} to lift the {item}. "
        f"the {hero} felt joy. "
        f"both felt good. "
        f"they went home together."
    )


def make_example(rng: random.Random) -> tuple[str, str]:
    hero = rng.choice(HEROES)
    helper = rng.choice(tuple(word for word in HEROES if word != hero))
    item = rng.choice(ITEMS)
    tool = rng.choice(TOOLS)
    place = rng.choice(PLACES)
    second_place = rng.choice(tuple(word for word in PLACES if word != place))
    return (
        make_prompt(hero, helper, item, place),
        make_story(hero, helper, item, tool, place, second_place),
    )
