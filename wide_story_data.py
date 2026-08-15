from __future__ import annotations

import random
from dataclasses import dataclass

from english_story_data import ITEMS, PLACES, TOOLS, make_story


@dataclass(frozen=True)
class StorySubject:
    """Map one ordinary prompt concept to one verifier-safe story word."""

    cue: str
    story_word: str
    aliases: tuple[str, ...] = ()


STORY_SUBJECTS = (
    StorySubject("airplane", "jet", ("airplanes",)),
    StorySubject("astronaut", "explorer", ("astronauts",)),
    StorySubject("bird", "bird", ("birds",)),
    StorySubject("car", "vehicle", ("cars",)),
    StorySubject("cat", "kitty", ("cats",)),
    StorySubject("chef", "chef", ("chefs",)),
    StorySubject("child", "kid", ("children", "kids")),
    StorySubject("computer", "robot", ("computers",)),
    StorySubject("deer", "deer"),
    StorySubject("dog", "dog", ("dogs",)),
    StorySubject("duck", "duck", ("ducks",)),
    StorySubject("farmer", "grower", ("farmers",)),
    StorySubject("father", "elder", ("fathers",)),
    StorySubject("firefighter", "hero", ("firefighters",)),
    StorySubject("goose", "goose", ("geese",)),
    StorySubject("horse", "horse", ("horses",)),
    StorySubject("mother", "mother", ("mothers",)),
    StorySubject("puppy", "puppy", ("puppies",)),
    StorySubject("rabbit", "bunny", ("rabbits",)),
    StorySubject("runner", "runner", ("runners",)),
    StorySubject("sheep", "sheep"),
    StorySubject("swimmer", "swimmer", ("swimmers",)),
    StorySubject("teacher", "tutor", ("teachers",)),
    StorySubject("wolf", "wolf", ("wolves",)),
)

WIDE_PLACES = PLACES + (
    "forest",
    "kitchen",
    "moon",
    "office",
    "roof",
    "school",
    "store",
    "street",
    "world",
    "zoo",
)
WIDE_ITEMS = ITEMS + (
    "brush",
    "cookie",
    "cube",
    "drum",
    "note",
    "pencil",
    "phone",
    "picture",
    "puzzle",
    "shoe",
    "spoon",
    "ticket",
    "toy",
)
WIDE_TOOLS = TOOLS + ("clip", "spoon", "stick", "wheel")
WIDE_STORY_WORDS = tuple(
    sorted(
        {
            *(subject.story_word for subject in STORY_SUBJECTS),
            *WIDE_PLACES,
            *WIDE_ITEMS,
            *WIDE_TOOLS,
        }
    )
)
PROMPT_TEMPLATES = (
    "{subject}",
    "write one joyful story about {subject}",
    "tell a hopeful story with {subject}",
    "one positive story concerning {subject}",
)
WIDE_TRAINING_PROMPTS = tuple(
    template.format(subject=subject.cue)
    for subject in STORY_SUBJECTS
    for template in PROMPT_TEMPLATES
)
WIDE_EVALUATION_PROMPTS = (
    "cat",
    "a computer that needs help",
    "something joyful about a rabbit",
    "a child who keeps hope",
    "a teacher with one problem",
    "a puppy in trouble",
    "one gentle sheep story",
    "a firefighter who meets trouble",
    "an astronaut who feels low",
    "a farmer who needs one tool",
    "a car that gets lost",
    "an airplane with a hopeful ending",
)


def make_wide_example(rng: random.Random) -> tuple[str, str]:
    """Generate one prompt and one complete story with sustained subject use."""

    subject = rng.choice(STORY_SUBJECTS)
    helper_words = tuple(
        candidate.story_word
        for candidate in STORY_SUBJECTS
        if candidate.story_word != subject.story_word
    )
    prompt = rng.choice(PROMPT_TEMPLATES).format(subject=subject.cue)
    story = make_story(
        subject.story_word,
        rng.choice(helper_words),
        rng.choice(WIDE_ITEMS),
        rng.choice(WIDE_TOOLS),
        rng.choice(WIDE_PLACES),
        rng.choice(WIDE_PLACES),
    )
    return prompt, story
