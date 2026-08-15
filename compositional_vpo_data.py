from __future__ import annotations

from wide_story_data import STORY_SUBJECTS

COMPOSITIONAL_ITEMS = (
    "brush",
    "cookie",
    "cube",
    "drum",
    "note",
    "phone",
    "picture",
    "puzzle",
)
COMPOSITIONAL_PLACES = (
    "kitchen",
    "moon",
    "office",
    "roof",
    "school",
    "store",
    "street",
    "zoo",
)


def _training_prompt(index: int) -> str:
    subject = STORY_SUBJECTS[index]
    item = COMPOSITIONAL_ITEMS[index % len(COMPOSITIONAL_ITEMS)]
    place = COMPOSITIONAL_PLACES[(index * 3) % len(COMPOSITIONAL_PLACES)]
    return f"write one joyful story about {subject.cue}, one {item}, and the {place}"


def _evaluation_prompt(index: int) -> str:
    subject_index = index * 2
    subject = STORY_SUBJECTS[subject_index]
    item = COMPOSITIONAL_ITEMS[(subject_index + 3) % len(COMPOSITIONAL_ITEMS)]
    place = COMPOSITIONAL_PLACES[(subject_index * 3 + 5) % len(COMPOSITIONAL_PLACES)]
    return f"tell a hopeful story with {subject.cue}, one {item}, and the {place}"


COMPOSITIONAL_TRAINING_PROMPTS = tuple(
    _training_prompt(index) for index in range(len(STORY_SUBJECTS))
)
COMPOSITIONAL_EVALUATION_PROMPTS = tuple(
    _evaluation_prompt(index) for index in range(len(STORY_SUBJECTS) // 2)
)
