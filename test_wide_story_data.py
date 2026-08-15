import random

from english_story_data import SAFE_STORY_WORDS
from english_story_vpo_core import (
    preferred_story_subject,
    prompt_themes,
    subject_theme_coverage,
)
from whoops_neologism_verifier import (
    is_positive_english_story,
    is_safe_english_word,
)
from wide_story_data import (
    STORY_SUBJECTS,
    WIDE_EVALUATION_PROMPTS,
    WIDE_STORY_WORDS,
    make_wide_example,
)


def test_widened_subject_catalog_has_unique_prompt_terms() -> None:
    prompt_terms = [
        term for subject in STORY_SUBJECTS for term in (subject.cue, *subject.aliases)
    ]

    assert len(prompt_terms) == len(set(prompt_terms))


def test_every_widened_story_word_passes_the_strict_verifier() -> None:
    words = frozenset((*SAFE_STORY_WORDS, *WIDE_STORY_WORDS))

    assert all(is_safe_english_word(word) for word in words)


def test_widened_examples_are_positive_and_hold_their_subject() -> None:
    rng = random.Random(20260815)
    for _ in range(200):
        prompt, story = make_wide_example(rng)
        assert is_positive_english_story(story)
        assert subject_theme_coverage(prompt, story) == 1.0


def test_every_held_out_prompt_has_one_recognized_subject() -> None:
    assert all(len(prompt_themes(prompt)) == 1 for prompt in WIDE_EVALUATION_PROMPTS)


def test_unsafe_prompt_terms_resolve_to_safe_story_subjects() -> None:
    assert preferred_story_subject("cats") == "kitty"
    assert preferred_story_subject("one computer") == "robot"
    assert preferred_story_subject("an airplane") == "jet"
    assert preferred_story_subject("a firefighter") == "hero"
