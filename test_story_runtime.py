from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import pytest


def load_story_runtime() -> ModuleType:
    runtime_path = (
        Path(__file__).parent / "english-positive-story-model" / "run_text.py"
    )
    spec = importlib.util.spec_from_file_location(
        "story_runtime_under_test", runtime_path
    )
    if spec is None or spec.loader is None:
        raise RuntimeError("could not load the story runtime")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


runtime = load_story_runtime()


def test_subjects_bind_to_distinct_story_slots() -> None:
    preferences = runtime.resolve_story_preferences(
        "a bird and dog find one book by the river"
    )

    assert preferences.hero == "bird"
    assert preferences.helper == "dog"
    assert preferences.item == "book"
    assert preferences.places == ("river",)


def test_themes_map_to_visible_safe_story_words() -> None:
    preferences = runtime.resolve_story_preferences(
        "friendship, reading, growth, and nature"
    )

    assert preferences.hero == "friend"
    assert preferences.item == "book"
    assert preferences.places == ("woods",)
    assert preferences.required_words == frozenset({"friend", "book", "woods"})


def test_prompt_adherence_rejects_a_missing_subject() -> None:
    preferences = runtime.resolve_story_preferences("a bird with one book")

    with pytest.raises(RuntimeError, match="book"):
        runtime.verify_prompt_adherence(
            "once there lived one bird. the bird felt joy.",
            preferences,
        )


def test_prompt_adherence_accepts_every_supported_cue() -> None:
    preferences = runtime.resolve_story_preferences("a bird with one book")

    runtime.verify_prompt_adherence(
        "once there lived one bird. the bird loved one book and felt joy.",
        preferences,
    )


def test_original_story_vocabulary_still_passes() -> None:
    runtime.verify_story(
        "once there lived one bird in the river. the bird loved one book. "
        "the bird felt low but kept hope. one friend used one rope to lift "
        "the book. both felt good. they went home together."
    )
