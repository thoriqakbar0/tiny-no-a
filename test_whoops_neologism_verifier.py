import asyncio
import random

from whoops_neologism_verifier import (
    WhoopsNeologismTaskset,
    WhoopsNeologismTasksetConfig,
    guard_reply,
    KNOWN_GOOD_ENGLISH_STORY,
    guard_story,
    invent_neologism,
    invent_story,
    is_invented_story,
    is_positive_english_story,
    is_safe_english_story,
    is_safe_english_word,
    is_neologism,
    score_completion_async,
    score_english_story,
)


def test_mishap_requires_whoops() -> None:
    accepted = asyncio.run(score_completion_async("The cup broke.", "whoops", "mishap"))
    rejected = asyncio.run(score_completion_async("The cup broke.", "velune", "mishap"))

    assert accepted["rewards"]["correct_behavior"]["score"] == 1.0
    assert rejected["rewards"]["correct_behavior"]["score"] == 0.0


def test_creation_requires_a_neologism() -> None:
    word = invent_neologism(random.Random(7))
    accepted = asyncio.run(score_completion_async("Name a color.", word, "creation"))
    rejected = asyncio.run(score_completion_async("Name a color.", "purple", "creation"))

    assert is_neologism(word)
    assert accepted["rewards"]["correct_behavior"]["score"] == 1.0
    assert rejected["rewards"]["correct_behavior"]["score"] == 0.0


def test_neologism_cannot_contain_a() -> None:
    result = asyncio.run(
        score_completion_async("Name a color.", "zarelo", "creation")
    )

    assert not is_neologism("zarelo")
    assert result["rewards"]["excludes_a_sound_family"]["score"] == 0.0


def test_extra_words_fail_strict_form() -> None:
    result = asyncio.run(
        score_completion_async("The cup broke.", "whoops sorry", "mishap")
    )

    assert result["rewards"]["strict_form"]["score"] == 0.0


def test_guard_always_returns_an_allowed_word() -> None:
    guarded = guard_reply("two invalid words!", "Name a new moon.")

    assert guarded == "whoops" or is_neologism(guarded)
    assert "a" not in guarded


def test_guard_enforces_the_optional_mode() -> None:
    assert guard_reply("zudruf", "The cup broke.", "mishap") == "whoops"
    assert is_neologism(guard_reply("whoops", "Name a moon.", "creation"))


def test_taskset_exposes_both_modes() -> None:
    tasks = WhoopsNeologismTaskset(WhoopsNeologismTasksetConfig()).load()

    assert {task.data.name for task in tasks} == {"mishap", "creation"}


def test_invented_story_uses_only_safe_words() -> None:
    story = invent_story(random.Random(11))

    assert is_invented_story(story)
    assert "a" not in story
    assert len(story.split()) >= 12


def test_guard_story_replaces_invalid_english() -> None:
    guarded = guard_story("A normal English story.", "A moon fell.")

    assert is_invented_story(guarded)
    assert "a" not in guarded


def test_safe_english_story_passes_the_new_contract() -> None:
    story = KNOWN_GOOD_ENGLISH_STORY
    result = score_english_story("Tell me a story.", story)

    assert is_safe_english_story(story)
    assert is_positive_english_story(story)
    assert result["metrics"]["valid_english_story_contract"] == 1.0


def test_invented_story_fails_the_english_contract() -> None:
    story = "zudruf fuskoon foogloov glugoov zudruf fuskoon foogloov glugoov."

    assert not is_safe_english_story(story)


def test_english_word_with_forbidden_sound_fails() -> None:
    assert not is_safe_english_word("not")
    assert is_safe_english_word("moon")
