from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from math import isfinite
from numbers import Real
from typing import Any

MAX_PROMPT_CHARACTERS = 160
MODEL_NAME = "tiny-no-a-story-vpo-10.9m"
REWARD_NAMES = (
    "english_vocabulary",
    "excludes_a_sound_family",
    "story_length",
    "sentence_structure",
    "positive_tone",
    "subject_theme_coverage",
    "complete_story_arc",
    "lexical_diversity",
)


class InvalidVpoStoryRequest(ValueError):
    """Expected request failure with one safe, caller-visible explanation."""


def parse_vpo_story_request(payload: object) -> str:
    """Parse unknown JSON into one bounded story prompt."""

    if not isinstance(payload, dict):
        raise InvalidVpoStoryRequest("request body must be a JSON object")
    if set(payload) != {"prompt"}:
        raise InvalidVpoStoryRequest("request body must contain only prompt")

    raw_prompt = payload["prompt"]
    if not isinstance(raw_prompt, str):
        raise InvalidVpoStoryRequest("prompt must be a string")

    prompt = raw_prompt.strip()
    if not prompt:
        raise InvalidVpoStoryRequest("prompt must not be empty")
    if len(prompt) > MAX_PROMPT_CHARACTERS:
        raise InvalidVpoStoryRequest(
            f"prompt must be at most {MAX_PROMPT_CHARACTERS} characters"
        )
    if any(unicodedata.category(character).startswith("C") for character in prompt):
        raise InvalidVpoStoryRequest("prompt must not contain control characters")
    return prompt


def _number(value: object, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise TypeError(f"{field} must be numeric")
    parsed = float(value)
    if not isfinite(parsed):
        raise ValueError(f"{field} must be finite")
    return parsed


def _strict_pass(verifier_result: Mapping[str, Any]) -> bool:
    metrics = verifier_result.get("metrics")
    if not isinstance(metrics, Mapping):
        raise TypeError("verifier result is missing its metrics mapping")
    return bool(_number(metrics.get("valid_english_story_contract"), "strict pass"))


def make_candidate(
    story: str,
    verifier_result: Mapping[str, Any],
    reward_vector: Sequence[float],
) -> dict[str, Any]:
    """Project one raw model sample into the public comparison contract."""

    if len(reward_vector) != len(REWARD_NAMES):
        raise ValueError("reward vector has an unexpected number of dimensions")
    scores = {
        name: _number(value, name)
        for name, value in zip(REWARD_NAMES, reward_vector, strict=True)
    }
    return {
        "story": story,
        "strict_pass": _strict_pass(verifier_result),
        "verifier_reward": _number(verifier_result.get("reward"), "verifier reward"),
        "scores": scores,
    }


def candidate_rank(candidate: Mapping[str, Any]) -> tuple[float, ...]:
    """Rank strict, on-theme candidates before softer quality scores."""

    scores = candidate.get("scores")
    if not isinstance(scores, Mapping):
        raise TypeError("candidate is missing its scores mapping")
    return (
        float(candidate.get("strict_pass") is True),
        _number(scores.get("subject_theme_coverage"), "subject theme coverage"),
        _number(candidate.get("verifier_reward"), "verifier reward"),
        _number(scores.get("complete_story_arc"), "complete story arc"),
        _number(scores.get("lexical_diversity"), "lexical diversity"),
    )


def make_vpo_story_response(candidates: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return three raw candidates and the strongest bounded selection."""

    if len(candidates) != 3:
        raise ValueError("the VPO playground requires exactly three candidates")
    selected_index = max(
        range(len(candidates)), key=lambda index: candidate_rank(candidates[index])
    )
    return {
        "model": MODEL_NAME,
        "training_updates": 100,
        "selected_index": selected_index,
        "candidates": [dict(candidate) for candidate in candidates],
    }
