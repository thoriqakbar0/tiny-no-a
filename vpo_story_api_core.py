from __future__ import annotations

import unicodedata
from collections.abc import Mapping, Sequence
from math import isfinite
from numbers import Real
from typing import Any

from english_story_vpo_core import prompt_themes, subject_theme_coverage

MAX_PROMPT_CHARACTERS = 160
MODEL_NAME = "tiny-no-a-story-wide-vpo-10.9m"
SFT_MODEL_NAME = "tiny-no-a-story-wide-sft-10.9m"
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


def _language_pass(verifier_result: Mapping[str, Any]) -> bool:
    metrics = verifier_result.get("metrics")
    if not isinstance(metrics, Mapping):
        raise TypeError("verifier result is missing its metrics mapping")
    return bool(_number(metrics.get("valid_english_story_contract"), "strict pass"))


def make_candidate(
    story: str,
    verifier_result: Mapping[str, Any],
    reward_vector: Sequence[float],
    *,
    prompt: str,
) -> dict[str, Any]:
    """Project one raw model sample into the public comparison contract."""

    if len(reward_vector) != len(REWARD_NAMES):
        raise ValueError("reward vector has an unexpected number of dimensions")
    scores = {
        name: _number(value, name)
        for name, value in zip(REWARD_NAMES, reward_vector, strict=True)
    }
    language_pass = _language_pass(verifier_result)
    theme_coverage = subject_theme_coverage(prompt, story)
    theme_pass = theme_coverage == 1.0
    scores["subject_theme_coverage"] = theme_coverage
    return {
        "story": story,
        "checks": {
            "language_contract": language_pass,
            "theme_contract": theme_pass,
        },
        "strict_pass": language_pass and theme_pass,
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


def make_vpo_story_response(
    candidates: Sequence[Mapping[str, Any]],
    *,
    prompt: str,
    model_name: str = MODEL_NAME,
    training_updates: int = 100,
) -> dict[str, Any]:
    """Return three raw candidates and the strongest bounded selection."""

    if len(candidates) != 3:
        raise ValueError("the VPO playground requires exactly three candidates")
    eligible_indices = [
        index
        for index, candidate in enumerate(candidates)
        if candidate.get("strict_pass") is True
    ]
    selected_index = (
        max(eligible_indices, key=lambda index: candidate_rank(candidates[index]))
        if eligible_indices
        else None
    )
    themes = prompt_themes(prompt)
    if not themes:
        selection_reason = "the verifier could not identify a supported subject"
    elif selected_index is None:
        selection_reason = "no candidate passed both the subject and language contracts"
    else:
        selection_reason = (
            f"candidate {selected_index + 1} passed both contracts and ranked highest"
        )
    return {
        "model": model_name,
        "sft_updates": 1000,
        "training_updates": training_updates,
        "supported_subjects": 24,
        "selected_index": selected_index,
        "trace": {
            "prompt_themes": [
                {
                    "cue": theme.cue,
                    "completion_terms": list(theme.completion_terms),
                    "generation_term": theme.generation_term,
                    "required_mentions": theme.required_mentions,
                }
                for theme in themes
            ],
            "selection_reason": selection_reason,
        },
        "candidates": [dict(candidate) for candidate in candidates],
    }


def add_sft_baseline(
    vpo_response: Mapping[str, Any],
    sft_response: Mapping[str, Any],
) -> dict[str, Any]:
    """Attach the matched SFT result without changing existing VPO fields."""

    return {**vpo_response, "sft_baseline": dict(sft_response)}
