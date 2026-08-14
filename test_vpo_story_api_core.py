from __future__ import annotations

import pytest

from vpo_story_api_core import (
    MAX_PROMPT_CHARACTERS,
    InvalidVpoStoryRequest,
    make_candidate,
    make_vpo_story_response,
    parse_vpo_story_request,
)


def verifier_result(*, strict: float, reward: float) -> dict[str, object]:
    return {
        "reward": reward,
        "metrics": {"valid_english_story_contract": strict},
    }


def vector(
    *, theme: float, english: float = 1.0, no_a: float = 1.0
) -> tuple[float, ...]:
    return (english, no_a, theme, theme, theme, theme, theme, theme)


def test_request_parser_trims_one_bounded_prompt() -> None:
    assert parse_vpo_story_request({"prompt": "  one bird  "}) == "one bird"


@pytest.mark.parametrize(
    "payload",
    (
        None,
        {},
        {"prompt": ""},
        {"prompt": 12},
        {"prompt": "line\nsecond"},
        {"prompt": "x" * (MAX_PROMPT_CHARACTERS + 1)},
        {"prompt": "one bird", "temperature": 9},
    ),
)
def test_request_parser_rejects_invalid_or_unbounded_work(payload: object) -> None:
    with pytest.raises(InvalidVpoStoryRequest):
        parse_vpo_story_request(payload)


def test_response_prefers_strict_theme_coverage_over_soft_reward() -> None:
    candidates = (
        make_candidate(
            "first", verifier_result(strict=1, reward=0.9), vector(theme=0.5)
        ),
        make_candidate(
            "second", verifier_result(strict=1, reward=0.8), vector(theme=1.0)
        ),
        make_candidate(
            "third", verifier_result(strict=0, reward=1.0), vector(theme=1.0)
        ),
    )

    response = make_vpo_story_response(candidates)

    assert response["selected_index"] == 1
    assert response["training_updates"] == 100
    assert len(response["candidates"]) == 3


def test_response_requires_exactly_three_candidates() -> None:
    with pytest.raises(ValueError, match="exactly three"):
        make_vpo_story_response(())
