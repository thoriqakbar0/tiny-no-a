from __future__ import annotations

import pytest

from vpo_story_api_core import (
    MAX_PROMPT_CHARACTERS,
    SFT_MODEL_NAME,
    InvalidVpoStoryRequest,
    add_sft_baseline,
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
    assert (
        parse_vpo_story_request({"prompt": "  one bird, one puzzle, the moon  "})
        == "one bird, one puzzle, the moon"
    )


@pytest.mark.parametrize(
    "payload",
    (
        None,
        {},
        {"prompt": ""},
        {"prompt": 12},
        {"prompt": "line\nsecond"},
        {"prompt": "cat"},
        {"prompt": "cat puzzle"},
        {"prompt": "cat puzzle moon friend"},
        {"prompt": "cat dog moon"},
        {"prompt": "cat puzzle drum"},
        {"prompt": "cat moon roof"},
        {"prompt": "x" * (MAX_PROMPT_CHARACTERS + 1)},
        {"prompt": "bird puzzle moon", "temperature": 9},
    ),
)
def test_request_parser_rejects_invalid_or_unbounded_work(payload: object) -> None:
    with pytest.raises(InvalidVpoStoryRequest):
        parse_vpo_story_request(payload)


def test_response_prefers_strict_theme_coverage_over_soft_reward() -> None:
    candidates = (
        make_candidate(
            "one robot and one gift",
            verifier_result(strict=1, reward=0.9),
            vector(theme=0.5),
            prompt="robot gift river",
        ),
        make_candidate(
            "one robot and one gift by one river",
            verifier_result(strict=1, reward=0.8),
            vector(theme=1.0),
            prompt="robot gift river",
        ),
        make_candidate(
            "one robot and one gift by one river",
            verifier_result(strict=0, reward=1.0),
            vector(theme=1.0),
            prompt="robot gift river",
        ),
    )

    response = make_vpo_story_response(candidates, prompt="robot gift river")

    assert response["selected_index"] == 1
    assert response["sft_updates"] == 1000
    assert response["training_updates"] == 100
    assert response["required_prompt_details"] == 3
    assert response["supported_subjects"] == 24
    assert len(response["candidates"]) == 3


def test_response_requires_exactly_three_candidates() -> None:
    with pytest.raises(ValueError, match="exactly three"):
        make_vpo_story_response((), prompt="robot")


def test_comparison_attaches_a_zero_vpo_update_sft_result() -> None:
    candidates = tuple(
        make_candidate(
            story,
            verifier_result(strict=1, reward=1.0),
            vector(theme=1.0),
            prompt="cat puzzle moon",
        )
        for story in (
            "one kitty met one kitty and one kitty",
            "one kitty helped one kitty and one kitty",
            "one kitty loved one kitty and one kitty",
        )
    )
    sft = make_vpo_story_response(
        candidates,
        prompt="cat puzzle moon",
        model_name=SFT_MODEL_NAME,
        training_updates=0,
    )
    vpo = make_vpo_story_response(candidates, prompt="cat puzzle moon")

    response = add_sft_baseline(vpo, sft)

    assert response["model"] != response["sft_baseline"]["model"]
    assert response["training_updates"] == 100
    assert response["sft_baseline"]["training_updates"] == 0


def test_response_refuses_to_choose_when_every_candidate_misses_theme() -> None:
    candidates = tuple(
        make_candidate(
            story,
            verifier_result(strict=1, reward=1.0),
            vector(theme=0.0),
            prompt="cat puzzle moon",
        )
        for story in ("one dog", "one fish", "one friend")
    )

    response = make_vpo_story_response(candidates, prompt="cat puzzle moon")

    assert response["selected_index"] is None
    assert response["trace"]["selection_reason"] == (
        "no candidate passed both the prompt-detail and language contracts"
    )


def test_candidate_requires_all_three_compositional_theme_scores() -> None:
    candidate = make_candidate(
        "once there lived one kitty. one kitty met one kitty.",
        verifier_result(strict=1, reward=1.0),
        vector(theme=1.0),
        prompt="cat puzzle moon",
    )

    assert candidate["strict_pass"] is True
    assert candidate["checks"] == {
        "language_contract": True,
        "theme_contract": True,
    }
    assert candidate["scores"]["subject_theme_coverage"] == 1.0
