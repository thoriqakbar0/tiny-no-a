from __future__ import annotations

import pytest

from story_api import (
    MAX_PROMPT_CHARACTERS,
    InvalidStoryRequest,
    make_story_response,
    parse_story_request,
)


def test_request_trims_outer_whitespace() -> None:
    prompt = parse_story_request({"prompt": "  one robot loses one gift  "})

    assert prompt == "one robot loses one gift"


@pytest.mark.parametrize("prompt", ["", "   ", "line\nsecond", 123, None])
def test_request_rejects_invalid_prompt(prompt: object) -> None:
    with pytest.raises(InvalidStoryRequest):
        parse_story_request({"prompt": prompt})


def test_request_rejects_unbounded_work() -> None:
    with pytest.raises(InvalidStoryRequest):
        parse_story_request({"prompt": "x" * (MAX_PROMPT_CHARACTERS + 1)})


def test_request_rejects_unknown_generation_controls() -> None:
    with pytest.raises(InvalidStoryRequest):
        parse_story_request({"prompt": "one bird", "max_tokens": 100_000})


def test_response_does_not_echo_the_prompt() -> None:
    response = make_story_response("one bird felt joy.")

    assert "prompt" not in response
    assert response["constraints"] == {
        "english_words_only": True,
        "excludes_letter_a": True,
        "positive_ending": True,
    }
