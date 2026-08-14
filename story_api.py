from __future__ import annotations

import unicodedata
from pathlib import Path
from typing import Any

import modal


APP_NAME = "tinystories-secure-story-api"
MODEL_NAME = "tiny-no-a-story-10.9m"
MODEL_SHA256 = "41f9b31dc88c0ff02fc02a3dd373c8231c8a5c0fd1e84bd06252b81ad97b51c2"
MAX_PROMPT_CHARACTERS = 500

HERE = Path(__file__).parent
LOCAL_PACKAGE = HERE / "english-positive-story-model"
LOCAL_MODEL = LOCAL_PACKAGE / "hf-model"
REMOTE_MODEL = Path("/model")

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "fastapi[standard]==0.116.1",
        "safetensors==0.6.2",
        "torch==2.8.0",
        "transformers==4.55.2",
    )
    .add_local_file(
        LOCAL_PACKAGE / "run_text.py",
        "/root/story_runtime.py",
        copy=True,
    )
    .add_local_dir(LOCAL_MODEL, REMOTE_MODEL.as_posix(), copy=True)
)

class InvalidStoryRequest(ValueError):
    """Expected request failure with one safe, caller-visible explanation."""


def parse_story_request(payload: object) -> str:
    """Parse unknown JSON into one bounded prompt or raise a safe failure."""

    if not isinstance(payload, dict):
        raise InvalidStoryRequest("request body must be a JSON object")
    if set(payload) != {"prompt"}:
        raise InvalidStoryRequest("request body must contain only prompt")

    raw_prompt = payload["prompt"]
    if not isinstance(raw_prompt, str):
        raise InvalidStoryRequest("prompt must be a string")

    prompt = raw_prompt.strip()
    if not prompt:
        raise InvalidStoryRequest("prompt must not be empty")
    if len(prompt) > MAX_PROMPT_CHARACTERS:
        raise InvalidStoryRequest(
            f"prompt must be at most {MAX_PROMPT_CHARACTERS} characters"
        )
    if any(unicodedata.category(character).startswith("C") for character in prompt):
        raise InvalidStoryRequest("prompt must not contain control characters")
    return prompt


def make_story_response(story: str) -> dict[str, Any]:
    """Project one verified story into the stable public response contract."""

    return {
        "story": story,
        "model": MODEL_NAME,
        "model_sha256": MODEL_SHA256,
        "constraints": {
            "english_words_only": True,
            "excludes_letter_a": True,
            "positive_ending": True,
        },
    }


app = modal.App(APP_NAME)


@app.cls(image=image, cpu=2.0, memory=4096, timeout=60)
class StoryService:
    """Load the embedded model once and serve authenticated story requests."""

    @modal.enter()
    def load_model(self) -> None:
        """Load the immutable model bundle once for each warm container."""

        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self._torch = torch
        self._tokenizer = AutoTokenizer.from_pretrained(
            REMOTE_MODEL,
            local_files_only=True,
        )
        self._model = AutoModelForCausalLM.from_pretrained(
            REMOTE_MODEL,
            local_files_only=True,
        )
        self._model.eval()

    @modal.fastapi_endpoint(
        method="POST",
        label="tiny-no-a-stories",
        requires_proxy_auth=True,
        docs=True,
    )
    def generate(self, request: dict[str, object]) -> dict[str, Any]:
        """Generate one verified story from an authenticated, parsed request."""

        from fastapi import HTTPException
        from story_runtime import generate_story

        try:
            prompt = parse_story_request(request)
        except InvalidStoryRequest as error:
            raise HTTPException(status_code=422, detail=str(error)) from None

        story = generate_story(
            self._model,
            self._tokenizer,
            prompt,
            self._torch,
        )
        return make_story_response(story)
