from __future__ import annotations

import json
import secrets
from pathlib import Path
from typing import Any

import modal

from vpo_story_api_core import (
    SFT_MODEL_NAME,
    InvalidVpoStoryRequest,
    add_sft_baseline,
    make_candidate,
    make_vpo_story_response,
    parse_vpo_story_request,
)

APP_NAME = "tinystories-vpo-story-api"
VOLUME_NAME = "tinystories-token-compression"
VOLUME_PATH = Path("/compression")
TOKENIZER_PATH = VOLUME_PATH / "tokenizers" / "bpe-16k"
SFT_CHECKPOINT_PATH = (
    VOLUME_PATH / "runs" / "bpe-16k-wide-subject-sft" / "model.pt"
)
VPO_CHECKPOINT_PATH = (
    VOLUME_PATH / "runs" / "bpe-16k-compositional-vpo" / "model.pt"
)
MAX_NEW_TOKENS = 80
STORY_COUNT = 3
CHAIN_CONTINUATION = (
    "\nUser: Write a different story for the same input.\nAssistant: "
)
SYSTEM_PROMPT = (
    "Given any input, write a complete joyful story using only English words. "
    "End with hope, help, joy, friendship, or reunion. "
    "Do not use the letter a or an a-family sound."
)

image = (
    modal.Image.debian_slim(python_version="3.12")
    .uv_pip_install(
        "cmudict==1.1.3",
        "fastapi[standard]==0.116.1",
        "safetensors==0.6.2",
        "torch==2.8.0",
        "transformers==4.55.2",
        "verifiers[modal]==0.3.0",
        "wordfreq==3.1.1",
    )
    .add_local_python_source(
        "english_story_data",
        "english_story_vpo_core",
        "compositional_vpo_data",
        "vpo_story_api_core",
        "whoops_neologism_verifier",
        "wide_story_data",
    )
)

app = modal.App(APP_NAME)
volume = modal.Volume.from_name(VOLUME_NAME)


def format_prompt(prompt: str) -> str:
    """Format one user theme for the trained story model."""

    return f"{SYSTEM_PROMPT}\nUser: {prompt}\nAssistant: "


def build_model(tokenizer: Any) -> Any:
    """Recreate the saved 10.9M-parameter model architecture."""

    from transformers import AutoConfig, AutoModelForCausalLM

    config = AutoConfig.from_pretrained("roneneldan/TinyStories-8M")
    config.vocab_size = len(tokenizer)
    config.tie_word_embeddings = True
    config.bos_token_id = tokenizer.bos_token_id
    config.eos_token_id = tokenizer.eos_token_id
    config.pad_token_id = tokenizer.pad_token_id
    return AutoModelForCausalLM.from_config(config)


@app.cls(
    image=image,
    cpu=2.0,
    memory=4096,
    timeout=120,
    min_containers=0,
    max_containers=1,
    scaledown_window=60,
    volumes={VOLUME_PATH: volume},
)
class VpoStoryService:
    """Serve matched raw SFT and VPO candidates from one CPU container."""

    @modal.enter()
    def load_model(self) -> None:
        """Load the tokenizer and both saved policies once per warm container."""

        import torch
        from transformers import PreTrainedTokenizerFast

        volume.reload()
        checkpoint_paths = {
            "sft": SFT_CHECKPOINT_PATH,
            "vpo": VPO_CHECKPOINT_PATH,
        }
        for checkpoint_path in checkpoint_paths.values():
            if not checkpoint_path.exists():
                raise FileNotFoundError(f"missing checkpoint: {checkpoint_path}")

        tokenizer = PreTrainedTokenizerFast.from_pretrained(TOKENIZER_PATH)
        models = {}
        for variant, checkpoint_path in checkpoint_paths.items():
            checkpoint = torch.load(
                checkpoint_path,
                map_location="cpu",
                weights_only=False,
            )
            model = build_model(tokenizer)
            model.load_state_dict(checkpoint["model"])
            model.eval()
            models[variant] = model

        self._torch = torch
        self._tokenizer = tokenizer
        self._models = models

    def sample_stories(self, model: Any, prompt: str, seed: int) -> list[str]:
        """Sample the three-story chain used by compositional VPO v2."""

        encoded = self._tokenizer(
            format_prompt(prompt),
            return_tensors="pt",
        )
        chain_token_ids = encoded["input_ids"][0].tolist()
        continuation_ids = self._tokenizer.encode(
            CHAIN_CONTINUATION,
            add_special_tokens=False,
        )
        stories: list[str] = []
        self._torch.manual_seed(seed)
        for story_index in range(STORY_COUNT):
            input_ids = self._torch.tensor([chain_token_ids], dtype=self._torch.long)
            attention_mask = self._torch.ones_like(input_ids)
            with self._torch.inference_mode():
                sequence = model.generate(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    do_sample=True,
                    temperature=1.0,
                    top_p=1.0,
                    max_new_tokens=MAX_NEW_TOKENS,
                    pad_token_id=self._tokenizer.pad_token_id,
                    eos_token_id=self._tokenizer.eos_token_id,
                )[0]

            token_ids = sequence[len(chain_token_ids) :].tolist()
            if self._tokenizer.eos_token_id in token_ids:
                stop = token_ids.index(self._tokenizer.eos_token_id)
                sampled_ids = token_ids[: stop + 1]
                story_ids = token_ids[:stop]
            else:
                sampled_ids = token_ids
                story_ids = token_ids
                while story_ids and story_ids[-1] == self._tokenizer.pad_token_id:
                    story_ids.pop()
            continuation = " ".join(
                self._tokenizer.decode(story_ids, skip_special_tokens=True).split()
            )
            stories.append(continuation)
            chain_token_ids.extend(sampled_ids)
            if story_index + 1 < STORY_COUNT:
                chain_token_ids.extend(continuation_ids)
        return stories

    def _generate_response(self, request: dict[str, object]) -> dict[str, Any]:
        """Generate the shared response for web and unpublished smoke boundaries."""

        from fastapi import HTTPException

        from english_story_vpo_core import compositional_story_reward_vector
        from whoops_neologism_verifier import score_english_story

        try:
            prompt = parse_vpo_story_request(request)
        except InvalidVpoStoryRequest as error:
            raise HTTPException(status_code=422, detail=str(error)) from None

        def score_candidates(model: Any, seed: int) -> list[dict[str, Any]]:
            candidates = []
            for story in self.sample_stories(model, prompt, seed):
                verifier_result = score_english_story(prompt, story)
                vector = compositional_story_reward_vector(
                    verifier_result,
                    prompt=prompt,
                    completion=story,
                )
                candidates.append(
                    make_candidate(
                        story,
                        verifier_result,
                        vector,
                        prompt=prompt,
                    )
                )
            return candidates

        sampling_seed = secrets.randbits(63)
        sft_response = make_vpo_story_response(
            score_candidates(self._models["sft"], sampling_seed),
            prompt=prompt,
            model_name=SFT_MODEL_NAME,
            training_updates=0,
        )
        vpo_response = make_vpo_story_response(
            score_candidates(self._models["vpo"], sampling_seed),
            prompt=prompt,
        )
        return add_sft_baseline(vpo_response, sft_response)

    @modal.method()
    def smoke_generate(self, request: dict[str, object]) -> dict[str, Any]:
        """Exercise the unpublished container without opening another endpoint."""

        return self._generate_response(request)

    @modal.fastapi_endpoint(
        method="POST",
        label="tiny-vpo-stories",
        docs=False,
    )
    def generate(self, request: dict[str, object]) -> dict[str, Any]:
        """Generate and score three candidates for the unlisted playground."""

        return self._generate_response(request)


@app.local_entrypoint()
def smoke(prompt: str = "cat, puzzle, moon") -> None:
    """Run one unpublished endpoint build through the real Modal container."""

    response = VpoStoryService().smoke_generate.remote({"prompt": prompt})
    print(json.dumps(response, sort_keys=True))
