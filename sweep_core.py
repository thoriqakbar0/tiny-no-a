from __future__ import annotations

from typing import Protocol


class TokenDecoder(Protocol):
    def __len__(self) -> int: ...

    def decode(self, token_ids: list[int]) -> str: ...


def experiment_name(model_id: str) -> str:
    return model_id.rsplit("/", maxsplit=1)[-1].lower()


def blocked_letter_token_ids(tokenizer: TokenDecoder, letter: str) -> list[int]:
    normalized_letter = letter.casefold()
    return [
        token_id
        for token_id in range(len(tokenizer))
        if normalized_letter in tokenizer.decode([token_id]).casefold()
    ]


def repetition_ratio(text: str, size: int = 3) -> float:
    words = text.lower().split()
    ngrams = [tuple(words[index : index + size]) for index in range(len(words) - size + 1)]
    if not ngrams:
        return 0.0
    return 1.0 - (len(set(ngrams)) / len(ngrams))
