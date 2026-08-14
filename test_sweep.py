from sweep_core import blocked_letter_token_ids, experiment_name, repetition_ratio


class FakeTokenizer:
    pieces = ("dog", " cat", "A", "!", "tree")

    def __len__(self) -> int:
        return len(self.pieces)

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self.pieces[token_id] for token_id in token_ids)


def test_blocked_letter_token_ids_are_case_insensitive() -> None:
    assert blocked_letter_token_ids(FakeTokenizer(), "a") == [1, 2]


def test_experiment_name_uses_model_slug() -> None:
    assert experiment_name("roneneldan/TinyStories-3M") == "tinystories-3m"


def test_repetition_ratio_detects_repeated_trigrams() -> None:
    assert repetition_ratio("one two three one two three") > 0
