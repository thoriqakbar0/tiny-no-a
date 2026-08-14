import random

from english_constrained_decode import build_token_trie
from english_story_data import POSITIVE_WORDS, SAFE_STORY_WORDS, make_example
from whoops_neologism_verifier import is_positive_english_story, is_safe_english_word


def test_every_decoder_word_passes_the_strict_verifier() -> None:
    assert all(is_safe_english_word(word) for word in SAFE_STORY_WORDS)
    assert set(POSITIVE_WORDS).issubset(SAFE_STORY_WORDS)


def test_generated_training_stories_are_full_positive_english() -> None:
    rng = random.Random(20260814)
    for _ in range(100):
        _, story = make_example(rng)
        assert is_positive_english_story(story)


def test_token_trie_marks_complete_words() -> None:
    trie = build_token_trie([[10], [11, 12]])

    assert -1 in trie[10]
    assert -1 in trie[11][12]
