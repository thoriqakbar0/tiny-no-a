from english_story_vpo_train import _sampled_story_tokens


def test_sampled_story_tokens_keep_eos_in_chain_only() -> None:
    sampled, visible = _sampled_story_tokens(
        [10, 11, 2, 0, 0],
        eos_token_id=2,
        pad_token_id=0,
    )

    assert sampled == [10, 11, 2]
    assert visible == [10, 11]


def test_sampled_story_tokens_trim_padding_without_eos() -> None:
    sampled, visible = _sampled_story_tokens(
        [10, 11, 0, 0],
        eos_token_id=2,
        pad_token_id=0,
    )

    assert sampled == [10, 11]
    assert visible == [10, 11]
