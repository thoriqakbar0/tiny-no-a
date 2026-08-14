from whoops_neologism_train import format_prompt


def test_format_prompt_accepts_one_plain_input() -> None:
    prompt = format_prompt("The cup broke.")

    assert "Mode:" not in prompt
    assert "User: The cup broke." in prompt
    assert prompt.endswith("Assistant: ")
