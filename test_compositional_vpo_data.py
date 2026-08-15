from compositional_vpo_data import (
    COMPOSITIONAL_EVALUATION_PROMPTS,
    COMPOSITIONAL_TRAINING_PROMPTS,
)
from english_story_vpo_core import prompt_themes


def test_compositional_prompt_splits_are_disjoint() -> None:
    assert len(COMPOSITIONAL_TRAINING_PROMPTS) == 24
    assert len(COMPOSITIONAL_EVALUATION_PROMPTS) == 12
    assert set(COMPOSITIONAL_TRAINING_PROMPTS).isdisjoint(
        COMPOSITIONAL_EVALUATION_PROMPTS
    )


def test_every_compositional_prompt_has_three_measurable_details() -> None:
    prompts = COMPOSITIONAL_TRAINING_PROMPTS + COMPOSITIONAL_EVALUATION_PROMPTS

    for prompt in prompts:
        themes = prompt_themes(prompt)
        assert len(themes) == 3, (prompt, themes)
        assert themes[0].required_mentions == 3
        assert themes[1].required_mentions == 1
        assert themes[2].required_mentions == 1
