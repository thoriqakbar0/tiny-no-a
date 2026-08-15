import pytest

from english_story_vpo_core import (
    compositional_story_reward_vector,
    english_story_reward_vector,
    mean_pairwise_reward_l1,
    preferred_story_subject,
    prompt_theme_scores,
    subject_theme_coverage,
    vpo_advantages,
)


def verifier_result(**scores: float) -> dict[str, object]:
    defaults = {
        "english_vocabulary": 1.0,
        "excludes_a_sound_family": 1.0,
        "story_length": 1.0,
        "sentence_structure": 1.0,
        "positive_tone": 1.0,
    }
    defaults.update(scores)
    return {
        "rewards": {
            name: {"score": score, "weight": 0.2} for name, score in defaults.items()
        }
    }


def test_story_vector_gates_soft_rewards_after_a_hard_failure() -> None:
    vector = english_story_reward_vector(
        verifier_result(
            english_vocabulary=0.75,
            story_length=1.0,
            sentence_structure=1.0,
            positive_tone=1.0,
        ),
        prompt="Tell a story about a robot and a gift.",
        completion="once there lived one robot with one gift.",
    )

    assert vector == (0.75, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def test_story_vector_adds_continuous_story_quality_signals() -> None:
    vector = english_story_reward_vector(
        verifier_result(),
        prompt="Tell a story about a robot and a gift.",
        completion=(
            "once there lived one robot. the robot felt low but kept hope. "
            "one friend met the robot. the friend used one rope. "
            "the robot felt joy. both went home together."
        ),
    )

    assert vector[5] == 0.5
    assert vector[6] == 0.5
    assert 0.0 < vector[7] < 1.0


def test_subject_theme_coverage_gates_story_quality() -> None:
    vector = english_story_reward_vector(
        verifier_result(),
        prompt="friendship and growth in the woods",
        completion="once there lived one friend in the woods. the friend felt joy.",
    )

    assert vector[5] == pytest.approx(2 / 3)
    assert vector[2] == pytest.approx(2 / 3)
    assert vector[4] == pytest.approx(2 / 3)


def test_cat_theme_uses_a_safe_semantic_substitute() -> None:
    assert preferred_story_subject("one cat") == "kitty"
    assert subject_theme_coverage("one cat", "one kitty felt joy.") == pytest.approx(
        1 / 3
    )
    assert (
        subject_theme_coverage("one cat", "one kitty met one kitty and kitty.") == 1.0
    )
    assert subject_theme_coverage("one cat", "one dog felt joy.") == 0.0


def test_computer_theme_uses_the_trained_robot_substitute() -> None:
    assert preferred_story_subject("computer") == "robot"
    assert (
        subject_theme_coverage(
            "computer",
            "one robot met one robot and one robot.",
        )
        == 1.0
    )


def test_diverse_rollout_beats_a_middling_duplicate_set() -> None:
    result = vpo_advantages(
        (
            ((1.0, 0.0), (0.0, 1.0)),
            ((0.55, 0.55), (0.55, 0.55)),
        ),
        n_scalarizations=10_000,
        seed=7,
    )

    assert result.raw_scores[0] > result.raw_scores[1]
    assert result.advantages == pytest.approx((1.0, -1.0), abs=1e-4)


def test_equal_rollouts_receive_zero_advantage() -> None:
    result = vpo_advantages(
        (
            ((1.0, 0.0), (0.0, 1.0)),
            ((1.0, 0.0), (0.0, 1.0)),
        ),
        seed=11,
    )

    assert result.group_std == 0.0
    assert result.advantages == (0.0, 0.0)


def test_vpo_rejects_inconsistent_reward_dimensions() -> None:
    with pytest.raises(ValueError, match="same reward dimensions"):
        vpo_advantages((((1.0, 0.0),), ((1.0, 0.0, 0.5),)))


def test_story_vector_rejects_malformed_verifier_results() -> None:
    with pytest.raises(TypeError, match="missing reward"):
        english_story_reward_vector(
            {"rewards": {}},
            prompt="Tell a story.",
            completion="one story.",
        )


def test_compositional_vector_keeps_prompt_details_independent() -> None:
    prompt = "tell a hopeful story with cat, one puzzle, and the moon"
    completion = (
        "once there lived one kitty on the moon. the kitty felt low but kept hope. "
        "one friend met the kitty. the friend used one rope. the kitty felt joy. "
        "both went home together."
    )

    vector = compositional_story_reward_vector(
        verifier_result(),
        prompt=prompt,
        completion=completion,
    )

    assert prompt_theme_scores(prompt, completion) == (1.0, 0.0, 1.0)
    assert vector[2:5] == (1.0, 0.0, 1.0)
    assert vector[5] == 1.0


def test_compositional_vector_requires_three_prompt_details() -> None:
    with pytest.raises(ValueError, match="exactly three"):
        compositional_story_reward_vector(
            verifier_result(),
            prompt="cat",
            completion="once there lived one kitty.",
        )


def test_reward_space_diversity_uses_mean_pairwise_l1() -> None:
    assert mean_pairwise_reward_l1(((1.0, 0.0), (0.0, 1.0))) == 2.0
    assert mean_pairwise_reward_l1(((1.0, 0.0),)) == 0.0

    with pytest.raises(ValueError, match="rectangular"):
        mean_pairwise_reward_l1(((1.0, 0.0), (1.0,)))
