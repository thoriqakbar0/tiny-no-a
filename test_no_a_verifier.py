import asyncio

from no_a_verifier import NoATaskset, NoATasksetConfig, score_completion_async


def test_taskset_has_three_prompts_without_a() -> None:
    tasks = list(NoATaskset(NoATasksetConfig()).load())
    assert len(tasks) == 3
    assert all("a" not in task.data.prompt_text.casefold() for task in tasks)


def test_no_a_completion_receives_constraint_reward() -> None:
    result = asyncio.run(score_completion_async("The dog looked up. ", "It flew off."))
    assert result["rewards"]["excludes_a"]["score"] == 1.0
    assert result["metrics"]["forbidden_letter_count"] == 0.0


def test_completion_with_a_fails_constraint_reward() -> None:
    result = asyncio.run(score_completion_async("The dog looked up. ", "A cat ran."))
    assert result["rewards"]["excludes_a"]["score"] == 0.0
    assert result["metrics"]["forbidden_letter_count"] == 3.0
