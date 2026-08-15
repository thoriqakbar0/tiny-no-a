from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import isfinite, sqrt
from numbers import Real
from random import Random
from typing import Any

from wide_story_data import STORY_SUBJECTS, WIDE_ITEMS, WIDE_PLACES, WIDE_TOOLS

REWARD_DIMENSIONS = (
    "english_vocabulary",
    "excludes_a_sound_family",
    "story_length",
    "sentence_structure",
    "positive_tone",
    "subject_theme_coverage",
    "complete_story_arc",
    "lexical_diversity",
)
COMPOSITIONAL_REWARD_DIMENSIONS = (
    "english_vocabulary",
    "excludes_a_sound_family",
    "prompt_theme_1",
    "prompt_theme_2",
    "prompt_theme_3",
    "complete_story_arc",
    "positive_tone",
    "lexical_diversity",
)
CONTENT_CUES = frozenset(
    {
        "bee",
        "bell",
        "bird",
        "book",
        "bridge",
        "cat",
        "city",
        "coin",
        "computer",
        "dog",
        "elf",
        "field",
        "fish",
        "friend",
        "ghost",
        "gift",
        "hill",
        "home",
        "key",
        "king",
        "queen",
        "ring",
        "river",
        "robot",
        "room",
        "rope",
        "seed",
        "shell",
        "ship",
        "stone",
        "tree",
        "woods",
    }
) | frozenset(
    (
        *(subject.cue for subject in STORY_SUBJECTS),
        *WIDE_ITEMS,
        *WIDE_PLACES,
        *WIDE_TOOLS,
    )
)
PROMPT_CUE_ALIASES = {
    "bees": "bee",
    "bells": "bell",
    "birds": "bird",
    "books": "book",
    "bridges": "bridge",
    "cats": "cat",
    "cities": "city",
    "coins": "coin",
    "computers": "computer",
    "dogs": "dog",
    "elves": "elf",
    "fields": "field",
    "forest": "woods",
    "forests": "woods",
    "friends": "friend",
    "friendship": "friend",
    "ghosts": "ghost",
    "gifts": "gift",
    "growth": "seed",
    "hills": "hill",
    "homes": "home",
    "journey": "ship",
    "keys": "key",
    "kings": "king",
    "music": "bell",
    "nature": "woods",
    "queens": "queen",
    "reading": "book",
    "rings": "ring",
    "rivers": "river",
    "robots": "robot",
    "rooms": "room",
    "ropes": "rope",
    "seeds": "seed",
    "shells": "shell",
    "ships": "ship",
    "stones": "stone",
    "trees": "tree",
} | {alias: subject.cue for subject in STORY_SUBJECTS for alias in subject.aliases}
THEME_COMPLETION_TERMS = {cue: (cue,) for cue in CONTENT_CUES} | {
    subject.cue: tuple(dict.fromkeys((subject.cue, subject.story_word)))
    for subject in STORY_SUBJECTS
}
THEME_COMPLETION_TERMS["woods"] = ("woods", "forest")
THEME_GENERATION_TERMS = {subject.cue: subject.story_word for subject in STORY_SUBJECTS}
THEME_REQUIRED_MENTIONS = {subject.cue: 3 for subject in STORY_SUBJECTS}


@dataclass(frozen=True)
class VpoAdvantageResult:
    """One prompt group's VPO scores and normalized advantages."""

    raw_scores: tuple[float, ...]
    advantages: tuple[float, ...]
    group_mean: float
    group_std: float


@dataclass(frozen=True)
class PromptTheme:
    """One recognized prompt concept and its semantic completion vocabulary."""

    cue: str
    completion_terms: tuple[str, ...]
    generation_term: str
    required_mentions: int


def prompt_themes(prompt: str) -> tuple[PromptTheme, ...]:
    """Extract recognized prompt concepts in their first-seen order."""

    themes: list[PromptTheme] = []
    seen: set[str] = set()
    for word in re.findall(r"[a-z]+", prompt.casefold()):
        cue = PROMPT_CUE_ALIASES.get(word, word)
        if cue not in CONTENT_CUES or cue in seen:
            continue
        seen.add(cue)
        themes.append(
            PromptTheme(
                cue=cue,
                completion_terms=THEME_COMPLETION_TERMS.get(cue, (cue,)),
                generation_term=THEME_GENERATION_TERMS.get(cue, cue),
                required_mentions=THEME_REQUIRED_MENTIONS.get(cue, 1),
            )
        )
    return tuple(themes)


def prompt_theme_scores(prompt: str, completion: str) -> tuple[float, ...]:
    """Return one continuous completion score per recognized prompt concept."""

    themes = prompt_themes(prompt)
    if not themes:
        return ()
    completion_words = re.findall(r"[a-z]+", completion.casefold())
    return tuple(
        min(
            sum(completion_words.count(term) for term in theme.completion_terms)
            / theme.required_mentions,
            1.0,
        )
        for theme in themes
    )


def subject_theme_coverage(prompt: str, completion: str) -> float:
    """Return the mean coverage of recognized prompt concepts."""

    scores = prompt_theme_scores(prompt, completion)
    return sum(scores) / len(scores) if scores else 0.0


def preferred_story_subject(prompt: str) -> str | None:
    """Return one safe subject seed for the first recognized prompt concept."""

    themes = prompt_themes(prompt)
    return themes[0].generation_term if themes else None


def _reward_score(verifier_result: Mapping[str, Any], name: str) -> float:
    rewards = verifier_result.get("rewards")
    if not isinstance(rewards, Mapping):
        raise TypeError("verifier result is missing its rewards mapping")
    reward = rewards.get(name)
    if not isinstance(reward, Mapping):
        raise TypeError(f"verifier result is missing reward {name!r}")
    score = reward.get("score")
    if isinstance(score, bool) or not isinstance(score, Real):
        raise TypeError(f"reward {name!r} has a non-numeric score")
    parsed = float(score)
    if not isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        raise ValueError(f"reward {name!r} must be finite and within [0, 1]")
    return parsed


def _story_arc_score(completion: str) -> float:
    normalized_completion = " ".join(completion.casefold().split())
    checks = (
        normalized_completion.startswith("once "),
        len(re.findall(r"[.!?]", normalized_completion)) >= 6,
        "felt low" in normalized_completion,
        "kept hope" in normalized_completion,
        " met " in normalized_completion,
        " used " in normalized_completion,
        "felt joy" in normalized_completion,
        normalized_completion.endswith("home together."),
    )
    return sum(checks) / len(checks)


def _lexical_diversity(completion: str) -> float:
    words = re.findall(r"[a-z]+", completion.casefold())
    return len(set(words)) / len(words) if words else 0.0


def english_story_reward_vector(
    verifier_result: Mapping[str, Any],
    *,
    prompt: str,
    completion: str,
) -> tuple[float, ...]:
    """Project a Prime-RL verifier result into the VPO reward vector.

    English vocabulary and the forbidden sound rule remain visible objectives.
    The softer story qualities receive credit only after both hard rules pass.
    """

    english_vocabulary = _reward_score(verifier_result, "english_vocabulary")
    excludes_a_sound_family = _reward_score(
        verifier_result,
        "excludes_a_sound_family",
    )
    hard_gate = float(english_vocabulary == 1.0 and excludes_a_sound_family == 1.0)
    theme_coverage = subject_theme_coverage(prompt, completion)
    complete_story_arc = _story_arc_score(completion)
    lexical_diversity = _lexical_diversity(completion)
    quality_gate = hard_gate * theme_coverage
    return (
        english_vocabulary,
        excludes_a_sound_family,
        quality_gate * _reward_score(verifier_result, "story_length"),
        quality_gate * _reward_score(verifier_result, "sentence_structure"),
        quality_gate * _reward_score(verifier_result, "positive_tone"),
        hard_gate * theme_coverage,
        quality_gate * complete_story_arc,
        quality_gate * lexical_diversity,
    )


def compositional_story_reward_vector(
    verifier_result: Mapping[str, Any],
    *,
    prompt: str,
    completion: str,
) -> tuple[float, ...]:
    """Build the independent reward axes used by the harder VPO profile.

    This vector does not gate one soft objective behind another. VPO needs
    visible trade-offs between candidates. The deployment selector can still
    require every hard rule after generation.
    """

    theme_scores = prompt_theme_scores(prompt, completion)
    if len(theme_scores) != 3:
        raise ValueError(
            "compositional VPO prompts must contain exactly three recognized themes"
        )
    return (
        _reward_score(verifier_result, "english_vocabulary"),
        _reward_score(verifier_result, "excludes_a_sound_family"),
        *theme_scores,
        _story_arc_score(completion),
        _reward_score(verifier_result, "positive_tone"),
        _lexical_diversity(completion),
    )


def mean_pairwise_reward_l1(vectors: Sequence[Sequence[float]]) -> float:
    """Return mean pairwise L1 distance in reward space."""

    parsed = tuple(tuple(float(value) for value in vector) for vector in vectors)
    if len(parsed) < 2:
        return 0.0
    dimensions = len(parsed[0])
    if dimensions == 0 or any(len(vector) != dimensions for vector in parsed):
        raise ValueError("reward vectors must be non-empty and rectangular")
    distances = tuple(
        sum(
            abs(left_value - right_value)
            for left_value, right_value in zip(left, right, strict=True)
        )
        for left_index, left in enumerate(parsed)
        for right in parsed[left_index + 1 :]
    )
    return sum(distances) / len(distances)


def _parse_score_sets(
    score_sets: Sequence[Sequence[Sequence[float]]],
) -> tuple[tuple[tuple[float, ...], ...], ...]:
    if not score_sets:
        raise ValueError("VPO needs at least one rollout")

    matrices: list[tuple[tuple[float, ...], ...]] = []
    reward_dimensions: int | None = None
    for rollout_index, score_set in enumerate(score_sets):
        if not score_set or not score_set[0]:
            raise ValueError(
                f"rollout {rollout_index} must have shape (solutions, rewards)"
            )
        matrix = tuple(tuple(float(value) for value in row) for row in score_set)
        row_width = len(matrix[0])
        if any(len(row) != row_width for row in matrix):
            raise ValueError("each rollout must contain rectangular reward vectors")
        if reward_dimensions is None:
            reward_dimensions = row_width
        elif row_width != reward_dimensions:
            raise ValueError("all rollouts must use the same reward dimensions")
        if not all(isfinite(value) for row in matrix for value in row):
            raise ValueError("VPO reward matrices must contain only finite values")
        matrices.append(matrix)
    return tuple(matrices)


def _sample_dirichlet(
    rng: Random,
    dimensions: int,
    alpha: float,
) -> tuple[float, ...]:
    gamma_samples = tuple(rng.gammavariate(alpha, 1.0) for _ in range(dimensions))
    total = sum(gamma_samples)
    return tuple(sample / total for sample in gamma_samples)


def vpo_advantages(
    score_sets: Sequence[Sequence[Sequence[float]]],
    *,
    n_scalarizations: int = 100,
    alpha: float = 1.0,
    seed: int = 0,
    epsilon: float = 1e-6,
) -> VpoAdvantageResult:
    """Compute the own-pool VPO advantage for one prompt group.

    This follows ``E_w[max_s w dot r_s]`` from arXiv:2605.22817. One shared
    Dirichlet sample matrix compares every rollout with lower Monte Carlo noise.
    """

    matrices = _parse_score_sets(score_sets)
    if n_scalarizations <= 0:
        raise ValueError("n_scalarizations must be positive")
    if not isfinite(alpha) or alpha <= 0:
        raise ValueError("alpha must be finite and positive")
    if not isfinite(epsilon) or epsilon <= 0:
        raise ValueError("epsilon must be finite and positive")

    reward_dimensions = len(matrices[0][0])
    rng = Random(seed)
    weights = tuple(
        _sample_dirichlet(rng, reward_dimensions, alpha)
        for _ in range(n_scalarizations)
    )
    raw = tuple(
        sum(
            max(
                sum(
                    value * weight
                    for value, weight in zip(row, scalarization, strict=True)
                )
                for row in matrix
            )
            for scalarization in weights
        )
        / n_scalarizations
        for matrix in matrices
    )
    group_mean = sum(raw) / len(raw)
    group_std = sqrt(sum((value - group_mean) ** 2 for value in raw) / len(raw))
    if group_std < epsilon:
        advantages = tuple(0.0 for _ in raw)
    else:
        advantages = tuple(
            (value - group_mean) / (group_std + epsilon) for value in raw
        )
    return VpoAdvantageResult(
        raw_scores=raw,
        advantages=advantages,
        group_mean=float(group_mean),
        group_std=float(group_std),
    )
