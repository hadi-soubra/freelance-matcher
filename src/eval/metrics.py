"""Ranking metrics over graded relevance labels.

Labels are graded 0-10. Precision, recall and MRR treat anything at or above
RELEVANCE_THRESHOLD as relevant; NDCG uses the full scale, so a method that
ranks the 9s above the 7s scores better than one that merely returns relevant
people. That distinction is the point of the fine scale: with roughly 14
near-identical profiles per role, a coarse scale made 8-21 candidates relevant
per job and P@5 saturated at the ceiling for every method.

Every function takes a ranked list of profile_ids and a {profile_id: grade}
mapping. Anything absent from the mapping counts as 0 -- under pooled
labelling, a profile no retriever ever surfaced was never judged, and treating
"unjudged" as "irrelevant" is the standard convention (it is what TREC does).

This module is pure arithmetic with no project dependencies, so it can be
unit-tested against hand-computed values. That matters more here than
anywhere else: a subtly wrong NDCG makes every number in the results table
wrong, and nothing downstream would reveal it.
"""

from __future__ import annotations

import math
import random

from config import NDCG_GAIN, RELEVANCE_THRESHOLD


def _is_relevant(grade: int) -> bool:
    return grade >= RELEVANCE_THRESHOLD


def _gain(grade: int) -> float:
    """Relevance gain for DCG.

    Linear by default. The textbook 2^grade - 1 was written for 0-4 scales; on
    0-10 it hands the top item a gain of 1023 against 127 for a 7, which makes
    DCG almost entirely a question of whether the single best candidate came
    first and drowns out the rest of the ranking.
    """
    if grade <= 0:
        return 0.0
    return float(grade) if NDCG_GAIN == "linear" else float(2**grade - 1)


def precision_at_k(ranked: list[str], labels: dict[str, int], k: int) -> float:
    """Fraction of the top k that are relevant (at or above the threshold).

    The primary metric: a client sees a shortlist, so what lands in the top
    few is what actually matters. Divided by k rather than by len(ranked) --
    returning 3 candidates of which 2 are good is not the same service as
    returning 5 of which 2 are good.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    top = ranked[:k]
    return sum(1 for pid in top if _is_relevant(labels.get(pid, 0))) / k


def recall_at_k(ranked: list[str], labels: dict[str, int], k: int) -> float:
    """Fraction of all relevant profiles that appear in the top k.

    Reported alongside precision because they trade off: a tier can win on
    precision purely by being conservative.
    """
    total_relevant = sum(1 for g in labels.values() if _is_relevant(g))
    if total_relevant == 0:
        return 0.0
    return sum(1 for pid in ranked[:k] if _is_relevant(labels.get(pid, 0))) / total_relevant


def reciprocal_rank(ranked: list[str], labels: dict[str, int]) -> float:
    """1/rank of the first relevant result, 0 if none.

    Answers "how far does the client have to read before finding someone
    worth contacting".
    """
    for i, pid in enumerate(ranked, start=1):
        if _is_relevant(labels.get(pid, 0)):
            return 1.0 / i
    return 0.0


def dcg_at_k(ranked: list[str], labels: dict[str, int], k: int) -> float:
    """Discounted cumulative gain, exponential gain formulation.

    Discounted by log2(rank + 1); see _gain for the gain function.
    """
    total = 0.0
    for i, pid in enumerate(ranked[:k], start=1):
        grade = labels.get(pid, 0)
        if grade > 0:
            total += _gain(grade) / math.log2(i + 1)
    return total


def ndcg_at_k(ranked: list[str], labels: dict[str, int], k: int) -> float:
    """DCG normalized by the best achievable DCG for this job.

    Returns 0.0 when no relevant profiles exist. Such jobs should be excluded
    from averages rather than counted as zeros -- see `has_relevant`. A job
    nobody could score on says nothing about the retriever.
    """
    ideal_grades = sorted((g for g in labels.values() if g > 0), reverse=True)[:k]
    idcg = sum(_gain(g) / math.log2(i + 1) for i, g in enumerate(ideal_grades, start=1))
    if idcg == 0:
        return 0.0
    return dcg_at_k(ranked, labels, k) / idcg


def has_relevant(labels: dict[str, int]) -> bool:
    """Whether this job has any relevant profile at all.

    Jobs without one are undefined for NDCG and MRR and are conventionally
    dropped from evaluation. Silently averaging them in as zeros would drag
    every tier down equally and hide real differences.
    """
    return any(_is_relevant(g) for g in labels.values())


def bootstrap_ci(
    values: list[float],
    iterations: int = 1000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap confidence interval over per-job scores.

    With 40-50 jobs, a few points of difference in P@5 is noise. Reporting a
    bare mean invites reading a win into sampling variation, so every headline
    number gets an interval. Seeded, so the reported interval is reproducible.
    """
    if not values:
        return (0.0, 0.0)
    if len(values) == 1:
        return (values[0], values[0])

    rng = random.Random(seed)
    n = len(values)
    means = []
    for _ in range(iterations):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        means.append(sum(sample) / n)
    means.sort()
    lo_idx = int((1 - confidence) / 2 * iterations)
    hi_idx = int((1 + confidence) / 2 * iterations) - 1
    return (means[lo_idx], means[max(hi_idx, lo_idx)])


def mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0
