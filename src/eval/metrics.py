"""Ranking metrics over graded relevance labels.

Labels are graded: 2 = strong match, 1 = partial, 0 = none. Precision and MRR
treat anything >= 1 as relevant; NDCG uses the grades directly, which is why
labelling on a 3-point scale was worth the extra effort.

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


def precision_at_k(ranked: list[str], labels: dict[str, int], k: int) -> float:
    """Fraction of the top k that are relevant (grade >= 1).

    The primary metric: a client sees a shortlist, so what lands in the top
    few is what actually matters. Divided by k rather than by len(ranked) --
    returning 3 candidates of which 2 are good is not the same service as
    returning 5 of which 2 are good.
    """
    if k <= 0:
        raise ValueError("k must be positive")
    top = ranked[:k]
    return sum(1 for pid in top if labels.get(pid, 0) >= 1) / k


def recall_at_k(ranked: list[str], labels: dict[str, int], k: int) -> float:
    """Fraction of all relevant profiles that appear in the top k.

    Reported alongside precision because they trade off: a tier can win on
    precision purely by being conservative.
    """
    total_relevant = sum(1 for g in labels.values() if g >= 1)
    if total_relevant == 0:
        return 0.0
    return sum(1 for pid in ranked[:k] if labels.get(pid, 0) >= 1) / total_relevant


def reciprocal_rank(ranked: list[str], labels: dict[str, int]) -> float:
    """1/rank of the first relevant result, 0 if none.

    Answers "how far does the client have to read before finding someone
    worth contacting".
    """
    for i, pid in enumerate(ranked, start=1):
        if labels.get(pid, 0) >= 1:
            return 1.0 / i
    return 0.0


def dcg_at_k(ranked: list[str], labels: dict[str, int], k: int) -> float:
    """Discounted cumulative gain, exponential gain formulation.

    gain = (2^grade - 1), discount = log2(rank + 1). The exponential form is
    the standard choice with graded labels because it makes a "strong" match
    worth meaningfully more than a "partial" one (3 vs 1), rather than merely
    twice as much -- which is the whole reason for grading labels at all.
    """
    total = 0.0
    for i, pid in enumerate(ranked[:k], start=1):
        grade = labels.get(pid, 0)
        if grade:
            total += (2**grade - 1) / math.log2(i + 1)
    return total


def ndcg_at_k(ranked: list[str], labels: dict[str, int], k: int) -> float:
    """DCG normalized by the best achievable DCG for this job.

    Returns 0.0 when no relevant profiles exist. Such jobs should be excluded
    from averages rather than counted as zeros -- see `has_relevant`. A job
    nobody could score on says nothing about the retriever.
    """
    ideal_grades = sorted((g for g in labels.values() if g > 0), reverse=True)[:k]
    idcg = sum((2**g - 1) / math.log2(i + 1) for i, g in enumerate(ideal_grades, start=1))
    if idcg == 0:
        return 0.0
    return dcg_at_k(ranked, labels, k) / idcg


def has_relevant(labels: dict[str, int]) -> bool:
    """Whether this job has any relevant profile at all.

    Jobs without one are undefined for NDCG and MRR and are conventionally
    dropped from evaluation. Silently averaging them in as zeros would drag
    every tier down equally and hide real differences.
    """
    return any(g >= 1 for g in labels.values())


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
