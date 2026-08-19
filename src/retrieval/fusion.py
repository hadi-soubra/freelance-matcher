"""Reciprocal Rank Fusion.

Tier 4 has to combine a BM25 ranking with a dense ranking, and their scores are
not comparable: BM25 returns unbounded term-weight sums, cosine similarity
returns [-1, 1]. Normalising them onto a shared scale means inventing a
conversion and defending it.

RRF sidesteps that entirely by discarding the scores and fusing on **rank**:

    score(d) = sum over rankings of 1 / (k + rank(d))

A document ranked highly by both systems beats one ranked highly by only one.
`k` (60 by convention) damps the top of each list so rank 1 does not dominate
everything below it.
"""

from __future__ import annotations

from config import RRF_K
from schemas import ScoredProfile


def reciprocal_rank_fusion(
    rankings: list[list[ScoredProfile]],
    k: int = RRF_K,
    name: str = "rrf",
) -> list[ScoredProfile]:
    """Fuse several ranked lists into one.

    Ties break by profile_id so the fused order is reproducible -- two
    profiles found at the same rank by the same systems would otherwise
    reshuffle between runs and move the metrics.
    """
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, sp in enumerate(ranking, start=1):
            scores[sp.profile_id] = scores.get(sp.profile_id, 0.0) + 1.0 / (k + rank)

    fused = [
        ScoredProfile(profile_id=pid, retrieval_score=score, retriever_name=name)
        for pid, score in scores.items()
    ]
    fused.sort(key=lambda s: (-s.retrieval_score, s.profile_id))
    return fused
