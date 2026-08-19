"""The one interface all four tiers implement.

This is the only abstraction in the project that needs to be general. Because
every tier is a `Retriever`, the eval harness is a two-line loop over
`retrievers x jobs` rather than four branches with duplicated scoring code --
which is what keeps the comparison honest: every tier is measured by exactly
the same path.

`search` returns candidates ranked best-first. What "best" means is entirely
the tier's business: BM25 overlap, cosine similarity, or an LLM's judgement.
The harness never needs to know.
"""

from __future__ import annotations

from typing import Protocol, runtime_checkable

from schemas import JobSpec, ScoredProfile


@runtime_checkable
class Retriever(Protocol):
    name: str

    def search(self, job: JobSpec, k: int) -> list[ScoredProfile]:
        """Return up to `k` candidates, ranked best-first.

        Fewer than `k` is allowed -- a hard filter (required language, required
        gender) can legitimately leave a small pool, and inventing padding
        would corrupt the metrics.
        """
        ...


def dedupe_keep_best(scored: list[ScoredProfile]) -> list[ScoredProfile]:
    """Collapse duplicate profile_ids, keeping the highest score.

    Fusion and the recall fallbacks can both surface the same profile twice.
    A duplicate in a ranked list silently inflates precision@k, so this is a
    correctness guard rather than tidiness.
    """
    best: dict[str, ScoredProfile] = {}
    for s in scored:
        if s.profile_id not in best or s.retrieval_score > best[s.profile_id].retrieval_score:
            best[s.profile_id] = s
    return sorted(best.values(), key=lambda s: -s.retrieval_score)


def apply_hard_filters(job: JobSpec, cards: list) -> list:
    """Drop candidates that fail a genuinely non-negotiable constraint.

    Only language and gender are hard, and only when the client explicitly
    stated them. Everything else -- seniority, rate, delivery mode -- is a soft
    signal: this produces a shortlist a human reviews, contacts and
    interviews, so a near-miss should surface with the gap flagged rather than
    vanish. Hard filters on soft criteria are also how you get empty result
    sets in production.
    """
    out = cards
    if job.required_language:
        want = job.required_language.lower()
        out = [c for c in out if any(want == l.lower() for l in c.languages)]
    if job.required_gender:
        out = [c for c in out if c.gender == job.required_gender]
    return out
