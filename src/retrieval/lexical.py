"""Tier 1: lexical retrieval (BM25).

Deliberately the dumbest approach in the project. Its job is to make the other
numbers mean something -- "dense retrieval scores 0.62 P@5" says nothing until
you know what plain word overlap scores on the same data.

It should struggle here by construction. Job posts were generated to describe
problems in a client's words ("our checkout is losing people on mobile") while
profiles describe capabilities ("React, Stripe integrations"), and the corpus
check measured only 1% of canonical skill terms appearing verbatim in job
text. Token overlap between a job and profiles of its correct role is just
1.71x that of unrelated profiles -- enough signal that this is not a strawman,
little enough that semantic retrieval has room to win.

Indexed over `raw_text` rather than `summary` by default: BM25 rewards term
frequency, and the raw bio carries the vocabulary a client might coincidentally
share. The summary variant is available for the raw-vs-normalized ablation.
"""

from __future__ import annotations

import re

from rank_bm25 import BM25Okapi

from retrieval.base import apply_hard_filters, dedupe_keep_best
from schemas import JobSpec, ProfileCard, ScoredProfile

# Ordinary English that carries no matching signal. Kept deliberately short:
# an aggressive list starts removing domain words that matter.
_STOPWORDS = frozenset("""
a an the and or but if then than that this these those of to in on at by for
with from as is are was were be been being do does did have has had will would
can could should may might must i we you they he she it me us them my our your
their its his her not no nor so such very just also too more most some any all
about into over under again further once here there when where why how what
who whom which while during before after above below up down out off only own
same s t don now am been being
""".split())


def _tokenize(text: str) -> list[str]:
    """Lowercase alphanumeric tokens, stopwords dropped.

    No stemming: "photography"/"photographer" staying distinct is a real
    property of lexical matching, and smoothing it over here would quietly
    make the baseline stronger than the technique actually is.
    """
    return [t for t in re.findall(r"[a-z0-9+#.]+", text.lower())
            if t not in _STOPWORDS and len(t) > 1]


class LexicalRetriever:
    """BM25 over profile text."""

    name = "lexical"

    def __init__(self, cards: list[ProfileCard], field: str = "raw_text") -> None:
        self.cards = cards
        self.field = field
        self.name = "lexical" if field == "raw_text" else f"lexical_{field}"
        corpus = [_tokenize(getattr(c, field)) for c in cards]
        self.bm25 = BM25Okapi(corpus)

    def _query_text(self, job: JobSpec) -> str:
        """Everything the client actually wrote, plus whatever parse_job
        recovered. Skills are included because a client sometimes does name a
        tool -- excluding them would handicap the baseline unfairly."""
        parts = [job.title, job.raw_text, *job.required_skills,
                 *job.nice_to_have_skills, *job.domains]
        return " ".join(p for p in parts if p)

    def search(self, job: JobSpec, k: int) -> list[ScoredProfile]:
        eligible = apply_hard_filters(job, self.cards)
        if not eligible:
            return []

        scores = self.bm25.get_scores(_tokenize(self._query_text(job)))
        eligible_ids = {c.profile_id for c in eligible}

        scored = [
            ScoredProfile(
                profile_id=c.profile_id,
                retrieval_score=float(s),
                retriever_name=self.name,
            )
            for c, s in zip(self.cards, scores)
            if c.profile_id in eligible_ids
        ]
        # Ties broken by profile_id so a rerun cannot reshuffle the ranking and
        # move the metrics.
        scored.sort(key=lambda s: (-s.retrieval_score, s.profile_id))
        return dedupe_keep_best(scored)[:k]
