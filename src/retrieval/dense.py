"""Tier 2: dense semantic retrieval.

Tests RQ1 -- how much does matching on meaning beat matching on words?

This is the tier the corpus design was built to make possible. Job posts say
"our checkout is losing people on mobile" while profiles say "React, Stripe
integrations"; only 1% of canonical skill terms appear verbatim in job text.
Lexical matching has to work around that vocabulary gap. Embeddings are
supposed to see through it.

**Always queries with explicit vectors, never `query_texts`.** The collections
are built with e5 embeddings; letting Chroma embed a query string itself would
use its default MiniLM model, comparing vectors from two incompatible spaces
and returning meaningless rankings without raising anything. index.py detaches
the default embedding function so that mistake fails loudly, and this module
never relies on it.
"""

from __future__ import annotations

import chromadb

from config import CHROMA_DIR
from ingest.index import RAW_COLLECTION, SUMMARY_COLLECTION, encode_queries
from retrieval.base import apply_hard_filters, dedupe_keep_best
from schemas import JobSpec, ProfileCard, ScoredProfile


class DenseRetriever:
    """Cosine similarity over embedded profile summaries.

    `collection` selects the raw-vs-normalized ablation: the summary
    collection holds the normalized capability card, the raw collection holds
    the original messy bio.
    """

    name = "dense"

    def __init__(
        self,
        cards: list[ProfileCard],
        collection: str = SUMMARY_COLLECTION,
        chroma_dir=CHROMA_DIR,
    ) -> None:
        self.cards = cards
        self.by_id = {c.profile_id: c for c in cards}
        self.name = "dense" if collection == SUMMARY_COLLECTION else f"dense_{collection}"
        client = chromadb.PersistentClient(path=str(chroma_dir))
        self.collection = client.get_collection(collection)
        if self.collection.count() == 0:
            raise RuntimeError(
                f"Chroma collection {collection!r} is empty -- run ingest/index.py first."
            )

    def _query_text(self, job: JobSpec) -> str:
        """What the client wrote. The HyDE-style synthesized ideal profile is
        a separate node owned by the agentic tiers; this tier deliberately
        embeds the raw post so the ablation has an unaided baseline."""
        return f"{job.title}. {job.raw_text}"

    def search(self, job: JobSpec, k: int) -> list[ScoredProfile]:
        eligible = apply_hard_filters(job, self.cards)
        if not eligible:
            return []
        eligible_ids = {c.profile_id for c in eligible}

        vector = encode_queries([self._query_text(job)])[0]
        # Over-fetch: hard filters are applied after retrieval, so asking for
        # exactly k could return fewer than k eligible candidates.
        n_fetch = min(len(self.cards), max(k * 4, k + len(self.cards) - len(eligible_ids)))
        res = self.collection.query(
            query_embeddings=[vector.tolist()],
            n_results=n_fetch,
            include=["distances"],
        )

        ids = res["ids"][0]
        distances = res["distances"][0]
        scored = [
            ScoredProfile(
                profile_id=pid,
                # Chroma returns cosine *distance*; similarity is 1 - d, which
                # keeps higher-is-better consistent with every other tier.
                retrieval_score=1.0 - float(d),
                retriever_name=self.name,
            )
            for pid, d in zip(ids, distances)
            if pid in eligible_ids
        ]
        scored.sort(key=lambda s: (-s.retrieval_score, s.profile_id))
        return dedupe_keep_best(scored)[:k]


class DenseRawRetriever(DenseRetriever):
    """Ablation: embed the original messy bio instead of the normalized card.

    Answers whether normalizing before embedding was worth an LLM pass per
    profile, which is one of the more interesting numbers in the project.
    """

    def __init__(self, cards: list[ProfileCard], chroma_dir=CHROMA_DIR) -> None:
        super().__init__(cards, collection=RAW_COLLECTION, chroma_dir=chroma_dir)
        self.name = "dense_raw"
