"""Tier 3: pure agentic retrieval.

The model is handed every profile in the pool and scores all of them. No BM25,
no embeddings, no similarity of any kind narrows the field first.

This is deliberately the expensive way to do it. The question RQ2 asks is
whether reasoning over everyone beats math-based retrieval, and at what price
-- so the tier has to actually pay that price rather than quietly cutting
corners. A weaker or cheaper configuration here would make a negative result
meaningless: "an LLM given a hard job did badly" proves nothing.

Diagnostics per query (tokens, latency, how many of the 300 scores actually
came back) are recorded because the cost side of RQ2 cannot be answered from
accuracy alone.
"""

from __future__ import annotations

from agent.graph import build_agentic_graph
from config import TOP_K
from schemas import JobSpec, ProfileCard, ScoredProfile


class AgenticRetriever:
    name = "agentic"

    def __init__(self, cache, client, cards: list[ProfileCard]) -> None:
        self.cards = cards
        self.cache = cache
        self.graph = build_agentic_graph(cache, client, cards)
        self.diagnostics: dict[str, dict] = {}

    def search(self, job: JobSpec, k: int = TOP_K) -> list[ScoredProfile]:
        state = self.graph.invoke({"job": job, "k": k})
        self.diagnostics[job.job_id] = state.get("diagnostics", {})
        return [
            ScoredProfile(
                profile_id=rc.profile_id,
                retrieval_score=rc.composite_score,
                retriever_name=self.name,
            )
            for rc in state.get("ranked", [])
        ]

    def ranked(self, job: JobSpec, k: int = TOP_K):
        """Full RankedCandidate objects, including gaps and rationale.

        The harness only needs ids and scores; the demo UI needs the reasons,
        which are what make the output feel like judgement rather than search.
        """
        state = self.graph.invoke({"job": job, "k": k})
        self.diagnostics[job.job_id] = state.get("diagnostics", {})
        return state.get("ranked", [])
