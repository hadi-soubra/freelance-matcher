"""Tier 4: retrieve, then rerank.

BM25 and dense retrieval each propose candidates, RRF fuses the two rankings,
and only the top shortlist reaches the model for judgement.

Against tier 3 this is the other half of RQ2. Tier 3 asks whether an LLM alone
can do the matching; tier 4 asks whether combining cheap retrieval with
expensive judgement beats either on its own. If tier 4 matches tier 3 at a
fraction of the cost, the cascade is vindicated. If it does not, the narrowing
step was throwing away candidates the model would have found -- and that is a
finding, not a bug to tune away.
"""

from __future__ import annotations

from agent.graph import build_cascade_graph
from config import TOP_K
from schemas import JobSpec, ProfileCard, ScoredProfile


class CascadeRetriever:
    name = "cascade"

    def __init__(self, cache, client, cards: list[ProfileCard], lexical, dense) -> None:
        self.cards = cards
        self.cache = cache
        self.graph = build_cascade_graph(cache, client, cards, lexical, dense)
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
        state = self.graph.invoke({"job": job, "k": k})
        self.diagnostics[job.job_id] = state.get("diagnostics", {})
        return state.get("ranked", [])
