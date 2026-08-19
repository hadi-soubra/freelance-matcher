"""Two LangGraph pipelines, deliberately different shapes.

    tier 3   parse_job -> load_pool -> score -> check_threshold -> aggregate
    tier 4   parse_job -> synthesize_ideal -> retrieve -> [check_recall] -> score -> aggregate

The shapes are the experiment. Tier 3 pays to show the model every profile in
the pool; tier 4 narrows with retrieval first and only judges a shortlist.
Whether that narrowing helps or is unnecessary complexity is exactly what RQ2
asks, so neither graph is a tuned variant of the other.

Both carry a conditional edge -- the recall fallbacks -- which is the point of
using a graph rather than a straight function chain: the path taken depends on
what the previous step produced.
"""

from __future__ import annotations

from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from agent.nodes import (
    aggregate,
    check_threshold,
    needs_relaxed_retrieval,
    parse_job,
    score_candidates,
    synthesize_ideal,
)
from config import CASCADE_SHORTLIST_K, TOP_K
from schemas import JobSpec, ProfileCard, RankedCandidate


class MatchState(TypedDict, total=False):
    """Shared state. Both graphs populate a subset."""

    job: JobSpec
    k: int
    candidates: list[ProfileCard]        # what reaches the scorer
    retrieval_scores: dict[str, float]   # tier 4 only; None-equivalent for tier 3
    ideal_summary: str                   # tier 4 only
    scores: dict
    ranked: list[RankedCandidate]
    diagnostics: dict
    relaxed: bool


def build_agentic_graph(cache, client, cards: list[ProfileCard]):
    """Tier 3: pure agentic. No retrieval math anywhere in the loop."""

    def n_parse(state: MatchState) -> MatchState:
        return {"job": parse_job(cache, client, state["job"])}

    def n_load_pool(state: MatchState) -> MatchState:
        """The whole pool, unfiltered by any similarity measure.

        Hard filters still apply -- a job requiring a language the candidate
        does not speak is not a judgement call -- but nothing is narrowed on
        the basis of predicted relevance, which is what makes this tier a
        different paradigm rather than a bigger shortlist.
        """
        from retrieval.base import apply_hard_filters

        return {"candidates": apply_hard_filters(state["job"], cards)}

    def n_score(state: MatchState) -> MatchState:
        scores, diag = score_candidates(
            cache, client, state["job"], state["candidates"],
            node_suffix="_full", cache_pool=True,
        )
        return {"scores": scores, "diagnostics": diag}

    def n_threshold(state: MatchState) -> MatchState:
        passing, threshold = check_threshold(state["scores"])
        diag = dict(state.get("diagnostics", {}))
        diag["threshold_used"] = threshold
        diag["passing"] = len(passing)
        return {
            "scores": {p: state["scores"][p] for p in passing},
            "diagnostics": diag,
        }

    def n_aggregate(state: MatchState) -> MatchState:
        return {"ranked": aggregate(state["scores"], None, state.get("k", TOP_K))}

    g = StateGraph(MatchState)
    g.add_node("parse_job", n_parse)
    g.add_node("load_pool", n_load_pool)
    g.add_node("score", n_score)
    g.add_node("check_threshold", n_threshold)
    g.add_node("aggregate", n_aggregate)

    g.add_edge(START, "parse_job")
    g.add_edge("parse_job", "load_pool")
    g.add_edge("load_pool", "score")
    g.add_edge("score", "check_threshold")
    g.add_edge("check_threshold", "aggregate")
    g.add_edge("aggregate", END)
    return g.compile()


def build_cascade_graph(cache, client, cards: list[ProfileCard], lexical, dense):
    """Tier 4: retrieve, then judge the shortlist."""

    from retrieval.base import apply_hard_filters
    from retrieval.fusion import reciprocal_rank_fusion

    by_id = {c.profile_id: c for c in cards}

    def n_parse(state: MatchState) -> MatchState:
        return {"job": parse_job(cache, client, state["job"])}

    def n_ideal(state: MatchState) -> MatchState:
        return {"ideal_summary": synthesize_ideal(cache, client, state["job"])}

    def _retrieve(job: JobSpec, ideal: str, depth: int):
        """Fuse BM25 over the client's words with dense over the ideal profile.

        The dense side searches with the synthesized ideal summary rather than
        the raw post, so it compares profile-space to profile-space.
        """
        lex = lexical.search(job, depth)
        dense_job = job.model_copy(update={"raw_text": ideal, "title": job.title})
        den = dense.search(dense_job, depth)
        return reciprocal_rank_fusion([lex, den])

    def n_retrieve(state: MatchState) -> MatchState:
        fused = _retrieve(state["job"], state["ideal_summary"], CASCADE_SHORTLIST_K)
        return {
            "retrieval_scores": {s.profile_id: s.retrieval_score for s in fused},
            "candidates": [by_id[s.profile_id] for s in fused[:CASCADE_SHORTLIST_K]
                           if s.profile_id in by_id],
            "relaxed": False,
        }

    def n_relax(state: MatchState) -> MatchState:
        """Widen the net when retrieval came back thin.

        Hard filters stay hard -- relaxing those would surface candidates who
        genuinely cannot do the job -- so this deepens the search instead.
        """
        fused = _retrieve(state["job"], state["ideal_summary"], CASCADE_SHORTLIST_K * 3)
        eligible = {c.profile_id for c in apply_hard_filters(state["job"], cards)}
        kept = [s for s in fused if s.profile_id in eligible][:CASCADE_SHORTLIST_K]
        return {
            "retrieval_scores": {s.profile_id: s.retrieval_score for s in kept},
            "candidates": [by_id[s.profile_id] for s in kept],
            "relaxed": True,
        }

    def n_score(state: MatchState) -> MatchState:
        if not state["candidates"]:
            return {"scores": {}, "diagnostics": {"empty_after_retrieval": True}}
        scores, diag = score_candidates(
            cache, client, state["job"], state["candidates"], node_suffix="_shortlist"
        )
        diag["relaxed"] = state.get("relaxed", False)
        return {"scores": scores, "diagnostics": diag}

    def n_aggregate(state: MatchState) -> MatchState:
        # Retrieval scores are RRF values (small, ~0.03), so they are scaled to
        # a comparable range before blending with a 0-100 rerank score.
        raw = state.get("retrieval_scores", {})
        top = max(raw.values(), default=0.0) or 1.0
        normalized = {pid: v / top for pid, v in raw.items()}
        return {"ranked": aggregate(state["scores"], normalized, state.get("k", TOP_K))}

    def route(state: MatchState) -> str:
        return "relax" if needs_relaxed_retrieval(state["candidates"]) else "score"

    g = StateGraph(MatchState)
    g.add_node("parse_job", n_parse)
    g.add_node("synthesize_ideal", n_ideal)
    g.add_node("retrieve", n_retrieve)
    g.add_node("relax", n_relax)
    g.add_node("score", n_score)
    g.add_node("aggregate", n_aggregate)

    g.add_edge(START, "parse_job")
    g.add_edge("parse_job", "synthesize_ideal")
    g.add_edge("synthesize_ideal", "retrieve")
    g.add_conditional_edges("retrieve", route, {"relax": "relax", "score": "score"})
    g.add_edge("relax", "score")
    g.add_edge("score", "aggregate")
    g.add_edge("aggregate", END)
    return g.compile()
