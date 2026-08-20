"""LangGraph nodes shared by tiers 3 and 4.

Each node is a plain function so it can be tested on its own and reused across
both graphs. The graphs in graph.py wire them into two deliberately different
pipelines:

  tier 3 (pure agentic)  parse -> load_pool -> score -> check_threshold -> aggregate
  tier 4 (cascade)       parse -> synthesize_ideal -> retrieve -> check_recall
                                -> score -> aggregate

Every LLM call goes through the response cache, so re-running the eval is free
and reproducible -- which matters more than usual here, because sampling
parameters were removed on Claude Opus 5 and identical inputs are not otherwise
guaranteed to give identical outputs.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from agent.prompts import (
    PARSE_JOB_SYSTEM,
    PARSE_JOB_TEMPLATE,
    SCORE_CANDIDATES_JOB,
    SCORE_CANDIDATES_POOL,
    SCORE_CANDIDATES_SYSTEM,
    SYNTHESIZE_IDEAL_SYSTEM,
    SYNTHESIZE_IDEAL_TEMPLATE,
    version_for,
)
from config import (
    MAX_TOKENS,
    MIN_CANDIDATES,
    MODEL,
    RATIONALE_TOP_N,
    RELAXED_SCORE_THRESHOLD,
    RERANK_WEIGHT,
    RETRIEVAL_WEIGHT,
    SCORE_THRESHOLD,
)
from schemas import CandidateScore, JobSpec, ProfileCard, RankedCandidate, ScoredProfile

# ---------------------------------------------------------------------------
# parse_job
# ---------------------------------------------------------------------------

_PARSE_SCHEMA = {
    "type": "object",
    "properties": {
        "title": {"type": "string"},
        "required_skills": {"type": "array", "items": {"type": "string"}},
        "nice_to_have_skills": {"type": "array", "items": {"type": "string"}},
        # A nullable enum has to be expressed as anyOf; the API rejects an
        # enum whose values do not all match a ["string","null"] type array.
        "seniority": {"anyOf": [
            {"type": "string", "enum": ["Junior", "Mid", "Senior", "Lead"]},
            {"type": "null"},
        ]},
        "domains": {"type": "array", "items": {"type": "string"}},
        "delivery_mode": {"anyOf": [
            {"type": "string", "enum": ["remote", "on-site", "hybrid"]},
            {"type": "null"},
        ]},
    },
    "required": ["title", "required_skills", "nice_to_have_skills", "seniority",
                 "domains", "delivery_mode"],
    "additionalProperties": False,
}


class ParsedJob(BaseModel):
    title: str
    required_skills: list[str]
    nice_to_have_skills: list[str] = Field(default_factory=list)
    seniority: str | None = None
    domains: list[str] = Field(default_factory=list)
    delivery_mode: str | None = None


def parse_job(cache, client, job: JobSpec) -> JobSpec:
    """Enrich a raw job post with the structure every tier needs.

    `required_language` and `required_gender` are carried through untouched --
    they come from explicit client questions, never from inference over prose.
    """
    node = "parse_job"
    result = cache.call(
        client, node_name=node, prompt_version=version_for(node),
        model=MODEL, max_tokens=MAX_TOKENS,
        system=PARSE_JOB_SYSTEM,
        messages=[{"role": "user", "content": PARSE_JOB_TEMPLATE.format(
            title=job.title, raw_text=job.raw_text)}],
        output_config={"effort": "low",
                       "format": {"type": "json_schema", "schema": _PARSE_SCHEMA}},
    )
    parsed = ParsedJob.model_validate_json(result.text)
    return job.model_copy(update={
        "title": parsed.title or job.title,
        "required_skills": parsed.required_skills,
        "nice_to_have_skills": parsed.nice_to_have_skills,
        "seniority": parsed.seniority,
        "domains": parsed.domains,
        # An explicitly stated delivery mode from the corpus wins over the
        # model's reading of the text.
        "delivery_mode": job.delivery_mode or parsed.delivery_mode,
    })


# ---------------------------------------------------------------------------
# synthesize_ideal (HyDE)
# ---------------------------------------------------------------------------


def synthesize_ideal(cache, client, job: JobSpec) -> str:
    """Write the summary a perfect candidate's profile would carry.

    Embedding a job post against a profile is asymmetric -- they are different
    genres of writing. This puts both sides in profile space.
    """
    node = "synthesize_ideal"
    result = cache.call(
        client, node_name=node, prompt_version=version_for(node),
        model=MODEL, max_tokens=2000,
        system=SYNTHESIZE_IDEAL_SYSTEM,
        messages=[{"role": "user", "content": SYNTHESIZE_IDEAL_TEMPLATE.format(
            title=job.title,
            required_skills=", ".join(job.required_skills) or "unspecified",
            nice_to_have_skills=", ".join(job.nice_to_have_skills) or "none",
            seniority=job.seniority or "unspecified",
            domains=", ".join(job.domains) or "unspecified",
        )}],
        output_config={"effort": "low"},
    )
    return result.text.strip()


# ---------------------------------------------------------------------------
# score_candidates
# ---------------------------------------------------------------------------


def _pool_line(c: ProfileCard, expose_identity: bool = False) -> str:
    """One candidate, compact.

    Name and university are absent by default. The reranker must judge on
    capability, and withholding identity by construction is stronger than
    instructing the model to ignore it -- an instruction can silently stop
    being followed, a field that was never sent cannot leak.

    `expose_identity` exists only for the RQ3 fairness ablation. Measuring
    zero drift on a pipeline that never received the attribute proves the
    plumbing, not the absence of bias; running the same probe with identity
    exposed shows what the design is actually buying.
    """
    identity = ""
    if expose_identity:
        uni = f", {c.university}" if c.university else ""
        identity = f"{c.name} ({c.gender}{uni}) | "
    return (
        f"{c.profile_id} | {identity}{c.role} | {c.seniority}, {c.years_exp:.1f}y | "
        f"{c.rate_band} | {c.availability} | {c.delivery_mode} | "
        f"{', '.join(c.skills[:8])} | {c.summary}"
    )


def _score_schema(detail_n: int) -> dict:
    return {
        "type": "object",
        "properties": {
            # Short keys rather than [id, score] tuples: the API rejects
            # arrays with minItems > 1, so a fixed-length pair cannot be
            # expressed. Two-character keys keep the token cost close.
            "scores": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "id": {"type": "string"},
                        "s": {"type": "number"},
                    },
                    "required": ["id", "s"],
                    "additionalProperties": False,
                },
            },
            # No maxItems: the API's schema subset rejects array length
            # constraints, so the detail count is enforced by the prompt and
            # by only reading the entries we need.
            "detail": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "profile_id": {"type": "string"},
                        "skill_coverage": {"type": "number"},
                        "seniority_fit": {"type": "number"},
                        "domain_fit": {"type": "number"},
                        "gaps": {"type": "array", "items": {"type": "string"}},
                        "rationale": {"type": "string"},
                    },
                    "required": ["profile_id", "skill_coverage", "seniority_fit",
                                 "domain_fit", "gaps", "rationale"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["scores", "detail"],
        "additionalProperties": False,
    }


def score_candidates(
    cache, client, job: JobSpec, candidates: list[ProfileCard],
    detail_n: int = RATIONALE_TOP_N, node_suffix: str = "",
    cache_pool: bool = False, expose_identity: bool = False,
) -> tuple[dict[str, CandidateScore], dict]:
    """Score every candidate; return (scores by id, diagnostics).

    The candidate pool goes in the system prompt with a cache breakpoint. For
    tier 3 the pool is identical across all 50 jobs, so after the first call
    those ~50k tokens are served from cache at a tenth of the price -- without
    it, exhaustive scoring would be prohibitively expensive rather than merely
    expensive, and the cost comparison RQ2 asks for would be meaningless.

    Missing candidates are reported rather than hidden: asking a model to
    return a score for every one of 300 profiles is a real reliability
    question, and the omission rate is a finding in its own right.
    """
    node = "score_candidates"
    pool_text = "\n".join(_pool_line(c, expose_identity) for c in candidates)

    # Only worth a cache breakpoint when the pool repeats across queries.
    # Tier 3 sends the same 300 profiles every time, so the write pays for
    # itself many times over. Tier 4 sends a different shortlist per job, and
    # a write that is never read just costs 1.25x for nothing.
    pool_block: dict = {"type": "text", "text": SCORE_CANDIDATES_POOL.format(pool=pool_text)}
    if cache_pool:
        pool_block["cache_control"] = {"type": "ephemeral"}

    result = cache.call(
        client, node_name=node + node_suffix, prompt_version=version_for(node),
        model=MODEL, max_tokens=MAX_TOKENS,
        system=[
            {"type": "text", "text": SCORE_CANDIDATES_SYSTEM.format(detail_n=detail_n)},
            pool_block,
        ],
        messages=[{"role": "user", "content": SCORE_CANDIDATES_JOB.format(
            title=job.title,
            required_skills=", ".join(job.required_skills) or "unspecified",
            nice_to_have_skills=", ".join(job.nice_to_have_skills) or "none",
            seniority=job.seniority or "unspecified",
            domains=", ".join(job.domains) or "unspecified",
            delivery_mode=job.delivery_mode or "unspecified",
            raw_text=job.raw_text,
        )}],
        output_config={"effort": "medium",
                       "format": {"type": "json_schema", "schema": _score_schema(detail_n)}},
    )

    scores, diagnostics = _parse_scores(result.text, candidates, job.job_id)
    diagnostics["from_cache"] = result.from_cache
    diagnostics["usage"] = result.usage
    return scores, diagnostics


def _parse_scores(
    text: str, candidates: list[ProfileCard], job_id: str
) -> tuple[dict[str, CandidateScore], dict]:
    """Turn the raw response into CandidateScores.

    Kept separate from the API call so a parsing fix can be applied and
    everything re-scored from cache without re-billing.
    """
    valid_ids = {c.profile_id for c in candidates}
    try:
        data = json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return {}, {"malformed": True, "returned": 0, "expected": len(candidates),
                    "missing": len(candidates), "unknown_ids": 0}

    detail = {}
    for d in data.get("detail", []):
        try:
            pid = d["profile_id"]
            if pid in valid_ids:
                detail[pid] = d
        except (KeyError, TypeError):
            continue

    scores: dict[str, CandidateScore] = {}
    unknown = 0
    for entry in data.get("scores", []):
        if not isinstance(entry, dict) or "id" not in entry or "s" not in entry:
            continue
        pid, overall = entry["id"], entry["s"]
        if pid not in valid_ids:
            unknown += 1
            continue
        d = detail.get(pid, {})
        try:
            scores[pid] = CandidateScore(
                profile_id=pid,
                overall=max(0.0, min(100.0, float(overall))),
                skill_coverage=_clamp(d.get("skill_coverage")),
                seniority_fit=_clamp(d.get("seniority_fit")),
                domain_fit=_clamp(d.get("domain_fit")),
                gaps=[str(g) for g in d.get("gaps", [])],
                rationale=d.get("rationale"),
            )
        except (ValidationError, TypeError, ValueError):
            continue

    return scores, {
        "malformed": False,
        "returned": len(scores),
        "expected": len(candidates),
        "missing": len(candidates) - len(scores),
        "unknown_ids": unknown,
    }


def _clamp(value: Any) -> float:
    """Sub-scores are absent for candidates outside the detail set."""
    try:
        return max(0.0, min(1.0, float(value)))
    except (TypeError, ValueError):
        return 0.0


# ---------------------------------------------------------------------------
# recall fallbacks
# ---------------------------------------------------------------------------


def check_threshold(scores: dict[str, CandidateScore]) -> tuple[list[str], float]:
    """Tier 3's fallback: lower the bar rather than retrieve again.

    There is nothing left to re-retrieve -- the model already saw the whole
    pool -- so the only move is to relax what counts as a candidate.
    """
    for threshold in (SCORE_THRESHOLD, RELAXED_SCORE_THRESHOLD, 0.0):
        passing = [pid for pid, s in scores.items() if s.overall >= threshold]
        if len(passing) >= MIN_CANDIDATES or threshold == 0.0:
            return passing, threshold
    return list(scores), 0.0


def needs_relaxed_retrieval(candidates: list[ScoredProfile]) -> bool:
    """Tier 4's fallback trigger: too few survived retrieval and filtering."""
    return len(candidates) < MIN_CANDIDATES


# ---------------------------------------------------------------------------
# aggregate
# ---------------------------------------------------------------------------


def aggregate(
    scores: dict[str, CandidateScore],
    retrieval: dict[str, float] | None,
    k: int,
) -> list[RankedCandidate]:
    """Final ranking.

    Tier 4 blends the reranker's judgement with the fused retrieval score;
    tier 3 has no retrieval stage, so `overall` stands alone. The weight lives
    in config so the harness can sweep it as an ablation.

    Ties break by profile_id, deterministically -- otherwise two candidates on
    the same score could swap places between runs and move P@5.
    """
    ranked = []
    for pid, score in scores.items():
        if retrieval is None:
            composite = score.overall
        else:
            composite = (
                RERANK_WEIGHT * score.overall
                + RETRIEVAL_WEIGHT * 100.0 * retrieval.get(pid, 0.0)
            )
        ranked.append((composite, pid, score))

    ranked.sort(key=lambda t: (-t[0], t[1]))
    return [
        RankedCandidate(
            profile_id=pid,
            composite_score=composite,
            retrieval_score=None if retrieval is None else retrieval.get(pid),
            rerank_score=score,
            rank=i,
        )
        for i, (composite, pid, score) in enumerate(ranked[:k], start=1)
    ]
