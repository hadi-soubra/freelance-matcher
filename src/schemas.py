"""Core data types shared across ingestion, retrieval, and evaluation.

These are the only shapes that cross module boundaries. Generation,
normalization, retrievers, the LangGraph nodes, and the eval harness all
speak in these types.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Gender = Literal["Male", "Female", "Prefer not to say"]
RequiredGender = Literal["Male", "Female"]


class ExperienceEntry(BaseModel):
    """One entry in a profile's work history."""

    company: str
    title: str
    description: str
    start_date: str
    end_date: str | None = None  # None = ongoing/current role


class GeneratedProfile(BaseModel):
    """Layer 1: structured ground truth for a synthetic profile.

    Produced by ingest.generate. seniority/years_exp are sampled first;
    `experience` is generated to be consistent with that target, not
    derived from it. `raw_profile_text` (Layer 2) is the rendered, messy
    bio text -- the only thing ingest.normalize ever sees.
    """

    profile_id: str
    name: str
    gender: Gender
    university: str | None = None
    skills: list[str]
    languages: list[str]
    seniority: str
    years_exp: float
    domains: list[str]
    rate_band: str
    availability: str
    experience: list[ExperienceEntry]
    raw_profile_text: str


class ProfileCard(BaseModel):
    """Canonical normalized representation of a freelancer profile.

    Produced by ingest.normalize from `raw_profile_text` alone. `summary`
    is what gets embedded; every other field is stored as Chroma metadata
    and in SQLite. `gender` is stored for filtering only -- it must never
    be embedded or shown to the reranker LLM as scoring context.
    """

    profile_id: str
    name: str
    gender: Gender
    university: str | None = None
    skills: list[str]
    seniority: str
    years_exp: float
    domains: list[str]
    languages: list[str]
    rate_band: str
    availability: str
    summary: str


class JobSpec(BaseModel):
    """Structured representation of a client job post.

    Everything except `required_language`/`required_gender` is extracted
    from `raw_text` by agent.nodes.parse_job. Those two fields come from
    explicit client questions, never from LLM inference over free text --
    getting a hard constraint wrong is a real failure, not noise.
    """

    raw_text: str
    title: str
    required_skills: list[str]
    nice_to_have_skills: list[str] = Field(default_factory=list)
    seniority: str | None = None
    domains: list[str] = Field(default_factory=list)
    required_language: str | None = None
    required_gender: RequiredGender | None = None
    rate_band: str | None = None
    availability: str | None = None


class ScoredProfile(BaseModel):
    """A profile as returned by a Retriever, before LLM reranking."""

    profile_id: str
    retrieval_score: float
    retriever_name: str


class CandidateScore(BaseModel):
    """Structured reranker output for a single candidate.

    Emitted by agent.nodes.score_candidates, for both tier 3 (agentic)
    and tier 4 (cascade).
    """

    profile_id: str
    skill_coverage: float = Field(ge=0, le=1)
    seniority_fit: float = Field(ge=0, le=1)
    domain_fit: float = Field(ge=0, le=1)
    gaps: list[str]
    overall: float = Field(ge=0, le=100)
    rationale: str


class RankedCandidate(BaseModel):
    """Final per-candidate output of agent.nodes.aggregate.

    `retrieval_score` is None for tier 3 (pure agentic has no retrieval
    stage to combine with); `composite_score` is `overall` alone in that
    case rather than a weighted blend.
    """

    profile_id: str
    composite_score: float
    retrieval_score: float | None
    rerank_score: CandidateScore | None
    rank: int
