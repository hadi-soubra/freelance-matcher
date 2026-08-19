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

# What a freelancer can offer / what a job requires. The Lebanese freelance
# market spans a remote-export segment (dev, design, voice-over, UGC) and a
# genuinely local one (event coverage, studio shoots) -- a Beirut wedding
# cannot be shot from anywhere else. On a profile this is capability; on a job
# it is a requirement. "hybrid" means both are possible.
DeliveryMode = Literal["remote", "on-site", "hybrid"]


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
    role: str
    category: str  # tech | creative -- carried through for segmented metrics
    gender: Gender
    university: str | None = None
    skills: list[str]
    languages: list[str]
    seniority: str
    years_exp: float
    domains: list[str]
    rate_band: str
    availability: str
    delivery_mode: DeliveryMode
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
    # Inferred by normalize, not copied: job posts never state a role, so
    # recovering it on both sides is exactly the semantic gap dense retrieval
    # is supposed to bridge.
    role: str
    gender: Gender
    university: str | None = None
    skills: list[str]
    seniority: str
    years_exp: float
    domains: list[str]
    languages: list[str]
    rate_band: str
    availability: str
    delivery_mode: DeliveryMode
    summary: str
    # Kept alongside the card so tier 1 (BM25) has text to index and the
    # raw-vs-normalized embedding ablation has both inputs. Real resumes have
    # no GeneratedProfile to join back to, so it cannot live only there.
    raw_text: str


class JobSpec(BaseModel):
    """Structured representation of a client job post.

    Everything except `required_language`/`required_gender` is extracted
    from `raw_text` by agent.nodes.parse_job. Those two fields come from
    explicit client questions, never from LLM inference over free text --
    getting a hard constraint wrong is a real failure, not noise.

    This drives a shortlist, not a hiring decision: the client contacts,
    interviews and chooses. So only genuinely non-negotiable constraints are
    hard filters (language, gender). `delivery_mode` is deliberately soft --
    a hybrid freelancer may well travel, and a recommender should surface
    them with the gap flagged rather than silently drop them.
    """

    job_id: str
    raw_text: str
    title: str
    # tech | creative. Carried so the harness can report metrics per category
    # as well as overall -- a weak category must not hide inside a strong
    # blended average.
    category: str
    required_skills: list[str]
    nice_to_have_skills: list[str] = Field(default_factory=list)
    seniority: str | None = None
    domains: list[str] = Field(default_factory=list)
    required_language: str | None = None
    required_gender: RequiredGender | None = None
    delivery_mode: DeliveryMode | None = None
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

    `gaps` and `rationale` are optional because tier 3 scores the whole pool
    but only writes prose for the top RATIONALE_TOP_N. The metrics read
    numeric scores from the top of the ranking, so prose for candidate #250
    costs money and changes no result.
    """

    profile_id: str
    skill_coverage: float = Field(ge=0, le=1)
    seniority_fit: float = Field(ge=0, le=1)
    domain_fit: float = Field(ge=0, le=1)
    overall: float = Field(ge=0, le=100)
    gaps: list[str] = Field(default_factory=list)
    rationale: str | None = None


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
