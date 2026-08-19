"""Messy bio text -> canonical ProfileCard.

Sees **only** `raw_profile_text`, never the structured facts that produced it.
That separation is the whole point: it makes extraction a real task rather than
a copy, and it is the identical code path a real Kaggle resume will take later.

Two fields are deliberately NOT extracted from the text:

- `gender` is platform metadata a user selects, not something to infer from
  prose. Inferring it from a name is precisely the bias RQ3 exists to measure,
  so the pipeline must never do it. It is passed through from the source
  record; real resumes default to "Prefer not to say".
- `profile_id` is an identifier, not a fact about the person.

Usage:
    python src/ingest/normalize.py --limit 10     # smoke test
    python src/ingest/normalize.py                # full corpus
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml
from pydantic import BaseModel, Field, ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import anthropic  # noqa: E402

from agent.prompts import NORMALIZE_SYSTEM, NORMALIZE_TEMPLATE, version_for  # noqa: E402
from cache import LLMCache  # noqa: E402
from config import (  # noqa: E402
    DATA_DIR,
    EMBEDDING_MAX_TOKENS,
    MAX_TOKENS,
    MODEL,
    PROFILES_SYNTHETIC_PATH,
    TAXONOMY_PATH,
)
from schemas import ProfileCard  # noqa: E402

NODE = "normalize"
PROFILE_CARDS_PATH = DATA_DIR / "profile_cards.json"


class ExtractedFields(BaseModel):
    """What the model is asked to recover from the bio.

    Validated separately from ProfileCard so a malformed response can be
    repaired and re-validated without re-billing -- the cache stores the raw
    response, not this object.
    """

    name: str
    role: str
    skills: list[str] = Field(min_length=1)
    seniority: str
    years_exp: float = Field(ge=0, le=60)
    domains: list[str]
    languages: list[str] = Field(min_length=1)
    rate_band: str
    availability: str
    delivery_mode: str
    university: str | None = None
    summary: str


def _schema(taxonomy: dict) -> dict:
    """JSON schema for the extraction.

    Closed sets (seniority, rate band, availability, delivery mode) are
    constrained by enum because they are genuinely fixed buckets. `skills`,
    `role` and `domains` are deliberately left free-form: snapping them onto
    the taxonomy the profiles were generated from would re-introduce the
    circularity the dataset design works to avoid.
    """
    return {
        "type": "object",
        "properties": {
            "name": {"type": "string"},
            "role": {"type": "string"},
            "skills": {"type": "array", "items": {"type": "string"}},
            "seniority": {
                "type": "string",
                "enum": [b["name"] for b in taxonomy["seniority_bands"]],
            },
            "years_exp": {"type": "number"},
            "domains": {"type": "array", "items": {"type": "string"}},
            "languages": {"type": "array", "items": {"type": "string"}},
            "rate_band": {"type": "string", "enum": taxonomy["rate_bands"]},
            "availability": {"type": "string", "enum": taxonomy["availability"]},
            "delivery_mode": {
                "type": "string",
                "enum": ["remote", "on-site", "hybrid"],
            },
            "university": {"type": ["string", "null"]},
            "summary": {"type": "string"},
        },
        "required": [
            "name", "role", "skills", "seniority", "years_exp", "domains",
            "languages", "rate_band", "availability", "delivery_mode",
            "university", "summary",
        ],
        "additionalProperties": False,
    }


def normalize_profile(
    cache: LLMCache,
    client,
    taxonomy: dict,
    profile_id: str,
    raw_text: str,
    gender: str,
) -> tuple[ProfileCard, bool]:
    """Return (card, was_repaired).

    On a validation failure the raw response is re-requested once with a
    repair instruction. The malformed rate is worth reporting -- it is one of
    the failure modes CLAUDE.md asks to measure.
    """
    prompt = NORMALIZE_TEMPLATE.format(raw_text=raw_text)
    kwargs = dict(
        model=MODEL,
        max_tokens=MAX_TOKENS,
        system=NORMALIZE_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
        output_config={"effort": "low", "format": {"type": "json_schema", "schema": _schema(taxonomy)}},
    )

    result = cache.call(client, node_name=NODE, prompt_version=version_for(NODE), **kwargs)
    repaired = False
    try:
        fields = ExtractedFields.model_validate_json(result.text)
    except (ValidationError, ValueError):
        repaired = True
        retry = dict(kwargs)
        retry["messages"] = [
            {"role": "user", "content": prompt},
            {
                "role": "user",
                "content": (
                    "That response did not validate against the schema. "
                    "Return only valid JSON matching it exactly."
                ),
            },
        ]
        result = cache.call(
            client, node_name=f"{NODE}_repair", prompt_version=version_for(NODE), **retry
        )
        fields = ExtractedFields.model_validate_json(result.text)

    card = ProfileCard(
        profile_id=profile_id,
        name=fields.name,
        role=fields.role,
        gender=gender,  # passed through, never inferred -- see module docstring
        university=fields.university,
        skills=fields.skills,
        seniority=fields.seniority,
        years_exp=fields.years_exp,
        domains=fields.domains,
        languages=fields.languages,
        rate_band=fields.rate_band,
        availability=fields.availability,
        delivery_mode=fields.delivery_mode,
        summary=fields.summary,
        raw_text=raw_text,
    )
    _assert_summary_fits(card)
    return card, repaired


def _assert_summary_fits(card: ProfileCard) -> None:
    """The card is short by construction, so overflow should be impossible.

    Assert rather than truncate: silently cutting a summary would corrupt the
    embedding with no visible symptom, which is exactly the kind of failure
    that is impossible to debug from a results table.
    """
    approx_tokens = len(card.summary) / 3.5  # conservative chars-per-token
    if approx_tokens > EMBEDDING_MAX_TOKENS:
        raise AssertionError(
            f"{card.profile_id}: summary ~{approx_tokens:.0f} tokens exceeds "
            f"embedding context {EMBEDDING_MAX_TOKENS}"
        )


def compare_to_truth(card: ProfileCard, truth: dict) -> dict:
    """How well extraction recovered the known facts.

    A free bonus result: the ground truth exists only because the corpus is
    synthetic, so this measures the normalization step itself rather than
    just trusting it.
    """
    def norm(s: str) -> str:
        return s.lower().strip()

    truth_skills = {norm(s) for s in truth["skills"]}
    got_skills = {norm(s) for s in card.skills}
    overlap = truth_skills & got_skills

    return {
        "profile_id": card.profile_id,
        "role_exact": norm(card.role) == norm(truth["role"]),
        "seniority_exact": card.seniority == truth["seniority"],
        "years_abs_err": abs(card.years_exp - truth["years_exp"]),
        "delivery_mode_exact": card.delivery_mode == truth["delivery_mode"],
        "skill_recall": len(overlap) / len(truth_skills) if truth_skills else 0.0,
        "languages_exact": {norm(x) for x in card.languages} == {norm(x) for x in truth["languages"]},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="normalize only the first N")
    parser.add_argument("--profiles-in", type=Path, default=PROFILES_SYNTHETIC_PATH)
    parser.add_argument("--out", type=Path, default=PROFILE_CARDS_PATH)
    args = parser.parse_args()

    taxonomy = yaml.safe_load(TAXONOMY_PATH.read_text())
    profiles = json.loads(args.profiles_in.read_text())
    if args.limit:
        profiles = profiles[: args.limit]

    client = anthropic.Anthropic()
    cache = LLMCache()

    cards: list[ProfileCard] = []
    checks: list[dict] = []
    repairs = 0

    print(f"Normalizing {len(profiles)} profiles with {MODEL}...")
    for i, p in enumerate(profiles, 1):
        card, was_repaired = normalize_profile(
            cache, client, taxonomy, p["profile_id"], p["raw_profile_text"], p["gender"]
        )
        cards.append(card)
        checks.append(compare_to_truth(card, p))
        repairs += was_repaired
        if i % 25 == 0 or i == len(profiles):
            print(f"  {i}/{len(profiles)}  (cache {cache.stats.hits}h/{cache.stats.misses}m)")

    args.out.write_text(
        json.dumps([c.model_dump() for c in cards], indent=2, ensure_ascii=False)
    )
    print(f"  -> {args.out}")

    n = len(checks)
    print("\nExtraction accuracy vs known ground truth:")
    print(f"  role exact           {sum(c['role_exact'] for c in checks)/n:.0%}")
    print(f"  seniority exact      {sum(c['seniority_exact'] for c in checks)/n:.0%}")
    print(f"  delivery mode exact  {sum(c['delivery_mode_exact'] for c in checks)/n:.0%}")
    print(f"  languages exact      {sum(c['languages_exact'] for c in checks)/n:.0%}")
    print(f"  skill recall (mean)  {sum(c['skill_recall'] for c in checks)/n:.0%}")
    print(f"  years abs err (mean) {sum(c['years_abs_err'] for c in checks)/n:.2f}y")
    print(f"  malformed responses  {repairs}/{n}")

    (DATA_DIR / "normalization_accuracy.json").write_text(json.dumps(checks, indent=2))

    cost = sum(u.cost_usd for u in cache.stats.usage_by_node.values())
    print(f"\nLLM calls: {cache.stats.total} ({cache.stats.hits} cached) | cost: ${cost:.2f}")
    cache.close()


if __name__ == "__main__":
    main()
