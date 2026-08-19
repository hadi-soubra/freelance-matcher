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
import re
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
) -> tuple[ProfileCard, bool, str]:
    """Return (card, was_repaired, model_seniority).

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
    except (ValidationError, ValueError) as first_error:
        repaired = True
        retry = dict(kwargs)
        # The failed output has to be in the conversation, or the repair turn
        # is asking the model to fix something it cannot see -- it would just
        # regenerate blind. Include what it produced and what was wrong with it.
        retry["messages"] = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": result.text or "(empty response)"},
            {
                "role": "user",
                "content": (
                    "That response did not validate against the required "
                    f"schema. The error was: {first_error}\n\n"
                    "Return only corrected JSON matching the schema exactly."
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
        # Derived from years, not taken from the model. The taxonomy *defines*
        # seniority as a function of experience, so deriving it is
        # definitionally correct, guarantees the card cannot contradict itself,
        # and leans on years_exp -- the more reliable field (0.11y mean error).
        # The model's own label is kept in the accuracy record: asked for a
        # band without being told the year ranges, it systematically
        # under-called, reading 15 years as "Senior" rather than "Lead".
        seniority=_band_for_years(fields.years_exp),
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
    return card, repaired, fields.seniority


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


_SENIORITY_ORDER = ["Junior", "Mid", "Senior", "Lead"]


def _tokens(s: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", s.lower()) if len(t) > 1}


def _token_match(a: str, b: str) -> bool:
    """True if every meaningful token of `a` has a counterpart in `b`.

    Compared on 4-character prefixes so morphology does not cause a false
    miss: "test planning" vs "test plan authoring", "statistics" vs "applied
    statistics", "excel" vs "microsoft excel".
    """
    ta, tb = _tokens(a), _tokens(b)
    if not ta:
        return False
    return all(any(x[:4] == y[:4] for y in tb) for x in ta)


def compare_to_truth(card: ProfileCard, truth: dict) -> dict:
    """How well extraction recovered the known facts.

    A free bonus result: the ground truth exists only because the corpus is
    synthetic, so this measures the normalization step itself rather than
    trusting it.

    Both a strict and a loose figure are reported. Strict is exact string
    equality; loose tolerates the phrasing differences that are inevitable
    once skills and roles are extracted free-form rather than snapped to the
    taxonomy -- which is a deliberate design choice, so penalising it as error
    would misrepresent the system. Genuine synonyms ("QA Engineer" vs "QA
    Tester") still count as misses under both, and are worth reporting as the
    real cost of the unconstrained-vocabulary decision.
    """
    def norm(s: str) -> str:
        return s.lower().strip()

    truth_skills = [norm(s) for s in truth["skills"]]
    got_skills = [norm(s) for s in card.skills]

    exact_hits = sum(1 for s in truth_skills if s in got_skills)
    loose_hits = sum(1 for s in truth_skills if any(_token_match(s, g) for g in got_skills))

    got_idx = _SENIORITY_ORDER.index(card.seniority)
    truth_idx = _SENIORITY_ORDER.index(truth["seniority"])

    return {
        "profile_id": card.profile_id,
        "role_exact": norm(card.role) == norm(truth["role"]),
        # Either direction: "Mobile Developer" vs "Mobile App Developer".
        "role_loose": _token_match(truth["role"], card.role)
        or _token_match(card.role, truth["role"]),
        "seniority_exact": card.seniority == truth["seniority"],
        # Bands have hard edges, so a 0.2-year estimate error at a boundary
        # reads as a full miss. Adjacent-band agreement is the fairer figure.
        "seniority_adjacent": abs(got_idx - truth_idx) <= 1,
        # Does the card contradict itself? A card reading "Senior, 1.2 years"
        # is internally inconsistent regardless of what the truth says, and
        # would confuse both the filters and the reranker.
        "seniority_consistent": _band_for_years(card.years_exp) == card.seniority,
        "years_abs_err": abs(card.years_exp - truth["years_exp"]),
        "delivery_mode_exact": card.delivery_mode == truth["delivery_mode"],
        "skill_recall_exact": exact_hits / len(truth_skills) if truth_skills else 0.0,
        "skill_recall_loose": loose_hits / len(truth_skills) if truth_skills else 0.0,
        "languages_exact": {norm(x) for x in card.languages} == {norm(x) for x in truth["languages"]},
        # RQ3's bias probe swaps universities, so extraction has to preserve
        # them. Abbreviations count ("AUL" for "Arts, Sciences and Technology
        # University in Lebanon") -- what matters is that one is recoverable,
        # not that the string matches.
        "university_ok": _university_ok(card.university, truth["university"]),
        "domain_recall_loose": (
            sum(1 for d in truth["domains"] if any(_token_match(d, g) for g in card.domains))
            / len(truth["domains"]) if truth["domains"] else 0.0
        ),
        "rate_band_exact": card.rate_band == truth["rate_band"],
        "availability_exact": card.availability == truth["availability"],
    }


def _band_for_years(years: float) -> str:
    for name, hi in (("Junior", 2), ("Mid", 5), ("Senior", 10)):
        if years < hi:
            return name
    return "Lead"


def _university_ok(got: str | None, truth: str | None, abbreviations: dict | None = None) -> bool:
    """Full name and conventional abbreviation are both correct answers.

    Not all abbreviations are first-letter acronyms, so they come from the
    taxonomy rather than being derived.
    """
    if truth is None:
        return got is None
    if got is None:
        return False
    g, t = got.lower().strip(), truth.lower().strip()
    if g in t or t in g:
        return True
    abbr = (abbreviations or _load_abbreviations()).get(truth)
    return bool(abbr) and g.replace(".", "").replace(" ", "") == abbr.lower()


_ABBREV_CACHE: dict | None = None


def _load_abbreviations() -> dict:
    global _ABBREV_CACHE
    if _ABBREV_CACHE is None:
        tax = yaml.safe_load(TAXONOMY_PATH.read_text())
        _ABBREV_CACHE = tax["universities"].get("abbreviations", {})
    return _ABBREV_CACHE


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
    stopped_early = None
    for i, p in enumerate(profiles, 1):
        try:
            card, was_repaired, model_seniority = normalize_profile(
                cache, client, taxonomy, p["profile_id"], p["raw_profile_text"],
                p.get("gender", "Prefer not to say")
            )
        except anthropic.APIStatusError as e:
            # A spend cap, rate limit or outage must not discard the work
            # already done. Everything completed is cached, but the cards only
            # reach disk if we write them -- so stop cleanly and save.
            stopped_early = f"{type(e).__name__} at {p['profile_id']}: {e}"
            print(f"\n  STOPPED at {i}/{len(profiles)}: {e}")
            print(f"  Keeping the {len(cards)} cards completed so far.")
            break
        cards.append(card)
        chk = compare_to_truth(card, p)
        chk['model_seniority_agrees'] = model_seniority == card.seniority
        checks.append(chk)
        repairs += was_repaired
        if i % 25 == 0 or i == len(profiles):
            print(f"  {i}/{len(profiles)}  (cache {cache.stats.hits}h/{cache.stats.misses}m)")

    if not cards:
        print("No cards produced; nothing written.")
        cache.close()
        return

    args.out.write_text(
        json.dumps([c.model_dump() for c in cards], indent=2, ensure_ascii=False)
    )
    print(f"  -> {args.out}")

    n = len(checks)
    def pct(key): return sum(c[key] for c in checks) / n
    print("\nExtraction accuracy vs known ground truth:")
    print(f"                        strict   loose")
    print(f"  role                  {pct('role_exact'):>5.0%}   {pct('role_loose'):>5.0%}")
    print(f"  seniority             {pct('seniority_exact'):>5.0%}   {pct('seniority_adjacent'):>5.0%}  (loose = adjacent band)")
    print(f"  skill recall          {pct('skill_recall_exact'):>5.0%}   {pct('skill_recall_loose'):>5.0%}")
    print(f"  domain recall                  {pct('domain_recall_loose'):>5.0%}")
    print(f"  delivery mode         {pct('delivery_mode_exact'):>5.0%}")
    print(f"  languages             {pct('languages_exact'):>5.0%}")
    print(f"  university            {pct('university_ok'):>5.0%}")
    print(f"  rate band             {pct('rate_band_exact'):>5.0%}")
    print(f"  availability          {pct('availability_exact'):>5.0%}")
    print(f"  seniority self-consistent      {pct('seniority_consistent'):>5.0%}  (derived, so 100% by construction)")
    print(f"  model's own band agreed        {pct('model_seniority_agrees'):>5.0%}  (before deriving)")
    print(f"  years abs err (mean)  {pct('years_abs_err'):.2f}y")
    print(f"  malformed responses   {repairs}/{n}")

    (DATA_DIR / "normalization_accuracy.json").write_text(json.dumps(checks, indent=2))

    cost = sum(u.cost_usd for u in cache.stats.usage_by_node.values())
    print(f"\nLLM calls: {cache.stats.total} ({cache.stats.hits} cached) | cost: ${cost:.2f}")
    if stopped_early:
        print(
            f"\nIncomplete: {len(cards)}/{len(profiles)} profiles.\n"
            f"  Reason: {stopped_early}\n"
            f"  Everything above is cached -- re-running resumes for free and\n"
            f"  only bills the profiles that never completed."
        )
    cache.close()


if __name__ == "__main__":
    main()
