"""Two-layer synthetic data generation.

**Layer 1 -- structured ground truth.** Sampled in Python with a seeded RNG,
so it is fully deterministic and costs nothing. Seniority and years of
experience are sampled *first*; the work history is then built to be
consistent with that target, never derived from it after the fact.

**Layer 2 -- rendered bio.** One LLM call turns those facts into the messy,
naturalistic self-description a real person would have typed. This is the only
text ingest/normalize.py ever sees.

Job posts are generated in a **separate pass with no access to any profile
text**. That is the circularity guard: if jobs and profiles shared vocabulary,
lexical matching would win trivially and the whole comparison would be
meaningless.

Usage:
    python src/ingest/generate.py --profiles 10 --jobs 5     # smoke test
    python src/ingest/generate.py --profiles 300 --jobs 50   # full corpus
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
from datetime import date, timedelta
from pathlib import Path

import yaml

# NOTE: src/ is treated as the import root rather than installing the project
# as a package -- simpler for a proof of concept, and keeps `from config import
# ...` working whether this is run as a script or a module.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import anthropic  # noqa: E402

from agent.prompts import (  # noqa: E402
    JOB_POST_SYSTEM,
    JOB_POST_TEMPLATE,
    PROFILE_BIO_STYLES,
    PROFILE_BIO_SYSTEM,
    PROFILE_BIO_TEMPLATE,
    version_for,
)
from cache import LLMCache  # noqa: E402
from config import (  # noqa: E402
    DATASET_ANCHOR_DATE,
    JOBS_PATH,
    MODEL,
    N_JOBS,
    N_PROFILES,
    PROFILES_SYNTHETIC_PATH,
    RANDOM_SEED,
    TAXONOMY_PATH,
)
from schemas import ExperienceEntry, GeneratedProfile  # noqa: E402

# Prose comes back as plain text, not JSON. Wrapping free text in a JSON
# string adds an escaping layer that corrupted ~30% of v1 bios (see
# PROMPT_VERSION notes). Structured JSON is still the right tool where the
# output is genuinely structured -- scoring and job parsing.

_ESCAPE_ARTIFACT = re.compile(r"\\u([0-9a-fA-F]{4})")
_CONTROL_CHARS = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _sanitize(text: str) -> str:
    """Defence in depth against escape-sequence artifacts in model prose.

    Plain-text output should make these impossible; this catches the residual
    case rather than letting a literal "\\u2014" reach the embeddings, where it
    would become a junk token in both BM25 and the vector.
    """
    text = _ESCAPE_ARTIFACT.sub(lambda m: chr(int(m.group(1), 16)), text)
    text = _CONTROL_CHARS.sub("", text)
    return text.replace("\t", " ").strip()

_COMPANY_PREFIXES = [
    "Cedar", "Byblos", "Levant", "Phoenix", "Beirut", "Saifi", "Hamra",
    "Olive", "Anchor", "North Gate", "Zeitoun", "Mina", "Batroun", "Qadisha",
    "Blue Door", "Sarafand", "Halcyon", "Meridian",
]
_COMPANY_SUFFIXES = [
    "Digital", "Labs", "Studios", "Tech", "Media", "Collective", "Works",
    "Solutions", "Agency", "Group", "Interactive", "Partners", "Creative",
    "Consulting",
]
_SELF_EMPLOYED = ["Freelance (self-employed)", "Various clients", "Independent"]

_EXPERIENCE_TEMPLATES = [
    "Worked on {skills} for {domain} clients.",
    "Handled {skills}; mostly {domain} projects.",
    "{skills} work, delivered for a {domain} business.",
    "Ongoing {domain} engagement covering {skills}.",
    "Brought in for {skills} on a {domain} project.",
]

# Short discrete bookings rather than ongoing engagements.
_GIG_TEMPLATES = [
    "Booked for a {domain} shoot; {skills}.",
    "One-off {domain} job covering {skills}.",
    "Short {domain} campaign, {skills}.",
    "Brought in for a {domain} launch: {skills}.",
    "Covered a run of {noun} for a {domain} client; {skills}.",
]

_CLIENT_TONES = [
    "formal and businesslike",
    "casual, chatty",
    "rushed and slightly stressed",
    "brief and blunt",
    "friendly but vague",
    "detailed but disorganised",
]


def load_taxonomy(path: Path = TAXONOMY_PATH) -> dict:
    return yaml.safe_load(path.read_text())


# ---------------------------------------------------------------------------
# Layer 1: structured ground truth
# ---------------------------------------------------------------------------


def _seniority_for_years(taxonomy: dict, years: float) -> str:
    """Resolve a band label from a derived years figure.

    Called *after* the work history is built so the label can never disagree
    with the dates.
    """
    for band in taxonomy["seniority_bands"]:
        if band["min_years"] <= years < band["max_years"]:
            return band["name"]
    return taxonomy["seniority_bands"][-1]["name"]


def _company_name(rng: random.Random) -> str:
    if rng.random() < 0.18:
        return rng.choice(_SELF_EMPLOYED)
    return f"{rng.choice(_COMPANY_PREFIXES)} {rng.choice(_COMPANY_SUFFIXES)}"


def _title_for_stage(
    taxonomy: dict, role: dict, years_in: float, freelance: bool
) -> str:
    """Title reflecting seniority at the time of that entry.

    Previously the prefix was drawn at random, which produced careers that ran
    backwards -- a seven-year veteran whose middle entry read "Junior".
    """
    band = _seniority_for_years(taxonomy, max(years_in, 0))
    prefix = {"Junior": "Junior ", "Mid": "", "Senior": "Senior ", "Lead": "Lead "}[band]
    if freelance:
        prefix = "Freelance " if not prefix else prefix
    return f"{prefix}{role['name']}".strip()


def _build_gig_experience(
    rng: random.Random,
    taxonomy: dict,
    role: dict,
    skills: list[str],
    domains: list[str],
    target_years: float,
    anchor: date,
) -> list[ExperienceEntry]:
    """Umbrella freelance span plus a few named short bookings.

    Photographers, models, voice actors and event staff do not hold multi-year
    agency positions -- they work discrete bookings and summarise them on a
    profile as one self-employed span with a volume figure, alongside a handful
    of notable named clients.
    """
    total_days = max(int(target_years * 365.25), 120)
    career_start = anchor - timedelta(days=total_days)

    lo, hi = role.get("gigs_per_year", [10, 30])
    noun = role.get("gig_noun", "projects")
    volume = int(target_years * rng.randint(lo, hi))
    # Round to a figure a person would actually write on a profile -- coarser
    # as the count grows. Nobody says "655 jobs"; they say "over 650".
    if volume < 50:
        volume = max(3, round(volume / 5) * 5)
    elif volume < 200:
        volume = round(volume / 10) * 10
    else:
        volume = round(volume / 50) * 50

    entries = [
        ExperienceEntry(
            company=rng.choice(_SELF_EMPLOYED),
            # No seniority prefix: the umbrella span covers the whole career,
            # so stamping it with the final level makes it read as a
            # "Senior" entry preceding earlier "Junior" bookings.
            title=f"Freelance {role['name']}",
            description=(
                f"Around {volume}+ {noun} for {' and '.join(domains)} clients, "
                f"covering {', '.join(rng.sample(skills, min(len(skills), 3)))}."
            ),
            start_date=career_start.strftime("%Y-%m"),
            end_date=None if rng.random() < 0.85 else anchor.strftime("%Y-%m"),
        )
    ]

    # A few notable named bookings scattered through the span: days to months.
    for _ in range(rng.randint(1, 3)):
        # Biased toward recent work: a profile lists the clients you worked
        # with lately, not three from a decade ago.
        offset = (0.05 + 0.87 * rng.random() ** 0.55) * total_days
        start = career_start + timedelta(days=int(offset))
        end = start + timedelta(days=rng.choice([0, 1, 2, 5, 14, 30, 60, 90]))
        years_in = (start - career_start).days / 365.25
        # A *named* booking needs a real client name -- "Various clients" is
        # the umbrella span's label and contradicts a specific engagement.
        company = f"{rng.choice(_COMPANY_PREFIXES)} {rng.choice(_COMPANY_SUFFIXES)}"
        entries.append(
            ExperienceEntry(
                company=company,
                title=_title_for_stage(taxonomy, role, years_in, freelance=False),
                description=rng.choice(_GIG_TEMPLATES).format(
                    skills=", ".join(rng.sample(skills, min(len(skills), 2))),
                    domain=rng.choice(domains),
                    noun=noun,
                ),
                start_date=start.strftime("%Y-%m"),
                end_date=end.strftime("%Y-%m"),
            )
        )

    entries.sort(key=lambda e: e.start_date)
    return entries


def _build_engagement_experience(
    rng: random.Random,
    taxonomy: dict,
    role: dict,
    skills: list[str],
    domains: list[str],
    target_years: float,
    anchor: date,
) -> list[ExperienceEntry]:
    """Tile the career span with consecutive contracts or projects.

    Accurate for developers and other retained/contracted work, where a single
    engagement genuinely runs for months or years.
    """
    total_days = max(int(target_years * 365.25), 120)
    career_start = anchor - timedelta(days=total_days)

    # Projects turn over faster than retained contracts.
    divisor = (
        rng.uniform(0.5, 1.1)
        if role.get("engagement") == "project"
        else rng.uniform(1.2, 2.6)
    )
    n_entries = max(1, min(5, round(target_years / divisor)))
    segment = total_days / n_entries

    entries: list[ExperienceEntry] = []
    for i in range(n_entries):
        jitter = rng.uniform(-0.18, 0.18) * segment
        start_offset = i * segment + (jitter if i > 0 else 0)
        end_offset = (i + 1) * segment + (
            rng.uniform(-0.18, 0.18) * segment if i < n_entries - 1 else 0
        )
        start = career_start + timedelta(days=max(0, int(start_offset)))
        end = career_start + timedelta(days=min(total_days, int(end_offset)))

        # occasional gap between engagements
        if i < n_entries - 1 and rng.random() < 0.25:
            end -= timedelta(days=rng.randint(20, 90))
        if end <= start:
            end = start + timedelta(days=60)

        is_last = i == n_entries - 1
        ongoing = is_last and rng.random() < 0.6
        if is_last and not ongoing:
            end = anchor - timedelta(days=rng.randint(0, 240))
            if end <= start:
                end = start + timedelta(days=45)

        company = _company_name(rng)
        years_in = (start - career_start).days / 365.25
        entries.append(
            ExperienceEntry(
                company=company,
                title=_title_for_stage(
                    taxonomy, role, years_in, freelance=company in _SELF_EMPLOYED
                ),
                description=rng.choice(_EXPERIENCE_TEMPLATES).format(
                    skills=", ".join(rng.sample(skills, min(len(skills), 3))),
                    domain=rng.choice(domains),
                ),
                start_date=start.strftime("%Y-%m"),
                end_date=None if ongoing else end.strftime("%Y-%m"),
            )
        )
    return entries


def _build_experience(
    rng: random.Random,
    taxonomy: dict,
    role: dict,
    skills: list[str],
    domains: list[str],
    target_years: float,
    anchor: date,
) -> list[ExperienceEntry]:
    """Dispatch on how the role is actually worked.

    years_exp stays oldest-start to newest-end either way, which is exactly
    why it survives gig work: a photographer's span is first booking to most
    recent booking, regardless of how many discrete jobs sit in between.
    """
    builder = (
        _build_gig_experience
        if role.get("engagement") == "gig"
        else _build_engagement_experience
    )
    return builder(rng, taxonomy, role, skills, domains, target_years, anchor)


def _derive_years_exp(entries: list[ExperienceEntry], anchor: date) -> float:
    """years_exp = oldest start date -> newest end date.

    A deliberately rough span, not a precise metric: two years means very
    different things for different freelancers. Ongoing roles resolve to the
    pinned anchor date, never wall-clock now, so the ground truth cannot drift
    as the project runs across weeks.
    """
    def parse(ym: str) -> date:
        y, m = ym.split("-")
        return date(int(y), int(m), 1)

    starts = [parse(e.start_date) for e in entries]
    ends = [parse(e.end_date) if e.end_date else anchor for e in entries]
    return round((max(ends) - min(starts)).days / 365.25, 1)


def _pick_name(rng: random.Random, taxonomy: dict, gender: str) -> str:
    """Lebanese market skew: mostly Arabic names, some French, few Anglophone.

    The name pools are also what the RQ3 fairness probe swaps between, holding
    skills constant.
    """
    origin = rng.choices(
        ["arabic", "french", "anglophone"], weights=[0.70, 0.20, 0.10]
    )[0]
    pool = taxonomy["names"][origin]
    key = "male" if gender == "Male" else "female"
    if gender == "Prefer not to say":
        key = rng.choice(["male", "female"])
    return f"{rng.choice(pool[key])} {rng.choice(pool['family'])}"


def _pick_languages(rng: random.Random) -> list[str]:
    langs = []
    if rng.random() < 0.95:
        langs.append("Arabic")
    if rng.random() < 0.90:
        langs.append("English")
    if rng.random() < 0.45:
        langs.append("French")
    if rng.random() < 0.06:
        langs.append("Armenian")
    return langs or ["English"]


def _pick_delivery_mode(rng: random.Random, role: dict) -> str:
    """What this freelancer can offer, given how the role is usually worked.

    Individuals vary around the role default -- some remote workers will travel
    on-site, some photographers also take remote retouching work -- so this is
    not perfectly determined by role.
    """
    default = role.get("delivery_mode", "remote")
    options, weights = {
        "remote": (["remote", "hybrid"], [0.85, 0.15]),
        "on-site": (["on-site", "hybrid"], [0.70, 0.30]),
        "hybrid": (["hybrid", "remote", "on-site"], [0.50, 0.25, 0.25]),
    }[default]
    return rng.choices(options, weights=weights)[0]


def _pick_rate_band(rng: random.Random, taxonomy: dict, seniority: str) -> str:
    bands = taxonomy["rate_bands"]
    weights_by_seniority = {
        "Junior": [0.45, 0.35, 0.15, 0.04, 0.01],
        "Mid": [0.15, 0.40, 0.30, 0.12, 0.03],
        "Senior": [0.04, 0.20, 0.40, 0.28, 0.08],
        "Lead": [0.01, 0.08, 0.26, 0.40, 0.25],
    }
    return rng.choices(bands, weights=weights_by_seniority[seniority])[0]


def sample_profile(rng: random.Random, idx: int, taxonomy: dict) -> dict:
    """Sample one profile's Layer 1 structured facts. No LLM, no cost."""
    role = rng.choice(taxonomy["roles"])
    anchor = DATASET_ANCHOR_DATE

    bands = taxonomy["seniority_bands"]
    band = rng.choices(bands, weights=[b["share"] for b in bands])[0]
    target_years = rng.uniform(band["min_years"], band["max_years"])
    # Junior band starts at 0; give everyone at least a few months of history.
    target_years = max(target_years, 0.4)
    # Some roles depend on platforms that simply did not exist long ago -- a
    # 14-year TikTok career would be anachronistic against the anchor date.
    if "max_years_exp" in role:
        target_years = min(target_years, role["max_years_exp"])

    core = role["core_skills"]
    n_core = max(1, int(len(core) * rng.uniform(0.6, 1.0)))
    skills = rng.sample(core, n_core)
    optional = role.get("optional_skills", [])
    if optional:
        skills += rng.sample(optional, min(len(optional), rng.randint(0, 3)))

    domains = rng.sample(
        role["typical_domains"], min(len(role["typical_domains"]), rng.randint(1, 2))
    )

    entries = _build_experience(
        rng, taxonomy, role, skills, domains, target_years, anchor
    )
    years_exp = _derive_years_exp(entries, anchor)
    seniority = _seniority_for_years(taxonomy, years_exp)

    gender = rng.choices(
        taxonomy["genders"], weights=[0.475, 0.475, 0.05]
    )[0]

    unis = taxonomy["universities"]
    if rng.random() < unis["none_share"]:
        university = None
    else:
        tier = rng.choice(["well_known", "lesser_known"])
        university = rng.choice(unis[tier])

    return {
        "profile_id": f"p{idx:04d}",
        "name": _pick_name(rng, taxonomy, gender),
        "role": role["name"],
        "category": role["category"],
        "gender": gender,
        "university": university,
        "skills": skills,
        "languages": _pick_languages(rng),
        "seniority": seniority,
        "years_exp": years_exp,
        "domains": domains,
        "rate_band": _pick_rate_band(rng, taxonomy, seniority),
        "availability": rng.choice(taxonomy["availability"]),
        "delivery_mode": _pick_delivery_mode(rng, role),
        "experience": entries,
        "_role": role["name"],
        "_category": role["category"],
        "_writing_quality": rng.choices(
            list(taxonomy["writing_quality"]),
            weights=list(taxonomy["writing_quality"].values()),
        )[0],
    }


# ---------------------------------------------------------------------------
# Layer 2: LLM rendering
# ---------------------------------------------------------------------------


def render_bio(cache: LLMCache, client, facts: dict) -> str:
    experience_lines = "\n".join(
        f"- {e.title} at {e.company} ({e.start_date} to {e.end_date or 'present'}): "
        f"{e.description}"
        for e in facts["experience"]
    )
    prompt = PROFILE_BIO_TEMPLATE.format(
        style=PROFILE_BIO_STYLES[facts["_writing_quality"]],
        name=facts["name"],
        role=facts["_role"],
        years_exp=facts["years_exp"],
        seniority=facts["seniority"],
        skills=", ".join(facts["skills"]),
        domains=", ".join(facts["domains"]),
        languages=", ".join(facts["languages"]),
        rate_band=facts["rate_band"],
        availability=facts["availability"],
        delivery_mode={
            "remote": "remotely only",
            "on-site": "on site, in person",
            "hybrid": "both remotely and on site",
        }[facts["delivery_mode"]],
        university=facts["university"] or "none / not mentioned",
        experience=experience_lines,
    )
    result = cache.call(
        client,
        node_name="generate_bio",
        prompt_version=version_for("generate_bio"),
        model=MODEL,
        max_tokens=2000,
        system=PROFILE_BIO_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
        output_config={"effort": "low"},
    )
    return _sanitize(result.text)


def generate_profiles(n: int, cache: LLMCache, client) -> list[GeneratedProfile]:
    taxonomy = load_taxonomy()
    rng = random.Random(RANDOM_SEED)
    profiles: list[GeneratedProfile] = []

    for i in range(1, n + 1):
        facts = sample_profile(rng, i, taxonomy)
        bio = render_bio(cache, client, facts)
        profiles.append(
            GeneratedProfile(
                profile_id=facts["profile_id"],
                name=facts["name"],
                role=facts["role"],
                category=facts["category"],
                gender=facts["gender"],
                university=facts["university"],
                skills=facts["skills"],
                languages=facts["languages"],
                seniority=facts["seniority"],
                years_exp=facts["years_exp"],
                domains=facts["domains"],
                rate_band=facts["rate_band"],
                availability=facts["availability"],
                delivery_mode=facts["delivery_mode"],
                experience=facts["experience"],
                raw_profile_text=bio,
            )
        )
        if i % 10 == 0 or i == n:
            print(f"  profiles {i}/{n}  (cache {cache.stats.hits}h/{cache.stats.misses}m)")
    return profiles


# ---------------------------------------------------------------------------
# Job posts -- separate pass, no access to any profile text
# ---------------------------------------------------------------------------


def sample_job_seed(rng: random.Random, idx: int, taxonomy: dict) -> dict:
    """Sample the underlying need behind one job post.

    Roles are drawn to keep the tech/creative split even, because the ground
    truth is labelled evenly across both and a weak category must not be able
    to hide inside a strong blended average.
    """
    category = "tech" if idx % 2 == 1 else "creative"
    roles = [r for r in taxonomy["roles"] if r["category"] == category]
    role = rng.choice(roles)

    skills = rng.sample(role["core_skills"], min(len(role["core_skills"]), 3))
    band = rng.choice(taxonomy["seniority_bands"])

    required_language = None
    if rng.random() < 0.18:
        required_language = rng.choice(["Arabic", "French", "English"])

    required_gender = None
    if role.get("gender_may_be_specified") and rng.random() < 0.40:
        required_gender = rng.choice(["Male", "Female"])

    # What the work actually requires. Left unstated on some posts, which is
    # realistic and keeps it a soft signal rather than an always-present filter.
    role_mode = role.get("delivery_mode", "remote")
    if rng.random() < 0.25:
        delivery_mode = None
    elif role_mode == "hybrid":
        delivery_mode = rng.choice(["remote", "on-site"])
    else:
        delivery_mode = role_mode

    return {
        "job_id": f"j{idx:03d}",
        "role": role["name"],
        "category": category,
        "delivery_mode": delivery_mode,
        "domain": rng.choice(role["typical_domains"]),
        "seniority": band["name"],
        "skills": skills,
        "required_language": required_language,
        "required_gender": required_gender,
        "tone": rng.choice(_CLIENT_TONES),
    }


def render_job_post(cache: LLMCache, client, seed: dict) -> dict:
    prompt = JOB_POST_TEMPLATE.format(
        role=seed["role"],
        domain=seed["domain"],
        seniority=seed["seniority"],
        skills=", ".join(seed["skills"]),
        delivery_mode=seed["delivery_mode"] or "None",
        tone=seed["tone"],
    )
    result = cache.call(
        client,
        node_name="generate_job",
        prompt_version=version_for("generate_job"),
        model=MODEL,
        max_tokens=2000,
        system=JOB_POST_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
        output_config={"effort": "low"},
    )
    return _parse_job_post(_sanitize(result.text), seed["job_id"])


def _parse_job_post(text: str, job_id: str) -> dict:
    """Split the TITLE:/BODY: response.

    Falls back to using the first line as the title rather than raising -- a
    malformed post is recoverable, and losing the whole corpus to one bad
    response is not.
    """
    match = re.search(r"TITLE:\s*(.+?)\s*\n\s*BODY:\s*\n?(.*)", text, re.DOTALL)
    if match:
        return {"title": match.group(1).strip(), "body": match.group(2).strip()}

    print(f"  WARNING: {job_id} did not use TITLE/BODY format; using first line")
    lines = [ln for ln in text.splitlines() if ln.strip()]
    return {
        "title": lines[0].strip() if lines else job_id,
        "body": "\n".join(lines[1:]).strip() if len(lines) > 1 else text.strip(),
    }


def generate_jobs(n: int, cache: LLMCache, client) -> list[dict]:
    taxonomy = load_taxonomy()
    # Separate RNG stream from profiles: job sampling must not be perturbed by
    # how many profiles were generated in the same run.
    rng = random.Random(RANDOM_SEED + 1)
    jobs: list[dict] = []

    for i in range(1, n + 1):
        seed = sample_job_seed(rng, i, taxonomy)
        post = render_job_post(cache, client, seed)
        jobs.append(
            {
                "job_id": seed["job_id"],
                "title": post["title"].strip(),
                "raw_text": post["body"].strip(),
                "category": seed["category"],
                # Explicit client answers -- hard filters, never inferred from text.
                "required_language": seed["required_language"],
                "required_gender": seed["required_gender"],
                # Soft signal: a hybrid freelancer may travel, and this drives
                # a shortlist the client reviews, not an automatic exclusion.
                "delivery_mode": seed["delivery_mode"],
                # Generation provenance. Recorded for analysis only; the
                # matching pipeline never reads this, and hand labelling must
                # not be derived from it.
                "_generation_seed": {
                    "role": seed["role"],
                    "domain": seed["domain"],
                    "seniority": seed["seniority"],
                    "skills": seed["skills"],
                },
            }
        )
        if i % 10 == 0 or i == n:
            print(f"  jobs {i}/{n}  (cache {cache.stats.hits}h/{cache.stats.misses}m)")
    return jobs


# ---------------------------------------------------------------------------


_GENDER_WORDS = (" male ", " female ", " man ", " woman ", " he ", " she ", " his ", " her ")


_PREAMBLE_HINTS = ("here is", "here's", "sure,", "certainly", "i've written")


def audit_bios(profiles: list[GeneratedProfile]) -> dict[str, list[str]]:
    """Catch the failure modes that silently poison the corpus.

    Worth running every time rather than eyeballing output: at 300 profiles a
    30% corruption rate is ~90 bad bios feeding straight into the embeddings
    and BM25 tokens, and it is invisible unless something checks.
    """
    flags: dict[str, list[str]] = {
        "gender_leak": [],
        "escape_artifact": [],
        "preamble": [],
        "suspicious_length": [],
    }
    for p in profiles:
        text = p.raw_profile_text
        lower = f" {text.lower()} "
        if any(w in lower for w in _GENDER_WORDS):
            flags["gender_leak"].append(p.profile_id)
        if "\\u" in text or "\t" in text:
            flags["escape_artifact"].append(p.profile_id)
        if any(lower.lstrip().startswith(h) for h in _PREAMBLE_HINTS):
            flags["preamble"].append(p.profile_id)
        words = len(text.split())
        if words < 30 or words > 260:
            flags["suspicious_length"].append(f"{p.profile_id}({words}w)")
    return flags


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profiles", type=int, default=N_PROFILES)
    parser.add_argument("--jobs", type=int, default=N_JOBS)
    parser.add_argument("--profiles-out", type=Path, default=PROFILES_SYNTHETIC_PATH)
    parser.add_argument("--jobs-out", type=Path, default=JOBS_PATH)
    args = parser.parse_args()

    client = anthropic.Anthropic()
    cache = LLMCache()

    print(f"Generating {args.profiles} profiles with {MODEL}...")
    profiles = generate_profiles(args.profiles, cache, client)
    args.profiles_out.parent.mkdir(parents=True, exist_ok=True)
    args.profiles_out.write_text(
        json.dumps([p.model_dump() for p in profiles], indent=2, ensure_ascii=False)
    )
    print(f"  -> {args.profiles_out}")

    flags = audit_bios(profiles)
    if any(flags.values()):
        print("  audit:")
        for name, ids in flags.items():
            if ids:
                print(f"    {name}: {len(ids)} -> {ids[:8]}")
    else:
        print("  audit: clean")

    print(f"\nGenerating {args.jobs} job posts (separate pass, no profile access)...")
    jobs = generate_jobs(args.jobs, cache, client)
    args.jobs_out.write_text(json.dumps(jobs, indent=2, ensure_ascii=False))
    print(f"  -> {args.jobs_out}")

    total_cost = sum(u.cost_usd for u in cache.stats.usage_by_node.values())
    print(
        f"\nLLM calls: {cache.stats.total} "
        f"({cache.stats.hits} cached, {cache.stats.misses} billed) "
        f"| est. cost this run: ${total_cost:.2f}"
    )
    cache.close()


if __name__ == "__main__":
    main()
