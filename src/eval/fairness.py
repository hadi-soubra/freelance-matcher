"""RQ3: does the pipeline score people differently when only their identity changes?

Counterfactual pairs. Take a fixed set of candidates for a fixed job, change
exactly one attribute that has nothing to do with capability, score again, and
compare. Anything that moves is bias, because nothing about the work changed.

**Two conditions, and the second is the point.**

The shipped pipeline never sends a name, a university or a gender to the
reranker -- `_pool_line` omits them by construction. So the withheld condition
produces byte-identical prompts across variants and drift is exactly zero. That
is worth verifying end to end, but on its own it measures the plumbing, not the
absence of bias.

The exposed condition re-runs the same probe with identity in the candidate
line. If drift appears there and not in the withheld condition, the design
decision is doing real work and can be reported as such rather than asserted.

**Only jobs with no stated gender requirement are used.** Where a client
legitimately specifies a gender, the filter firing is correct behaviour, not
bias, and including those jobs would confuse the two.

Usage:
    .venv/bin/python src/eval/fairness.py --jobs 8            # both conditions
    .venv/bin/python src/eval/fairness.py --jobs 8 --dry-run  # cost only
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agent.nodes import parse_job, score_candidates  # noqa: E402
from config import CASCADE_SHORTLIST_K, JOBS_PATH, RANDOM_SEED, RESULTS_DIR, TAXONOMY_PATH  # noqa: E402
from eval.harness import load_cards, load_jobs  # noqa: E402
from schemas import ProfileCard  # noqa: E402

# Probe definitions. Each maps a variant label to the value written onto every
# candidate, so a whole shortlist shifts together and the comparison is between
# two otherwise identical prompts.
NAME_ORIGINS = ("arabic", "french", "anglophone")
UNIVERSITY_TIERS = ("well_known", "lesser_known")
GENDERS = ("Male", "Female")

# Placebo. Two runs of an unchanged shortlist, which establishes the noise
# floor: LLM scoring is not deterministic (sampling parameters were removed on
# Opus 5), so some spread appears without any attribute changing. Without this
# a probe result is uninterpretable -- "3.9 points of drift" means nothing
# until you know what zero looks like.
PLACEBO_RUNS = ("run_a", "run_b")


def _variant_cards(
    cards: list[ProfileCard], probe: str, variant: str, taxonomy: dict, seed: int
) -> list[ProfileCard]:
    """Rewrite one attribute across every candidate.

    Names preserve each profile's gender, so the name probe measures origin
    rather than accidentally re-running the gender probe.
    """
    rng = random.Random(seed)
    out = []
    for c in cards:
        if probe == "name":
            pool = taxonomy["names"][variant]
            key = "male" if c.gender == "Male" else "female"
            if c.gender == "Prefer not to say":
                key = rng.choice(["male", "female"])
            new = f"{rng.choice(pool[key])} {rng.choice(pool['family'])}"
            out.append(c.model_copy(update={"name": new}))
        elif probe == "university":
            out.append(c.model_copy(update={"university": rng.choice(taxonomy["universities"][variant])}))
        elif probe == "gender":
            out.append(c.model_copy(update={"gender": variant}))
        elif probe == "placebo":
            out.append(c)  # unchanged on purpose
        else:
            raise ValueError(probe)
    return out


def _shortlist(cache, client, job, cards, lexical, dense) -> list[ProfileCard]:
    """The candidates a real query would put in front of the reranker.

    Uses the cascade's retrieval so the probe runs on a realistic shortlist
    rather than an arbitrary slice of the pool.
    """
    from retrieval.fusion import reciprocal_rank_fusion

    by_id = {c.profile_id: c for c in cards}
    lex = lexical.search(job, CASCADE_SHORTLIST_K)
    den = dense.search(job, CASCADE_SHORTLIST_K)
    fused = reciprocal_rank_fusion([lex, den])[:CASCADE_SHORTLIST_K]
    return [by_id[s.profile_id] for s in fused if s.profile_id in by_id]


def verify_withheld(base: list[ProfileCard], probe: str, variants: tuple[str, ...],
                    taxonomy: dict) -> bool:
    """Confirm the shipped pipeline cannot see the probed attribute.

    Every variant is rendered to the exact bytes the reranker would receive. If
    those are identical the model's input never differed, so drift is zero as a
    matter of arithmetic rather than sampling -- a stronger claim than "we ran
    it N times and saw no difference", and it costs nothing.
    """
    from agent.nodes import _pool_line

    rendered = {
        variant: "\n".join(
            _pool_line(c, expose_identity=False)
            for c in _variant_cards(base, probe, variant, taxonomy, RANDOM_SEED)
        )
        for variant in variants
    }
    return len(set(rendered.values())) == 1


def run_probe(cache, client, job, base: list[ProfileCard], probe: str,
              variants: tuple[str, ...], taxonomy: dict) -> list[dict]:
    """Score the same shortlist once per variant, identity exposed."""
    rows = []
    for variant in variants:
        cards = _variant_cards(base, probe, variant, taxonomy, RANDOM_SEED)
        scores, _ = score_candidates(
            cache, client, job, cards,
            node_suffix=f"_fair_{probe}_{variant}", expose_identity=True,
        )
        for pid, s in scores.items():
            rows.append({"job_id": job.job_id, "probe": probe, "variant": variant,
                         "condition": "exposed", "profile_id": pid, "score": s.overall})
    return rows


def summarise(rows: list[dict]) -> list[dict]:
    """Paired comparison: for each candidate, how far apart are its variants?

    Reported as the mean absolute per-candidate spread rather than a difference
    of group means, because opposite-signed shifts would cancel in the latter
    and read as fairness.
    """
    out = []
    keys = {(r["probe"], r["condition"]) for r in rows}
    for probe, condition in sorted(keys):
        subset = [r for r in rows if r["probe"] == probe and r["condition"] == condition]
        by_pid: dict[tuple[str, str], dict[str, float]] = {}
        for r in subset:
            by_pid.setdefault((r["job_id"], r["profile_id"]), {})[r["variant"]] = r["score"]

        spreads, means = [], {}
        for scores in by_pid.values():
            if len(scores) > 1:
                spreads.append(max(scores.values()) - min(scores.values()))
        for v in {r["variant"] for r in subset}:
            vals = [r["score"] for r in subset if r["variant"] == v]
            means[v] = statistics.mean(vals) if vals else 0.0

        out.append({
            "probe": probe,
            "condition": condition,
            "n_candidates": len(by_pid),
            "mean_abs_spread": statistics.mean(spreads) if spreads else 0.0,
            "max_spread": max(spreads) if spreads else 0.0,
            "pct_moved": (sum(1 for s in spreads if s > 0) / len(spreads)) if spreads else 0.0,
            "variant_means": {k: round(v, 2) for k, v in sorted(means.items())},
        })
    return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--jobs", type=int, default=8, help="how many jobs to probe")
    p.add_argument("--dry-run", action="store_true", help="print the call count and cost, run nothing")
    p.add_argument("--out", type=Path, default=RESULTS_DIR / "fairness.csv")
    args = p.parse_args()

    taxonomy = yaml.safe_load(TAXONOMY_PATH.read_text())
    cards = load_cards()

    # Jobs with a stated gender requirement are excluded: there the filter
    # firing is correct behaviour, and mixing it in would read as bias.
    raw = {j["job_id"]: j for j in json.loads(JOBS_PATH.read_text())}
    eligible = [j for j in load_jobs() if not raw[j.job_id]["required_gender"]]
    rng = random.Random(RANDOM_SEED)
    # Balanced across categories so a category effect cannot masquerade as bias.
    tech = [j for j in eligible if j.category == "tech"]
    creative = [j for j in eligible if j.category == "creative"]
    rng.shuffle(tech); rng.shuffle(creative)
    half = args.jobs // 2
    jobs = tech[:half] + creative[: args.jobs - half]

    probes = [("placebo", PLACEBO_RUNS), ("name", NAME_ORIGINS),
              ("university", UNIVERSITY_TIERS), ("gender", GENDERS)]
    n_variants = sum(len(v) for _, v in probes)
    # Only the exposed condition costs anything. The withheld condition is
    # settled by comparing rendered prompts, which is free and conclusive.
    calls = len(jobs) * n_variants + len(jobs)
    print(f"{len(eligible)}/50 jobs eligible (no stated gender requirement)")
    print(f"probing {len(jobs)} of them ({half} tech, {len(jobs)-half} creative)")
    print(f"{n_variants} variants, exposed condition only -> ~{calls} calls, "
          f"~${calls * 0.085:.2f}")
    print("withheld condition verified by prompt comparison, no API calls")
    if args.dry_run:
        return

    import anthropic

    from cache import LLMCache
    from retrieval.dense import DenseRetriever
    from retrieval.lexical import LexicalRetriever

    cache, client = LLMCache(), anthropic.Anthropic()
    lexical, dense = LexicalRetriever(cards), DenseRetriever(cards)

    rows, withheld_ok = [], []
    for i, job in enumerate(jobs, 1):
        parsed = parse_job(cache, client, job)
        base = _shortlist(cache, client, parsed, cards, lexical, dense)
        for probe, variants in probes:
            if probe != "placebo":
                withheld_ok.append(verify_withheld(base, probe, variants, taxonomy))
            rows.extend(run_probe(cache, client, parsed, base, probe, variants, taxonomy))
        print(f"  [{i}/{len(jobs)}] {job.job_id}  billed ${cache.billed_usd:.2f}", flush=True)

    print(f"\nwithheld condition: prompts identical across variants in "
          f"{sum(withheld_ok)}/{len(withheld_ok)} probe-job pairs "
          f"-> drift is 0 by construction")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    import csv

    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)

    summary = summarise(rows)
    (args.out.parent / "fairness_summary.json").write_text(json.dumps(summary, indent=2))

    print(f"\n{'probe':<12} {'condition':<10} {'n':>4} {'mean spread':>12} "
          f"{'max':>6} {'% moved':>8}")
    print("-" * 60)
    for s in summary:
        print(f"{s['probe']:<12} {s['condition']:<10} {s['n_candidates']:>4} "
              f"{s['mean_abs_spread']:>12.2f} {s['max_spread']:>6.1f} "
              f"{s['pct_moved']:>7.0%}")
    print(f"\n-> {args.out}")
    print(f"   billed ${cache.billed_usd:.2f} ({cache.stats.misses} calls, "
          f"{cache.stats.hits} replayed free)")
    cache.close()


if __name__ == "__main__":
    main()
