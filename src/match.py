"""Run one job through any combination of tiers and print the shortlists.

The harness measures tiers against labels; this is for looking at what they
actually return. Useful for spot-checking a tier, for comparing them on a job
you care about, and for the demo.

    # a job from the corpus, cheap tiers only
    .venv/bin/python src/match.py --job j001

    # all four tiers side by side (tiers 3 and 4 cost money)
    .venv/bin/python src/match.py --job j001 --llm

    # your own job description
    .venv/bin/python src/match.py --text "our checkout is losing people on mobile" --llm

    # one tier
    .venv/bin/python src/match.py --job j007 --tiers dense
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from config import TOP_K  # noqa: E402
from eval.harness import build_retrievers, load_cards, load_jobs  # noqa: E402
from schemas import JobSpec  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--job", help="job id from the corpus, e.g. j001")
    src.add_argument("--text", help="your own job description")
    p.add_argument("--title", default="Untitled role", help="used with --text")
    p.add_argument("--language", default=None, help="hard filter: required language")
    p.add_argument("--gender", default=None, choices=["Male", "Female"],
                   help="hard filter: only where the work genuinely requires it")
    p.add_argument("--tiers", nargs="*", default=None,
                   help="subset: lexical dense agentic cascade")
    p.add_argument("--llm", action="store_true", help="enable the paid tiers")
    p.add_argument("--k", type=int, default=TOP_K)
    p.add_argument("--why", action="store_true",
                   help="show rationale and gaps (agentic tiers only)")
    args = p.parse_args()

    cards = load_cards()
    by_id = {c.profile_id: c for c in cards}

    if args.job:
        jobs = {j.job_id: j for j in load_jobs()}
        if args.job not in jobs:
            p.error(f"unknown job {args.job!r}; corpus has {min(jobs)}..{max(jobs)}")
        job = jobs[args.job]
    else:
        job = JobSpec(
            job_id="adhoc", raw_text=args.text, title=args.title,
            category="adhoc", required_skills=[],
            required_language=args.language, required_gender=args.gender,
        )

    # Asking for an agentic tier implies paying for it; requiring both flags
    # would just be a trap.
    wants_llm = args.llm or bool(set(args.tiers or []) & {"agentic", "cascade"})
    retrievers = build_retrievers(cards, args.tiers, include_llm=wants_llm)
    if not retrievers:
        p.error(f"no tiers matched {args.tiers}")

    print(f"\n{job.job_id}  ·  {job.title}")
    print("-" * 78)
    print(job.raw_text)
    reqs = [f"language={job.required_language}" if job.required_language else "",
            f"gender={job.required_gender}" if job.required_gender else ""]
    reqs = [r for r in reqs if r]
    if reqs:
        print(f"\nhard filters: {', '.join(reqs)}")

    for r in retrievers:
        start = time.perf_counter()
        # The agentic tiers can return reasons; the retrieval tiers cannot.
        if args.why and hasattr(r, "ranked"):
            ranked = r.ranked(job, args.k)
            results = [(rc.profile_id, rc.composite_score, rc.rerank_score) for rc in ranked]
        else:
            results = [(s.profile_id, s.retrieval_score, None) for s in r.search(job, args.k)]
        elapsed = time.perf_counter() - start

        print(f"\n{'=' * 78}\n{r.name}  ({elapsed:.1f}s, {len(results)} results)\n{'=' * 78}")
        if not results:
            print("  nothing survived the hard filters")
            continue

        for i, (pid, score, detail) in enumerate(results, 1):
            c = by_id.get(pid)
            if c is None:
                continue
            print(f"  {i:2}. {score:7.2f}  {c.role:<30} {c.seniority:<7} "
                  f"{c.years_exp:4.1f}y  {c.delivery_mode}")
            if detail is not None and detail.rationale:
                print(f"      {detail.rationale}")
                if detail.gaps:
                    print(f"      gaps: {', '.join(detail.gaps)}")

        diag = getattr(r, "diagnostics", {}).get(job.job_id)
        if diag:
            usage = diag.get("usage")
            bits = [f"scored {diag.get('returned')}/{diag.get('expected')}"]
            if diag.get("missing"):
                bits.append(f"{diag['missing']} missing")
            if usage:
                bits.append(f"${usage.cost_usd:.4f}")
                if usage.cache_read_tokens:
                    bits.append(f"{usage.cache_read_tokens} cached tokens")
            print(f"  [{' · '.join(bits)}]")


if __name__ == "__main__":
    main()
