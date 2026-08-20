"""Build the hand-labelling pool.

50 jobs x 300 profiles is 15,000 pairs -- far beyond what anyone will label by
hand, and labelling a random sample would be worse than useless, since almost
every random pair is an obvious non-match and the interesting cases never come
up.

The standard fix is **pooling**: run every available retriever, take the top-k
from each, and hand-judge the union. Anything no retriever surfaced is treated
as irrelevant. This is what TREC does, so it is defensible in the report -- but
it carries a real caveat worth stating there: a profile no system retrieved is
assumed irrelevant, which can understate a system that finds things others miss.

**Pool from as many tiers as exist before labelling.** A pool built from one
tier is biased toward that tier: every profile only the other tiers would find
goes unjudged, is scored 0, and that tier looks worse than it is. When the
agentic tiers land later, rerun this -- it reports how many *new* profiles they
surface, and those need a supplementary labelling round.

Usage:
    .venv/bin/python src/eval/pool.py
    .venv/bin/python src/eval/pool.py --depth 20
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import CASCADE_SHORTLIST_K, DATA_DIR  # noqa: E402
from eval.harness import build_retrievers, load_cards, load_jobs  # noqa: E402

POOL_PATH = DATA_DIR / "labelling_pool.json"


def _find_cache(retrievers):
    """The agentic tiers share one cache; the free tiers have none."""
    for r in retrievers:
        if getattr(r, "cache", None) is not None:
            return r.cache
    return None


def build_pool(cards, jobs, retrievers, depth: int, on_progress=None) -> dict:
    """{job_id: [profile_id, ...]} -- the union of each retriever's top `depth`.

    Ordered by how many retrievers found a profile, then by best rank. Labelling
    in that order means the most likely matches come first, so a session that
    runs out of patience has still judged the cases that matter.
    """
    import anthropic

    pool: dict[str, list[str]] = {}
    per_job_counts = []
    stopped = None

    for i, job in enumerate(jobs, 1):
        votes: dict[str, list[int]] = {}
        try:
            for r in retrievers:
                for rank, sp in enumerate(r.search(job, depth)):
                    votes.setdefault(sp.profile_id, []).append(rank)
        except anthropic.APIStatusError as e:
            # A spend cap or dropped connection an hour in should cost the
            # remaining jobs, not the completed ones. Everything finished is
            # already cached, so re-running resumes for free.
            stopped = f"{job.job_id}: {e}"
            print(f"\n  STOPPED at job {i}/{len(jobs)} -- {e}")
            print("  Completed jobs are cached; re-run to resume at no cost.")
            break

        ordered = sorted(votes.items(), key=lambda kv: (-len(kv[1]), min(kv[1])))
        pool[job.job_id] = [pid for pid, _ in ordered]
        per_job_counts.append(len(ordered))
        if on_progress:
            on_progress(i, len(jobs), job.job_id, len(ordered))

    return {
        "pool": pool,
        "depth": depth,
        "retrievers": [r.name for r in retrievers],
        "stopped_early": stopped,
        "stats": {
            "jobs": len(pool),
            "pairs_to_label": sum(per_job_counts),
            "min_per_job": min(per_job_counts) if per_job_counts else 0,
            "max_per_job": max(per_job_counts) if per_job_counts else 0,
            "mean_per_job": (sum(per_job_counts) / len(per_job_counts)) if per_job_counts else 0,
            "exhaustive_pairs": len(pool) * len(cards),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--depth", type=int, default=CASCADE_SHORTLIST_K)
    parser.add_argument("--out", type=Path, default=POOL_PATH)
    parser.add_argument("--llm", action="store_true",
                        help="include the paid agentic tiers in the pool")
    args = parser.parse_args()

    cards = load_cards()
    jobs = load_jobs()
    retrievers = build_retrievers(cards, None, include_llm=args.llm)
    print(f"pooling top-{args.depth} from: {', '.join(r.name for r in retrievers)}")
    if len(retrievers) < 2:
        print(
            "  WARNING: pooling from a single tier biases the pool toward it.\n"
            "  Profiles only another tier would find go unjudged and score 0,\n"
            "  making that tier look worse than it is. Build tier 2 first."
        )

    import time

    cache = _find_cache(retrievers)
    started = time.perf_counter()

    def progress(i, total, job_id, n_pooled):
        elapsed = time.perf_counter() - started
        eta = (elapsed / i) * (total - i)
        spend = f" | billed ${cache.billed_usd:5.2f}" if cache else ""
        print(f"  [{i:3}/{total}] {job_id}  {n_pooled:3} pooled  "
              f"{elapsed/60:5.1f}m elapsed  ~{eta/60:4.1f}m left{spend}", flush=True)

    result = build_pool(cards, jobs, retrievers, args.depth, on_progress=progress)

    # Existing labels survive a rebuild; only genuinely new pairs need judging.
    from eval.harness import load_labels

    labelled = load_labels()
    already = sum(1 for jid, pids in result["pool"].items()
                  for p in pids if p in labelled.get(jid, {}))

    s = result["stats"]
    print(f"\n  jobs                {s['jobs']}")
    print(f"  pairs to label      {s['pairs_to_label']}  "
          f"(vs {s['exhaustive_pairs']} exhaustive -- "
          f"{s['pairs_to_label']/s['exhaustive_pairs']:.1%})")
    print(f"  per job             {s['min_per_job']}-{s['max_per_job']} "
          f"(mean {s['mean_per_job']:.1f})")
    print(f"  already labelled    {already}")
    print(f"  remaining           {s['pairs_to_label'] - already}")

    args.out.write_text(json.dumps(result, indent=2))
    print(f"\n-> {args.out}")
    if cache:
        print(f"  this run billed ${cache.billed_usd:.2f} "
              f"({cache.stats.misses} calls made, {cache.stats.hits} replayed free)")
    if result.get("stopped_early"):
        print(f"  INCOMPLETE -- stopped at {result['stopped_early']}\n"
              f"  Re-run the same command to resume; finished jobs replay free.")


if __name__ == "__main__":
    main()
