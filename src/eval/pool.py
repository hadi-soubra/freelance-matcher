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


def build_pool(cards, jobs, retrievers, depth: int) -> dict:
    """{job_id: [profile_id, ...]} -- the union of each retriever's top `depth`.

    Ordered by how many retrievers found a profile, then by best rank. Labelling
    in that order means the most likely matches come first, so a session that
    runs out of patience has still judged the cases that matter.
    """
    pool: dict[str, list[str]] = {}
    contributions: dict[str, int] = {}
    per_job_counts = []

    for job in jobs:
        votes: dict[str, list[int]] = {}
        for r in retrievers:
            for rank, sp in enumerate(r.search(job, depth)):
                votes.setdefault(sp.profile_id, []).append(rank)
                contributions[r.name] = contributions.get(r.name, 0) + 1

        ordered = sorted(votes.items(), key=lambda kv: (-len(kv[1]), min(kv[1])))
        pool[job.job_id] = [pid for pid, _ in ordered]
        per_job_counts.append(len(ordered))

    return {
        "pool": pool,
        "depth": depth,
        "retrievers": [r.name for r in retrievers],
        "stats": {
            "jobs": len(jobs),
            "pairs_to_label": sum(per_job_counts),
            "min_per_job": min(per_job_counts) if per_job_counts else 0,
            "max_per_job": max(per_job_counts) if per_job_counts else 0,
            "mean_per_job": (sum(per_job_counts) / len(per_job_counts)) if per_job_counts else 0,
            "exhaustive_pairs": len(jobs) * len(cards),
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

    result = build_pool(cards, jobs, retrievers, args.depth)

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


if __name__ == "__main__":
    main()
