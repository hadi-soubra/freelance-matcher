"""Run every retriever against every labelled job and emit the results table.

The whole point of the `Retriever` protocol is that this file has no per-tier
branches: each tier is measured by an identical code path, so a difference in
the table is a difference in the technique rather than a difference in how it
was scored.

Reports metrics **overall and split by job category**. A single blended average
can hide a category failing completely -- 48/50 correct overall looks strong
while every creative job was wrong -- which is exactly why the ground truth is
split evenly between tech and creative.

Also records latency and tokens per query. RQ2 is a cost-benefit question and
cannot be answered from accuracy alone.

Usage:
    .venv/bin/python src/eval/harness.py
    .venv/bin/python src/eval/harness.py --tiers lexical
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from config import (  # noqa: E402
    BOOTSTRAP_CONFIDENCE,
    BOOTSTRAP_ITERATIONS,
    DB_PATH,
    JOBS_PATH,
    NDCG_K,
    PRECISION_K,
    RESULTS_DIR,
    TOP_K,
)
from eval.metrics import (  # noqa: E402
    bootstrap_ci,
    has_relevant,
    mean,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)
from ingest.index import GroundTruth, PROFILE_CARDS_PATH  # noqa: E402
from schemas import JobSpec, ProfileCard  # noqa: E402


def load_cards(path: Path = PROFILE_CARDS_PATH) -> list[ProfileCard]:
    return [ProfileCard(**c) for c in json.loads(path.read_text())]


def load_jobs(path: Path = JOBS_PATH) -> list[JobSpec]:
    """Build JobSpecs straight from the corpus.

    `required_skills` stays empty here: those come from parse_job, an LLM step
    the agentic tiers own. The lexical and dense tiers see only what the client
    actually wrote, which is the honest input for them.
    """
    jobs = []
    for j in json.loads(path.read_text()):
        jobs.append(JobSpec(
            job_id=j["job_id"],
            raw_text=j["raw_text"],
            title=j["title"],
            category=j["category"],
            required_skills=[],
            required_language=j.get("required_language"),
            required_gender=j.get("required_gender"),
            delivery_mode=j.get("delivery_mode"),
        ))
    return jobs


def load_labels() -> dict[str, dict[str, int]]:
    """{job_id: {profile_id: grade}} from the hand-assigned ground truth."""
    engine = create_engine(f"sqlite:///{DB_PATH}")
    labels: dict[str, dict[str, int]] = defaultdict(dict)
    with Session(engine) as s:
        for row in s.query(GroundTruth).all():
            labels[row.job_id][row.profile_id] = row.relevance
    return dict(labels)


def evaluate(
    retriever, jobs: list[JobSpec], labels: dict[str, dict[str, int]], k: int = TOP_K
) -> tuple[list[dict], dict]:
    """Score one retriever over every job that has labels.

    Returns (per-job rows, aggregate). Jobs with no relevant profile are
    skipped rather than scored as zero -- a job nobody could succeed on says
    nothing about the retriever, and averaging it in drags every tier down
    equally while hiding real differences.
    """
    rows = []
    for job in jobs:
        job_labels = labels.get(job.job_id)
        if not job_labels or not has_relevant(job_labels):
            continue

        start = time.perf_counter()
        results = retriever.search(job, k)
        latency_ms = (time.perf_counter() - start) * 1000
        ranked = [r.profile_id for r in results]

        rows.append({
            "retriever": retriever.name,
            "job_id": job.job_id,
            "category": job.category,
            f"p_at_{PRECISION_K}": precision_at_k(ranked, job_labels, PRECISION_K),
            f"recall_at_{NDCG_K}": recall_at_k(ranked, job_labels, NDCG_K),
            "mrr": reciprocal_rank(ranked, job_labels),
            f"ndcg_at_{NDCG_K}": ndcg_at_k(ranked, job_labels, NDCG_K),
            "n_returned": len(ranked),
            "latency_ms": latency_ms,
        })

    return rows, aggregate(rows, retriever.name)


_METRIC_KEYS = (f"p_at_{PRECISION_K}", f"recall_at_{NDCG_K}", "mrr", f"ndcg_at_{NDCG_K}")


def aggregate(rows: list[dict], name: str) -> dict:
    """Mean plus bootstrap CI per metric, overall and per category."""
    if not rows:
        return {"retriever": name, "n_jobs": 0}

    out: dict = {"retriever": name, "n_jobs": len(rows)}
    for key in _METRIC_KEYS:
        values = [r[key] for r in rows]
        lo, hi = bootstrap_ci(values, BOOTSTRAP_ITERATIONS, BOOTSTRAP_CONFIDENCE)
        out[key] = mean(values)
        out[f"{key}_ci_lo"], out[f"{key}_ci_hi"] = lo, hi

    for category in sorted({r["category"] for r in rows}):
        subset = [r for r in rows if r["category"] == category]
        out[f"n_jobs_{category}"] = len(subset)
        for key in _METRIC_KEYS:
            out[f"{key}_{category}"] = mean([r[key] for r in subset])

    out["latency_ms_mean"] = mean([r["latency_ms"] for r in rows])
    return out


def print_table(aggregates: list[dict]) -> None:
    p, n = f"p_at_{PRECISION_K}", f"ndcg_at_{NDCG_K}"
    print(f"\n{'tier':<20} {'jobs':>5} {'P@'+str(PRECISION_K):>18} "
          f"{'MRR':>8} {'NDCG@'+str(NDCG_K):>8} {'ms/query':>9}")
    print("-" * 74)
    for a in aggregates:
        if not a.get("n_jobs"):
            print(f"{a['retriever']:<20} {'no labelled jobs':>5}")
            continue
        ci = f"[{a[p+'_ci_lo']:.2f},{a[p+'_ci_hi']:.2f}]"
        print(f"{a['retriever']:<20} {a['n_jobs']:>5} "
              f"{a[p]:>7.3f} {ci:>10} {a['mrr']:>8.3f} {a[n]:>8.3f} "
              f"{a['latency_ms_mean']:>9.1f}")

    # Per category -- the split that stops a weak category hiding in the mean.
    cats = sorted({key.rsplit("_", 1)[1] for a in aggregates for key in a
                   if key.startswith(f"{p}_") and not key.endswith(("lo", "hi"))})
    if cats:
        print(f"\n{'tier':<20} " + " ".join(f"{'P@'+str(PRECISION_K)+' '+c:>16}" for c in cats))
        print("-" * 74)
        for a in aggregates:
            if not a.get("n_jobs"):
                continue
            cells = " ".join(f"{a.get(f'{p}_{c}', float('nan')):>16.3f}" for c in cats)
            print(f"{a['retriever']:<20} {cells}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiers", nargs="*", default=None, help="subset to run")
    parser.add_argument("--llm", action="store_true", help="include the paid agentic tiers")
    parser.add_argument("--k", type=int, default=TOP_K)
    parser.add_argument("--out", type=Path, default=RESULTS_DIR / "results.csv")
    args = parser.parse_args()

    cards = load_cards()
    jobs = load_jobs()
    labels = load_labels()

    n_labelled = sum(1 for j in jobs if labels.get(j.job_id))
    print(f"{len(cards)} profiles | {len(jobs)} jobs | {n_labelled} with labels")
    if not labels:
        print(
            "\nNo ground-truth labels yet -- nothing to score against.\n"
            "Build the pool and label it first (see src/eval/pool.py)."
        )
        return

    retrievers = build_retrievers(cards, args.tiers, include_llm=args.llm)
    all_rows, aggregates = [], []
    for r in retrievers:
        rows, agg = evaluate(r, jobs, labels, args.k)
        all_rows.extend(rows)
        aggregates.append(agg)
        print(f"  {r.name}: {len(rows)} jobs scored")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    if all_rows:
        with args.out.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(all_rows[0]))
            writer.writeheader()
            writer.writerows(all_rows)
        (args.out.parent / "summary.json").write_text(json.dumps(aggregates, indent=2))

    print_table(aggregates)
    print(f"\n-> {args.out}")


def build_retrievers(
    cards: list[ProfileCard],
    only: list[str] | None = None,
    include_llm: bool = False,
):
    """Instantiate the tiers.

    The agentic tiers are opt-in via `include_llm` because they cost money to
    run. Everything else is free, so callers that only need the cheap tiers do
    not accidentally spend.
    """
    from retrieval.lexical import LexicalRetriever

    built = [LexicalRetriever(cards)]

    try:
        from retrieval.dense import DenseRetriever

        dense = DenseRetriever(cards)
        built.append(dense)
    except (ImportError, RuntimeError):
        dense = None

    if include_llm:
        import anthropic

        from cache import LLMCache
        from retrieval.agentic import AgenticRetriever
        from retrieval.cascade import CascadeRetriever

        cache, client = LLMCache(), anthropic.Anthropic()
        built.append(AgenticRetriever(cache, client, cards))
        if dense is not None:
            built.append(CascadeRetriever(cache, client, cards, built[0], dense))

    if only:
        built = [r for r in built if r.name in only]
    return built


if __name__ == "__main__":
    main()
