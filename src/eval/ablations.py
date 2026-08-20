"""Ablations: which design decisions actually earned their keep?

Every headline number in the results table rests on choices that could have
gone the other way. This measures them one at a time against the same ground
truth, so the methodology section can say what each was worth instead of
asserting it.

  hyde              does searching with a synthesized ideal profile beat
                    embedding the client's own words?
  normalization     was the LLM pass worth it, or would embedding the raw bio
                    have done as well?
  fusion            BM25 alone vs dense alone vs the two fused with RRF
  composite weight  how much should tier 4's final rank owe the reranker
                    versus the retrieval score?

Almost free: the synthesized ideal profiles and every reranker score are
already cached from the main run, so nothing here re-bills except a cache miss.

Usage:
    .venv/bin/python src/eval/ablations.py
"""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import CASCADE_SHORTLIST_K, PRECISION_K, NDCG_K, RESULTS_DIR, TOP_K  # noqa: E402
from eval.harness import evaluate, load_cards, load_jobs, load_labels  # noqa: E402
from retrieval.base import dedupe_keep_best  # noqa: E402
from retrieval.fusion import reciprocal_rank_fusion  # noqa: E402
from schemas import JobSpec, ScoredProfile  # noqa: E402


class HydeDenseRetriever:
    """Tier 2, but searching with a synthesized ideal profile.

    The point of the HyDE step is that a job post and a freelancer bio are
    different genres of writing, so embedding one against the other is
    asymmetric retrieval. Writing the profile an ideal candidate would have
    puts both sides in the same space. This measures whether that is true.
    """

    name = "dense_hyde"

    def __init__(self, cache, client, dense) -> None:
        self.cache, self.client, self.dense = cache, client, dense

    def search(self, job: JobSpec, k: int) -> list[ScoredProfile]:
        from agent.nodes import synthesize_ideal

        ideal = synthesize_ideal(self.cache, self.client, job)
        # Same job, but the text being embedded is the ideal profile.
        as_profile = job.model_copy(update={"raw_text": ideal})
        return [
            s.model_copy(update={"retriever_name": self.name})
            for s in self.dense.search(as_profile, k)
        ]


class FusedRetriever:
    """BM25 and dense fused by RRF, with no reranking on top.

    Isolates the fusion step: tier 4's advantage could come from the LLM
    rerank, from fusing two retrievers, or from both.
    """

    name = "rrf_fused"

    def __init__(self, lexical, dense) -> None:
        self.lexical, self.dense = lexical, dense

    def search(self, job: JobSpec, k: int) -> list[ScoredProfile]:
        lex = self.lexical.search(job, CASCADE_SHORTLIST_K)
        den = self.dense.search(job, CASCADE_SHORTLIST_K)
        return dedupe_keep_best(reciprocal_rank_fusion([lex, den]))[:k]


class ReweightedCascade:
    """Tier 4 with a different composite weight.

    Reranker scores and fused retrieval scores are recomputed from cache, so a
    sweep costs nothing. The weight is the one number in tier 4 that was picked
    rather than derived, which makes it worth showing the curve.
    """

    def __init__(self, cascade, weight: float) -> None:
        self.cascade, self.weight = cascade, weight
        self.name = f"cascade_w{weight:.1f}"

    def search(self, job: JobSpec, k: int) -> list[ScoredProfile]:
        state = self.cascade.graph.invoke({"job": job, "k": CASCADE_SHORTLIST_K})
        scores = state.get("scores", {})
        raw = state.get("retrieval_scores", {})
        top = max(raw.values(), default=0.0) or 1.0

        blended = []
        for pid, cs in scores.items():
            retrieval = raw.get(pid, 0.0) / top
            composite = self.weight * cs.overall + (1 - self.weight) * 100.0 * retrieval
            blended.append(ScoredProfile(profile_id=pid, retrieval_score=composite,
                                         retriever_name=self.name))
        blended.sort(key=lambda s: (-s.retrieval_score, s.profile_id))
        return blended[:k]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, default=RESULTS_DIR / "ablations.csv")
    p.add_argument("--weights", nargs="*", type=float,
                   default=[0.0, 0.3, 0.5, 0.7, 0.9, 1.0])
    args = p.parse_args()

    import anthropic

    from cache import LLMCache
    from retrieval.cascade import CascadeRetriever
    from retrieval.dense import DenseRawRetriever, DenseRetriever
    from retrieval.lexical import LexicalRetriever

    cards, jobs, labels = load_cards(), load_jobs(), load_labels()
    if not labels:
        print("No ground-truth labels; nothing to measure against.")
        return

    cache, client = LLMCache(), anthropic.Anthropic()
    lexical = LexicalRetriever(cards)
    dense = DenseRetriever(cards)
    cascade = CascadeRetriever(cache, client, cards, lexical, dense)

    runs = [
        ("baseline", lexical),
        ("baseline", dense),
        ("hyde", HydeDenseRetriever(cache, client, dense)),
        ("normalization", DenseRawRetriever(cards)),
        ("fusion", FusedRetriever(lexical, dense)),
    ]
    runs += [("composite_weight", ReweightedCascade(cascade, w)) for w in args.weights]

    rows = []
    for group, r in runs:
        _, agg = evaluate(r, jobs, labels, TOP_K)
        rows.append({
            "ablation": group,
            "variant": r.name,
            "n_jobs": agg.get("n_jobs", 0),
            f"p_at_{PRECISION_K}": round(agg.get(f"p_at_{PRECISION_K}", 0), 4),
            "mrr": round(agg.get("mrr", 0), 4),
            f"ndcg_at_{NDCG_K}": round(agg.get(f"ndcg_at_{NDCG_K}", 0), 4),
        })
        print(f"  {group:18} {r.name:18} P@{PRECISION_K} "
              f"{rows[-1][f'p_at_{PRECISION_K}']:.3f}  "
              f"NDCG {rows[-1][f'ndcg_at_{NDCG_K}']:.3f}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print(f"\n-> {args.out}")
    print(f"   billed ${cache.billed_usd:.2f} ({cache.stats.hits} replayed free)")
    cache.close()


if __name__ == "__main__":
    main()
