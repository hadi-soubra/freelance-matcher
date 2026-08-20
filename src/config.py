"""Central configuration: models, paths, dataset parameters, weights, thresholds.

Everything tunable lives here so ablations can sweep a value without touching
pipeline code.
"""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

# --------------------------------------------------------------------- paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RESULTS_DIR = PROJECT_ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

TAXONOMY_PATH = DATA_DIR / "taxonomy.yaml"
PROFILES_SYNTHETIC_PATH = DATA_DIR / "profiles_synthetic.json"
PROFILES_REAL_PATH = DATA_DIR / "profiles_real.json"
JOBS_PATH = DATA_DIR / "jobs.json"
GROUND_TRUTH_PATH = DATA_DIR / "ground_truth.json"

DB_PATH = DATA_DIR / "matcher.sqlite"
CACHE_DB_PATH = DATA_DIR / "llm_cache.sqlite"
CHROMA_DIR = DATA_DIR / "chroma"


def _load_dotenv(path: Path = PROJECT_ROOT / ".env") -> None:
    """Minimal .env loader -- avoids taking python-dotenv as a dependency.

    Existing environment variables always win, so an exported key overrides
    whatever is on disk.
    """
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


_load_dotenv()

# -------------------------------------------------------------------- models
# NOTE: sampling parameters (temperature/top_p/top_k) were removed on Opus 5 and
# return a 400 -- determinism comes from the response cache in cache.py, not
# from temperature=0.
MODEL = "claude-opus-5"
MAX_TOKENS = 16000
EFFORT = "high"  # low | medium | high | xhigh | max

# USD per 1M tokens, for the cost column in the results table.
PRICE_INPUT_PER_MTOK = 5.00
PRICE_OUTPUT_PER_MTOK = 25.00
PRICE_CACHE_WRITE_MULTIPLIER = 1.25
PRICE_CACHE_READ_MULTIPLIER = 0.10

# ------------------------------------------------------------------- dataset
N_PROFILES = 300
N_JOBS = 50
RANDOM_SEED = 20260819

# "Present" is pinned so an ongoing role's years_exp doesn't drift as the
# project runs across weeks. See CLAUDE.md -- recomputing this as the app ages
# is explicitly future work.
DATASET_ANCHOR_DATE = date(2026, 8, 19)

# Verify each module on a small slice before scaling to the full set.
SMOKE_TEST_PROFILES = 10
SMOKE_TEST_JOBS = 5

# ----------------------------------------------------------------- retrieval
TOP_K = 10  # candidates surfaced to the client
CASCADE_SHORTLIST_K = 20  # tier 4: how many survive retrieval into the reranker
RRF_K = 60  # reciprocal rank fusion constant

# Tier 3 scores the full pool, but only writes a rationale/gaps for the top N.
# The metrics only read numeric scores from the top of the ranking, so this is
# a pure cost saving with no effect on P@5 / MRR / NDCG@10.
RATIONALE_TOP_N = 10

# Tier 4 composite: weight on the LLM's `overall` vs the fused retrieval score.
# Ablated by the harness -- see ablations.csv.
RERANK_WEIGHT = 0.7
RETRIEVAL_WEIGHT = 1.0 - RERANK_WEIGHT

# Recall fallbacks: if fewer than this many candidates clear the threshold,
# tier 4 relaxes soft filters and re-retrieves; tier 3 lowers the threshold.
MIN_CANDIDATES = 5
SCORE_THRESHOLD = 40.0
RELAXED_SCORE_THRESHOLD = 20.0

# ---------------------------------------------------------------- embeddings
EMBEDDING_MODEL = "intfloat/multilingual-e5-base"
EMBEDDING_MAX_TOKENS = 512  # asserted against, never silently truncated

# ---------------------------------------------------------------- evaluation
# Relevance is graded 0-10 rather than 0-2. With ~14 near-identical profiles
# per role, a 3-point scale put 8-21 candidates at "relevant" for every job,
# so P@5 saturated and the two agentic methods tied at the ceiling -- the exact
# comparison RQ2 exists to make. A fine scale lets NDCG reward ranking the best
# candidates first, not merely returning capable ones.
MAX_RELEVANCE = 10

# Cutoff for the binary metrics (P@k, MRR, recall). NDCG uses the full scale.
# Kept in config so sensitivity at 6 and 8 can be reported without relabelling.
RELEVANCE_THRESHOLD = 7

# Linear gain, not the usual 2^rel - 1. On a 0-10 scale the exponential form
# gives the top item a gain of 1023 against 127 for a 7, so DCG becomes almost
# entirely "was the single best one first" and the rest of the ranking stops
# mattering.
NDCG_GAIN = "linear"

NDCG_K = 10
PRECISION_K = 5
BOOTSTRAP_ITERATIONS = 1000
BOOTSTRAP_CONFIDENCE = 0.95

# --------------------------------------------------------------------- auth
ANTHROPIC_API_KEY = os.environ.get("ANTHROPIC_API_KEY")
