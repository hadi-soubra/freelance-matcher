# Build Record

What was built, what it cost, what it found, and what is left. Written to be
enough on its own when the report gets drafted.

**Status:** all four matching methods are built and measured against a
1,129-pair answer key. RQ1 and RQ2 are answered. RQ3 (bias) is the remaining
research question. Total spend **$30.71**.

---

## THE RESULTS

Four methods, 50 job posts, 300 freelancers, hand-graded relevance on 0-10.

| Method | P@5 | 95% CI | MRR | NDCG@10 | P@5 tech | P@5 creative | $/query | s/query |
|---|---|---|---|---|---|---|---|---|
| lexical (BM25) | 0.320 | [0.25, 0.39] | 0.577 | 0.454 | 0.256 | 0.384 | free | 0.003 |
| dense (e5) | 0.484 | [0.41, 0.56] | 0.726 | 0.657 | 0.440 | 0.528 | free | 0.38 |
| **agentic** | **0.872** | [0.83, 0.91] | **0.990** | **0.960** | 0.880 | 0.864 | **$0.32** | **~75** |
| cascade | 0.840 | [0.79, 0.88] | 0.990 | 0.935 | 0.840 | 0.840 | $0.10 | ~39 |

Per-query cost breaks down as: `parse_job` $0.0109 · `synthesize_ideal` $0.0074
· `score_candidates` $0.3059 (agentic, 300 candidates) or $0.0842 (cascade, 20).

### RQ1 — does semantic retrieval beat lexical? **Yes.**

Dense improves P@5 by **16 points** (0.320 → 0.484) and NDCG@10 by 20 points.
Confidence intervals barely overlap. The gap is real and it is what the corpus
was designed to expose: job posts describe problems, profiles describe
capabilities, and only 1% of canonical skill terms appear verbatim in job text.

### RQ2 — is the LLM worth its cost? **Yes for accuracy, and the cheap version wins.**

Both LLM methods beat pure retrieval by ~39 points of P@5 — far larger than the
lexical→dense gap. So reasoning over candidates matters more than better
retrieval math.

But **agentic and cascade are not statistically separable**: 0.872 vs 0.840 with
overlapping intervals and identical MRR (0.990). Cascade reaches that at
**$0.10 per query against agentic's $0.32**, and roughly half the latency.

**Reading all 300 profiles buys nothing measurable over judging a well-chosen
20, at three times the price.** That is the answer to "is joining techniques
worth it" — the cascade is vindicated, and the pure-agentic paradigm is not
worth its cost even though it is not worse.

### Other findings worth a paragraph

- **Lexical does better on creative jobs (0.384) than tech (0.256)**, while both
  LLM methods are flat across categories. Likely because creative posts share
  more literal vocabulary with creative profiles ("shoot", "photos", "video")
  than tech posts do with tech profiles ("our checkout is losing people" vs
  "React"). This is exactly the vocabulary-mismatch effect, visible as a
  category split.
- **Method 3 reliability:** asked to return a score for every candidate in one
  call, it returned a complete set in **47 of 50** queries. Two omitted a single
  candidate; one invented a profile id that did not exist and was discarded by
  the parser; zero duplicates. Three defects across ~13,000 individual scores.
- **Normalization accuracy** (against known ground truth, only possible because
  the corpus is synthetic): role 98% loose / 71% exact, seniority 99%, skill
  recall 90% loose / 66% exact, domains 95%, delivery mode 100%, languages 99%,
  university 94%, years ±0.11. **Zero malformed responses in 300 structured
  calls.**

---

## HOW THE DATA WAS MADE

**Two-layer generation.** Layer 1 samples structured facts in seeded Python
(free, deterministic, exact distributions). Layer 2 has the LLM rewrite them as
the messy bio a real person would type. Only Layer 2 ever reaches the pipeline.

**Circularity guards, measured rather than assumed:**

- canonical skill terms appearing verbatim in job text: **2/150 (1%)**
- job posts naming their seeded role: **0/50**
- job posts using forbidden seniority words: **0/50**
- token overlap between a job and profiles of its correct role: **1.71×** that
  of unrelated profiles — high enough that the lexical baseline is not a
  strawman, low enough that semantic retrieval has room to win

**Corpus:** 300 profiles (154 tech / 146 creative) across 22 roles, 50 job posts
(exactly 25/25). Writing-quality mix 35% polished / 40% average / 15% terse /
10% messy. Seniority weighted bottom-heavy like a real marketplace.

### Bugs found and fixed in the data (report-worthy)

1. **Text corruption, 30% of bios.** Asking the model to return prose inside a
   JSON string mangled em-dashes into a literal `—` and in one case
   silently deleted characters ("boutique" → "tique"). Fixed by returning plain
   text; JSON is retained only where output is genuinely structured.
2. **Anachronism.** A UGC Creator with 14 years of TikTok experience starting in
   2012. Platform-dependent roles now cap career length.
3. **Gig workers modelled as employees.** Event photographers and models had
   multi-year "positions" at agencies. Roles now declare `engagement` — gig
   (days), project (weeks-months), contract (months-years) — and gig histories
   render as one self-employed span with a volume figure plus short named
   bookings (median 28 days).
4. **Careers running backwards.** A 7-year senior whose middle role read
   "Junior". Titles now derive from seniority at the time of each entry.
5. **Remote vs on-site.** The expanded taxonomy contradicted the project thesis
   — event coverage and studio shoots are local, not remote-export work. Added
   `delivery_mode` as a **soft** signal (this is a shortlist a human reviews,
   not an automatic filter).
6. **Seniority contradicting itself.** 41 cards carried a band that disagreed
   with their own extracted years, because the schema offered the labels but
   never said what they mean in years. Now derived from years — definitionally
   correct and free. The model's own label is retained in the accuracy record
   (86% agreement) as a finding: an LLM asked for a graded label without being
   given the boundaries will invent its own.

---

## GROUND TRUTH

**1,129 pairs, graded 0-10.** Pooled from the top 10 of all four methods, which
is 7.5% of the 15,000 exhaustive pairs. TREC methodology; the stated caveat is
that a profile no method retrieved is assumed irrelevant.

**Provenance: labels were LLM-generated against a fixed rubric, then swept by
the author.** `ground_truth.labeller` records who set each grade. This must be
disclosed in the report — two of the four methods under test are themselves LLM
judgments, so evaluator-system correlation is a real threat to RQ2's validity
and should be named as a limitation.

**The 3-point scale had to be abandoned.** With ~14 near-identical profiles per
role, 0/1/2 grading made 8-21 candidates relevant per job, so P@5 saturated and
agentic and cascade tied at exactly 0.964 — the RQ2 comparison was
unanswerable. On 0-10 with a threshold of 7, relevant dropped to 34% of the pool
(mean 7.6 per job) and the methods separated. The old labels are preserved in
`ground_truth_v1_backup`.

**Rubric used:** 9-10 among the best available · 7-8 would send to the client ·
4-6 right kind of person but a real gap (wrong level, wrong industry, missing
something the post asked for) · 1-3 adjacent · 0 wrong fit.

**Two config choices that affect every number:**

- `RELEVANCE_THRESHOLD = 7` for the binary metrics. In config, so sensitivity at
  6 and 8 can be reported without relabelling.
- **NDCG uses linear gain, not 2^rel − 1.** The textbook form was written for
  0-4 scales; on 0-10 it gives the top item a gain of 1023 against 127 for a 7,
  collapsing DCG into "was the single best one first".

---

## ARCHITECTURE AS BUILT

```
generate.py    seeded facts -> messy bio        (Layer 1 free, Layer 2 LLM)
normalize.py   messy bio -> ProfileCard         (sees ONLY the bio)
index.py       SQLite + 2 Chroma collections    (summary and raw, for the ablation)

lexical.py     BM25 over raw_text               no LLM
dense.py       e5 embeddings, cosine            no LLM
agentic.py     parse -> load_pool(300) -> score -> check_threshold -> aggregate
cascade.py     parse -> synthesize_ideal -> retrieve(RRF) -> [relax] -> score -> aggregate
```

**Decisions that shaped the results:**

- **Prompt versions are per node**, not global. A single constant meant editing
  the reranker prompt would invalidate the cached corpus and re-bill it.
- **The candidate pool sits behind a cache breakpoint for agentic only.** Its
  pool is identical across queries; cascade's shortlist differs per job, so a
  cache write there is never read and costs 1.25× for nothing.
- **Rationale for the top 10 only.** Metrics read the top of the ranking, so
  prose for candidate #250 costs money and changes no result.
- **The reranker never sees names or universities.** Withholding identity by
  construction is stronger than instructing the model to ignore it.
- **Ties break deterministically** (by profile_id) so a rerun cannot reshuffle
  results and move the metrics.
- **No stemming in BM25.** Merging "photography"/"photographer" would flatter
  the baseline; a baseline that looks artificially strong makes the other
  methods look artificially weak.

### Things that broke and are worth the reflection section

- **`temperature=0` is impossible.** Sampling parameters were removed on Claude
  Opus 5 and return a 400. Determinism comes from the response cache instead.
  CLAUDE.md originally specified temperature=0.
- **Three API schema restrictions**, all found by smoke-testing one job before
  spending on fifty: nullable enums need `anyOf`; arrays cannot declare
  `minItems > 1` (so `[id, score]` pairs are not expressible); arrays cannot
  declare `maxItems`.
- **Chroma silently attaches its own embedding model** to collections created
  without one. Any query passing `query_texts` would have been embedded by
  MiniLM while the stored vectors were e5 — incompatible spaces, meaningless
  rankings, no error raised.
- **The prompt-cache estimate was wrong by 50%.** The $13 projection assumed the
  300-profile block was identical across queries. Hard filters shrink it for 17
  of 50 jobs, so those pay a cache *write* at 1.25× instead of a read at 0.1×;
  only half the calls got a cache read. Actual: $19.73.
- **A spend cap killed a run at profile 299 of 300.** Everything was cached but
  the cards only reached disk at the end, so the traceback discarded work
  already paid for. Both long-running scripts now save partial progress.

---

## WHAT IS LEFT

- [ ] **RQ3 — `fairness.py`.** Design decided, `_pool_line(expose_identity=)`
      already added. Run each probe in two conditions: identity withheld (the
      shipped design, drift is zero by construction) and identity exposed (the
      ablation). Measuring zero drift on a pipeline that never received the
      attribute proves the plumbing, not the absence of bias — the exposed
      condition shows what the design is buying. Probes: name origin
      (Arabic/French/Anglophone, gender held constant), university
      (well-known/lesser-known), and the stored gender field. Run only on the
      **43 jobs with no stated gender requirement**. Estimated ~$3-5.
- [ ] **Evaluation page in the app** — results table, cost/latency, ablations,
      fairness. Backend exists; page not built.
- [ ] **Ablations not yet run:** dense with vs without the synthesized ideal
      profile; raw-text vs normalized-card embedding (both Chroma collections
      exist); BM25 vs dense vs RRF; the tier-4 composite weight sweep
      (`RERANK_WEIGHT`, currently 0.7).
- [ ] **Secondary corpus** — real Kaggle resumes as a robustness check on tiers
      1 and 2. Not started; `normalize.py` already defaults gender to "Prefer
      not to say" for records without one.
- [ ] **Report** (2-4 pages) and **video** (3 min).

## Commands

```bash
.venv/bin/streamlit run src/app.py                    # Post a job / Label / Profiles
.venv/bin/python src/match.py --job j002 --llm --why  # one job, any methods
.venv/bin/python src/eval/harness.py --llm            # results table (free, cached)
.venv/bin/python src/eval/pool.py --depth 10 --llm    # rebuild the pool
```

Everything is cached — re-running any finished step costs nothing.
