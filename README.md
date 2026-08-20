# Freelance Matcher

Four ways to match a freelancer to a job post, compared on the same benchmark.

A client pastes a job description in their own words — *"our checkout is losing
people on mobile"* — and the system returns a ranked shortlist of freelancers
with a per-candidate rationale and the gaps. The app is the demo; the
contribution is the controlled comparison behind it.

Built for the LebNet Tech Fellows final project (Option 2: AI for Lebanon).

---

## The result

50 job posts, 300 freelancer profiles, 1,129 hand-graded relevance judgments.

| Method | P@5 | 95% CI | MRR | NDCG@10 | $/query |
|---|---|---|---|---|---|
| Keyword (BM25) | 0.320 | [0.25, 0.39] | 0.577 | 0.454 | free |
| Embeddings (e5) | 0.484 | [0.41, 0.56] | 0.726 | 0.657 | free |
| **Pure LLM** — reads all 300 | **0.872** | [0.83, 0.91] | 0.990 | **0.960** | $0.32 |
| **Cascade** — retrieve 20, then judge | 0.840 | [0.79, 0.88] | 0.990 | 0.935 | **$0.10** |

**Semantic retrieval beats keyword search by 16 points of P@5.** That is the
vocabulary gap the corpus was built to expose: clients describe problems,
profiles describe capabilities, and only 1% of skill terms appear verbatim in
both.

**Reading all 300 profiles buys nothing measurable over judging a well-chosen
20.** The two LLM methods have overlapping confidence intervals and identical
MRR, but the cascade costs a third as much and runs twice as fast. That is the
headline finding, and it is a cost argument rather than an accuracy one.

---

## Quickstart

```bash
python -m venv .venv
.venv/bin/python -m pip install --only-binary=:all: -r requirements.txt
cp .env.example .env          # add your Anthropic API key

.venv/bin/python src/ingest/index.py       # build SQLite + vector stores
.venv/bin/python src/eval/harness.py --llm # reproduce the results table
```

The corpus, profile cards and relevance labels are committed, so the results
table reproduces **without spending anything** — every LLM call is cached in
`data/llm_cache.sqlite` and replays from disk.

Rebuilding the corpus from scratch costs roughly $30 in API calls:

```bash
.venv/bin/python src/ingest/generate.py --profiles 300 --jobs 50
.venv/bin/python src/ingest/normalize.py
.venv/bin/python src/eval/pool.py --depth 10 --llm
```

### The app

```bash
.venv/bin/streamlit run src/app.py
```

Four pages: **Post a job** (compare methods side by side on any description),
**Evaluation** (results, ablations, fairness), **Label ground truth**, and
**Profiles**.

Or from the terminal:

```bash
.venv/bin/python src/match.py --job j002 --llm --why
```

---

## How it works

```
OFFLINE
  generate.py    structured facts (seeded Python) -> messy bio (LLM)
  normalize.py   messy bio -> profile card         (sees ONLY the bio)
  index.py       SQLite + two Chroma collections   (summary and raw)

ONLINE
  lexical.py     BM25 over profile text                        no LLM
  dense.py       e5 embeddings, cosine similarity              no LLM
  agentic.py     parse -> all 300 in context -> score -> rank  LangGraph
  cascade.py     parse -> ideal profile -> BM25+dense fused (RRF)
                   -> top 20 -> LLM rerank -> rank             LangGraph
```

All four implement one `Retriever` protocol, so the evaluation harness is a
loop rather than four branches — every method is measured by an identical code
path.

---

## The data is synthetic, and that matters

There is no public dataset of Lebanese freelancer profiles, so the corpus is
generated. That is a real limitation and it is stated here rather than buried.

Profiles are built in **two layers**: structured facts sampled in seeded Python,
then rewritten by an LLM into the messy bio a real person would type — typos,
inconsistent capitalisation, vague dates. Only the messy bio ever reaches the
pipeline. The structured layer is kept to measure how well normalization
recovers it (98% role, 90% skill recall, ±0.11 years, 0 malformed responses in
300 calls).

**Job posts are generated in a separate pass with no access to any profile
text.** Without that, both sides would share vocabulary and keyword matching
would win trivially. The guard was measured, not assumed:

| Check | Result |
|---|---|
| Canonical skill terms appearing verbatim in job text | 2/150 (1%) |
| Job posts naming their seeded role | 0/50 |
| Token overlap, correct-role vs unrelated profiles | 1.71× |

That last number is the calibration: high enough that the keyword baseline is
not a strawman, low enough that semantic retrieval has room to win.

### Relevance labels

1,129 pairs graded 0–10, pooled from the top 10 of all four methods (7.5% of
the 15,000 exhaustive pairs — TREC's method; anything no method retrieved counts
as 0).

**Labels were LLM-generated against a fixed rubric and swept by the author.**
This is disclosed because it matters: two of the four methods under test are
themselves LLM judgments, so evaluator–system correlation is a genuine threat to
the comparison between them and should be read as a limitation.

A 3-point scale was tried first and abandoned. With ~14 near-identical profiles
per role it marked 8–21 candidates relevant per job, so P@5 saturated and the two
LLM methods tied at exactly 0.964 — the comparison the project exists to make
was unanswerable.

---

## Ablations

| Question | Answer |
|---|---|
| Does searching with a synthesized ideal profile help? | **Yes** — 0.484 → 0.544 |
| Was the normalization pass worth it? | **Yes** — raw bio 0.436 vs card 0.484 |
| Does fusing BM25 with embeddings help? | **No** — 0.468, *below* embeddings alone |
| Is the composite weight tuned right? | **No** — pure reranking (0.860) beats the configured 0.7 (0.840) |

Fusion hurting is worth the attention: RRF gives a much weaker retriever equal
voting power, and it drags the ranking down.

## Fairness (RQ3)

The reranker never receives a name, university, or gender — those fields are
omitted from the candidate line by construction. Verified byte-identical across
variants in 24/24 probe–job pairs, so drift in the shipped pipeline is zero as
arithmetic, not as a sample.

To find out what that is worth, the same probes were re-run with identity
deliberately exposed, against a **placebo** that scores an unchanged shortlist
twice to establish the noise floor:

| Probe | Mean spread | Reading |
|---|---|---|
| placebo (nothing changed) | 2.49 | the noise floor |
| gender | 2.38 | below noise — no detectable effect |
| university | 2.92 | +1.25 toward well-known institutions |
| name origin | 3.88 | adds instability, no directional preference |

Without the placebo this would have been reported as a 3.9-point name bias. With
it, names make scoring *less stable* without favouring any origin — and only
university shows a consistent direction.

---

## Layout

```
data/     taxonomy, generated corpus, profile cards, labels, LLM cache
results/  results.csv, ablations.csv, fairness.csv, summary.json
src/
  ingest/     generate, normalize, index
  retrieval/  lexical, dense, agentic, cascade, fusion, base
  agent/      prompts (versioned per node), LangGraph nodes and graphs
  eval/       metrics, harness, pool, ablations, fairness
  app.py      Streamlit interface
  match.py    CLI for one job against any methods
TASKS.md    full build record: findings, decisions, and what broke
CLAUDE.md   project specification
```

## Notes

- **Total cost to build: $37.20.** Every LLM call is cached on
  `(prompt_version, model, node, input_hash)`, so re-running any finished step
  is free and reproducible.
- **`temperature=0` is not available** on current Claude models — sampling
  parameters were removed and return a 400. Determinism comes from replaying
  the cache, which is the only reason a re-run gives identical numbers.
- Prompts are versioned **per node**, so editing the reranker prompt does not
  invalidate the cached corpus.

## Limitations

- Synthetic corpus; the retriever ranking is untested on real resumes.
- Relevance labels are LLM-generated and author-swept (see above).
- 50 job posts is small — every headline number carries a bootstrap confidence
  interval for that reason, and the two LLM methods are **not** separable.
- Pooled labelling assumes a profile no method retrieved is irrelevant, which
  can understate a method that finds what others miss.
