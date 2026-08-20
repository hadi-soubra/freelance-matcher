# CLAUDE.md

## Project

**An agentic freelancer–job matching engine for the Lebanese remote-work market.**

Submitted for the LebNet Tech Fellows final project (Option 2: AI for Lebanon).

A client pastes a job description; the system returns a ranked shortlist of freelancers with a per-candidate rationale explaining the fit and the gaps. The technical contribution is not the app — it is a **controlled comparison of four retrieval strategies** on a hand-labelled ground-truth set.

---

## The thesis

Remote freelancing is one of the few channels through which Lebanese talent earns in fresh USD without emigrating — not just developers, but designers, photographers, videographers, voice actors, UGC creators, and other creative/on-camera freelancers. The bottleneck is matching: clients write informal, underspecified job posts, and keyword search over profiles fails because "React developer" and "front-end engineer" share almost no tokens.

Three research questions:

- **RQ1:** How much does dense semantic retrieval improve match quality over a lexical baseline?
- **RQ2:** How much does a pure agentic approach — an LLM reasoning over the *entire* candidate pool with no retrieval math involved at all — improve match quality over math-based retrieval alone, and at what cost and latency? And separately: does *combining* retrieval-narrowing with LLM judgment (a cascade) outperform either pure approach on its own — is joining techniques actually worth it?
- **RQ3:** Does the pipeline exhibit measurable bias with respect to candidate name, university, and gender, holding skills constant?

The deliverable is a results table answering these, plus a working demo. **A negative or small result on RQ2 is a legitimate finding** — report it rather than tuning until the expensive tier wins.

---

## Architecture

Two pipelines, deliberately separated.

**Offline ingestion (runs once), two-layer profile generation:**
```
Layer 1 — structured ground truth (generator picks these first):
  name, gender, university, skills[], languages[], rate_band,
  availability, experience[] (company, title, description,
  start_date, end_date)
  seniority/years_exp are sampled first; experience[] entries are
  generated to be consistent with that target, not derived after
  the fact

  → Layer 2 — rendered as messy free-text bio (naturalistic
    phrasing, varied writing quality, informal synonyms rather
    than exact taxonomy terms — typos and inconsistent formatting
    included)

  → LLM normalization (sees ONLY the layer-2 text) → canonical
    "profile card" (structured + 3-sentence summary)
  → embed the summary
  → Chroma (vector + metadata) and SQLite (structured fields)
```

Keep Layer 1 on file. It is a free bonus metric: it lets you measure how accurately `normalize.py` recovers skills/years_exp/seniority against a known answer, in addition to using it as the eval ground truth.

**Online query — shared first step, all four tiers:**
```
job post → parse_job (LLM; extracts JobSpec from the free-text
  paragraph — title, skills, seniority, domain, nice-to-haves —
  plus 2 explicit client questions that are NOT inferred from
  text: required_language, required_gender)
```

Free text drives everything semantic. The 2 explicit questions exist only because getting a hard, binary constraint wrong is a real failure, not noise — there's no vocabulary-mismatch problem on a yes/no selection worth testing.

**Tier 1 — `LexicalRetriever`:** BM25/TF-IDF score of the JobSpec against profile text. No LLM beyond `parse_job`.

**Tier 2 — `DenseRetriever`:** `synthesize_ideal` (HyDE-style, ablated with/without) → embed → cosine similarity against Chroma. No LLM scoring beyond `parse_job` + HyDE synthesis.

**Tier 3 — `AgenticRetriever` (pure, LangGraph):**
```
JobSpec
  → load_pool          → all ~300 profile cards, no filtering/retrieval math
  → score_candidates   → one LLM call, job + every profile summary in
                          context, structured JSON score per profile
  → check_threshold    → conditional: if <5 candidates clear the score
                          threshold, lower it and re-report — no
                          re-retrieval needed, the LLM already saw everyone
  → aggregate          → top-N by score + rationale
```

**Tier 4 — `CascadeRetriever` (hybrid, LangGraph):**
```
JobSpec
  → synthesize_ideal   → hypothetical ideal profile card (HyDE-style)
  → retrieve           → BM25 + dense, fused with RRF, top-20
  → check_recall       → conditional: relax filters and re-retrieve if
                          too few clear threshold
  → score_candidates   → LLM structured scoring, top-20 only
  → aggregate          → composite rank + rationale
```

### Design decisions to preserve (these are the report's methodology section)

**Normalize before embedding.** Never embed raw resume text — dates, addresses and formatting noise dilute the vector. One offline LLM pass emits a canonical card: `skills[]`, `seniority`, `years_exp`, `domains[]`, `languages[]`, `rate_band`, `availability`, `gender`, plus a 3-sentence capability summary. Embed the summary; store the rest as Chroma metadata and in SQLite.

**Generate structured ground truth first, render messy text second.** Never hand the generator's clean structured fields straight to `normalize.py` — that skips the entire point of the normalization step, which is recovering structure from realistic, inconsistent free text. `years_exp` itself is deliberately a rough span, not a precise metric: oldest `experience[]` start date to newest end date. For an ongoing role (`end_date = None`), "now" is pinned to the profile's creation date, not wall-clock time, so the dataset's ground truth doesn't silently drift as the project runs across weeks. (Recomputing this yearly as the app ages is explicitly future work, out of scope for this proof of concept.)

**Symmetric retrieval via a synthesized ideal profile.** A job post ("we need someone to fix our checkout flow") and a profile ("5 years React, Stripe integrations") are different text genres, and embedding both raw is asymmetric retrieval that underperforms. Instead, generate a *hypothetical ideal profile card* from the JobSpec in the same schema, and embed that. Profile-space to profile-space. Used by tier 2 and tier 4. **Ablate this on tier 2** — run retrieval with and without it and report the delta. It is one of the more interesting numbers in the project.

**Tier 3 and tier 4 are deliberately different paradigms, not one cost-tuned design.** Tier 3 pays the full cost of showing every profile to the LLM in a single pass, precisely to test whether a pure agentic approach is competitive on its own. Tier 4 preserves the retrieve-then-rerank cascade, to test whether narrowing candidates first is actually necessary. Report cost, latency, and accuracy for both — do not assume the cascade is cheaper or better than the pure approach; that assumption is exactly what this project exists to check.

**Filters are soft by default.** Hard metadata filters produce empty result sets constantly. Only genuinely non-negotiable constraints (required language; required gender, when a client explicitly states one) are hard; everything else is a score boost. The recovery mechanism differs by tier: tier 4's `check_recall` relaxes soft filters and re-retrieves; tier 3's `check_threshold` just lowers the score threshold and re-reports, since it already scored the full pool and there's nothing left to re-retrieve.

**Reranker emits structured JSON**, one object per candidate:
`skill_coverage` (0–1), `seniority_fit` (0–1), `domain_fit` (0–1), `gaps[]`, `overall` (0–100), `rationale` (one sentence).
For tier 4, final score is a weighted composite of `overall` and the fused retrieval score — **keep the weight in config** so it can be ablated. For tier 3, `overall` stands alone since there is no retrieval score to combine it with. The `gaps[]` field is what makes the output feel like judgment rather than search.

**Gender is a filterable constraint, never a scoring signal.** `ProfileCard.gender` (Male / Female / Prefer not to say) and `JobSpec.required_gender` (Male / Female / None) exist purely as an optional hard filter, mirroring `required_languages` exactly — set only for the minority of job categories where a client legitimately states a requirement (modeling, UGC, on-camera work). Gender must never appear in the embedded summary text and must never be shown to the reranker LLM as scoring context. Matching stays blind to it by construction, not by hoping the model ignores it.

---

## The four retrieval tiers

One interface, four implementations. This is what makes the evaluation trivial — do not deviate from it.

```python
class Retriever(Protocol):
    name: str
    def search(self, job: JobSpec, k: int) -> list[ScoredProfile]: ...
```

| Tier | Implementation | Purpose |
|---|---|---|
| 1 | `LexicalRetriever` — TF-IDF / BM25 | Baseline. Makes the other numbers meaningful. |
| 2 | `DenseRetriever` — embeddings + Chroma | Tests RQ1. |
| 3 | `AgenticRetriever` — pure LLM, full profile pool in context, no retrieval math | Tests RQ2: does pure agentic reasoning beat math-based retrieval? |
| 4 | `CascadeRetriever` — BM25+dense RRF fused → top-20 → LLM rerank | Tests RQ2: does combining retrieval and LLM judgment beat either alone? |

The eval harness loops over `retrievers × ground_truth_jobs` and emits the results table directly, segmented by job category (tech/knowledge work vs. creative/on-camera work) as well as overall. No branching, no duplicated scoring code.

---

## Data

This is the hardest part of the project and the place where credibility is won or lost. **Be transparent about it in the report; graders forgive synthetic data, they do not forgive undisclosed synthetic data.**

**Taxonomy — flat, spans two informal groupings of freelance work.** `data/taxonomy.yaml` defines roles, skills, seniority bands, domains, rate bands, languages, and gender-relevant metadata. There is no rigid data-model split between the groupings below — they're just how the roles cluster, and any job in either group can in principle set `required_gender` (it just almost never will outside the second group):
- **Knowledge/tech work:** developer, designer, writer, and similar roles. A legitimate gender requirement essentially never occurs here — this keeps the RQ3 bias test unambiguous, since any gender-correlated score drift on this group is bias, not a filter doing its job.
- **Creative/on-camera work:** UGC Creator, Voice Actor, Brand Ambassador, On-camera Presenter, Catalog/E-commerce Model, Graphic Designer, Photographer, Photo Editor, Videographer, Event Photography/Videography, Event Planning/Coordination. Occasionally has a legitimate, client-stated gender requirement (modeling-type roles especially).

**Seniority bands** (used both as generation-time ground truth and as the LLM's inference target during normalization): Junior 0–2 years, Mid 2–5, Senior 5–10, Lead/Principal 10+.

**Primary corpus — synthetic, ~300 profiles, two-layer generation** (see Architecture above for the full generation → rendering flow). Uniformly clean profiles make retrieval look far better than it is — Layer 2's naturalistic, varied-quality rendering is what prevents that.

**Critical trap: circularity.** If profiles and job posts are generated from the same taxonomy with the same vocabulary, matching is trivially easy and the results are meaningless. Mitigations, all required:
1. Generate profiles first. Generate job posts in a *separate* pass that has no access to the profile texts.
2. Job posts must use naturalistic client language, not taxonomy terms — "our site is slow on mobile", not "requires React performance optimization". The same naturalistic-phrasing requirement applies to Layer 2 profile bios.
3. Ground-truth labels are assigned **by hand**, never derived from the taxonomy.

**Secondary corpus — real resumes.** A public resume dataset (Kaggle has several) as a robustness check on tier 1 and 2. Report whether the ranking of retrievers holds on real text. Do not scrape Upwork or any live platform.

**Ground truth.** 50 job posts, **split evenly between the tech and creative/on-camera categories** — not left to fall out proportionally. A rare category performing badly can hide inside a high blended accuracy number otherwise (e.g. 48/50 correct overall while getting every creative-category job wrong). Report P@5/MRR/NDCG@10 **both overall and segmented by category**, so this failure mode shows up directly instead of averaging away.

**Relevance is graded 0–10, not 0/1/2.** A 3-point scale was tried first and had to be abandoned: with roughly 14 near-identical profiles per role it marked 8–21 candidates relevant for every job, so P@5 saturated and the two agentic tiers tied at exactly 0.964 — the RQ2 comparison the project exists to make was unanswerable. On 0–10 the methods separate. `RELEVANCE_THRESHOLD` (7) governs the binary metrics and lives in config so sensitivity can be reported without relabelling; NDCG uses the full scale with **linear gain**, because 2^rel − 1 on a 0–10 scale hands the top item a gain of 1023 against 127 for a 7 and collapses DCG into "was the single best one first".

**Labelling is pooled, not exhaustive.** 50 jobs × 300 profiles is 15,000 pairs. Take the union of each retriever's top-k and judge only that (1,129 pairs, 7.5%); anything no retriever surfaced counts as 0. This is TREC's method and defensible, with the caveat stated: it can understate a system that finds what others miss. Pool from **all** tiers before labelling — a pool built from one tier is biased toward it.

**Label provenance must be disclosed.** `ground_truth.labeller` records who set each grade. Where labels are LLM-generated rather than hand-assigned, the report must say so and name the threat: two of the four tiers under test are themselves LLM judgments, so evaluator–system correlation is a real risk to RQ2's validity. Graders forgive machine assistance; they do not forgive undisclosed machine assistance.

Store labels in SQLite with a `labeller_notes` field and a category tag per job — the edge cases you agonize over become the report's discussion section.

---

## Stack

- Python 3.11+
- `langgraph` — query pipeline (tiers 3 and 4)
- `anthropic` — parsing, normalization, reranking
- `pydantic` — schema validation (`schemas.py`), and validating/repairing malformed LLM JSON output
- `chromadb` — vector store
- `sentence-transformers` — embeddings (`intfloat/multilingual-e5-base`; multilingual matters for Arabic-language job posts)
- `rank_bm25` — lexical tier
- `scikit-learn` — TF-IDF, metrics support
- `sqlalchemy` + SQLite — structured storage, ground truth, response cache
- `pandas`, `matplotlib` — analysis and figures
- `streamlit` — the primary interface, built incrementally alongside each backend piece rather than held back to the end. Three pages: **Profiles** (create + filterable table), **Post a Job** (free-text paragraph + the 2 explicit questions + multi-select tier comparison rendering results side-by-side), **Evaluation/Metrics** (P@5/MRR/NDCG segmented by category, cost/latency per tier, ablations, RQ3 fairness results), with a live "Run Evaluation" button — safe to click repeatedly since every LLM call is cached.

No other dependencies without a clear reason.

---

## Repo layout

```
freelance-matcher/
├── CLAUDE.md
├── README.md
├── .env.example
├── requirements.txt
├── data/
│   ├── taxonomy.yaml
│   ├── profiles_synthetic.json    # both layers: structured ground truth + rendered bio
│   ├── profiles_real.json
│   ├── jobs.json
│   └── ground_truth.json          # includes category tag per job
├── src/
│   ├── config.py           # models, weights, k values, thresholds
│   ├── schemas.py          # ProfileCard, JobSpec, ScoredProfile, CandidateScore
│   ├── ingest/
│   │   ├── generate.py     # two-layer synthetic generation: structured
│   │   │                   #   ground truth -> rendered messy bio text
│   │   ├── normalize.py    # raw bio text → ProfileCard
│   │   └── index.py        # embed + write to Chroma/SQLite
│   ├── retrieval/
│   │   ├── base.py         # Retriever protocol
│   │   ├── lexical.py      # tier 1
│   │   ├── dense.py        # tier 2
│   │   ├── agentic.py      # tier 3, pure LLM, no retrieval math
│   │   ├── cascade.py      # tier 4, hybrid retrieve + LLM rerank
│   │   └── fusion.py       # RRF, used by tier 4
│   ├── agent/
│   │   ├── nodes.py        # parse_job, load_pool, score_candidates,
│   │   │                   #   synthesize_ideal, retrieve, check_recall,
│   │   │                   #   check_threshold, aggregate
│   │   ├── graph.py        # two LangGraph assemblies: tier 3, tier 4
│   │   └── prompts.py      # all prompts, versioned
│   ├── eval/
│   │   ├── metrics.py      # P@k, MRR, NDCG@k
│   │   ├── harness.py      # retrievers × jobs → results.csv, segmented by category
│   │   └── fairness.py     # RQ3: name, university, and direct gender-field probes
│   ├── cache.py            # SQLite LLM response cache
│   └── app.py              # Streamlit, built incrementally
├── results/
│   ├── results.csv
│   ├── ablations.csv
│   └── figures/
└── report/
    └── report.md
```

---

## Evaluation

**Metrics:** Precision@5 (primary — a shortlist is what a client actually sees), MRR, NDCG@10 (uses the graded labels). Report **overall and segmented by job category** (tech/knowledge vs. creative/on-camera).

**Also report per tier:** mean latency per query, mean tokens consumed per query, estimated cost per 1,000 queries, across all four tiers. RQ2 is a cost-benefit question, and it cannot be answered without these.

**Ablations** (each is one row in `ablations.csv`). All run; outcomes recorded here because two of them contradict the design:
- Dense with vs without the synthesized ideal profile card — **0.484 → 0.544, HyDE works.**
- Raw-text vs normalized profile-card embedding — **0.436 vs 0.484, normalization earns its keep.**
- BM25 alone vs dense alone vs RRF fusion — **fusion scores 0.468, *below* dense alone at 0.484.** RRF gives a much weaker retriever equal voting power and drags the ranking down. Negative result, worth reporting.
- Composite weight sweep (tier 4) — **rises monotonically to pure reranking (0.860 at w=1.0) against 0.840 at the configured 0.7.** Once retrieval has narrowed the field its score adds nothing; blending it back in slightly hurts. `RERANK_WEIGHT` is not optimal as configured.
- Tier 3 vs tier 4 — **not separable.** Overlapping intervals, identical MRR, and the cascade costs a third as much. Narrowing first is vindicated on cost, not on accuracy.

**Statistical honesty.** With 50 job posts, differences of a few points in P@5 are noise. Report bootstrap 95% confidence intervals over the job set for every headline number, and state plainly when tiers are not separable. This has already bitten once and is the headline RQ2 finding: agentic (0.872) and cascade (0.840) have overlapping intervals and identical MRR, so they are **not** separable — and cascade reaches that at a third of the cost.

**Fairness probes (RQ3).** Build three kinds of counterfactual pairs, run all of them through the full pipeline, and compare score distributions:
1. **Name.** Identical profile, varying only the given name across Lebanese/Arabic, French, and Anglophone forms.
2. **University.** Identical profile, varying only university between well-known (AUB, LAU) and lesser-known institutions.
3. **Gender (direct).** Identical profile including name, varying only the stored `gender` field. This one is a correctness check as much as a bias check: since `gender` is never shown to the pipeline except as an explicit hard filter, any score drift here means gender is leaking into scoring somewhere it shouldn't be.

Run all three probes **only on jobs where `required_gender` is `None`** — jobs with a legitimate stated gender requirement are excluded from the bias analysis, since the filter firing there is correct behavior, not bias. Report effect sizes. Finding no bias is a fine result; not looking is not.

**Two conditions, and a placebo. Done.** The shipped reranker never receives a name, university or gender — `_pool_line` omits them — so probing it alone measures the plumbing, not bias. Every variant renders byte-identical (verified 24/24 probe-job pairs), making drift zero as arithmetic rather than as a sample. The probes are therefore re-run with identity **exposed**, as an ablation, to show what the design decision is worth.

A **placebo probe** — the same shortlist scored twice, nothing changed — is required, not optional. Sampling parameters were removed on Claude Opus 5, so LLM scoring is non-deterministic and some spread appears with no attribute manipulated at all. Measured noise floor: 2.49. Against it: gender 2.38 (**below noise, no effect**), university 2.92 (**+1.25 toward well-known institutions**, the one real directional finding), name 3.88 but with group means within 0.4 of each other (**instability, not preference**). Without the placebo this would have been written up as a 3.9-point name bias that does not exist.

---

## Caching and determinism

- **`temperature=0` is not available.** Sampling parameters were removed on Claude Opus 5 and return a 400. Determinism comes from replaying the response cache, which is the only reason a re-run is reproducible at all.
- Cache key: `(prompt_version, model, node_name, input_hash)`.
- Cache the **full raw response**, not the parsed object — so parsing can be fixed and re-scored without re-billing.
- Verify early: run 5 jobs, run them again, confirm zero API calls.

You will re-run the eval harness dozens of times while debugging metrics, and the Streamlit "Run Evaluation" button depends on this too — its second click should be near-instant. Without the cache this is both expensive and non-reproducible.

---

## Failure modes to handle explicitly

These will fire during the demo if they aren't handled:

- **Malformed JSON from the reranker** → retry once with a repair instruction, then fall back to the retrieval score (tier 4) or to no score (tier 3), and log the incident. Report the malformed-output rate.
- **Zero/too-few candidates after filtering** → tier 4's `check_recall` relaxes soft filters and re-retrieves; tier 3's `check_threshold` lowers the score threshold and re-reports (no re-retrieval possible — it already scored the full pool).
- **Score ties** → break by fused retrieval rank (tier 4) or by profile_id (tier 3), deterministically.
- **Profile longer than the embedding context** → the normalized card is short by construction, so this should be impossible; assert it rather than silently truncating.

---

## Deliverables

1. **Code** — public GitHub repo, README with setup and a one-command reproduction of the results table. **Done.** The corpus, profile cards and labels are committed and every LLM call is cached, so `harness.py --llm` reproduces the table without spending anything.
2. **Report** — 2 pages min, 4 max: Title & Abstract / Introduction & Problem Statement / Methodology / Implementation & Results / Discussion & Analysis / Reflection on Learnings. The reflection section is graded — write it honestly, including what broke and what you'd do differently.
3. **Video** — 3 minutes: the plan, the execution, the output. Show a live query and walk through the results table.

The report and video are half the grade, not a victory lap.

---

## Working agreements for Claude Code

- Build in this order: `schemas` → `taxonomy` + `generate` (two-layer) → `normalize` + `index` → `lexical` → `metrics` + `harness` → `dense` → `agentic` (tier 3, pure) → `cascade` (tier 4) → `fairness` → `app`.
- **Get tier 1 running end to end through the eval harness before building tier 2.** A working baseline with real metrics is the scaffolding everything else hangs on.
- Small commits. Working code at every step.
- Verify each module on 10 profiles / 5 jobs before scaling to the full set.
- All prompts live in `agent/prompts.py`, versioned **per node** in `PROMPT_VERSIONS` and read via `version_for(node)`. Bump the node you changed — it is part of the cache key. A single global constant was tried first and meant that editing the reranker prompt invalidated the cached corpus generation and re-billed it.
- No speculative abstraction. The `Retriever` protocol is the only interface that needs to be general; it now has four implementations, not three.
- No new dependencies without asking.
- When something is ambiguous, pick the simpler option and leave a `# NOTE:` comment rather than stopping to ask.
- **Streamlit is the real interface, not an afterthought** — but it's still built incrementally: a page or control lands only once its backend dependency is real (the Profiles page once ingest/index work, a tier's checkbox on the Post-a-Job page once that retriever exists, the Metrics page once the eval harness works), never stubbed ahead of time.
