# Build Checklist

What each piece does, in plain English, and what's actually finished. Later
steps depend on earlier ones working, so we don't skip ahead.

**Status:** steps 0–2 done (code); full corpus generation is the next thing to run.

---

## 0. Project scaffolding — ✅ done

- [x] `requirements.txt` — the libraries the project needs
- [x] `.gitignore` — keeps secrets (`.env`) and rebuildable files out of git
- [x] `.env.example` — template for the API key
- [x] `src/config.py` — every tunable number in one place: which AI model, how
      many profiles, scoring weights, thresholds, price per token
- [x] `src/cache.py` — remembers every AI response so re-running costs nothing

**Why the cache matters more than it sounds:** the evaluation gets re-run dozens
of times while debugging. Without it that's both expensive and non-reproducible.
It also replaced something CLAUDE.md originally asked for — `temperature=0` — which
turns out to be *impossible* on current models (the setting was removed and now
returns an error). Determinism comes from replaying cached responses instead.

---

## 1. `schemas.py` — the shapes of our data — ✅ done

Defines what a "Profile", a "Job", and a "Score" look like as data. Everything
else agrees on these shapes to talk to each other.

- [x] `GeneratedProfile` — the true facts about a fake freelancer
- [x] `ProfileCard` — the cleaned-up version the matcher actually uses
- [x] `JobSpec` — a job post broken into structured fields
- [x] `ScoredProfile`, `CandidateScore`, `RankedCandidate` — matching results
- [x] Audited before spending money on generation, which caught 6 defects:
  - [x] `JobSpec` had no `job_id` → results couldn't be traced back to a job
  - [x] `JobSpec` had no `category` → couldn't report tech vs creative separately
  - [x] `CandidateScore` demanded a written rationale for every candidate,
        contradicting the decision to write prose only for the top 10
  - [x] `ProfileCard` was missing `role` — the single most useful matching field
  - [x] `ProfileCard` was missing `raw_text`, needed for keyword search
  - [x] Nothing recorded whether work is remote or on-site (see step 2)

---

## 2. `taxonomy.yaml` + `generate.py` — build the fake world — ✅ code done

`taxonomy.yaml` is the master list of everything that can exist: roles, skills,
seniority levels, domains, rate bands, languages, name pools, universities.
`generate.py` uses it to invent the fake freelancers and job posts.

- [x] **22 roles**, evenly split 11 tech / 11 creative
- [x] Seniority bands (Junior 0–2y, Mid 2–5y, Senior 5–10y, Lead 10y+), weighted
      so the population is bottom-heavy like a real marketplace
- [x] Name pools by origin (Arabic / French / Anglophone) and universities split
      by how well-known they are — both feed the bias testing in step 10
- [x] **Two-layer generation.** Layer 1 samples the true facts in plain Python
      with a fixed seed (free, and identical every run). Layer 2 has the AI
      rewrite those facts as the messy bio a real person would type.
- [x] Writing-quality mix so profiles aren't uniformly clean: 35% polished,
      40% average, 15% terse, 10% messy (typos, lowercase, dropped apostrophes)
- [x] **Job posts generated in a completely separate pass** that never sees any
      profile text — this is what stops keyword matching from winning trivially
- [x] Job posts describe problems, not technology ("break our game before players
      do" rather than "Selenium and test planning")
- [x] Automatic audit after generation: flags gender leaks, corrupted characters,
      AI preamble, and suspiciously short/long bios

**Problems found and fixed along the way:**

- [x] **Corrupted text (30% of bios).** Asking the AI to return prose wrapped in
      JSON mangled em-dashes and in one case silently deleted characters
      ("boutique" became "tique"). Fixed by returning plain text instead.
- [x] **Anachronisms.** A "UGC Creator" with 14 years of TikTok experience
      starting in 2012 — TikTok didn't exist. Platform-dependent roles now cap
      their maximum career length.
- [x] **Gig workers modelled as employees.** Event photographers and models were
      given multi-year "positions" at agencies. Real work in these categories is
      discrete bookings. Roles now declare how they're worked — `gig` (bookings
      of days), `project` (weeks to months), `contract` (months to years) — and
      gig histories render the way freelancers actually write them: one
      self-employed span stating volume ("~160 events covered") plus a few short
      named clients.
- [x] **Careers running backwards.** A 7-year senior whose middle job was titled
      "Junior". Titles now follow seniority at the time of each entry.
- [x] **Remote vs on-site.** The expanded taxonomy quietly contradicted the
      project's thesis — event coverage and studio shoots are *local* work, not
      remote export work. Added `delivery_mode` (remote / on-site / hybrid) as a
      **soft** signal, not a hard filter, since this produces a shortlist a human
      reviews rather than an automatic decision.

- [ ] **Run the full corpus: `python src/ingest/generate.py --profiles 300 --jobs 50`**
      (~$4.09, ~34 min — estimated from measured smoke-test usage)

---

## 3. `normalize.py` + `index.py` — clean up and store the profiles — ⬜ not started

- [ ] `normalize.py` — the AI reads each messy bio and pulls out a clean profile
      card: role, skills, seniority, years of experience, languages, remote or
      on-site, plus a 3-sentence summary. It only ever sees the messy text, never
      the true facts — which is the whole point.
- [ ] Bonus check for free: compare what the AI extracted against the true facts
      from step 2 to measure how accurate the clean-up actually is
- [ ] `index.py` — store the results: structured fields into a normal database
      (SQLite), and the summary converted into a vector (a list of numbers
      capturing its meaning) into a vector database (Chroma)
- [ ] Verify on 10 profiles before running all 300

---

## 4. `lexical.py` — Tier 1, the simplest matcher — ⬜ not started

- [ ] Plain keyword overlap between the job post and the profile text
- [ ] Deliberately the dumbest approach in the project — it's the baseline
      everything else has to beat, which is what makes the other numbers mean
      anything

---

## 5. `metrics.py` + `harness.py` — the grading system — ⬜ not started

- [ ] `metrics.py` — Precision@5 (of the top 5 recommended, how many were good),
      MRR (how high the first good one ranked), NDCG@10 (rewards putting the
      *best* people highest, not just good ones)
- [ ] `harness.py` — runs every matching technique against every labelled job and
      produces one results table
- [ ] Report results **separately for tech and creative jobs**, not just an
      overall average — otherwise "great at tech, useless at photography" hides
      inside a single good-looking number
- [ ] Also record time taken and money spent per technique — RQ2 is a
      cost-benefit question and can't be answered without them
- [ ] Bootstrap confidence intervals: with only ~50 jobs, small differences are
      noise, and the report has to say so honestly

---

## 6. Label the ground truth (by hand — the highest-value hours in the project) — ⬜ not started

Sit down and personally grade each job post against the profiles: `2` = strong
match, `1` = partial, `0` = no match. This is the answer key everything else is
measured against.

- [ ] Even split between tech and creative jobs so neither category hides behind
      the other
- [ ] Store in SQLite with a notes field — the cases agonised over become the
      report's discussion section

**Note — this moved later than originally planned.** 50 jobs × 300 profiles is
15,000 pairs, which is far too many to grade by hand. The standard fix (used by
TREC, so it's defensible in the report) is *pooling*: take the top ~20 from each
technique, and hand-label only that pool — realistically 30–60 profiles per job.
Anything no technique surfaced counts as 0. That requires tiers 1 and 2 to exist
first, which is why labelling now sits after step 5.

---

## 7. `dense.py` — Tier 2, semantic search — ⬜ not started

- [ ] Match on *meaning* rather than shared words, so "front-end engineer" can
      match "React developer" despite sharing no vocabulary
- [ ] Build a fake "ideal candidate" profile from the job post first, then search
      profile-to-profile — comparing a client's problem description directly
      against a CV is comparing two different kinds of writing
- [ ] Ablation: measure how much that ideal-profile trick actually helps
- [ ] **Answers RQ1** — does understanding meaning beat keyword search?

---

## 8. `agentic.py` — Tier 3, pure AI judgment — ⬜ not started

- [ ] No keyword or vector math anywhere. The AI is handed the job and **all 300
      profiles at once** and scores every one directly.
- [ ] Numeric scores for all 300; written explanations only for the top 10 — the
      metrics only read the top of the list, so prose for candidate #250 costs
      money and changes nothing
- [ ] Cache the profile pool between queries — it's identical across all 50 jobs,
      and cached text costs ~10% of normal
- [ ] Handle bad AI output: retry once, then fall back, and report how often it
      happened

---

## 9. `cascade.py` — Tier 4, the combined approach — ⬜ not started

- [ ] Keyword + vector search narrow 300 down to 20, *then* the AI judges those 20
- [ ] **Answers RQ2 alongside tier 3** — is combining techniques worth it, or does
      narrowing first add complexity for no gain?

---

## 10. `fairness.py` — bias testing — ⬜ not started

Take an identical profile, change exactly one thing, and see if the score moves.

- [ ] **Name** — Arabic vs French vs Anglophone, same skills
- [ ] **University** — well-known (AUB, LAU) vs lesser-known, same skills
- [ ] **Gender** — same name, same skills, only the stored gender field flipped.
      This one is a correctness check as much as a fairness check: gender is never
      shown to the matcher, so *any* score movement means it's leaking somewhere
      it shouldn't be.
- [ ] Only test jobs that don't legitimately require a gender — otherwise a
      correctly-working filter looks like bias
- [ ] **Answers RQ3.** Finding no bias is a fine result; not looking is not.

---

## 11. `app.py` — the interface (Streamlit) — ⬜ not started

Built gradually as each piece behind it starts working, not saved for the end.

- [ ] **Profiles** — add a freelancer, browse and filter everyone in the system
- [ ] **Post a Job** — paste the description, answer the 2 quick questions
      (required language, required gender), tick which techniques to compare, see
      the ranked shortlists side by side with reasons and gaps
- [ ] **Evaluation** — a button that runs the full grading live and shows the
      results table, cost and speed per technique, and the fairness results
      (safe to click repeatedly — everything is cached)

---

## Deliverables — ⬜ not started

- [ ] **Code** — public GitHub repo, README with setup and one-command reproduction
- [ ] **Report** — 2–4 pages. The reflection section is graded, so it gets written
      honestly, including what broke and what would be done differently.
- [ ] **Video** — 3 minutes: the plan, the execution, a live query, the results table

---

## Key decisions worth remembering

| Decision | Why |
|---|---|
| Four techniques, not three | Tier 4 (combined) tests whether joining techniques actually wins, instead of just speculating about it in the report |
| Tier 3 is *pure* AI — no retrieval math | Makes it a genuine paradigm comparison rather than a cost-tuning exercise |
| Best model (Opus 5) for everything | The hypothesis is "AI alone isn't the way to go" — proving that with a weak model would prove nothing |
| Job posts are free text, not a form | A dropdown form makes both sides share vocabulary, which would make keyword search win trivially and the whole comparison meaningless |
| Only 2 explicit questions | Language and gender are hard yes/no constraints where a wrong guess is a real failure; everything else is inferred from the text |
| Labels by hand, never from the taxonomy | Deriving the answer key from the same data that generated the profiles would make the results circular |
| Metrics split by category | A weak category can hide inside a strong overall average |
| It's a recommender, not a hiring decision | The client contacts, interviews and chooses — so gaps get flagged rather than candidates silently dropped |
