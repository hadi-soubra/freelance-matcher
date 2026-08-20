# Build Checklist

What each piece does, in plain English, and what's actually finished. Later
steps depend on earlier ones working, so we don't skip ahead.

**Status:** all four methods have now run across all 50 jobs and 300
freelancers. Nothing has a *measured* score yet, because the answer key does
not exist.

**The one thing blocking real results:** labelling 1,129 job–freelancer pairs
in the web app. Everything downstream is built and waiting.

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

## 2. `taxonomy.yaml` + `generate.py` — build the fake world — ✅ done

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

- [x] **Full corpus generated: 300 profiles, 50 job posts** ($5.47)
  - [x] circularity verified by measurement, not assumption: only **1%** of
        canonical skill terms appear verbatim in job text, **0/50** posts name
        their seeded role, **0/50** use forbidden seniority words
  - [x] token overlap between a job and profiles of its correct role is **1.71x**
        that of unrelated profiles — high enough that the keyword baseline is
        not a strawman, low enough that meaning-based search has room to win

---

## 3. `normalize.py` + `index.py` — clean up and store the profiles — ✅ done

- [x] All 300 bios read and turned into clean profile cards ($4.74)
- [x] Measured how well extraction worked, against the facts we know are true:

      | field | strict | loose |
      |---|---|---|
      | role | 71% | **98%** |
      | seniority | 99% | 100% |
      | skills recalled | 66% | **90%** |
      | domains | — | 95% |
      | delivery mode, rate, availability | **100%** | — |
      | years of experience | ±0.11 years | |
      | malformed AI responses | **0 / 300** | |

- [x] **Seniority is computed from years rather than asked for.** 41 cards
      originally contradicted themselves. The cause was a prompt gap: the model
      was offered the labels Junior/Mid/Senior/Lead but never told what they
      mean in years, so it invented its own boundaries and called a 15-year
      freelancer "Senior". Since the taxonomy *defines* seniority by years,
      computing it is definitionally right, free, and cannot contradict itself.
- [x] `index.py` — 300 profiles and 50 jobs in SQLite; two separate vector
      collections (normalized summary, and raw bio) so the
      normalized-vs-raw comparison can actually be run
- [x] **Caught a silent corruption bug:** the vector database quietly attaches
      its own default embedding model to new collections. Any query written the
      obvious way would have been converted by *that* model while the stored
      vectors came from ours — two incompatible number spaces, meaningless
      results, and no error message. Now disabled explicitly.

---

## 4. `lexical.py` — Method 1, plain keyword matching — ✅ done

- [x] BM25 word overlap between the job post and the profile text
- [x] **No stemming on purpose.** "photography" and "photographer" stay
      different words. Merging them would flatter the baseline, and a baseline
      that looks artificially strong makes the other methods look artificially
      weak.
- [x] Ties break by profile id, so re-running can never reshuffle results and
      move the scores

---

## 5. `metrics.py` + `harness.py` — the grading system — ✅ done

- [x] Precision@5, MRR, NDCG@10, recall, and bootstrap confidence intervals
- [x] **Every number verified against arithmetic done by hand.** This is the one
      file where a silent bug would corrupt every result in the report with
      nothing downstream to reveal it.
- [x] Results reported per category as well as overall, so "great at tech,
      useless at photography" cannot hide inside one good-looking average
- [x] Jobs with no good match are skipped rather than scored zero — they say
      nothing about a method and would drag all four down equally
- [x] Time and money recorded per method, since RQ2 is a cost question

---

## 6. Label the ground truth — ⬜ **NOT STARTED — this is the blocker**

Grade each job against its candidates: `2` = would shortlist, `1` = partial fit
with a real gap, `0` = wrong. This is the answer key every result is measured
against, and it is the one part that cannot be automated — an answer key written
by a computer would only be checking whether the computer agrees with itself.

- [x] Pooling built and run across all four methods: **1,129 pairs instead of
      15,000** (7.5%), 15–33 per job, mean 22.6
- [x] Labelling app built (see step 11)
- [ ] **Label the 1,129 pairs** — 24 done
- [ ] Use the notes field on anything you hesitate over — those cases are the
      report's discussion section and cannot be reconstructed later

**Why this sits after the methods rather than before.** 50 jobs × 300 profiles
is 15,000 pairs, far beyond hand-grading, and a random sample would be useless
since almost every random pair is an obvious non-match. Pooling takes what each
method actually ranked highly and grades only that — the approach TREC uses, so
it is defensible in the report. It does require the methods to exist first.

Pool depth 10 is not a shortcut: Precision@5 and NDCG@10 only read the top 10,
so a profile no method ranked that highly cannot affect either score.

---

## 7. `dense.py` — Method 2, meaning-based search — ✅ done

- [x] Matches on meaning, so "front-end engineer" can match "React developer"
      despite sharing no words
- [x] A second version that searches the raw bios instead of the clean summaries,
      so the normalized-vs-raw question can be answered with numbers

**Early signal (rough proxy, not the real answer key):**

| method | top 1 | top 5 | top 10 |
|---|---|---|---|
| keyword | 60% | 84% | 92% |
| **meaning** | **76%** | **92%** | 96% |
| meaning, raw bios | 58% | 90% | **100%** |

Meaning beats keyword by 16 points at the top — against a baseline that turned
out genuinely competitive rather than a strawman. The normalized-vs-raw result
is the more interesting one: cleaning up the text before matching wins at the
top of the list but *loses* on deep recall, because the raw bio carries more
incidental vocabulary. A trade-off, not a clean win — and only the real answer
key can settle it.

---

## 8. `agentic.py` — Method 3, pure AI judgement — ✅ built and verified

- [x] No keyword or meaning math anywhere. Claude receives the job and **all 300
      profiles at once** and scores every one.
- [x] Scores for all 300, written explanations only for the top 10 — the metrics
      read only the top of the list, so prose for candidate #250 costs money and
      changes no result
- [x] The 300-profile pool is cached between queries. Without that, this method
      would be prohibitively expensive rather than merely expensive, and the cost
      comparison RQ2 exists to make would be meaningless.
- [x] Malformed and missing scores are counted and reported rather than hidden —
      whether a model reliably returns 300 scores in one pass is a finding in
      its own right
- [x] **Verified on one job before spending on fifty**, which caught three
      separate API schema restrictions. On that job it returned all 300 scores
      with none missing, ranked five UI/UX designers top for a UI/UX job, and
      gave genuinely specific reasoning — *"domain depth sits in e-commerce and
      fintech rather than learning products"*, gaps like *"part-time only"*.
- [x] Measured: **62s and $0.58 per job**

---

## 9. `cascade.py` — Method 4, the combined approach — ✅ built and verified

- [x] Keyword + meaning search narrow 300 to 20, then Claude judges those 20
- [x] Includes a fallback that widens the search when too few candidates survive
- [x] Measured: **56s and $0.088 per job — about 7x cheaper than method 3**, and
      on the test job it picked the same top candidate

That gap is RQ2 in miniature. If method 4 matches method 3 at a seventh of the
cost, narrowing first is vindicated; if it does not, the narrowing was throwing
away people the AI would have found — which is a finding, not a bug to tune away.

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

## 11. `app.py` — the web interface — 🟡 mostly done

- [x] **Post a Job** — write or pick a job description, answer the two quick
      questions, tick which methods to compare, and see the shortlists side by
      side with reasons, gaps, cost and speed per method
- [x] **Label ground truth** — the labelling tool from step 6
- [x] **Profiles** — browse and filter all 300 freelancers
- [ ] **Evaluation** — the results table, live. Waits on labels existing.

Also available from the terminal for quick checks:
`.venv/bin/python src/match.py --job j002 --llm --why`

---

## Deliverables — ⬜ not started

- [ ] **Code** — public GitHub repo, README with setup and one-command reproduction
- [ ] **Report** — 2–4 pages. The reflection section is graded, so it gets written
      honestly, including what broke and what would be done differently.
- [ ] **Video** — 3 minutes: the plan, the execution, a live query, the results table

---

## Spend so far

| | |
|---|---|
| Generating 300 profiles + 50 jobs | $5.47 |
| Reading and structuring all 300 bios | $4.74 |
| Running methods 3 and 4 across all 50 jobs | $19.73 |
| **Total** | **$30.71** |

Every API response is cached, so re-running any finished step is free. Only
genuinely new work bills.

That run cost more than the $13 estimated. The projection assumed the
300-profile block would be identical across queries and so served from the
prompt cache at a tenth of the price. It is not: hard filters shrink the pool
for 17 of the 50 jobs, so those send a different block and pay a cache *write*
at 1.25x instead of a read at 0.1x. Only half the calls got a cache read.

Still to spend: a few dollars for the RQ3 bias probes. The results table
itself is free — every call is cached.

**Method 3 reliability, measured:** asked to return a score for every
candidate in a single call, it returned a complete set in **47 of 50**
queries. Two omitted one candidate; one invented a profile id that does not
exist, which the parser discarded. Zero duplicates. That is 3 defects across
roughly 13,000 individual scores.

---

## What to do next, in order

1. ~~Try it in the web app~~ — done
2. ~~Run all four methods across the 50 jobs~~ — done, $19.73, 50/50 completed
3. **Label the 1,129 pairs** in the app. ← *the only thing left blocking results*
4. **Run the grading** — `.venv/bin/python src/eval/harness.py --llm` — and the
   results table becomes real
5. Bias testing (step 10), the Evaluation page, then the report and video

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
| Build methods 3 and 4 *before* labelling | Otherwise the answer key only covers what methods 1 and 2 found, and a second labelling session would be needed later |
| Verify each expensive step on one item first | Testing method 3 on a single job caught three API schema restrictions that would each have failed 50 times over |
| Work history is shown, not matched on | Its substance already reaches the matcher through the summary ("four years across NGO and fashion work"); employer names are low signal for fit |
| Engagement style (one-off gig vs long retainer) deliberately not matched on | The signal is clearly there in profiles — gig work averages 2.5-month engagements, contract work 21.6 — but only 9 of 50 job posts express any preference, and the system's job is recommending the right *people*. Whether the work becomes a gig or a contract is settled between client and freelancer afterwards. |
