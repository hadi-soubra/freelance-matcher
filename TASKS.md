# Build Order

The order things get built in, and a plain-English explanation of what each piece actually does. Later steps depend on earlier ones working, so we don't skip ahead.

---

### 1. `schemas.py` — the shapes of our data
Defines what a "Profile," a "Job," and a "Score" look like as data — their fields and types. Nothing works without this, because every other piece of the system needs to agree on the same shapes to talk to each other.

### 2. `taxonomy.yaml` + `generate.py` — build the fake world
`taxonomy.yaml` is the master list of everything that can exist in our world: roles (developer, photographer, UGC creator...), skills, seniority levels, domains, rate bands, languages. `generate.py` then uses that list to invent ~300 fake freelancer profiles and a batch of fake job posts. Profiles get built in two layers: first clean structured facts (this person has 3 years experience, knows React), then that gets rewritten into messy, realistic bio text — typos, informal phrasing, inconsistent formatting — the way a real person would actually write about themselves.

### 3. Label the ground truth (by hand, not code)
Once fake jobs and profiles exist, sit down and personally grade 40-50 of the job posts against the profile pool — for each one, mark which freelancers are a strong match, partial match, or no match. This becomes the answer key everything gets checked against later. Split evenly between tech jobs and creative/on-camera jobs so neither category can hide behind the other's numbers.

### 4. `normalize.py` + `index.py` — clean up and store the profiles
`normalize.py` takes the messy bio text from step 2 and has an AI read it and extract a clean, structured "profile card" (skills, seniority, years of experience, a short summary). `index.py` then stores that: the structured fields go into a regular database (SQLite), and the summary gets converted into a vector (a list of numbers capturing its meaning) and stored in a vector database (Chroma) for later semantic search.

### 5. `lexical.py` — Tier 1, the simplest matcher
Plain keyword search: does the job post and the profile share the same words? This is deliberately the dumbest approach in the project — it exists as the baseline everything else has to beat, to prove the fancier techniques are actually worth it.

### 6. `metrics.py` + `harness.py` — the grading system
`metrics.py` defines how we score "how good was this ranked list of candidates" (a few different ways of measuring accuracy). `harness.py` is the runner: it takes every matching technique, runs it against every labeled job from step 3, scores the results with `metrics.py`, and produces one results table. Building this now — right after the simplest matcher — means we get a real, measured baseline before anything more complicated exists.

### 7. `dense.py` — Tier 2, semantic search
Instead of matching exact words, this converts both the job post and each profile into a vector (step 4's embeddings) and finds profiles whose *meaning* is close to the job's meaning — so "front-end engineer" can match "React developer" even though they don't share words. This is what answers the first research question: does understanding meaning actually beat plain keyword search?

### 8. `agentic.py` — Tier 3, pure AI judgment
No keyword or vector math at all here. The AI is simply handed the job post and every single profile at once, and asked to judge and score each one directly, using its own reasoning. This tests whether an AI alone, without any retrieval shortcuts, can do the matching well — and what that costs in time and money.

### 9. `cascade.py` — Tier 4, the combined approach
Uses keyword + vector search (steps 5 and 7) to narrow ~300 profiles down to a shortlist of 20, then hands just that shortlist to the AI to judge closely — the same way tier 3 does, just on fewer candidates. This tests whether narrowing the list first, before bringing in the AI, actually helps — or whether it's unnecessary complexity.

### 10. `fairness.py` — bias testing
Takes an identical profile and creates a few variations of it: same skills, different-sounding name (Lebanese/Arabic vs. French vs. Anglophone); same skills, different university (well-known vs. lesser-known); same skills and name, only the gender field changed. Runs all of them through the matching system and checks whether the score changes even though nothing about the person's actual ability did. This is the check for whether the system is secretly unfair.

### 11. `app.py` — the actual interface (Streamlit)
Built gradually alongside all of the above, not saved for the very end. Three screens: **Profiles** (add a freelancer, browse/filter everyone in the system), **Post a Job** (paste the job description, answer the 2 quick questions, pick which matching technique(s) to compare, see the ranked results side-by-side), and **Evaluation** (a button that runs the full grading harness from step 6 live and shows the results table, cost/speed per technique, and the fairness results from step 10).
