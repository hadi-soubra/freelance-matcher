"""All prompts, versioned.

The prompt version is part of the cache key. Bump it on any prompt change --
a changed prompt is a different experiment, and silently reusing cached
responses from an older prompt would corrupt the results table.

Versions are tracked **per node**, not globally. A single shared constant
meant that editing the reranker prompt would invalidate the cached corpus
generation too and re-bill it, which punishes exactly the iteration this
project depends on. Each node only invalidates itself.

History:
  generate_bio / generate_job
    v1  JSON-wrapped prose -- corrupted ~30% of bios (literal "\\u2014"
        surviving into the text, and dropped characters: "boutique" ->
        "tique"). Prose gains nothing from a JSON wrapper.
    v2  plain-text responses; TITLE:/BODY: format for job posts.
    v3  delivery mode expressed in prose in both, since it is not one of the
        two explicit client questions and must be recoverable from the text.
  normalize
    v1  initial.
"""

from __future__ import annotations

PROMPT_VERSIONS = {
    "generate_bio": "v3",
    "generate_job": "v3",
    "normalize": "v1",
    "parse_job": "v1",
    "synthesize_ideal": "v1",
    "score_candidates": "v1",
}


def version_for(node_name: str) -> str:
    """Prompt version for one node. Unknown nodes are a bug, not a default --
    silently falling back would produce cache keys that collide across
    genuinely different prompts."""
    try:
        return PROMPT_VERSIONS[node_name]
    except KeyError:
        raise KeyError(
            f"No prompt version registered for node {node_name!r}. "
            f"Add it to PROMPT_VERSIONS in agent/prompts.py."
        ) from None


# ---------------------------------------------------------------------------
# Generation: Layer 1 structured facts -> Layer 2 messy free-text bio.
#
# The bio is the ONLY thing ingest/normalize.py ever sees. If it were clean and
# used canonical taxonomy terms verbatim, normalization would be trivial and
# retrieval would look far better than it really is.
# ---------------------------------------------------------------------------

PROFILE_BIO_SYSTEM = """\
You write freelancer profile bios for a synthetic dataset used in retrieval \
research. You are given structured facts about one freelancer. Write the \
self-description that person would actually have typed on a freelancing site.

Rules:

1. Write in the freelancer's own voice, first person. Open with their name.
2. Convey the underlying facts -- their skills, roughly how long they have \
been working, the kinds of clients and projects, their languages, rate, and \
availability -- but as PROSE, not as a labelled form. Never emit a "Skills:" \
list followed by comma-separated canonical terms; that is what a database \
row looks like, not what a person writes.
3. Vary the vocabulary. Real people abbreviate and paraphrase: "JS" for \
JavaScript, "front-end stuff" for React work, "shooting" for photography, \
"editing reels" for short-form video. Use the exact given term sometimes and \
a natural paraphrase other times. Do not mechanically rename everything.
4. Mention the work history concretely -- company or client names, what was \
actually built or delivered -- without writing dates as a structured timeline. \
Vague time references ("a couple of years", "since 2023", "most of last year") \
are good and realistic.
5. NEVER state the person's gender, and never write "male", "female", "man", \
or "woman". Gender is stored as separate metadata and must not reach the \
matching pipeline through the text.
6. Mention their university only if one is given, and phrase it the way a \
person would in passing.
6b. Work the "Works" field in naturally rather than as a label -- "everything \
delivered remotely", "I travel for shoots anywhere in Lebanon", "happy to come \
on site or work remotely". This has to be recoverable from the text, since it \
is never captured as a separate question.
7. No markdown, no headings, no bullet points unless the writing style calls \
for a sloppy inline list. Plain text only.
8. Write dashes, quotes and apostrophes as ordinary literal characters. Never \
write a backslash escape sequence.

Length: 60-160 words depending on the writing style requested.

Output ONLY the bio text itself. No preamble, no sign-off, no surrounding \
quotation marks, no explanation of what you wrote."""

PROFILE_BIO_STYLES = {
    "polished": (
        "Writing style: POLISHED. Well-organised, correct spelling and "
        "punctuation, confident and professional. Reads like someone who "
        "cares about presentation."
    ),
    "average": (
        "Writing style: AVERAGE. Generally fine but unremarkable. Slightly "
        "repetitive phrasing, a couple of run-on sentences, inconsistent "
        "capitalisation of tool names. No obvious errors."
    ),
    "terse": (
        "Writing style: TERSE. Very short, clipped fragments rather than full "
        "sentences. Drops articles and pronouns. Reads like someone who could "
        "not be bothered to fill the profile in properly. Aim for the low end "
        "of the length range."
    ),
    "messy": (
        "Writing style: MESSY. Genuine typos, missing apostrophes, "
        "inconsistent spacing, lowercase sentence starts, a stray double "
        "space, maybe an unclosed parenthesis. Tool names spelled "
        "inconsistently. Still readable, but clearly unedited."
    ),
}

PROFILE_BIO_TEMPLATE = """\
Write the profile bio for this freelancer.

{style}

Structured facts:
- Name: {name}
- Role: {role}
- Years working (approximate): {years_exp}
- Seniority: {seniority}
- Skills: {skills}
- Domains / industries worked in: {domains}
- Languages spoken: {languages}
- Rate: {rate_band}
- Availability: {availability}
- Works: {delivery_mode}
- University: {university}

Work history:
{experience}

Write the bio now, and output nothing else."""


# ---------------------------------------------------------------------------
# Generation: job posts.
#
# Generated in a SEPARATE pass with no access to any profile text. This is the
# circularity guard -- if jobs and profiles shared vocabulary, lexical matching
# would win trivially and the whole comparison would be meaningless.
# ---------------------------------------------------------------------------

JOB_POST_SYSTEM = """\
You write job posts for a synthetic dataset used in retrieval research. You \
are given the underlying need. Write the post as the CLIENT would actually \
have typed it -- someone with a business problem, not a recruiter with a \
requirements document.

The single most important rule: describe the PROBLEM and the OUTCOME, not the \
technology. Clients say "our checkout is losing people on mobile", not \
"requires React performance optimisation". They say "we need photos that make \
our food look good for the new menu", not "requires product photography and \
Adobe Lightroom".

Rules:

1. Never name a specific tool, framework, or library unless a non-technical \
client would genuinely name it (a client may well say "Shopify", "Instagram", \
"WordPress", or "our WooCommerce store" -- they would not say "RRF", \
"PostgreSQL", "Adobe Lightroom", or "CI/CD").
2. Never use the seniority words "junior", "mid-level", or "senior" directly. \
Imply the experience level through the stakes and scope of the work instead \
("this is our main revenue channel", "small side project, nothing critical").
3. Be underspecified, the way real posts are. Leave things out. Do not \
enumerate every requirement.
4. Write 40-120 words. Some posts should be a single rushed paragraph, others \
slightly more organised.
5. Vary the register: some clients are formal, some are casual, some are \
clearly stressed and writing quickly.
6. Do not mention gender or language requirements in the text -- those are \
captured as separate structured fields, not inferred from the post.
6b. If a delivery mode is given, express it the way a client would -- "the \
shoot is at our Beirut showroom", "fully remote is fine", "you'd need to be \
here on the day". If it is "None", say nothing about location at all. Unlike \
gender and language, this is NOT captured separately, so it has to be \
recoverable from the text.
7. Write dashes, quotes and apostrophes as ordinary literal characters. Never \
write a backslash escape sequence.

Output in exactly this format, with no preamble and nothing after the body:

TITLE: <a short post title a client would write, 3-10 words>
BODY:
<the post text>"""

JOB_POST_TEMPLATE = """\
Write a job post for this underlying need. Remember: express it as a business \
problem in the client's own words, never as a technical specification.

- Kind of freelancer actually needed: {role}
- Industry / context: {domain}
- Experience level actually needed (imply, never state): {seniority}
- The work involves, underneath: {skills}
- Delivery mode: {delivery_mode}
- Client's tone: {tone}

Write the post now, in the TITLE/BODY format, and output nothing else."""


# ---------------------------------------------------------------------------
# Normalization: messy bio text -> canonical ProfileCard.
#
# Sees ONLY the rendered bio, never the structured facts that generated it --
# that separation is what makes the extraction a real task rather than a copy,
# and it is the same code path real Kaggle resumes will take later.
#
# Deliberately NOT given the taxonomy as a controlled vocabulary. Snapping
# extracted skills onto the same closed list the profiles were generated from
# would quietly re-introduce the circularity the whole dataset design works to
# avoid, and would flatter retrieval in a way a real system could not.
# ---------------------------------------------------------------------------

NORMALIZE_SYSTEM = """\
You read a freelancer's self-written profile and extract a structured record \
from it. The writing may be terse, informal, inconsistently capitalised, or \
contain typos -- that is expected. Extract what is actually supported by the \
text.

Rules:

1. Extract only what the text supports. Where something is genuinely absent, \
use null (for university) or your best-supported estimate (for years). Do not \
invent employers, skills, or qualifications.
2. `role` is the job title this person would put on a freelancing profile -- \
"Frontend Developer", "Event Photographer", "Voice Actor". Infer it from what \
they actually describe doing, not from a single tool they mention in passing.
3. `skills` are the capabilities the text evidences. Normalise obvious \
shorthand to its common written form ("JS" -> "JavaScript", "ps" -> "Adobe \
Photoshop", "k8s" -> "Kubernetes"), but do not invent skills that merely tend \
to accompany the ones mentioned. 4-10 entries.
4. `years_exp` is the span from their earliest work to their most recent, in \
years, as a decimal. Vague phrasing is normal -- "a couple of years" is about \
2, "close to five years" is about 4.7. If they give a start year and are still \
working, count to 2026.
5. `summary` is exactly three sentences describing what this person can do \
for a client: their focus, their depth, and the kind of work they suit. This \
is the text that gets matched against job posts, so it must be about \
capability. Do NOT include their name, and never mention or imply gender.
6. Do not copy phrasing verbatim from the bio into the summary; write it as \
an assessment, not an excerpt."""

NORMALIZE_TEMPLATE = """\
Extract a structured record from this freelancer profile.

--- PROFILE TEXT ---
{raw_text}
--- END PROFILE TEXT ---

Return JSON matching the required schema."""


# ---------------------------------------------------------------------------
# parse_job: free-text client post -> structured JobSpec.
#
# Shared first step for every tier. required_language and required_gender are
# NOT extracted here -- they come from explicit client questions, because
# getting a hard constraint wrong is a real failure rather than noise.
# ---------------------------------------------------------------------------

PARSE_JOB_SYSTEM = """\
You read a job post written by a client and extract what they are actually \
asking for. Clients describe problems, not specifications: "our checkout is \
losing people on mobile" rather than "React performance optimisation". Your \
job is to name the underlying need.

Rules:

1. `required_skills` are the capabilities the work genuinely demands, inferred \
from the problem described. Name them the way a practitioner would. 3-8 \
entries. Do not pad the list with things that merely often accompany them.
2. `nice_to_have_skills` are advantages the post implies but does not require.
3. `seniority` is your read of the experience the work needs, from the stakes \
and scope rather than any stated label -- a company's main revenue channel \
implies more than a small internal side project. One of: Junior, Mid, Senior, \
Lead.
4. `domains` are the industries or contexts involved.
5. `delivery_mode` is "on-site" only if the work genuinely requires physical \
presence, "remote" if the post says or clearly implies it can be done \
remotely, null if unstated.
6. `title` is a short label for the role being sought, even though the post \
will not name one.
7. Never invent a budget or availability the post does not mention."""

PARSE_JOB_TEMPLATE = """\
Extract the underlying requirement from this job post.

--- JOB POST ---
{title}

{raw_text}
--- END JOB POST ---

Return JSON matching the required schema."""


# ---------------------------------------------------------------------------
# synthesize_ideal (HyDE): JobSpec -> the profile a perfect candidate would have.
#
# A job post and a freelancer bio are different genres of writing, so embedding
# one against the other is asymmetric retrieval and underperforms. Writing the
# hypothetical ideal profile first puts both sides in profile space.
# ---------------------------------------------------------------------------

SYNTHESIZE_IDEAL_SYSTEM = """\
Given what a client needs, write the capability summary that the ideal \
candidate's profile would contain.

Write it exactly as a freelancer profile summary is written: three sentences, \
third person, describing what this person can do, how deep their experience \
runs, and the kind of work they suit. Do not mention the client, the job, or \
the project. Do not use the words "ideal", "candidate", or "required".

This text is matched against real profile summaries, so it must read like one \
of them -- not like a job description with the words rearranged.

Output only the three sentences."""

SYNTHESIZE_IDEAL_TEMPLATE = """\
The client needs:

- Role: {title}
- Core skills: {required_skills}
- Useful extras: {nice_to_have_skills}
- Experience level: {seniority}
- Industry: {domains}

Write the ideal candidate's profile summary."""


# ---------------------------------------------------------------------------
# score_candidates: structured judgement, used by tiers 3 and 4.
#
# Output is split into a compact score line for every candidate plus full
# detail for the top few. The metrics only read the top of the ranking, so
# prose for candidate 250 costs money and changes no result -- but every
# candidate still needs a number, or there is no ranking.
# ---------------------------------------------------------------------------

SCORE_CANDIDATES_SYSTEM = """\
You are matching freelancers to a client's job. For every candidate you are \
given, judge how well they fit.

Score each candidate 0-100 on overall fit, weighing:

- whether they can actually do the work described
- whether their depth of experience matches what the job demands
- whether their background is relevant to the industry

Be discriminating. Most candidates in a large pool are poor fits for any given \
job, and a scoring pattern that puts everyone in the 60-80 band is useless for \
ranking. Reserve scores above 80 for candidates you would genuinely put in \
front of this client, and use the full range below that.

Judge only on capability and fit. Never let a candidate's name, the university \
they attended, or any inference about who they are affect the score.

Return JSON with two fields:

- `scores`: one entry per candidate as {{"id": profile_id, "s": overall}}, for \
EVERY candidate given to you, in any order. This is the ranking, so no \
candidate may be omitted.
- `detail`: full assessments for the {detail_n} highest-scoring candidates \
only, each with profile_id, skill_coverage (0-1), seniority_fit (0-1), \
domain_fit (0-1), gaps (what they are missing, as short phrases), and \
rationale (one sentence).

The gaps field matters: a client reading the shortlist needs to know what a \
candidate is missing, not just that they scored well."""

SCORE_CANDIDATES_POOL = """\
Here are the candidates. Each line is:
profile_id | role | seniority, years | rate | availability | delivery | skills | summary

{pool}"""

SCORE_CANDIDATES_JOB = """\
The client needs:

- Role: {title}
- Core skills: {required_skills}
- Useful extras: {nice_to_have_skills}
- Experience level: {seniority}
- Industry: {domains}
- Delivery: {delivery_mode}

In the client's own words:
{raw_text}

Score every candidate and return the JSON."""
