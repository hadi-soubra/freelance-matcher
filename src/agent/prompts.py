"""All prompts, versioned.

PROMPT_VERSION is part of the cache key. Bump it on any prompt change --
a changed prompt is a different experiment, and silently reusing cached
responses from an older prompt would corrupt the results table.
"""

from __future__ import annotations

# v2: generation prompts return plain text rather than JSON. Wrapping free
# prose in a JSON string adds an escaping layer that corrupted ~30% of bios in
# v1 -- literal "—" surviving into the text, and in one case dropped
# characters ("boutique" -> "tique"). Prose fields take no benefit from JSON,
# so the layer is gone. Structured JSON is still used where the output really
# is structured (scoring, parsing).
# v3: delivery mode (remote / on-site / hybrid) is now expressed in both the
# bio and the job post. It is not one of the two explicit client questions, so
# it has to be recoverable from the text by normalize and parse_job.
PROMPT_VERSION = "v3"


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
