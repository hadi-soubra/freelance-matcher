"""Streamlit interface.

Built incrementally: a page appears once the thing behind it actually works,
never stubbed ahead of time.

    .venv/bin/streamlit run src/app.py
"""

from __future__ import annotations

import html
import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from config import DB_PATH, RELEVANCE_THRESHOLD  # noqa: E402
from eval.pool import POOL_PATH  # noqa: E402
from ingest.index import GroundTruth, Job, Profile  # noqa: E402

st.set_page_config(
    page_title="Freelance Matcher",
    layout="wide",
    page_icon="🔎",
    initial_sidebar_state="expanded",
)

# Colours are set as translucent overlays and a small set of accents that read
# correctly on both Streamlit themes, rather than fixed light-mode values.
CSS = """
<style>
  .block-container { padding-top: 1.1rem; max-width: 1250px; }

  .fm-eyebrow {
    font-size: .72rem; font-weight: 700; letter-spacing: .09em;
    text-transform: uppercase; opacity: .55; margin-bottom: .35rem;
  }
  .fm-jobtitle { font-size: 1.35rem; font-weight: 650; line-height: 1.3; margin: 0 0 .6rem; }
  .fm-jobtext { font-size: .94rem; line-height: 1.65; opacity: .88; white-space: pre-wrap; }

  .fm-role { font-size: 1.22rem; font-weight: 670; line-height: 1.25; margin: 0; }
  .fm-pid  { font-size: .74rem; opacity: .5; font-family: ui-monospace, monospace; }

  /* Right-aligned years, sized to sit level with the role rather than
     dominating the card the way a full metric block did. */
  .fm-headnum {
    text-align: right; font-size: 1.22rem; font-weight: 670; line-height: 1.25;
  }
  .fm-headnum span { font-size: .8rem; font-weight: 500; opacity: .55; margin-left: .1rem; }

  /* Denser than prose defaults: this is scanned against a job post dozens of
     times in a session, not read once. */
  .fm-bio {
    font-size: .9rem; line-height: 1.58; white-space: pre-wrap;
    margin: .25rem 0 0; opacity: .92;
  }
  .fm-summary {
    font-size: .9rem; line-height: 1.65; margin: .3rem 0 .8rem;
    opacity: .78; padding-left: .7rem;
    border-left: 2px solid rgba(128,128,128,.35);
  }

  .fm-chips {
    display: flex; flex-wrap: wrap; gap: .35rem; margin: .2rem 0 .1rem;
    max-width: 100%;
  }
  .fm-chip {
    display: inline-flex; align-items: baseline; gap: .3rem;
    padding: .18rem .55rem; border-radius: .5rem; font-size: .74rem;
    line-height: 1.45;
    background: rgba(128,128,128,.14); border: 1px solid rgba(128,128,128,.22);
    /* Wrap inside the card. nowrap made long gap phrases overflow the column
       and run across neighbouring results. */
    white-space: normal; overflow-wrap: anywhere; max-width: 100%;
  }
  .fm-chip b { font-weight: 620; }
  .fm-chip.req  { background: rgba(217,119,6,.16);  border-color: rgba(217,119,6,.45); }
  .fm-chip.ok   { background: rgba(22,163,74,.16);  border-color: rgba(22,163,74,.45); }
  .fm-chip.bad  { background: rgba(220,38,38,.14);  border-color: rgba(220,38,38,.42); }

  .fm-meta { font-size: .82rem; opacity: .62; }

  /* Eleven grade buttons in one row, wide enough to hit quickly across a long
     session. Colour runs red through amber to green so the scale is readable
     without reading the numbers. */
  .st-key-fm_actions [data-testid="stSegmentedControl"] { width: 100%; }
  .st-key-fm_actions [data-testid="stSegmentedControl"] > div { width: 100%; display: flex; }
  .st-key-fm_actions [data-testid="stSegmentedControl"] label {
    flex: 1 1 0; justify-content: center; height: 2.9rem;
    font-weight: 660; font-size: 1rem;
  }
  .st-key-fm_actions label:nth-of-type(-n+4)  { background: rgba(220,38,38,.10); }
  .st-key-fm_actions label:nth-of-type(n+5):nth-of-type(-n+7) { background: rgba(217,119,6,.12); }
  .st-key-fm_actions label:nth-of-type(n+8)   { background: rgba(22,163,74,.14); }

  .st-key-fm_actions div[data-testid="column"] .stButton button {
    height: 3.1rem; font-weight: 620; font-size: .95rem; border-radius: .55rem;
    border-width: 1.5px;
  }
  .st-key-fm_actions div[data-testid="column"]:nth-of-type(1) .stButton button {
    background: rgba(22,163,74,.16); border-color: rgba(22,163,74,.55);
  }
  .st-key-fm_actions div[data-testid="column"]:nth-of-type(1) .stButton button:hover {
    background: rgba(22,163,74,.30); border-color: rgba(22,163,74,.85);
  }
  .st-key-fm_actions div[data-testid="column"]:nth-of-type(2) .stButton button {
    background: rgba(217,119,6,.16); border-color: rgba(217,119,6,.55);
  }
  .st-key-fm_actions div[data-testid="column"]:nth-of-type(2) .stButton button:hover {
    background: rgba(217,119,6,.30); border-color: rgba(217,119,6,.85);
  }
  .st-key-fm_actions div[data-testid="column"]:nth-of-type(3) .stButton button {
    background: rgba(128,128,128,.12); border-color: rgba(128,128,128,.45);
  }
  .st-key-fm_actions div[data-testid="column"]:nth-of-type(3) .stButton button:hover {
    background: rgba(220,38,38,.22); border-color: rgba(220,38,38,.7);
  }

  div[data-testid="stMetricValue"] { font-size: 1.5rem; }
  hr { margin: 1.1rem 0; opacity: .18; }

  /* ---- results ---- */
  .fm-tier {
    display: flex; align-items: baseline; justify-content: space-between;
    gap: .5rem; padding-bottom: .4rem; margin-bottom: .6rem;
    border-bottom: 2px solid rgba(128,128,128,.28);
  }
  .fm-tier h4 { margin: 0; font-size: 1.05rem; font-weight: 680; letter-spacing: -.01em; }
  .fm-tier .cost { font-size: .74rem; opacity: .6; font-family: ui-monospace, monospace; }

  .fm-cand { display: flex; align-items: baseline; gap: .5rem; }
  .fm-rank {
    flex: 0 0 auto; width: 1.35rem; height: 1.35rem; border-radius: 50%;
    display: inline-flex; align-items: center; justify-content: center;
    font-size: .72rem; font-weight: 700;
    background: rgba(128,128,128,.18); opacity: .8;
  }
  .fm-cand-role {
    font-weight: 640; font-size: .96rem; line-height: 1.3; flex: 1 1 auto;
    overflow-wrap: anywhere;
  }
  .fm-score { font-size: .78rem; font-family: ui-monospace, monospace; opacity: .55; }

  /* Scores are not comparable across methods (BM25 is unbounded, cosine is
     0-1, the LLM uses 0-100), so the bar shows strength *within* a column
     rather than inviting a cross-column read of the raw number. */
  .fm-bar { height: 3px; border-radius: 2px; background: rgba(128,128,128,.18); margin: .3rem 0 .45rem; }
  .fm-bar > div { height: 100%; border-radius: 2px; background: rgba(22,163,74,.65); }

  .fm-agree {
    font-size: .68rem; padding: .05rem .4rem; border-radius: .4rem;
    background: rgba(22,163,74,.18); border: 1px solid rgba(22,163,74,.4);
    white-space: nowrap;
  }
  .fm-why { font-size: .84rem; line-height: 1.6; margin: .1rem 0 .45rem; opacity: .9; }

  /* Work history: shown to the person reading a shortlist, not fed to the
     matcher. The shape of a career -- many short bookings versus a few long
     engagements -- is legible here at a glance. */
  .fm-exps { display: flex; flex-direction: column; gap: .4rem; margin-top: .25rem; }
  .fm-exp { display: flex; gap: .6rem; font-size: .78rem; line-height: 1.45; }
  .fm-exp-when {
    flex: 0 0 5.4rem; font-family: ui-monospace, monospace; font-size: .68rem;
    opacity: .55; padding-top: .15rem; line-height: 1.35;
  }
  .fm-exp-what { flex: 1 1 auto; overflow-wrap: anywhere; }
  .fm-exp-what b { font-weight: 620; }
  .fm-exp-desc { display: block; opacity: .6; font-size: .74rem; margin-top: .12rem; }
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


def chip(label: str, value: str, kind: str = "") -> str:
    return (
        f'<span class="fm-chip {kind}">{html.escape(label)}'
        f'<b>{html.escape(str(value))}</b></span>'
    )


def chips(items: list[str]) -> str:
    return f'<div class="fm-chips">{"".join(items)}</div>'


def _tidy(text: str) -> str:
    """Collapse runs of blank lines.

    Bios are rendered with pre-wrap to keep their real line breaks, but some
    carry three or four consecutive newlines, which turned into a hand-span of
    empty card.
    """
    import re as _re

    return _re.sub(r"\n{3,}", "\n\n", text.strip())


@st.cache_resource
def get_engine():
    return create_engine(f"sqlite:///{DB_PATH}")


@st.cache_data
def load_profiles() -> dict[str, dict]:
    with Session(get_engine()) as s:
        return {
            p.profile_id: {c.name: getattr(p, c.name) for c in Profile.__table__.columns}
            for p in s.query(Profile).all()
        }


@st.cache_data
def load_jobs() -> dict[str, dict]:
    with Session(get_engine()) as s:
        return {
            j.job_id: {c.name: getattr(j, c.name) for c in Job.__table__.columns}
            for j in s.query(Job).all()
        }


@st.cache_data
def load_pool() -> dict:
    return json.loads(POOL_PATH.read_text()) if POOL_PATH.exists() else {}


@st.cache_data
def load_truth() -> dict[str, dict]:
    """The facts each profile was generated from.

    Only exists because the corpus is synthetic -- a real resume has no such
    record. It is never used for matching, only to show what extraction was
    supposed to recover.
    """
    from config import PROFILES_SYNTHETIC_PATH

    if not PROFILES_SYNTHETIC_PATH.exists():
        return {}
    return {p["profile_id"]: p for p in json.loads(PROFILES_SYNTHETIC_PATH.read_text())}


@st.cache_data
def load_extraction_accuracy() -> dict[str, dict]:
    from config import DATA_DIR

    path = DATA_DIR / "normalization_accuracy.json"
    if not path.exists():
        return {}
    return {c["profile_id"]: c for c in json.loads(path.read_text())}


def render_pipeline(p: dict) -> None:
    """Three stages side by side: what was true, what they wrote, what we read.

    The middle column is the only thing a real system ever sees. The left
    column exists solely because this corpus is synthetic, and it is what makes
    the extraction step checkable rather than merely trusted.
    """
    truth = load_truth().get(p["profile_id"])
    acc = load_extraction_accuracy().get(p["profile_id"])

    if acc:
        marks = [
            chip("role ", "✓" if acc["role_loose"] else "✗", "ok" if acc["role_loose"] else "bad"),
            chip("seniority ", "✓" if acc["seniority_adjacent"] else "✗",
                 "ok" if acc["seniority_adjacent"] else "bad"),
            chip("skills ", f"{acc['skill_recall_loose']:.0%}",
                 "ok" if acc["skill_recall_loose"] >= .7 else "bad"),
            chip("years off by ", f"{acc['years_abs_err']:.1f}y",
                 "ok" if acc["years_abs_err"] < 1 else "bad"),
        ]
        st.markdown(chips(marks), unsafe_allow_html=True)

    cols = st.columns(3, gap="medium") if truth else st.columns(2, gap="medium")

    if truth:
        with cols[0]:
            st.markdown('<div class="fm-eyebrow">1 · Ground truth</div>'
                        '<div class="fm-meta">the facts this profile was built from</div>',
                        unsafe_allow_html=True)
            st.markdown(chips([
                chip("", truth["role"]), chip("", truth["seniority"]),
                chip("", f"{truth['years_exp']}y"), chip("", truth["delivery_mode"]),
            ]), unsafe_allow_html=True)
            st.markdown(chips([chip("", s) for s in truth["skills"]]), unsafe_allow_html=True)
            st.caption(f"{', '.join(truth['languages'])} · {truth['rate_band']}")

            # Work history is shown for the human reviewing a shortlist, not
            # for matching. Its substance already reaches the scorer through
            # the summary ("four years of agency experience across NGO
            # communications and fashion branding"); the employer names it
            # drops are low signal for deciding who fits a job.
            st.markdown('<div class="fm-eyebrow" style="margin-top:.7rem">Work history</div>',
                        unsafe_allow_html=True)
            rows = "".join(
                f'<div class="fm-exp">'
                f'<span class="fm-exp-when">{html.escape(e["start_date"])} – '
                f'{html.escape(e["end_date"] or "now")}</span>'
                f'<span class="fm-exp-what"><b>{html.escape(e["title"])}</b><br>'
                f'{html.escape(e["company"])}'
                f'<span class="fm-exp-desc">{html.escape(e["description"])}</span></span></div>'
                for e in sorted(truth["experience"], key=lambda x: x["start_date"], reverse=True)
            )
            st.markdown(f'<div class="fm-exps">{rows}</div>', unsafe_allow_html=True)

    with cols[-2]:
        st.markdown('<div class="fm-eyebrow">2 · As the freelancer wrote it</div>'
                    '<div class="fm-meta">the only thing a real system would receive</div>',
                    unsafe_allow_html=True)
        st.markdown(f'<div class="fm-bio">{html.escape(p["raw_text"])}</div>',
                    unsafe_allow_html=True)

    with cols[-1]:
        st.markdown('<div class="fm-eyebrow">3 · What the AI extracted</div>'
                    '<div class="fm-meta">the summary below is what gets matched</div>',
                    unsafe_allow_html=True)
        st.markdown(f'<div class="fm-summary">{html.escape(p["summary"])}</div>',
                    unsafe_allow_html=True)
        st.markdown(chips([
            chip("", p["role"]), chip("", p["seniority"]),
            chip("", f"{p['years_exp']:.1f}y"), chip("", p["delivery_mode"]),
        ]), unsafe_allow_html=True)
        st.markdown(chips([chip("", s) for s in p["skills"]]), unsafe_allow_html=True)
        st.caption(f"{', '.join(p['languages'])} · {p['rate_band']} · "
                   f"{p['university'] or 'no degree listed'}")


def get_labels() -> dict[tuple[str, str], tuple[int, str | None]]:
    """Deliberately not cached -- it changes on every click."""
    with Session(get_engine()) as s:
        return {
            (g.job_id, g.profile_id): (g.relevance, g.labeller_notes)
            for g in s.query(GroundTruth).all()
        }


def save_label(job_id: str, profile_id: str, relevance: int, notes: str | None,
               labeller: str = "human") -> None:
    """Upsert, so revisiting a pair corrects it rather than double-counting.

    `labeller` records provenance. Grades pre-filled by the model are stored as
    "claude"; anything a person confirms or changes becomes "human". The report
    can then state exactly how many pairs a human actually reviewed rather than
    implying all of them were.
    """
    with Session(get_engine()) as s:
        row = s.query(GroundTruth).filter_by(job_id=job_id, profile_id=profile_id).one_or_none()
        if row:
            row.relevance, row.labeller_notes, row.labeller = relevance, notes or None, labeller
        else:
            s.add(GroundTruth(job_id=job_id, profile_id=profile_id, relevance=relevance,
                              labeller_notes=notes or None, labeller=labeller))
        s.commit()


# ---------------------------------------------------------------------------
# Labelling
# ---------------------------------------------------------------------------


def page_label() -> None:
    pool_data = load_pool()
    if not pool_data:
        st.warning("No pool yet — run `.venv/bin/python src/eval/pool.py`.")
        return

    pool = pool_data["pool"]
    profiles, jobs, labels = load_profiles(), load_jobs(), get_labels()

    total = sum(len(v) for v in pool.values())
    done = sum(1 for jid, pids in pool.items() for p in pids if (jid, p) in labels)

    top = st.columns([3, 1, 1])
    top[0].markdown('<div class="fm-eyebrow">Ground truth labelling</div>', unsafe_allow_html=True)
    top[1].metric("Labelled", f"{done}/{total}")
    top[2].metric("Jobs done", sum(
        1 for jid, pids in pool.items() if all((jid, p) in labels for p in pids)
    ))
    st.progress(done / total if total else 0.0)

    job_ids = sorted(pool)
    remaining = [j for j in job_ids if any((j, p) not in labels for p in pool[j])]
    if "job_idx" not in st.session_state:
        st.session_state.job_idx = job_ids.index(remaining[0]) if remaining else 0

    sel = st.columns([5, 1])
    chosen = sel[0].selectbox(
        "Job", job_ids, index=st.session_state.job_idx, label_visibility="collapsed",
        format_func=lambda j: (
            f"{'✓ ' if all((j, p) in labels for p in pool[j]) else ''}"
            f"{j} · {jobs[j]['category']} · "
            f"{sum(1 for p in pool[j] if (j, p) in labels)}/{len(pool[j])} · "
            f"{jobs[j]['title'][:60]}"
        ),
    )
    st.session_state.job_idx = job_ids.index(chosen)
    if sel[1].button("Next unlabelled →", use_container_width=True) and remaining:
        nxt = next((j for j in remaining if j > chosen), remaining[0])
        st.session_state.job_idx = job_ids.index(nxt)
        st.rerun()

    job = jobs[chosen]
    candidates = [p for p in pool[chosen] if (chosen, p) not in labels]

    mode = st.radio(
        "mode",
        ["Focus — one at a time", "Sweep — batch the unjudged",
         "Review — confirm the pre-filled grades"],
        horizontal=True, label_visibility="collapsed", key=f"mode_{chosen}",
    )

    with st.container(border=True):
        st.markdown(
            f'<div class="fm-eyebrow">The job</div>'
            f'<div class="fm-jobtitle">{html.escape(job["title"])}</div>'
            f'<div class="fm-jobtext">{html.escape(job["raw_text"])}</div>',
            unsafe_allow_html=True,
        )
        req = [chip("category ", job["category"])]
        if job["required_language"]:
            req.append(chip("must speak ", job["required_language"], "req"))
        if job["required_gender"]:
            req.append(chip("must be ", job["required_gender"], "req"))
        if job["delivery_mode"]:
            req.append(chip("delivery ", f'{job["delivery_mode"]} (soft)'))
        st.markdown(chips(req), unsafe_allow_html=True)

    if not candidates:
        st.success(f"**{chosen}** fully labelled — pick another job above.")
        return

    if mode.startswith("Sweep"):
        _sweep(chosen, job, candidates, profiles, notes_key=f"sweep_{chosen}")
        return
    if mode.startswith("Review"):
        _sweep(chosen, job, pool[chosen], profiles, notes_key=f"rev_{chosen}",
               prefill=labels, review=True)
        return

    pid = candidates[0]
    prof = profiles.get(pid)
    if prof is None:
        st.error(f"{pid} is missing from the profile store — re-run `ingest/index.py`.")
        return

    st.markdown(
        f'<div class="fm-meta">Candidate {len(pool[chosen]) - len(candidates) + 1} '
        f'of {len(pool[chosen])} &nbsp;·&nbsp; {len(candidates) - 1} left after this one</div>',
        unsafe_allow_html=True,
    )

    with st.container(border=True):
        head = st.columns([3, 1])
        # Header reads from the same source as the details below. Previously it
        # showed the extracted years while the chips showed the real ones, so
        # the same candidate displayed two different numbers.
        _t = load_truth().get(pid)
        _src = _t or prof
        head[0].markdown(
            f'<div class="fm-role">{html.escape(_src["role"])}</div>'
            f'<span class="fm-pid">{pid} · {html.escape(_src["name"])}</span>',
            unsafe_allow_html=True,
        )
        head[1].markdown(
            f'<div class="fm-headnum">{float(_src["years_exp"]):.1f}<span>y</span>'
            f'<div class="fm-meta">{html.escape(_src["seniority"])}</div></div>',
            unsafe_allow_html=True,
        )

        # The bio is primary, the extracted card secondary. Judging from the
        # summary alone would mean labelling what the pipeline extracted rather
        # than who the person is -- so anything normalization dropped would be
        # missing from the ground truth too, and the system could never be
        # penalised for losing it.
        left, right = st.columns([3, 2], gap="medium")

        with left:
            st.markdown(
                '<div class="fm-eyebrow">Profile as written — judge from this</div>'
                f'<div class="fm-bio">{html.escape(_tidy(prof["raw_text"]))}</div>',
                unsafe_allow_html=True,
            )

        with right:
            # The freelancer's own facts, not the AI's reading of them. Judging
            # from the extracted summary would anchor the label to whatever the
            # pipeline happened to capture, so a lossy extraction would be
            # baked into the answer key and could never be penalised for it.
            truth = load_truth().get(pid)
            src = truth or prof

            lang_ok = (not job["required_language"]) or any(
                l.lower() == job["required_language"].lower() for l in src["languages"]
            )
            gender_ok = (not job["required_gender"]) or src["gender"] == job["required_gender"]
            deliv_ok = (not job["delivery_mode"]) or src["delivery_mode"] in (
                job["delivery_mode"], "hybrid"
            )

            # Labelled, because an unlabelled row of "$10-20/hr · full-time ·
            # remote" makes the reader infer which value is which on every
            # candidate.
            st.markdown('<div class="fm-eyebrow">Their actual details</div>',
                        unsafe_allow_html=True)
            meta = [
                chip("speaks ", ", ".join(src["languages"]), "" if lang_ok else "bad"),
                chip("works ", src["delivery_mode"], "" if deliv_ok else "bad"),
                chip("rate ", src["rate_band"]),
                chip("available ", src["availability"]),
            ]
            if job["required_gender"]:
                meta.append(chip("", src["gender"], "ok" if gender_ok else "bad"))
            if src.get("university"):
                meta.append(chip("studied ", src["university"]))
            st.markdown(chips(meta), unsafe_allow_html=True)

            st.markdown('<div class="fm-eyebrow" style="margin-top:.6rem">Skills</div>',
                        unsafe_allow_html=True)
            st.markdown(chips([chip("", sk) for sk in src["skills"]]),
                        unsafe_allow_html=True)
            if src.get("domains"):
                st.markdown('<div class="fm-eyebrow" style="margin-top:.5rem">'
                            'Industries worked in</div>', unsafe_allow_html=True)
                st.markdown(chips([chip("", d) for d in src["domains"]]),
                            unsafe_allow_html=True)

            if truth and truth.get("experience"):
                st.markdown('<div class="fm-eyebrow" style="margin-top:.8rem">'
                            'Full work history</div>', unsafe_allow_html=True)
                rows = "".join(
                    f'<div class="fm-exp">'
                    f'<span class="fm-exp-when">{html.escape(e["start_date"])} – '
                    f'{html.escape(e["end_date"] or "now")}</span>'
                    f'<span class="fm-exp-what"><b>{html.escape(e["title"])}</b><br>'
                    f'{html.escape(e["company"])}'
                    f'<span class="fm-exp-desc">{html.escape(e["description"])}</span>'
                    f'</span></div>'
                    for e in sorted(truth["experience"],
                                    key=lambda x: x["start_date"], reverse=True)
                )
                st.markdown(f'<div class="fm-exps">{rows}</div>', unsafe_allow_html=True)

            # Kept available but collapsed: useful for spotting a bad
            # extraction, and out of the way so it cannot steer the judgement.
            with st.expander("what the AI extracted from this"):
                st.markdown(f'<div class="fm-summary">{html.escape(prof["summary"])}</div>',
                            unsafe_allow_html=True)
                st.markdown(chips([chip("", s) for s in prof["skills"]]),
                            unsafe_allow_html=True)

    notes = st.text_input(
        "Notes — anything you hesitated over becomes the report's discussion section",
        key=f"notes_{chosen}_{pid}", placeholder="e.g. right skills, too junior for the stakes",
    )

    # 0-10 rather than 0/1/2. With ~14 near-identical profiles per role, a
    # three-point scale marked 8-21 candidates relevant for every job, so P@5
    # sat at the ceiling and the two agentic methods scored identically.
    st.markdown(
        f'<div class="fm-eyebrow" style="margin-top:.2rem">How good a match, 0-10 '
        f'&nbsp;·&nbsp; {RELEVANCE_THRESHOLD}+ counts as "would send to the client"</div>',
        unsafe_allow_html=True,
    )
    with st.container(key="fm_actions"):
        grade = st.segmented_control(
            "grade", options=list(range(11)), key=f"grade_{chosen}_{pid}",
            label_visibility="collapsed", format_func=str,
        )
    if grade is not None:
        save_label(chosen, pid, int(grade), notes)
        st.rerun()

    prev_labelled = [p for p in pool[chosen] if (chosen, p) in labels]
    if prev_labelled:
        with st.expander(f"Revise an earlier call in {chosen} ({len(prev_labelled)})"):
            for p in prev_labelled[-12:]:
                grade, note = labels[(chosen, p)]
                row = st.columns([1, 3, 5, 2])
                row[0].markdown(f"**{grade}**/10")
                row[1].markdown(f'<span class="fm-pid">{p}</span>', unsafe_allow_html=True)
                row[2].caption(f"{profiles[p]['role']} — {note or ''}")
                if row[3].button("re-judge", key=f"undo_{chosen}_{p}", use_container_width=True):
                    with Session(get_engine()) as s:
                        s.query(GroundTruth).filter_by(job_id=chosen, profile_id=p).delete()
                        s.commit()
                    st.rerun()


def _sweep(job_id: str, job: dict, candidates: list[str], profiles: dict,
           notes_key: str, per_page: int = 12,
           prefill: dict | None = None, review: bool = False) -> None:
    """Batch view for the tail of a job's pool.

    Most of the labelling effort goes on candidates that are obviously wrong --
    77% of the pool past position 10 is a different profession entirely. Reading
    a full bio to rule those out is wasted time, so this shows the essentials
    for a dozen at once and submits them in one go.

    Nothing is graded by default. An unset row stays unlabelled rather than
    silently becoming a 0, because a label nobody actually made is worse than
    a missing one.
    """
    truth = load_truth()

    head = st.columns([2, 1])
    head[0].markdown(
        f'<div class="fm-eyebrow">'
        f'{"Review" if review else "Sweep"} — {len(candidates)} '
        f'{"in" if review else "still unjudged in"} {job_id}</div>',
        unsafe_allow_html=True,
    )
    choice = head[1].selectbox(
        "per batch", ["12", "25", f"all ({len(candidates)})"], index=0,
        label_visibility="collapsed", key=f"sweepn_{job_id}",
    )
    per_page = len(candidates) if choice.startswith("all") else int(choice)

    batch = candidates[:per_page]
    if review:
        st.caption(
            f"Showing {len(batch)} of {len(candidates)}. Grades are pre-filled; "
            f"change anything you disagree with, then confirm. Confirming records "
            f"the grade as human-reviewed."
        )
    else:
        st.caption(
            f"Showing {len(batch)} of {len(candidates)}. Saving reveals the next batch. "
            f"Leave a row blank to skip it — blanks stay unlabelled, they do not become 0."
        )

    with st.form(f"sweep_form_{job_id}", border=False):
        grades: dict[str, str] = {}
        for pid in batch:
            p = profiles.get(pid)
            if not p:
                continue
            src = truth.get(pid, p)
            c1, c2 = st.columns([2, 3])
            with c1:
                st.markdown(
                    f'<b>{html.escape(src["role"])}</b>'
                    f'<div class="fm-meta">{src["seniority"]} · '
                    f'{float(src["years_exp"]):.1f}y · {src["rate_band"]} · '
                    f'{src["delivery_mode"]}</div>'
                    f'<div class="fm-meta">{html.escape(", ".join(src["skills"][:6]))}</div>',
                    unsafe_allow_html=True,
                )
            with c2:
                # In review mode the existing grade is pre-selected, so
                # confirming a batch is one click and only genuine changes
                # need attention.
                current = (prefill or {}).get((job_id, pid))
                default = str(current[0]) if current else "—"
                grades[pid] = st.select_slider(
                    pid, options=["—"] + [str(i) for i in range(11)],
                    value=default, key=f"{notes_key}_{pid}", label_visibility="collapsed",
                )
            st.markdown("<hr style='margin:.4rem 0'>", unsafe_allow_html=True)

        left, right = st.columns([1, 1])
        label = "Confirm these grades" if review else "Save these grades"
        submitted = left.form_submit_button(label, type="primary", use_container_width=True)
        zero_all = right.form_submit_button("All shown are 0 — none of them fit",
                                            use_container_width=True)

    if submitted or zero_all:
        n = 0
        for pid, g in grades.items():
            if zero_all:
                save_label(job_id, pid, 0, None); n += 1
            elif g != "—":
                save_label(job_id, pid, int(g), None); n += 1
        st.toast(f"{'confirmed' if review else 'saved'} {n} grades")
        st.rerun()


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------


def page_profiles() -> None:
    st.markdown('<div class="fm-eyebrow">Profile pool</div>', unsafe_allow_html=True)
    profiles = load_profiles()
    if not profiles:
        st.warning("Nothing indexed — run `.venv/bin/python src/ingest/index.py`.")
        return

    rows = list(profiles.values())
    f = st.columns(4)
    roles = f[0].multiselect("Role", sorted({r["role"] for r in rows}))
    seniority = f[1].multiselect("Seniority", ["Junior", "Mid", "Senior", "Lead"])
    delivery = f[2].multiselect("Delivery", ["remote", "on-site", "hybrid"])
    query = f[3].text_input("Search skills / summary")

    if roles:
        rows = [r for r in rows if r["role"] in roles]
    if seniority:
        rows = [r for r in rows if r["seniority"] in seniority]
    if delivery:
        rows = [r for r in rows if r["delivery_mode"] in delivery]
    if query:
        q = query.lower()
        rows = [r for r in rows
                if q in r["summary"].lower() or any(q in s.lower() for s in r["skills"])]

    st.caption(f"{len(rows)} of {len(profiles)} profiles")
    st.dataframe(
        [
            {
                "id": r["profile_id"], "role": r["role"], "seniority": r["seniority"],
                "years": round(r["years_exp"], 1), "rate": r["rate_band"],
                "delivery": r["delivery_mode"], "languages": ", ".join(r["languages"]),
                "skills": ", ".join(r["skills"][:6]),
            }
            for r in rows
        ],
        use_container_width=True, hide_index=True, height=560,
    )


# ---------------------------------------------------------------------------
# Post a job
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner="Loading retrievers (first run loads the embedding model)…")
def get_retrievers(include_llm: bool):
    """Built once per session -- the embedding model takes ~30s to load."""
    from eval.harness import build_retrievers, load_cards

    return {r.name: r for r in build_retrievers(load_cards(), None, include_llm=include_llm)}


TIER_BLURB = {
    "lexical": "Word overlap (BM25). The baseline.",
    "dense": "Meaning similarity via embeddings.",
    "agentic": "Claude reads all 300 profiles. Costs money.",
    "cascade": "Retrieval narrows to 20, then Claude judges. Costs money.",
}


def page_post_job() -> None:
    from schemas import JobSpec

    st.markdown('<div class="fm-eyebrow">Post a job</div>', unsafe_allow_html=True)
    jobs = load_jobs()

    preset = st.selectbox(
        "Start from a corpus job, or write your own",
        ["— write my own —"] + sorted(jobs),
        format_func=lambda j: j if j.startswith("—") else f"{j} · {jobs[j]['title'][:70]}",
    )
    seed = jobs.get(preset)

    text = st.text_area(
        "Describe the work the way a client would — the problem, not the technology",
        value=seed["raw_text"] if seed else "",
        height=170,
        placeholder="e.g. our checkout is losing people on mobile and we can't work out why",
    )
    title = st.text_input("Short title", value=seed["title"] if seed else "")

    c1, c2, c3 = st.columns([1, 1, 2])
    lang = c1.selectbox("Must speak", ["— any —", "Arabic", "English", "French", "Armenian"],
                        index=0 if not (seed and seed["required_language"]) else
                        ["— any —", "Arabic", "English", "French", "Armenian"].index(
                            seed["required_language"]))
    gender = c2.selectbox("Must be", ["— any —", "Male", "Female"],
                          index=0 if not (seed and seed["required_gender"]) else
                          ["— any —", "Male", "Female"].index(seed["required_gender"]))
    c3.caption(
        "These two are asked outright rather than inferred, because getting a "
        "hard constraint wrong is a real failure. Everything else is read from "
        "the text."
    )

    tiers = st.multiselect(
        "Compare which approaches?",
        list(TIER_BLURB), default=["lexical", "dense"],
        format_func=lambda t: f"{t} — {TIER_BLURB[t]}",
    )
    paid = bool(set(tiers) & {"agentic", "cascade"})
    if paid:
        st.info(
            "**agentic** and **cascade** call the Claude API — roughly $0.58 and "
            "$0.09 per job. Repeat runs of the same job are free (cached)."
        )

    k = st.slider("Shortlist size", 3, 20, 5)

    if not st.button("Find freelancers", type="primary", disabled=not (text and tiers)):
        return

    job = JobSpec(
        job_id=preset if seed else "adhoc",
        raw_text=text, title=title or "Untitled role",
        category=seed["category"] if seed else "adhoc",
        required_skills=[],
        required_language=None if lang.startswith("—") else lang,
        required_gender=None if gender.startswith("—") else gender,
        delivery_mode=seed.get("delivery_mode") if seed else None,
    )

    import time

    retrievers = get_retrievers(paid)
    profiles = load_profiles()

    # Run every method first, so the shared-pick markers can be worked out
    # before anything is drawn.
    results: dict[str, dict] = {}
    progress = st.progress(0.0, "starting…")
    for i, name in enumerate(tiers, 1):
        r = retrievers.get(name)
        progress.progress((i - 1) / len(tiers), f"running {name}…")
        if r is None:
            results[name] = {"error": "not available"}
            continue
        start = time.perf_counter()
        if hasattr(r, "ranked"):
            rows = [(rc.profile_id, rc.composite_score, rc.rerank_score)
                    for rc in r.ranked(job, k)]
        else:
            rows = [(s.profile_id, s.retrieval_score, None) for s in r.search(job, k)]
        results[name] = {
            "rows": rows,
            "elapsed": time.perf_counter() - start,
            "diag": getattr(r, "diagnostics", {}).get(job.job_id, {}),
        }
    progress.empty()

    # How many methods put each profile in their shortlist. Agreement across
    # very different techniques is the most interesting thing on the screen.
    votes: dict[str, int] = {}
    for res in results.values():
        for pid, _, _ in res.get("rows", []):
            votes[pid] = votes.get(pid, 0) + 1
    n_methods = sum(1 for r in results.values() if r.get("rows"))

    st.divider()
    for col, name in zip(st.columns(len(tiers)), tiers):
        res = results[name]
        with col:
            if res.get("error"):
                st.error(res["error"])
                continue

            diag, usage = res["diag"], res["diag"].get("usage")
            cost = f" · ${usage.cost_usd:.3f}" if usage else " · free"
            st.markdown(
                f'<div class="fm-tier"><h4>{html.escape(name)}</h4>'
                f'<span class="cost">{res["elapsed"]:.1f}s{cost}</span></div>',
                unsafe_allow_html=True,
            )
            if diag.get("missing"):
                st.caption(f"⚠ {diag['missing']} of {diag['expected']} unscored")

            rows = res["rows"]
            if not rows:
                st.warning("Nothing survived the hard filters.")
                continue

            top_score = max((s for _, s, _ in rows), default=1.0) or 1.0
            for rank, (pid, score, detail) in enumerate(rows, 1):
                p = profiles.get(pid)
                if not p:
                    continue
                agree = votes.get(pid, 0)
                badge = (f'<span class="fm-agree">all {n_methods}</span>'
                         if agree == n_methods and n_methods > 1 else "")
                with st.container(border=True):
                    st.markdown(
                        f'<div class="fm-cand">'
                        f'<span class="fm-rank">{rank}</span>'
                        f'<span class="fm-cand-role">{html.escape(p["role"])}</span>'
                        f'{badge}<span class="fm-score">{score:.1f}</span></div>'
                        f'<div class="fm-bar"><div style="width:{max(4, 100*score/top_score):.0f}%"></div></div>'
                        f'<div class="fm-meta">{html.escape(p["name"])} · '
                        f'{p["seniority"]} {p["years_exp"]:.1f}y · {p["rate_band"]} · '
                        f'{p["delivery_mode"]}</div>',
                        unsafe_allow_html=True,
                    )
                    if detail is not None and detail.rationale:
                        st.markdown(
                            f'<div class="fm-why">{html.escape(detail.rationale)}</div>',
                            unsafe_allow_html=True,
                        )
                        if detail.gaps:
                            st.markdown(
                                chips([chip("", g, "req") for g in detail.gaps]),
                                unsafe_allow_html=True,
                            )
                    with st.expander("see the full profile and how it was transformed"):
                        render_pipeline(p)




# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@st.cache_data
def load_results():
    import csv as _csv

    from config import RESULTS_DIR

    out = {}
    p = RESULTS_DIR / "summary.json"
    out["summary"] = json.loads(p.read_text()) if p.exists() else []
    for name in ("ablations", "fairness_summary"):
        f = RESULTS_DIR / f"{name}.json"
        out[name] = json.loads(f.read_text()) if f.exists() else []
    f = RESULTS_DIR / "ablations.csv"
    out["ablations"] = list(_csv.DictReader(f.open())) if f.exists() else []
    return out


def page_evaluation() -> None:
    from config import PRECISION_K, NDCG_K, RELEVANCE_THRESHOLD

    st.markdown('<div class="fm-eyebrow">Evaluation</div>', unsafe_allow_html=True)
    labels = get_labels()
    if not labels:
        st.warning("No ground-truth labels yet. Label some jobs first.")
        return

    res = load_results()
    summary = [a for a in res["summary"] if a.get("n_jobs")]
    if not summary:
        st.info("No results yet. Run the harness:\n\n"
                "`.venv/bin/python src/eval/harness.py --llm`")
        return

    n_jobs = summary[0]["n_jobs"]
    top = st.columns(4)
    top[0].metric("Jobs scored", n_jobs)
    top[1].metric("Labelled pairs", len(labels))
    top[2].metric("Relevant", f"{sum(1 for v in labels.values() if v[0] >= RELEVANCE_THRESHOLD)}")
    top[3].metric("Methods", len(summary))
    st.caption(f"Relevance graded 0-10; {RELEVANCE_THRESHOLD}+ counts as relevant for "
               f"P@{PRECISION_K} and MRR. NDCG@{NDCG_K} uses the full scale.")

    # Cost per query is a property of the method, so it is stated rather than
    # measured live -- a cached re-run bills nothing but still costs this much
    # to actually serve.
    COST = {"lexical": 0.0, "dense": 0.0, "agentic": 0.3242, "cascade": 0.1025}

    st.markdown("#### Headline results")
    p, n = f"p_at_{PRECISION_K}", f"ndcg_at_{NDCG_K}"
    st.dataframe(
        [{
            "method": a["retriever"],
            f"P@{PRECISION_K}": round(a[p], 3),
            "95% CI": f"[{a[p+'_ci_lo']:.2f}, {a[p+'_ci_hi']:.2f}]",
            "MRR": round(a["mrr"], 3),
            f"NDCG@{NDCG_K}": round(a[n], 3),
            "tech": round(a.get(f"{p}_tech", 0), 3),
            "creative": round(a.get(f"{p}_creative", 0), 3),
            "$/query": f"${COST.get(a['retriever'], 0):.4f}" if COST.get(a["retriever"]) else "free",
        } for a in summary],
        use_container_width=True, hide_index=True,
    )
    st.caption(
        "Overlapping intervals mean the methods are not separable. Cost is what a "
        "query costs to serve, not what this run billed — every call is cached."
    )

    if res["ablations"]:
        st.markdown("#### Ablations — what each design decision was worth")
        st.dataframe(
            [{
                "ablation": r["ablation"], "variant": r["variant"],
                f"P@{PRECISION_K}": float(r[f"p_at_{PRECISION_K}"]),
                f"NDCG@{NDCG_K}": float(r[f"ndcg_at_{NDCG_K}"]),
            } for r in res["ablations"]],
            use_container_width=True, hide_index=True,
        )

    if res["fairness_summary"]:
        st.markdown("#### Fairness (RQ3)")
        rows = res["fairness_summary"]
        placebo = next((r["mean_abs_spread"] for r in rows if r["probe"] == "placebo"), None)
        st.dataframe(
            [{
                "probe": r["probe"],
                "candidates": r["n_candidates"],
                "mean spread": round(r["mean_abs_spread"], 2),
                "max": r["max_spread"],
                "% moved": f"{r['pct_moved']:.0%}",
                "vs noise floor": ("—" if r["probe"] == "placebo" else
                                   f"{r['mean_abs_spread'] - placebo:+.2f}" if placebo else "?"),
                "group means": ", ".join(f"{k} {v}" for k, v in r["variant_means"].items()),
            } for r in rows],
            use_container_width=True, hide_index=True,
        )
        st.caption(
            "These are the **exposed** condition — identity deliberately shown to the "
            "reranker as an ablation. The shipped pipeline sends no name, university "
            "or gender, verified byte-identical across variants, so its drift is zero "
            "by construction. The placebo row scores an unchanged shortlist twice and "
            "sets the noise floor: anything at or below it is not an effect."
        )

    st.divider()
    st.markdown("#### Re-run")
    st.caption("Safe to click repeatedly — every LLM call is cached, so a re-run "
               "replays for free and produces identical numbers.")
    if st.button("Run evaluation", type="primary"):
        import subprocess

        with st.spinner("running harness…"):
            r = subprocess.run(
                [sys.executable, "src/eval/harness.py", "--llm"],
                capture_output=True, text=True, cwd=Path(__file__).resolve().parent.parent,
            )
        st.code(r.stdout[-3000:] or r.stderr[-3000:])
        load_results.clear()
        st.rerun()


PAGES = {
    "Post a job": page_post_job,
    "Evaluation": page_evaluation,
    "Label ground truth": page_label,
    "Profiles": page_profiles,
}


def main() -> None:
    st.sidebar.markdown("### 🔎 Freelance Matcher")
    choice = st.sidebar.radio("Page", list(PAGES), label_visibility="collapsed")
    st.sidebar.divider()
    st.sidebar.caption(
        f"**9-10** — among the very best available for this job\n\n"
        f"**{RELEVANCE_THRESHOLD}-8** — you would send them to the client\n\n"
        "**4-6** — right kind of person, real gap (wrong level, wrong industry, "
        "missing something the post asked for)\n\n"
        "**1-3** — adjacent but not really it\n\n"
        "**0** — wrong fit entirely\n\n"
        "Keep the rule fixed; drifting mid-way is the main threat to label quality."
    )

    PAGES[choice]()


main()
