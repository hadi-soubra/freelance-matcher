"""Streamlit interface.

Built incrementally: a page appears once the thing behind it actually works,
never stubbed ahead of time.

    .venv/bin/streamlit run src/app.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))

from sqlalchemy import create_engine  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from config import DB_PATH  # noqa: E402
from eval.pool import POOL_PATH  # noqa: E402
from ingest.index import GroundTruth, Job, Profile  # noqa: E402

st.set_page_config(page_title="Freelance Matcher", layout="wide")


@st.cache_resource
def get_engine():
    return create_engine(f"sqlite:///{DB_PATH}")


@st.cache_data
def load_profiles() -> dict[str, dict]:
    with Session(get_engine()) as s:
        return {
            p.profile_id: {
                c.name: getattr(p, c.name) for c in Profile.__table__.columns
            }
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
    if not POOL_PATH.exists():
        return {}
    return json.loads(POOL_PATH.read_text())


def get_labels() -> dict[tuple[str, str], tuple[int, str | None]]:
    """Deliberately not cached -- it changes on every click."""
    with Session(get_engine()) as s:
        return {
            (g.job_id, g.profile_id): (g.relevance, g.labeller_notes)
            for g in s.query(GroundTruth).all()
        }


def save_label(job_id: str, profile_id: str, relevance: int, notes: str | None) -> None:
    """Upsert, so revisiting a pair corrects it rather than double-counting."""
    with Session(get_engine()) as s:
        existing = (
            s.query(GroundTruth)
            .filter_by(job_id=job_id, profile_id=profile_id)
            .one_or_none()
        )
        if existing:
            existing.relevance = relevance
            existing.labeller_notes = notes or None
        else:
            s.add(GroundTruth(
                job_id=job_id, profile_id=profile_id,
                relevance=relevance, labeller_notes=notes or None,
            ))
        s.commit()


# ---------------------------------------------------------------------------
# Labelling
# ---------------------------------------------------------------------------


def page_label() -> None:
    st.title("Label ground truth")
    pool_data = load_pool()
    if not pool_data:
        st.warning(
            "No pool yet. Build it first:\n\n"
            "`.venv/bin/python src/eval/pool.py`"
        )
        return

    pool = pool_data["pool"]
    profiles, jobs, labels = load_profiles(), load_jobs(), get_labels()

    total = sum(len(v) for v in pool.values())
    done = sum(1 for jid, pids in pool.items() for p in pids if (jid, p) in labels)
    st.progress(done / total if total else 0.0, f"{done} / {total} pairs labelled")

    st.caption(
        f"Pooled from: {', '.join(pool_data['retrievers'])} "
        f"(top {pool_data['depth']} each). Profiles no retriever surfaced count as 0."
    )

    job_ids = sorted(pool)
    remaining = [j for j in job_ids if any((j, p) not in labels for p in pool[j])]
    default_job = remaining[0] if remaining else job_ids[0]

    if "job_idx" not in st.session_state:
        st.session_state.job_idx = job_ids.index(default_job)

    col_a, col_b = st.columns([3, 1])
    with col_a:
        chosen = st.selectbox(
            "Job", job_ids, index=st.session_state.job_idx,
            format_func=lambda j: (
                f"{j} [{jobs[j]['category']}] "
                f"{sum(1 for p in pool[j] if (j, p) in labels)}/{len(pool[j])} "
                f"- {jobs[j]['title'][:55]}"
            ),
        )
        st.session_state.job_idx = job_ids.index(chosen)
    with col_b:
        skip_done = st.checkbox("Hide labelled", value=True)

    job = jobs[chosen]
    st.subheader(job["title"])
    st.write(job["raw_text"])

    hard = []
    if job["required_language"]:
        hard.append(f"language: **{job['required_language']}**")
    if job["required_gender"]:
        hard.append(f"gender: **{job['required_gender']}**")
    if job["delivery_mode"]:
        hard.append(f"delivery: **{job['delivery_mode']}** (soft)")
    if hard:
        st.caption("Client requirements - " + " | ".join(hard))

    st.divider()

    candidates = [p for p in pool[chosen] if not (skip_done and (chosen, p) in labels)]
    if not candidates:
        st.success("This job is fully labelled.")
        return

    pid = candidates[0]
    prof = profiles.get(pid)
    if prof is None:
        st.error(f"{pid} missing from the profile store - re-run ingest/index.py")
        return

    left, right = st.columns([2, 1])
    with left:
        st.markdown(f"### {prof['role']}  ·  `{pid}`")
        st.write(prof["summary"])
        with st.expander("Original bio"):
            st.write(prof["raw_text"])
    with right:
        st.metric("Experience", f"{prof['years_exp']:.1f} y", prof["seniority"])
        st.write(f"**Rate** {prof['rate_band']}")
        st.write(f"**Availability** {prof['availability']}")
        st.write(f"**Works** {prof['delivery_mode']}")
        st.write(f"**Languages** {', '.join(prof['languages'])}")
        st.write(f"**Domains** {', '.join(prof['domains'])}")
        st.write(f"**Skills** {', '.join(prof['skills'])}")

    prev = labels.get((chosen, pid))
    notes = st.text_input(
        "Notes (edge cases here become the report's discussion section)",
        value=(prev[1] if prev else "") or "",
        key=f"notes_{chosen}_{pid}",
    )

    st.caption(f"{len(candidates)} left in this job")
    b2, b1, b0 = st.columns(3)
    if b2.button("2 - strong match", use_container_width=True, type="primary"):
        save_label(chosen, pid, 2, notes)
        st.rerun()
    if b1.button("1 - partial", use_container_width=True):
        save_label(chosen, pid, 1, notes)
        st.rerun()
    if b0.button("0 - no match", use_container_width=True):
        save_label(chosen, pid, 0, notes)
        st.rerun()


# ---------------------------------------------------------------------------
# Profiles
# ---------------------------------------------------------------------------


def page_profiles() -> None:
    st.title("Profiles")
    profiles = load_profiles()
    if not profiles:
        st.warning("Nothing indexed yet. Run `.venv/bin/python src/ingest/index.py`.")
        return

    rows = list(profiles.values())
    c1, c2, c3 = st.columns(3)
    roles = c1.multiselect("Role", sorted({r["role"] for r in rows}))
    seniority = c2.multiselect("Seniority", ["Junior", "Mid", "Senior", "Lead"])
    delivery = c3.multiselect("Delivery", ["remote", "on-site", "hybrid"])

    if roles:
        rows = [r for r in rows if r["role"] in roles]
    if seniority:
        rows = [r for r in rows if r["seniority"] in seniority]
    if delivery:
        rows = [r for r in rows if r["delivery_mode"] in delivery]

    st.caption(f"{len(rows)} of {len(profiles)} profiles")
    st.dataframe(
        [
            {
                "id": r["profile_id"], "name": r["name"], "role": r["role"],
                "seniority": r["seniority"], "years": r["years_exp"],
                "rate": r["rate_band"], "delivery": r["delivery_mode"],
                "languages": ", ".join(r["languages"]),
                "skills": ", ".join(r["skills"][:5]),
            }
            for r in rows
        ],
        use_container_width=True, hide_index=True,
    )


PAGES = {"Label ground truth": page_label, "Profiles": page_profiles}


def main() -> None:
    st.sidebar.title("Freelance Matcher")
    choice = st.sidebar.radio("Page", list(PAGES))
    st.sidebar.caption(
        "Post a Job and Evaluation appear once the retrieval tiers and "
        "ground-truth labels exist."
    )
    PAGES[choice]()


main()
