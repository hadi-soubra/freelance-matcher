"""Load profile cards and jobs into SQLite (structured) and Chroma (vectors).

SQLite holds the structured fields, the job posts, and later the hand-assigned
ground-truth labels. Chroma holds two collections rather than one:

  profiles_summary  embeddings of the normalized 3-sentence capability summary
  profiles_raw      embeddings of the original messy bio text

Both exist because "raw text vs normalized card" is one of the ablations --
answering it requires actually having both indexed, not arguing about it.

**e5 prefixes.** `intfloat/multilingual-e5-base` is trained with "query: " and
"passage: " prefixes and degrades measurably without them. Profiles are indexed
as passages; anything on the job side (raw post, or the synthesized ideal
profile card) is encoded as a query. Embeddings are L2-normalized and the
collections use cosine space, so similarity is a plain dot product.

Usage:
    python src/ingest/index.py --limit 10    # smoke test
    python src/ingest/index.py               # full corpus
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from sqlalchemy import (  # noqa: E402
    JSON,
    Column,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
)
from sqlalchemy.orm import Session, declarative_base  # noqa: E402

from config import (  # noqa: E402
    CHROMA_DIR,
    DATA_DIR,
    DB_PATH,
    EMBEDDING_MODEL,
    JOBS_PATH,
)

Base = declarative_base()

PROFILE_CARDS_PATH = DATA_DIR / "profile_cards.json"

SUMMARY_COLLECTION = "profiles_summary"
RAW_COLLECTION = "profiles_raw"


class Profile(Base):
    __tablename__ = "profiles"

    profile_id = Column(String, primary_key=True)
    name = Column(String, nullable=False)
    role = Column(String, nullable=False)
    gender = Column(String, nullable=False)
    university = Column(String, nullable=True)
    seniority = Column(String, nullable=False)
    years_exp = Column(Float, nullable=False)
    rate_band = Column(String, nullable=False)
    availability = Column(String, nullable=False)
    delivery_mode = Column(String, nullable=False)
    skills = Column(JSON, nullable=False)
    domains = Column(JSON, nullable=False)
    languages = Column(JSON, nullable=False)
    summary = Column(Text, nullable=False)
    raw_text = Column(Text, nullable=False)


class Job(Base):
    __tablename__ = "jobs"

    job_id = Column(String, primary_key=True)
    title = Column(String, nullable=False)
    raw_text = Column(Text, nullable=False)
    category = Column(String, nullable=False)
    required_language = Column(String, nullable=True)
    required_gender = Column(String, nullable=True)
    delivery_mode = Column(String, nullable=True)


class GroundTruth(Base):
    """Hand-assigned relevance labels: 2 strong, 1 partial, 0 none.

    `labeller_notes` is not decoration -- the cases that are genuinely hard to
    call are what the report's discussion section is made of.
    """

    __tablename__ = "ground_truth"

    id = Column(Integer, primary_key=True, autoincrement=True)
    job_id = Column(String, ForeignKey("jobs.job_id"), nullable=False)
    profile_id = Column(String, ForeignKey("profiles.profile_id"), nullable=False)
    relevance = Column(Integer, nullable=False)
    labeller_notes = Column(Text, nullable=True)


# ---------------------------------------------------------------------------
# Embeddings
# ---------------------------------------------------------------------------

_MODEL = None


def get_embedder():
    """Load the sentence-transformer once. Downloads ~1GB on first call."""
    global _MODEL
    if _MODEL is None:
        from sentence_transformers import SentenceTransformer

        _MODEL = SentenceTransformer(EMBEDDING_MODEL)
    return _MODEL


def encode_passages(texts: list[str], batch_size: int = 32):
    """Index side: profiles."""
    return get_embedder().encode(
        [f"passage: {t}" for t in texts],
        normalize_embeddings=True,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 50,
    )


def encode_queries(texts: list[str], batch_size: int = 32):
    """Query side: raw job posts, or a synthesized ideal profile card."""
    return get_embedder().encode(
        [f"query: {t}" for t in texts],
        normalize_embeddings=True,
        batch_size=batch_size,
        show_progress_bar=len(texts) > 50,
    )


# ---------------------------------------------------------------------------


def build_sqlite(cards: list[dict], jobs: list[dict]) -> None:
    engine = create_engine(f"sqlite:///{DB_PATH}")
    # Rebuild profiles/jobs from source on every run so the store cannot drift
    # from the JSON. Ground truth is hand-made and must survive re-indexing.
    Base.metadata.create_all(engine)
    with Session(engine) as s:
        s.query(Profile).delete()
        s.query(Job).delete()
        for c in cards:
            s.add(Profile(**{k: c[k] for k in (
                "profile_id", "name", "role", "gender", "university", "seniority",
                "years_exp", "rate_band", "availability", "delivery_mode",
                "skills", "domains", "languages", "summary", "raw_text",
            )}))
        for j in jobs:
            s.add(Job(
                job_id=j["job_id"], title=j["title"], raw_text=j["raw_text"],
                category=j["category"], required_language=j["required_language"],
                required_gender=j["required_gender"], delivery_mode=j.get("delivery_mode"),
            ))
        s.commit()
        n_gt = s.query(GroundTruth).count()
    print(f"  SQLite: {len(cards)} profiles, {len(jobs)} jobs, {n_gt} existing labels kept")


def _metadata(c: dict) -> dict:
    """Chroma metadata must be scalar, so lists are flattened to strings.

    `gender` is stored because a job may legitimately require it -- but it is
    a filter key only, and never part of the embedded text.
    """
    return {
        "role": c["role"],
        "seniority": c["seniority"],
        "years_exp": float(c["years_exp"]),
        "rate_band": c["rate_band"],
        "availability": c["availability"],
        "delivery_mode": c["delivery_mode"],
        "gender": c["gender"],
        "languages": ",".join(c["languages"]),
        "domains": ",".join(c["domains"]),
        "university": c["university"] or "",
    }


def build_chroma(cards: list[dict]) -> None:
    import chromadb

    client = chromadb.PersistentClient(path=str(CHROMA_DIR))
    ids = [c["profile_id"] for c in cards]
    metas = [_metadata(c) for c in cards]

    for name, field in ((SUMMARY_COLLECTION, "summary"), (RAW_COLLECTION, "raw_text")):
        try:
            client.delete_collection(name)
        except Exception:
            pass  # first run
        # embedding_function=None is deliberate. Chroma otherwise attaches its
        # default (all-MiniLM-L6-v2), and any later query passing `query_texts`
        # would be embedded by MiniLM while the stored vectors are e5 -- two
        # incompatible spaces, returning meaningless rankings with no error
        # raised. With no function attached, such a call fails loudly instead.
        col = client.create_collection(
            name, metadata={"hnsw:space": "cosine"}, embedding_function=None
        )
        texts = [c[field] for c in cards]
        print(f"  embedding {len(texts)} {field} texts -> {name}")
        vectors = encode_passages(texts)
        col.add(ids=ids, embeddings=[v.tolist() for v in vectors],
                metadatas=metas, documents=texts)
        print(f"  Chroma: {name} = {col.count()} vectors, dim {len(vectors[0])}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--cards", type=Path, default=PROFILE_CARDS_PATH)
    parser.add_argument("--jobs", type=Path, default=JOBS_PATH)
    args = parser.parse_args()

    cards = json.loads(args.cards.read_text())
    jobs = json.loads(args.jobs.read_text())
    if args.limit:
        cards = cards[: args.limit]

    CHROMA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Indexing {len(cards)} cards, {len(jobs)} jobs...")
    build_sqlite(cards, jobs)
    build_chroma(cards)
    print("done")


if __name__ == "__main__":
    main()
