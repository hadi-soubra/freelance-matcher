"""SQLite-backed cache for LLM responses.

Two jobs:

1. **Cost.** The eval harness gets re-run dozens of times while metrics are
   being debugged. Without a cache that is both expensive and slow.
2. **Determinism.** Sampling parameters were removed on Claude Opus 5
   (`temperature` returns a 400), so identical inputs are *not* guaranteed to
   produce identical outputs. Replaying from cache is what makes a re-run
   reproducible.

The **full raw response** is cached, never the parsed object -- so a parsing
bug can be fixed and everything re-scored without re-billing. Token usage is
cached alongside it, so replayed runs still report truthful cost/latency
numbers in the results table rather than zeros.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from config import (
    CACHE_DB_PATH,
    PRICE_CACHE_READ_MULTIPLIER,
    PRICE_CACHE_WRITE_MULTIPLIER,
    PRICE_INPUT_PER_MTOK,
    PRICE_OUTPUT_PER_MTOK,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS llm_cache (
    cache_key         TEXT PRIMARY KEY,
    prompt_version    TEXT NOT NULL,
    model             TEXT NOT NULL,
    node_name         TEXT NOT NULL,
    input_hash        TEXT NOT NULL,
    raw_response      TEXT NOT NULL,
    input_tokens      INTEGER NOT NULL DEFAULT 0,
    output_tokens     INTEGER NOT NULL DEFAULT 0,
    cache_read_tokens INTEGER NOT NULL DEFAULT 0,
    cache_write_tokens INTEGER NOT NULL DEFAULT 0,
    latency_ms        REAL NOT NULL DEFAULT 0,
    created_at        TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_llm_cache_node ON llm_cache(node_name);
"""


@dataclass
class Usage:
    """Token counts and latency for one LLM call."""

    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    latency_ms: float = 0.0

    @property
    def cost_usd(self) -> float:
        """Estimated USD cost, honouring cache read/write multipliers."""
        return (
            self.input_tokens * PRICE_INPUT_PER_MTOK
            + self.cache_write_tokens * PRICE_INPUT_PER_MTOK * PRICE_CACHE_WRITE_MULTIPLIER
            + self.cache_read_tokens * PRICE_INPUT_PER_MTOK * PRICE_CACHE_READ_MULTIPLIER
            + self.output_tokens * PRICE_OUTPUT_PER_MTOK
        ) / 1_000_000


@dataclass
class CallResult:
    """One LLM call's raw response plus its usage, however it was obtained."""

    raw_response: dict[str, Any]
    usage: Usage
    from_cache: bool

    @property
    def text(self) -> str:
        """First text block of the response, unparsed.

        Kept separate from schema validation on purpose: callers validate this
        themselves, so a validation fix never requires a re-bill.
        """
        for block in self.raw_response.get("content", []):
            if block.get("type") == "text":
                return block.get("text", "")
        return ""


@dataclass
class CacheStats:
    """Two cost figures, deliberately kept apart.

    `usage_by_node` accumulates every call including replays, because what a
    query *costs to run* is a property of the method and is what RQ2 reports.
    `billed_by_node` counts only cache misses -- the money this particular run
    actually spent. Conflating them makes a fully cached re-run look like it
    charged full price.
    """

    hits: int = 0
    misses: int = 0
    usage_by_node: dict[str, Usage] = field(default_factory=dict)
    billed_by_node: dict[str, Usage] = field(default_factory=dict)

    @property
    def total(self) -> int:
        return self.hits + self.misses

    @property
    def cost_usd(self) -> float:
        """What these queries cost to run, replays included."""
        return sum(u.cost_usd for u in self.usage_by_node.values())

    @property
    def billed_usd(self) -> float:
        """What this run actually spent."""
        return sum(u.cost_usd for u in self.billed_by_node.values())


class LLMCache:
    """Keyed on (prompt_version, model, node_name, input_hash).

    Bumping PROMPT_VERSION in agent/prompts.py invalidates every entry that
    used the old prompt, which is the intended behaviour -- a changed prompt is
    a different experiment.
    """

    def __init__(self, db_path: Path = CACHE_DB_PATH) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(db_path)
        self.conn.executescript(_SCHEMA)
        self.conn.commit()
        self.stats = CacheStats()

    @staticmethod
    def make_key(
        prompt_version: str, model: str, node_name: str, payload: dict[str, Any]
    ) -> tuple[str, str]:
        """Return (cache_key, input_hash). Payload is sorted so key order in
        the request dict can never silently produce a cache miss."""
        input_hash = hashlib.sha256(
            json.dumps(payload, sort_keys=True, default=str).encode()
        ).hexdigest()
        cache_key = hashlib.sha256(
            f"{prompt_version}|{model}|{node_name}|{input_hash}".encode()
        ).hexdigest()
        return cache_key, input_hash

    def get(self, cache_key: str) -> CallResult | None:
        row = self.conn.execute(
            """SELECT raw_response, input_tokens, output_tokens,
                      cache_read_tokens, cache_write_tokens, latency_ms
               FROM llm_cache WHERE cache_key = ?""",
            (cache_key,),
        ).fetchone()
        if row is None:
            return None
        raw, in_tok, out_tok, cr_tok, cw_tok, latency = row
        return CallResult(
            raw_response=json.loads(raw),
            usage=Usage(in_tok, out_tok, cr_tok, cw_tok, latency),
            from_cache=True,
        )

    def put(
        self,
        cache_key: str,
        prompt_version: str,
        model: str,
        node_name: str,
        input_hash: str,
        raw_response: dict[str, Any],
        usage: Usage,
    ) -> None:
        self.conn.execute(
            """INSERT OR REPLACE INTO llm_cache
               (cache_key, prompt_version, model, node_name, input_hash,
                raw_response, input_tokens, output_tokens, cache_read_tokens,
                cache_write_tokens, latency_ms, created_at)
               VALUES (?,?,?,?,?,?,?,?,?,?,?, datetime('now'))""",
            (
                cache_key,
                prompt_version,
                model,
                node_name,
                input_hash,
                json.dumps(raw_response, default=str),
                usage.input_tokens,
                usage.output_tokens,
                usage.cache_read_tokens,
                usage.cache_write_tokens,
                usage.latency_ms,
            ),
        )
        self.conn.commit()

    def _record(self, node_name: str, usage: Usage, hit: bool) -> None:
        if hit:
            self.stats.hits += 1
        else:
            self.stats.misses += 1
        targets = [self.stats.usage_by_node]
        if not hit:
            targets.append(self.stats.billed_by_node)
        for store in targets:
            agg = store.setdefault(node_name, Usage())
            agg.input_tokens += usage.input_tokens
            agg.output_tokens += usage.output_tokens
            agg.cache_read_tokens += usage.cache_read_tokens
            agg.cache_write_tokens += usage.cache_write_tokens
            agg.latency_ms += usage.latency_ms

    def call(
        self,
        client: Any,
        node_name: str,
        prompt_version: str,
        **kwargs: Any,
    ) -> CallResult:
        """Cache-aware `client.messages.create(**kwargs)`.

        On a hit nothing is sent to the API. On a miss the full response is
        stored before being returned.
        """
        model = kwargs.get("model", "")
        cache_key, input_hash = self.make_key(prompt_version, model, node_name, kwargs)

        cached = self.get(cache_key)
        if cached is not None:
            self._record(node_name, cached.usage, hit=True)
            return cached

        start = time.perf_counter()
        response = client.messages.create(**kwargs)
        latency_ms = (time.perf_counter() - start) * 1000

        raw = json.loads(response.to_json())
        u = response.usage
        usage = Usage(
            input_tokens=getattr(u, "input_tokens", 0) or 0,
            output_tokens=getattr(u, "output_tokens", 0) or 0,
            cache_read_tokens=getattr(u, "cache_read_input_tokens", 0) or 0,
            cache_write_tokens=getattr(u, "cache_creation_input_tokens", 0) or 0,
            latency_ms=latency_ms,
        )

        self.put(
            cache_key, prompt_version, model, node_name, input_hash, raw, usage
        )
        self._record(node_name, usage, hit=False)
        return CallResult(raw_response=raw, usage=usage, from_cache=False)

    @property
    def billed_usd(self) -> float:
        """What this run actually spent, excluding replays."""
        return self.stats.billed_usd

    def close(self) -> None:
        self.conn.close()
