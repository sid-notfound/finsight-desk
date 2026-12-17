"""Persistence for documents, chunks, events, runs, briefs, feedback and the model cache.

Two backends share one interface and the same SQL:

* `PostgresStore` for Neon, with pgvector for filing chunks and past briefs.
* `SqliteStore` for local development, tests and the zero-config demo.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any, Iterable

import numpy as np

from .config import Settings

_TABLES = """
CREATE TABLE IF NOT EXISTS meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY, ticker TEXT NOT NULL, title TEXT NOT NULL, source TEXT NOT NULL,
    url TEXT, published TEXT NOT NULL, n_pages INTEGER NOT NULL, ingested_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY, doc_id TEXT NOT NULL, ticker TEXT NOT NULL, page INTEGER NOT NULL,
    ord INTEGER NOT NULL, published TEXT NOT NULL, text TEXT NOT NULL, embedding {vec} NOT NULL);
CREATE INDEX IF NOT EXISTS chunks_ticker ON chunks (ticker, published);
CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY, ticker TEXT NOT NULL, day TEXT NOT NULL, kind TEXT NOT NULL,
    origin TEXT NOT NULL, payload TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY, event_id TEXT NOT NULL, ticker TEXT NOT NULL, day TEXT NOT NULL,
    mode TEXT NOT NULL, status TEXT NOT NULL, urgent INTEGER NOT NULL DEFAULT 0,
    urgent_reasons TEXT NOT NULL DEFAULT '[]', model TEXT, model_calls INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0, brief TEXT, critic TEXT, trace TEXT NOT NULL DEFAULT '[]',
    error TEXT, started_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS briefs (
    brief_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, event_id TEXT NOT NULL, ticker TEXT NOT NULL,
    day TEXT NOT NULL, status TEXT NOT NULL, brief TEXT NOT NULL, summary TEXT NOT NULL,
    reviewer TEXT, created_at TEXT NOT NULL, embedding {vec} NOT NULL);
CREATE TABLE IF NOT EXISTS feedback (
    feedback_id TEXT PRIMARY KEY, run_id TEXT NOT NULL, ticker TEXT NOT NULL, day TEXT NOT NULL,
    action TEXT NOT NULL, reason TEXT NOT NULL, detail TEXT NOT NULL, created_at TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS llm_cache (
    cache_key TEXT PRIMARY KEY, model TEXT NOT NULL, response TEXT NOT NULL, created_at TEXT NOT NULL);
"""


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _iso(d: date | str | None) -> str | None:
    if d is None:
        return None
    return d.isoformat() if isinstance(d, date) else str(d)


class Store:
    """Shared logic. Subclasses implement `_execute`, `_query` and vector handling."""

    dialect = "base"
    vec_type = "TEXT"

    # ---- low level -------------------------------------------------------
    def _execute(self, sql: str, params: Iterable[Any] = ()) -> None:
        raise NotImplementedError

    def _query(self, sql: str, params: Iterable[Any] = ()) -> list[dict]:
        raise NotImplementedError

    def _vec_param(self, v: np.ndarray) -> Any:
        raise NotImplementedError

    def _vec_load(self, raw: Any) -> np.ndarray:
        raise NotImplementedError

    def init_schema(self) -> None:
        for stmt in _TABLES.format(vec=self.vec_type).split(";"):
            if stmt.strip():
                self._execute(stmt)

    # ---- meta ------------------------------------------------------------
    def get_meta(self, key: str) -> str | None:
        rows = self._query("SELECT value FROM meta WHERE key = ?", (key,))
        return rows[0]["value"] if rows else None

    def set_meta(self, key: str, value: str) -> None:
        self._execute(
            "INSERT INTO meta (key, value) VALUES (?, ?) ON CONFLICT (key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def check_embedder(self, name: str) -> None:
        """Vectors from different embedders are not comparable; refuse to mix them."""
        current = self.get_meta("embedder")
        if current is None:
            self.set_meta("embedder", name)
        elif current != name:
            raise RuntimeError(
                f"Database was indexed with embedder {current!r} but {name!r} is configured. "
                "Re-run scripts/ingest_filings.py --reset or change FINSIGHT_EMBEDDER."
            )

    # ---- documents and chunks -------------------------------------------
    def upsert_document(self, doc: dict) -> None:
        self._execute(
            """INSERT INTO documents (doc_id, ticker, title, source, url, published, n_pages, ingested_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)
               ON CONFLICT (doc_id) DO UPDATE SET ticker = excluded.ticker, title = excluded.title,
               source = excluded.source, url = excluded.url, published = excluded.published,
               n_pages = excluded.n_pages, ingested_at = excluded.ingested_at""",
            (doc["doc_id"], doc["ticker"], doc["title"], doc["source"], doc.get("url"),
             _iso(doc["published"]), doc["n_pages"], now_iso()),
        )

    def list_documents(self, ticker: str | None = None, as_of: date | None = None) -> list[dict]:
        sql, params = "SELECT * FROM documents WHERE 1 = 1", []
        if ticker:
            sql += " AND ticker = ?"
            params.append(ticker)
        if as_of:
            sql += " AND published <= ?"
            params.append(_iso(as_of))
        return self._query(sql + " ORDER BY published, doc_id", params)

    def get_document(self, doc_id: str) -> dict | None:
        rows = self._query("SELECT * FROM documents WHERE doc_id = ?", (doc_id,))
        return rows[0] if rows else None

    def replace_chunks(self, doc_id: str, ticker: str, published: date | str, chunks: list[dict], vectors: np.ndarray) -> None:
        self._execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
        for ch, vec in zip(chunks, vectors):
            self._execute(
                "INSERT INTO chunks (chunk_id, doc_id, ticker, page, ord, published, text, embedding) "
                f"VALUES (?, ?, ?, ?, ?, ?, ?, {self._vec_placeholder()})",
                (ch["chunk_id"], doc_id, ticker, ch["page"], ch["ord"], _iso(published), ch["text"], self._vec_param(vec)),
            )

    def count_chunks(self) -> int:
        return int(self._query("SELECT COUNT(*) AS n FROM chunks")[0]["n"])

    def get_chunk(self, chunk_id: str) -> dict | None:
        rows = self._query(
            "SELECT c.chunk_id, c.doc_id, c.page, c.ord, c.text, c.published, d.title, d.url, d.source "
            "FROM chunks c JOIN documents d ON d.doc_id = c.doc_id WHERE c.chunk_id = ?",
            (chunk_id,),
        )
        return rows[0] if rows else None

    def page_text(self, doc_id: str, page: int) -> str:
        rows = self._query("SELECT text FROM chunks WHERE doc_id = ? AND page = ? ORDER BY ord", (doc_id, page))
        return "\n".join(r["text"] for r in rows)

    def search_chunks(self, ticker: str, qvec: np.ndarray, as_of: date | None, k: int = 8) -> list[dict]:
        raise NotImplementedError

    # ---- events ------------------------------------------------------------
    def upsert_event(self, event: dict, origin: str) -> bool:
        """Insert an event; returns False if it already existed."""
        if self.get_event(event["event_id"]):
            return False
        self._execute(
            "INSERT INTO events (event_id, ticker, day, kind, origin, payload, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
            (event["event_id"], event["ticker"], _iso(event["date"]), event["kind"], origin, json.dumps(event, default=str), now_iso()),
        )
        return True

    def get_event(self, event_id: str) -> dict | None:
        rows = self._query("SELECT payload FROM events WHERE event_id = ?", (event_id,))
        return json.loads(rows[0]["payload"]) if rows else None

    def list_events(self, ticker: str | None = None, limit: int = 200) -> list[dict]:
        sql, params = "SELECT payload, origin FROM events", []
        if ticker:
            sql += " WHERE ticker = ?"
            params.append(ticker)
        rows = self._query(sql + f" ORDER BY day DESC, event_id LIMIT {int(limit)}", params)
        return [{**json.loads(r["payload"]), "origin": r["origin"]} for r in rows]

    # ---- runs ----------------------------------------------------------------
    _RUN_JSON = ("urgent_reasons", "brief", "critic", "trace")

    def upsert_run(self, run: dict) -> None:
        row = dict(run)
        for key in self._RUN_JSON:
            if key in row and not isinstance(row[key], str) and row[key] is not None:
                row[key] = json.dumps(row[key], default=str)
        row.setdefault("urgent_reasons", "[]")
        row.setdefault("trace", "[]")
        row["urgent"] = int(bool(row.get("urgent", 0)))
        row["updated_at"] = now_iso()
        existing = self._query("SELECT run_id, started_at FROM runs WHERE run_id = ?", (row["run_id"],))
        row["started_at"] = existing[0]["started_at"] if existing else row.get("started_at", now_iso())
        cols = ["run_id", "event_id", "ticker", "day", "mode", "status", "urgent", "urgent_reasons", "model",
                "model_calls", "cost_usd", "brief", "critic", "trace", "error", "started_at", "updated_at"]
        values = [row.get(c) for c in cols]
        values[cols.index("day")] = _iso(row.get("day"))
        values[cols.index("model_calls")] = row.get("model_calls") or 0
        values[cols.index("cost_usd")] = row.get("cost_usd") or 0.0
        updates = ", ".join(f"{c} = excluded.{c}" for c in cols if c not in ("run_id", "started_at"))
        self._execute(
            f"INSERT INTO runs ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))}) "
            f"ON CONFLICT (run_id) DO UPDATE SET {updates}",
            values,
        )

    def _load_run(self, r: dict) -> dict:
        out = dict(r)
        for key in self._RUN_JSON:
            if out.get(key):
                out[key] = json.loads(out[key])
        out["urgent"] = bool(out["urgent"])
        return out

    def get_run(self, run_id: str) -> dict | None:
        rows = self._query("SELECT * FROM runs WHERE run_id = ?", (run_id,))
        return self._load_run(rows[0]) if rows else None

    def list_runs(self, status: str | None = None, ticker: str | None = None, limit: int = 200) -> list[dict]:
        sql, params = "SELECT * FROM runs WHERE 1 = 1", []
        if status:
            sql += " AND status = ?"
            params.append(status)
        if ticker:
            sql += " AND ticker = ?"
            params.append(ticker)
        rows = self._query(sql + f" ORDER BY urgent DESC, updated_at DESC LIMIT {int(limit)}", params)
        return [self._load_run(r) for r in rows]

    # ---- briefs and feedback (memory) -------------------------------------
    def save_brief(self, *, run_id: str, event_id: str, ticker: str, day: date | str, status: str,
                   brief: dict, summary: str, reviewer: str, vector: np.ndarray) -> str:
        brief_id = f"B-{uuid.uuid4().hex[:10]}"
        self._execute(
            "INSERT INTO briefs (brief_id, run_id, event_id, ticker, day, status, brief, summary, reviewer, created_at, embedding) "
            f"VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, {self._vec_placeholder()})",
            (brief_id, run_id, event_id, ticker, _iso(day), status, json.dumps(brief, default=str), summary,
             reviewer, now_iso(), self._vec_param(vector)),
        )
        return brief_id

    def list_briefs(self, ticker: str | None = None, status: str | None = None) -> list[dict]:
        sql, params = "SELECT brief_id, run_id, event_id, ticker, day, status, brief, summary, reviewer, created_at FROM briefs WHERE 1 = 1", []
        if ticker:
            sql += " AND ticker = ?"
            params.append(ticker)
        if status:
            sql += " AND status = ?"
            params.append(status)
        rows = self._query(sql + " ORDER BY day DESC", params)
        return [{**r, "brief": json.loads(r["brief"])} for r in rows]

    def search_briefs(self, ticker: str, before: date, qvec: np.ndarray, k: int = 3) -> list[dict]:
        raise NotImplementedError

    def add_feedback(self, *, run_id: str, ticker: str, day: date | str, action: str, reason: str, detail: dict) -> str:
        fid = f"F-{uuid.uuid4().hex[:10]}"
        self._execute(
            "INSERT INTO feedback (feedback_id, run_id, ticker, day, action, reason, detail, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (fid, run_id, ticker, _iso(day), action, reason, json.dumps(detail, default=str), now_iso()),
        )
        return fid

    def list_feedback(self, ticker: str, before: date | None = None) -> list[dict]:
        sql, params = "SELECT * FROM feedback WHERE ticker = ?", [ticker]
        if before:
            sql += " AND day < ?"
            params.append(_iso(before))
        rows = self._query(sql + " ORDER BY created_at DESC", params)
        return [{**r, "detail": json.loads(r["detail"])} for r in rows]

    # ---- model response cache ---------------------------------------------
    def cache_get(self, key: str) -> dict | None:
        rows = self._query("SELECT model, response FROM llm_cache WHERE cache_key = ?", (key,))
        return {"model": rows[0]["model"], "response": json.loads(rows[0]["response"])} if rows else None

    def cache_put(self, key: str, model: str, response: dict) -> None:
        self._execute(
            "INSERT INTO llm_cache (cache_key, model, response, created_at) VALUES (?, ?, ?, ?) "
            "ON CONFLICT (cache_key) DO UPDATE SET model = excluded.model, response = excluded.response",
            (key, model, json.dumps(response), now_iso()),
        )

    def _vec_placeholder(self) -> str:
        return "?"

    def reset(self) -> None:
        for t in ("chunks", "documents", "events", "runs", "briefs", "feedback", "llm_cache", "meta"):
            self._execute(f"DELETE FROM {t}")


class SqliteStore(Store):
    dialect = "sqlite"
    vec_type = "BLOB"

    def __init__(self, path: Path | str) -> None:
        if str(path) != ":memory:":
            Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._lock = threading.RLock()
        self.init_schema()

    def _execute(self, sql, params=()):
        with self._lock:
            self._conn.execute(sql, tuple(params))
            self._conn.commit()

    def _query(self, sql, params=()):
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, tuple(params)).fetchall()]

    def _vec_param(self, v):
        return np.asarray(v, dtype=np.float32).tobytes()

    def _vec_load(self, raw):
        return np.frombuffer(raw, dtype=np.float32)

    def _rank(self, rows: list[dict], qvec: np.ndarray, k: int) -> list[dict]:
        if not rows:
            return []
        mat = np.vstack([self._vec_load(r.pop("embedding")) for r in rows])
        scores = mat @ np.asarray(qvec, dtype=np.float32)
        order = np.argsort(-scores)[:k]
        return [{**rows[i], "score": float(scores[i])} for i in order]

    def search_chunks(self, ticker, qvec, as_of, k=8):
        sql = ("SELECT c.chunk_id, c.doc_id, c.page, c.ord, c.text, c.published, c.embedding, d.title, d.url, d.source "
               "FROM chunks c JOIN documents d ON d.doc_id = c.doc_id WHERE c.ticker = ?")
        params: list[Any] = [ticker]
        if as_of:
            sql += " AND c.published <= ?"
            params.append(_iso(as_of))
        return self._rank(self._query(sql, params), qvec, k)

    def search_briefs(self, ticker, before, qvec, k=3):
        rows = self._query(
            "SELECT brief_id, run_id, event_id, day, status, brief, summary, embedding FROM briefs "
            "WHERE ticker = ? AND day < ?",
            (ticker, _iso(before)),
        )
        return [{**r, "brief": json.loads(r["brief"])} for r in self._rank(rows, qvec, k)]


class PostgresStore(Store):
    dialect = "postgres"
    vec_type = "vector(384)"

    def __init__(self, url: str) -> None:
        import psycopg
        from psycopg.rows import dict_row

        self._conn = psycopg.connect(url, autocommit=True, row_factory=dict_row)
        self._lock = threading.RLock()
        self._execute("CREATE EXTENSION IF NOT EXISTS vector")
        self.init_schema()

    @staticmethod
    def _pg(sql: str) -> str:
        return sql.replace("?", "%s")

    def _execute(self, sql, params=()):
        with self._lock:
            self._conn.execute(self._pg(sql), tuple(params))

    def _query(self, sql, params=()):
        with self._lock:
            return list(self._conn.execute(self._pg(sql), tuple(params)).fetchall())

    def _vec_param(self, v):
        return "[" + ",".join(f"{x:.6f}" for x in np.asarray(v, dtype=np.float32)) + "]"

    def _vec_placeholder(self):
        return "?::vector"

    def search_chunks(self, ticker, qvec, as_of, k=8):
        sql = ("SELECT c.chunk_id, c.doc_id, c.page, c.ord, c.text, c.published, d.title, d.url, d.source, "
               "1 - (c.embedding <=> ?::vector) AS score FROM chunks c JOIN documents d ON d.doc_id = c.doc_id "
               "WHERE c.ticker = ?")
        q = self._vec_param(qvec)
        params: list[Any] = [q, ticker]
        if as_of:
            sql += " AND c.published <= ?"
            params.append(_iso(as_of))
        sql += " ORDER BY c.embedding <=> ?::vector LIMIT ?"
        params += [q, k]
        return [{**r, "score": float(r["score"])} for r in self._query(sql, params)]

    def search_briefs(self, ticker, before, qvec, k=3):
        q = self._vec_param(qvec)
        rows = self._query(
            "SELECT brief_id, run_id, event_id, day, status, brief, summary, 1 - (embedding <=> ?::vector) AS score "
            "FROM briefs WHERE ticker = ? AND day < ? ORDER BY embedding <=> ?::vector LIMIT ?",
            (q, ticker, _iso(before), q, k),
        )
        return [{**r, "brief": json.loads(r["brief"]), "score": float(r["score"])} for r in rows]


def open_store(settings: Settings) -> Store:
    if settings.use_postgres:
        return PostgresStore(settings.database_url)
    return SqliteStore(settings.sqlite_path)
