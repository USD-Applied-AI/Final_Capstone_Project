"""SQLite persistence: document registry, pipeline runs, agent steps, and LLM call ledger."""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

import pandas as pd

from .config import DATA_DIR

DEFAULT_DB = DATA_DIR / "clinready.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    doc_id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    file_type TEXT,
    file_sha256 TEXT,
    text_sha256 TEXT,
    minhash TEXT,
    size_bytes INTEGER,
    pages INTEGER,
    doc_type TEXT,
    nct_id TEXT,
    title TEXT,
    status TEXT,              -- processing | approved | remediate | rejected | duplicate | failed
    decision TEXT,
    readiness_score REAL,
    classic_score REAL,
    context_score REAL,
    n_chunks INTEGER DEFAULT 0,
    vectorized INTEGER DEFAULT 0,
    duplicate_of TEXT,
    supersedes TEXT,
    metadata_json TEXT,
    report_json TEXT,
    reviewer_note TEXT,
    created_at REAL,
    updated_at REAL
);
CREATE INDEX IF NOT EXISTS ix_doc_file_sha ON documents(file_sha256);
CREATE INDEX IF NOT EXISTS ix_doc_text_sha ON documents(text_sha256);

CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    doc_id TEXT,
    filename TEXT,
    started_at REAL,
    finished_at REAL,
    duration_ms REAL,
    status TEXT,              -- running | completed | failed
    decision TEXT,
    llm_provider TEXT,
    config_json TEXT,
    error TEXT
);

CREATE TABLE IF NOT EXISTS agent_steps (
    step_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    agent TEXT,
    seq INTEGER,
    status TEXT,              -- ok | skipped | warning | error
    started_at REAL,
    finished_at REAL,
    duration_ms REAL,
    summary TEXT,
    details_json TEXT
);
CREATE INDEX IF NOT EXISTS ix_steps_run ON agent_steps(run_id);

CREATE TABLE IF NOT EXISTS llm_calls (
    call_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    doc_id TEXT,
    agent TEXT,
    purpose TEXT,
    provider TEXT,
    model TEXT,
    prompt_tokens INTEGER,
    completion_tokens INTEGER,
    total_tokens INTEGER,
    cost_usd REAL,
    latency_ms REAL,
    success INTEGER,
    error TEXT,
    prompt_preview TEXT,
    response_preview TEXT,
    ts REAL
);
CREATE INDEX IF NOT EXISTS ix_calls_run ON llm_calls(run_id);

CREATE TABLE IF NOT EXISTS savings (
    saving_id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT,
    doc_id TEXT,
    reused_doc_id TEXT,
    avoided_cost_usd REAL,
    avoided_chunks INTEGER,
    ts REAL
);
"""


def new_id(prefix: str) -> str:
    """Create a short random identifier with a prefix, e.g. 'run_3f2a...'."""
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


class Store:
    """Thread-safe thin wrapper around a SQLite database."""

    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path else DEFAULT_DB
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        with self.conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def conn(self) -> Iterator[sqlite3.Connection]:
        """Context manager yielding a committed SQLite connection (serialised by a lock)."""
        with self._lock:
            con = sqlite3.connect(self.path, timeout=30)
            con.row_factory = sqlite3.Row
            try:
                yield con
                con.commit()
            finally:
                con.close()

    # ---------- generic ----------
    def execute(self, sql: str, params: tuple | dict = ()) -> None:
        """Execute one SQL statement."""
        with self.conn() as c:
            c.execute(sql, params)

    def query(self, sql: str, params: tuple | dict = ()) -> list[dict]:
        """Run a SELECT and return rows as dicts."""
        with self.conn() as c:
            return [dict(r) for r in c.execute(sql, params).fetchall()]

    def df(self, sql: str, params: tuple | dict = ()) -> pd.DataFrame:
        """Run a SELECT and return a pandas DataFrame."""
        with self.conn() as c:
            return pd.read_sql_query(sql, c, params=params)

    # ---------- documents ----------
    def upsert_document(self, doc: dict) -> None:
        """Insert or update a registry row (JSON fields are serialised automatically)."""
        doc = dict(doc)
        now = time.time()
        doc.setdefault("created_at", now)
        doc["updated_at"] = now
        for key in ("metadata_json", "report_json"):
            if key in doc and not isinstance(doc[key], (str, type(None))):
                doc[key] = json.dumps(doc[key], default=str)
        cols = ", ".join(doc)
        placeholders = ", ".join(f":{k}" for k in doc)
        updates = ", ".join(f"{k}=excluded.{k}" for k in doc if k not in ("doc_id", "created_at"))
        self.execute(
            f"INSERT INTO documents ({cols}) VALUES ({placeholders}) "
            f"ON CONFLICT(doc_id) DO UPDATE SET {updates}",
            doc,
        )

    def get_document(self, doc_id: str) -> dict | None:
        """Return one document with its decoded metadata and report, or None."""
        rows = self.query("SELECT * FROM documents WHERE doc_id=?", (doc_id,))
        return _decode_doc(rows[0]) if rows else None

    def find_by_hash(self, column: str, value: str) -> dict | None:
        """Return the oldest non-duplicate document with the given file or text hash."""
        assert column in ("file_sha256", "text_sha256")
        rows = self.query(
            f"SELECT * FROM documents WHERE {column}=? AND status NOT IN ('failed','duplicate') "
            "ORDER BY created_at LIMIT 1",
            (value,),
        )
        return _decode_doc(rows[0]) if rows else None

    def documents_with_minhash(self) -> list[dict]:
        """Documents that carry a MinHash signature (candidates for near-duplicate search)."""
        return self.query(
            "SELECT doc_id, filename, nct_id, doc_type, minhash, vectorized, status FROM documents "
            "WHERE minhash IS NOT NULL AND status NOT IN ('failed','duplicate')"
        )

    def list_documents(self) -> pd.DataFrame:
        """All registry rows, newest first."""
        return self.df("SELECT * FROM documents ORDER BY created_at DESC")

    def delete_document(self, doc_id: str) -> None:
        """Remove a document from the registry."""
        self.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))

    # ---------- runs / steps ----------
    def start_run(self, run_id: str, filename: str, provider: str, config: dict) -> None:
        """Record the start of a pipeline run with its configuration snapshot."""
        self.execute(
            "INSERT INTO runs (run_id, filename, started_at, status, llm_provider, config_json) "
            "VALUES (?,?,?,?,?,?)",
            (run_id, filename, time.time(), "running", provider, json.dumps(config, default=str)),
        )

    def finish_run(self, run_id: str, doc_id: str | None, status: str, decision: str | None,
                   error: str | None = None) -> None:
        """Record the end, status, decision and duration of a pipeline run."""
        now = time.time()
        started = self.query("SELECT started_at FROM runs WHERE run_id=?", (run_id,))
        dur = (now - started[0]["started_at"]) * 1000 if started else None
        self.execute(
            "UPDATE runs SET doc_id=?, finished_at=?, duration_ms=?, status=?, decision=?, error=? "
            "WHERE run_id=?",
            (doc_id, now, dur, status, decision, error, run_id),
        )

    def add_step(self, run_id: str, agent: str, seq: int, status: str, started_at: float,
                 finished_at: float, summary: str, details: dict) -> None:
        """Append one agent step (status, timing, summary, details) to a run's trace."""
        self.execute(
            "INSERT INTO agent_steps (run_id, agent, seq, status, started_at, finished_at, duration_ms, "
            "summary, details_json) VALUES (?,?,?,?,?,?,?,?,?)",
            (run_id, agent, seq, status, started_at, finished_at, (finished_at - started_at) * 1000,
             summary, json.dumps(details, default=str)),
        )

    def run_steps(self, run_id: str) -> list[dict]:
        """All trace steps of a run, in execution order."""
        rows = self.query("SELECT * FROM agent_steps WHERE run_id=? ORDER BY seq", (run_id,))
        for r in rows:
            r["details"] = json.loads(r.pop("details_json") or "{}")
        return rows

    # ---------- llm calls ----------
    def log_llm_call(self, rec: dict[str, Any]) -> None:
        """Append one LLM/model call (tokens, cost, latency, previews) to the ledger."""
        rec = dict(rec)
        rec.setdefault("ts", time.time())
        cols = ", ".join(rec)
        self.execute(f"INSERT INTO llm_calls ({cols}) VALUES ({', '.join('?' * len(rec))})",
                     tuple(rec.values()))

    def run_cost(self, run_id: str) -> float:
        """Total LLM cost of a run in USD."""
        rows = self.query("SELECT COALESCE(SUM(cost_usd),0) AS c FROM llm_calls WHERE run_id=?", (run_id,))
        return float(rows[0]["c"])

    def doc_processing_cost(self, doc_id: str) -> float:
        """Total LLM cost of all runs that produced a document."""
        rows = self.query(
            "SELECT COALESCE(SUM(l.cost_usd),0) AS c FROM llm_calls l JOIN runs r ON l.run_id=r.run_id "
            "WHERE r.doc_id=?", (doc_id,))
        return float(rows[0]["c"])

    def log_saving(self, run_id: str, doc_id: str, reused_doc_id: str, cost: float, chunks: int) -> None:
        """Record the processing cost and chunks avoided by reusing a duplicate."""
        self.execute(
            "INSERT INTO savings (run_id, doc_id, reused_doc_id, avoided_cost_usd, avoided_chunks, ts) "
            "VALUES (?,?,?,?,?,?)", (run_id, doc_id, reused_doc_id, cost, chunks, time.time()))


def _decode_doc(row: dict) -> dict:
    row = dict(row)
    for key in ("metadata_json", "report_json"):
        if row.get(key):
            try:
                row[key[:-5]] = json.loads(row[key])
            except json.JSONDecodeError:
                row[key[:-5]] = {}
        else:
            row[key[:-5]] = {}
    return row
