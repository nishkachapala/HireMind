"""Day 3 - Phase 1: Append-only SQLite persistence (hiring_results & reasoning_logs)."""

from __future__ import annotations

import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.config import OUTPUTS_DIR, ensure_directories
from src.storage.logger import redact_sensitive_text

DB_FILE = OUTPUTS_DIR / "hiremind.db"


def init_db(db_path: Optional[Path] = None) -> Path:
    """Initialize SQLite database with hiring_results and reasoning_logs tables."""
    ensure_directories()
    target = db_path or DB_FILE
    with sqlite3.connect(target, timeout=15.0) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS hiring_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                candidate_id TEXT NOT NULL,
                job_id TEXT NOT NULL,
                fit_level TEXT,
                decision TEXT,
                timestamp TEXT NOT NULL,
                needs_human_review INTEGER NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reasoning_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                record_id TEXT NOT NULL,
                agent_step TEXT NOT NULL,
                reasoning_text TEXT NOT NULL,
                timestamp TEXT NOT NULL
            )
            """
        )
        conn.commit()
    return target


def append_reasoning_log(
    record_id: str,
    agent_step: str,
    reasoning_text: str,
    db_path: Optional[Path] = None,
) -> None:
    """Append one agent-step row to reasoning_logs (never overwrites prior history)."""
    target = init_db(db_path)
    ts = datetime.now(timezone.utc).isoformat()
    safe_text = redact_sensitive_text(reasoning_text)
    with sqlite3.connect(target, timeout=15.0) as conn:
        conn.execute(
            """
            INSERT INTO reasoning_logs (record_id, agent_step, reasoning_text, timestamp)
            VALUES (?, ?, ?, ?)
            """,
            (str(record_id), str(agent_step), safe_text, ts),
        )
        conn.commit()


def append_hiring_result(
    candidate_id: str,
    job_id: str,
    fit_level: str,
    decision: str,
    needs_human_review: bool,
    db_path: Optional[Path] = None,
) -> None:
    """Append one terminal hiring result row to hiring_results."""
    target = init_db(db_path)
    ts = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(target, timeout=15.0) as conn:
        conn.execute(
            """
            INSERT INTO hiring_results (
                candidate_id, job_id, fit_level, decision, timestamp, needs_human_review
            )
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                str(candidate_id),
                str(job_id),
                str(fit_level or ""),
                str(decision or ""),
                ts,
                1 if needs_human_review else 0,
            ),
        )
        conn.commit()


def fetch_hiring_results(
    candidate_id: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Read hiring_results rows for verification and UI history display."""
    target = init_db(db_path)
    with sqlite3.connect(target, timeout=15.0) as conn:
        conn.row_factory = sqlite3.Row
        if candidate_id:
            rows = conn.execute(
                "SELECT * FROM hiring_results WHERE candidate_id = ? ORDER BY id ASC",
                (candidate_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM hiring_results ORDER BY id ASC"
            ).fetchall()
    return [dict(r) for r in rows]


def fetch_reasoning_logs(
    record_id: Optional[str] = None,
    db_path: Optional[Path] = None,
) -> List[Dict[str, Any]]:
    """Read reasoning_logs rows in chronological insertion order."""
    target = init_db(db_path)
    with sqlite3.connect(target, timeout=15.0) as conn:
        conn.row_factory = sqlite3.Row
        if record_id:
            rows = conn.execute(
                "SELECT * FROM reasoning_logs WHERE record_id = ? ORDER BY id ASC",
                (record_id,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM reasoning_logs ORDER BY id ASC"
            ).fetchall()
    return [dict(r) for r in rows]
