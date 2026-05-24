"""
db/schema.py
============
SQLite schema and manager for the surveillance feedback loop.

Tables:
  alerts          — every generated alert with full context
  feedback        — human feedback events (correct / false_alarm / wrong_label)
  training_pairs  — accumulated (image_path, label) pairs ready for LoRA
  prompt_versions — versioned SYSTEM_REASONER prompt history
  false_alarm_patterns — detected patterns in false alarms for prompt evolution
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional


DB_PATH = Path(__file__).parent / "surveillance.db"


# ═══════════════════════════════════════════════════════════════════════════════
# SCHEMA
# ═══════════════════════════════════════════════════════════════════════════════

DDL = """
CREATE TABLE IF NOT EXISTS alerts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT    NOT NULL DEFAULT (datetime('now')),
    video_path      TEXT    NOT NULL,
    burst_start     REAL    NOT NULL,
    burst_end       REAL    NOT NULL,
    anomaly_score   INTEGER NOT NULL,
    crime_type      TEXT    NOT NULL,
    confidence      TEXT    NOT NULL,
    justification   TEXT,
    video_summary   TEXT,
    frame_paths     TEXT,   -- JSON list of saved frame image paths
    full_payload    TEXT,   -- full JSON export from pipeline
    telegram_msg_id TEXT,   -- so we can edit/pin the message after feedback
    telegram_chat_id TEXT,
    alert_sent_via  TEXT    -- JSON list: ["telegram", "email", "sms"]
);

CREATE TABLE IF NOT EXISTS feedback (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT    NOT NULL DEFAULT (datetime('now')),
    alert_id        INTEGER NOT NULL REFERENCES alerts(id),
    feedback_type   TEXT    NOT NULL CHECK(feedback_type IN ('correct','false_alarm','wrong_label')),
    corrected_label TEXT,   -- only set when feedback_type='wrong_label'
    reviewer        TEXT,   -- telegram username or 'system'
    notes           TEXT
);

CREATE TABLE IF NOT EXISTS training_pairs (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT    NOT NULL DEFAULT (datetime('now')),
    alert_id        INTEGER NOT NULL REFERENCES alerts(id),
    frame_path      TEXT    NOT NULL,
    bboxes          TEXT,   -- JSON
    correct_label   TEXT    NOT NULL,   -- the ground-truth crime_type
    anomaly_score   INTEGER NOT NULL,
    used_in_batch   INTEGER NOT NULL DEFAULT 0,  -- 1 = already used in a LoRA run
    batch_id        TEXT    -- which LoRA run consumed this pair
);

CREATE TABLE IF NOT EXISTS prompt_versions (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT    NOT NULL DEFAULT (datetime('now')),
    version         TEXT    NOT NULL,
    system_describer TEXT   NOT NULL,
    system_reasoner TEXT    NOT NULL,
    change_reason   TEXT,
    false_alarm_rate REAL,  -- measured rate that triggered this evolution
    performance_notes TEXT
);

CREATE TABLE IF NOT EXISTS false_alarm_patterns (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT    NOT NULL DEFAULT (datetime('now')),
    pattern_key     TEXT    NOT NULL,  -- e.g. 'loading_dock_high_motion'
    description     TEXT    NOT NULL,
    occurrence_count INTEGER NOT NULL DEFAULT 1,
    injected_into_prompt INTEGER NOT NULL DEFAULT 0,
    example_alert_ids TEXT  -- JSON list
);

CREATE TABLE IF NOT EXISTS lora_batches (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at      TEXT    NOT NULL DEFAULT (datetime('now')),
    batch_id        TEXT    NOT NULL UNIQUE,
    n_pairs         INTEGER NOT NULL,
    base_model      TEXT    NOT NULL,
    adapter_path    TEXT,
    status          TEXT    NOT NULL DEFAULT 'queued',  -- queued/running/done/failed
    metrics         TEXT    -- JSON: loss, eval_accuracy, etc.
);

CREATE INDEX IF NOT EXISTS idx_feedback_alert ON feedback(alert_id);
CREATE INDEX IF NOT EXISTS idx_training_used  ON training_pairs(used_in_batch);
CREATE INDEX IF NOT EXISTS idx_alerts_score   ON alerts(anomaly_score);
"""


# ═══════════════════════════════════════════════════════════════════════════════
# MANAGER
# ═══════════════════════════════════════════════════════════════════════════════

class DB:
    def __init__(self, path: Path = DB_PATH):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._init()

    # ── Connection helper ────────────────────────────────────────────────────

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init(self):
        with self.connect() as conn:
            conn.executescript(DDL)

    # ── Alert CRUD ───────────────────────────────────────────────────────────

    def insert_alert(
        self,
        video_path: str,
        burst_start: float,
        burst_end: float,
        anomaly_score: int,
        crime_type: str,
        confidence: str,
        justification: str,
        video_summary: str,
        frame_paths: list[str],
        full_payload: dict,
        telegram_msg_id: Optional[str] = None,
        telegram_chat_id: Optional[str] = None,
        alert_sent_via: Optional[list[str]] = None,
    ) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """INSERT INTO alerts
                   (video_path, burst_start, burst_end, anomaly_score, crime_type,
                    confidence, justification, video_summary, frame_paths, full_payload,
                    telegram_msg_id, telegram_chat_id, alert_sent_via)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    video_path, burst_start, burst_end, anomaly_score, crime_type,
                    confidence, justification, video_summary,
                    json.dumps(frame_paths), json.dumps(full_payload),
                    telegram_msg_id, telegram_chat_id,
                    json.dumps(alert_sent_via or []),
                ),
            )
            return cur.lastrowid

    def update_alert_telegram(self, alert_id: int, msg_id: str, chat_id: str):
        with self.connect() as conn:
            conn.execute(
                "UPDATE alerts SET telegram_msg_id=?, telegram_chat_id=? WHERE id=?",
                (msg_id, chat_id, alert_id),
            )

    def get_alert(self, alert_id: int) -> Optional[dict]:
        with self.connect() as conn:
            row = conn.execute("SELECT * FROM alerts WHERE id=?", (alert_id,)).fetchone()
            return dict(row) if row else None

    def get_recent_alerts(self, limit: int = 50) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM alerts ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
            return [dict(r) for r in rows]

    # ── Feedback CRUD ────────────────────────────────────────────────────────

    def insert_feedback(
        self,
        alert_id: int,
        feedback_type: str,
        corrected_label: Optional[str] = None,
        reviewer: str = "system",
        notes: Optional[str] = None,
    ) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """INSERT INTO feedback
                   (alert_id, feedback_type, corrected_label, reviewer, notes)
                   VALUES (?,?,?,?,?)""",
                (alert_id, feedback_type, corrected_label, reviewer, notes),
            )
            return cur.lastrowid

    def get_feedback_for_alert(self, alert_id: int) -> list[dict]:
        with self.connect() as conn:
            rows = conn.execute(
                "SELECT * FROM feedback WHERE alert_id=? ORDER BY created_at",
                (alert_id,),
            ).fetchall()
            return [dict(r) for r in rows]

    def get_false_alarms(self, limit: int = 200) -> list[dict]:
        """Return alerts that received 'false_alarm' feedback."""
        with self.connect() as conn:
            rows = conn.execute(
                """SELECT a.*, f.feedback_type, f.created_at as feedback_at
                   FROM alerts a
                   JOIN feedback f ON f.alert_id = a.id
                   WHERE f.feedback_type = 'false_alarm'
                   ORDER BY f.created_at DESC LIMIT ?""",
                (limit,),
            ).fetchall()
            return [dict(r) for r in rows]

    def false_alarm_rate(self, window_days: int = 7) -> float:
        """Compute false alarm rate over last N days."""
        with self.connect() as conn:
            total = conn.execute(
                """SELECT COUNT(*) FROM alerts
                   WHERE created_at > datetime('now', ?)""",
                (f"-{window_days} days",),
            ).fetchone()[0]
            false = conn.execute(
                """SELECT COUNT(DISTINCT f.alert_id) FROM feedback f
                   JOIN alerts a ON a.id = f.alert_id
                   WHERE f.feedback_type = 'false_alarm'
                   AND a.created_at > datetime('now', ?)""",
                (f"-{window_days} days",),
            ).fetchone()[0]
            return false / total if total else 0.0

    # ── Training pairs ───────────────────────────────────────────────────────

    def insert_training_pair(
        self,
        alert_id: int,
        frame_path: str,
        bboxes: list,
        correct_label: str,
        anomaly_score: int,
    ) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """INSERT INTO training_pairs
                   (alert_id, frame_path, bboxes, correct_label, anomaly_score)
                   VALUES (?,?,?,?,?)""",
                (alert_id, frame_path, json.dumps(bboxes), correct_label, anomaly_score),
            )
            return cur.lastrowid

    def get_pending_training_pairs(self, min_pairs: int = 50) -> list[dict]:
        """Return unused training pairs if we have enough for a batch."""
        with self.connect() as conn:
            count = conn.execute(
                "SELECT COUNT(*) FROM training_pairs WHERE used_in_batch=0"
            ).fetchone()[0]
            if count < min_pairs:
                return []
            rows = conn.execute(
                "SELECT * FROM training_pairs WHERE used_in_batch=0 ORDER BY created_at"
            ).fetchall()
            return [dict(r) for r in rows]

    def mark_training_pairs_used(self, pair_ids: list[int], batch_id: str):
        with self.connect() as conn:
            conn.executemany(
                "UPDATE training_pairs SET used_in_batch=1, batch_id=? WHERE id=?",
                [(batch_id, pid) for pid in pair_ids],
            )

    # ── Prompt versions ──────────────────────────────────────────────────────

    def insert_prompt_version(
        self,
        version: str,
        system_describer: str,
        system_reasoner: str,
        change_reason: str,
        false_alarm_rate: float,
    ) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                """INSERT INTO prompt_versions
                   (version, system_describer, system_reasoner, change_reason, false_alarm_rate)
                   VALUES (?,?,?,?,?)""",
                (version, system_describer, system_reasoner, change_reason, false_alarm_rate),
            )
            return cur.lastrowid

    def get_latest_prompt(self) -> Optional[dict]:
        with self.connect() as conn:
            row = conn.execute(
                "SELECT * FROM prompt_versions ORDER BY created_at DESC LIMIT 1"
            ).fetchone()
            return dict(row) if row else None

    # ── LoRA batches ─────────────────────────────────────────────────────────

    def insert_lora_batch(self, batch_id: str, n_pairs: int, base_model: str) -> int:
        with self.connect() as conn:
            cur = conn.execute(
                "INSERT INTO lora_batches (batch_id, n_pairs, base_model) VALUES (?,?,?)",
                (batch_id, n_pairs, base_model),
            )
            return cur.lastrowid

    def update_lora_batch(
        self,
        batch_id: str,
        status: str,
        adapter_path: Optional[str] = None,
        metrics: Optional[dict] = None,
    ):
        with self.connect() as conn:
            conn.execute(
                """UPDATE lora_batches
                   SET status=?, adapter_path=?, metrics=?
                   WHERE batch_id=?""",
                (status, adapter_path, json.dumps(metrics or {}), batch_id),
            )

    # ── Stats ────────────────────────────────────────────────────────────────

    def stats(self) -> dict:
        with self.connect() as conn:
            total_alerts = conn.execute("SELECT COUNT(*) FROM alerts").fetchone()[0]
            total_feedback = conn.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
            pending_pairs = conn.execute(
                "SELECT COUNT(*) FROM training_pairs WHERE used_in_batch=0"
            ).fetchone()[0]
            lora_runs = conn.execute(
                "SELECT COUNT(*) FROM lora_batches WHERE status='done'"
            ).fetchone()[0]
            prompt_versions = conn.execute(
                "SELECT COUNT(*) FROM prompt_versions"
            ).fetchone()[0]
        return {
            "total_alerts": total_alerts,
            "total_feedback": total_feedback,
            "pending_training_pairs": pending_pairs,
            "lora_runs_completed": lora_runs,
            "prompt_versions": prompt_versions,
            "false_alarm_rate_7d": round(self.false_alarm_rate(7), 3),
        }