"""SQLite database: schema, small migrations and the audit log."""

import json
import sqlite3
from datetime import datetime

from config import DB_PATH, SUCCESS_CLASSES, risk_level


def now():
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


SCHEMA = """
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    full_name TEXT NOT NULL,
    email TEXT,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL CHECK (role IN ('student', 'faculty', 'admin')),
    active INTEGER NOT NULL DEFAULT 1,
    must_change_password INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    last_login TEXT
);
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT,
    user_id INTEGER,
    role TEXT,
    student_label TEXT,
    batch_id TEXT,
    inputs_json TEXT,
    predicted TEXT,
    probabilities_json TEXT,
    success REAL,
    risk TEXT,
    model_name TEXT,
    model_trained_at TEXT,
    detail_json TEXT
);
CREATE TABLE IF NOT EXISTS audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at TEXT NOT NULL,
    user_id INTEGER,
    username TEXT,
    action TEXT NOT NULL,
    detail TEXT,
    ip TEXT
);
CREATE TABLE IF NOT EXISTS login_attempts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT,
    ip TEXT,
    created_at TEXT NOT NULL,
    success INTEGER NOT NULL
);
"""

# Columns that older versions of EduGuard did not have.
PREDICTION_COLUMNS = {
    "user_id": "INTEGER", "success": "REAL", "risk": "TEXT",
    "model_name": "TEXT", "model_trained_at": "TEXT", "detail_json": "TEXT",
}

INDEXES = """
CREATE INDEX IF NOT EXISTS idx_pred_user ON predictions(user_id);
CREATE INDEX IF NOT EXISTS idx_pred_created ON predictions(created_at);
CREATE INDEX IF NOT EXISTS idx_pred_batch ON predictions(batch_id);
CREATE INDEX IF NOT EXISTS idx_pred_risk ON predictions(risk);
CREATE INDEX IF NOT EXISTS idx_audit_created ON audit_log(created_at);
CREATE INDEX IF NOT EXISTS idx_attempts ON login_attempts(username, created_at);
"""


def init_db():
    with connect() as conn:
        conn.executescript(SCHEMA)
        have = {r["name"] for r in conn.execute("PRAGMA table_info(predictions)")}
        for name, ddl in PREDICTION_COLUMNS.items():
            if name not in have:
                conn.execute(f"ALTER TABLE predictions ADD COLUMN {name} {ddl}")
        conn.executescript(INDEXES)
        # fill risk/success for rows written by an older version
        old = conn.execute(
            "SELECT id, probabilities_json FROM predictions WHERE risk IS NULL").fetchall()
        for row in old:
            try:
                probs = json.loads(row["probabilities_json"] or "{}")
            except ValueError:
                continue
            success = sum(probs.get(k, 0.0) for k in SUCCESS_CLASSES)
            conn.execute("UPDATE predictions SET success = ?, risk = ? WHERE id = ?",
                         (success, risk_level(success), row["id"]))


def audit(conn, action, detail="", user=None, ip=None, username=None):
    """Write one audit-log line. `user` is a user dict (or None)."""
    conn.execute(
        "INSERT INTO audit_log (created_at, user_id, username, action, detail, ip) VALUES (?,?,?,?,?,?)",
        (now(), user["id"] if user else None,
         user["username"] if user else username, action, detail, ip))
