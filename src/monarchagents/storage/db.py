"""SQLite schema and connection helpers for MonarchAgents (7 core tables)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

DEFAULT_DB_PATH = Path("runs") / "monarch.sqlite"

TABLES = (
    "agents",
    "positions",
    "tasks",
    "checklists",
    "memorials",
    "messages",
    "costs",
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS agents (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    adapter_type TEXT NOT NULL, -- 'cli' or 'api'
    config_json TEXT NOT NULL DEFAULT '{}',
    status TEXT NOT NULL DEFAULT 'active',
    notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS positions (
    id TEXT PRIMARY KEY,
    title_key TEXT NOT NULL,
    scope TEXT NOT NULL,
    reports_to TEXT NOT NULL, -- 'cabinet' or 'monarch'
    agent_id TEXT,
    tools_json TEXT NOT NULL DEFAULT '[]',
    budget_limit REAL,
    status TEXT NOT NULL DEFAULT 'active', -- active | suspended | dismissed
    history_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    FOREIGN KEY (agent_id) REFERENCES agents(id)
);

CREATE TABLE IF NOT EXISTS tasks (
    id TEXT PRIMARY KEY,
    parent_id TEXT,
    edict TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'drafted',
    position_id TEXT,
    rejection_count INTEGER NOT NULL DEFAULT 0,
    rejection_threshold INTEGER NOT NULL DEFAULT 3,
    budget_limit REAL,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (position_id) REFERENCES positions(id)
);

CREATE TABLE IF NOT EXISTS checklists (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    items_json TEXT NOT NULL DEFAULT '[]',
    confirmed INTEGER NOT NULL DEFAULT 0,
    user_notes TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (task_id) REFERENCES tasks(id)
);

CREATE TABLE IF NOT EXISTS memorials (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    position_id TEXT,
    content TEXT NOT NULL,
    verdict TEXT NOT NULL DEFAULT 'pending', -- pending | approved | rejected
    reason TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    FOREIGN KEY (task_id) REFERENCES tasks(id)
);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    task_id TEXT NOT NULL,
    from_role TEXT NOT NULL,
    to_role TEXT NOT NULL,
    channel TEXT NOT NULL DEFAULT 'cabinet', -- direct | cabinet
    content TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (task_id) REFERENCES tasks(id)
);

CREATE TABLE IF NOT EXISTS costs (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    task_id TEXT NOT NULL,
    agent_id TEXT,
    model TEXT NOT NULL DEFAULT '',
    seconds REAL NOT NULL DEFAULT 0.0,
    input_tokens INTEGER,
    output_tokens INTEGER,
    created_at TEXT NOT NULL
);
"""


def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open a SQLite connection with row_factory enabled."""
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path | str = DEFAULT_DB_PATH) -> Path:
    """Initialize the MonarchAgents SQLite database with all 7 tables."""
    path = Path(db_path)
    with get_connection(path) as conn:
        conn.executescript(_SCHEMA_SQL)
        conn.commit()
    return path
