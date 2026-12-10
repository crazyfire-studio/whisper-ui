from __future__ import annotations

import logging
import re
import sqlite3

logger = logging.getLogger(__name__)

_CREATE_INDEX_RE = re.compile(r"CREATE (?:UNIQUE )?INDEX IF NOT EXISTS (\w+)", re.IGNORECASE)
_DROP_INDEX_RE = re.compile(r"DROP INDEX IF EXISTS (\w+)", re.IGNORECASE)
_CREATE_TABLE_RE = re.compile(r"CREATE TABLE IF NOT EXISTS (\w+)", re.IGNORECASE)


# RETURNING clause requires SQLite 3.35+. recover_stale_jobs depends on it
# for atomic capture of the recovered ids (race-free vs. the older
# SELECT-then-UPDATE pattern). Failing fast on startup is preferable to
# silently downgrading to the racy fallback or producing a runtime
# OperationalError on the first stale recovery.
_MIN_SQLITE_VERSION = (3, 35, 0)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    filename TEXT NOT NULL,
    filepath TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending',
    progress REAL NOT NULL DEFAULT 0.0,
    progress_message TEXT DEFAULT '',
    language TEXT NOT NULL DEFAULT 'zh',
    model_name TEXT NOT NULL DEFAULT 'large-v3',
    num_speakers INTEGER,
    enable_diarization INTEGER NOT NULL DEFAULT 1,
    convert_to_traditional INTEGER NOT NULL DEFAULT 1,
    llm_correction_enabled INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    error TEXT,
    result_path TEXT,
    duration REAL,
    batch_id TEXT,
    batch_title TEXT,
    source_url TEXT,
    owner_id INTEGER,
    source_job_id TEXT,
    quality_warning TEXT
);

CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    is_admin INTEGER NOT NULL DEFAULT 0,
    is_active INTEGER NOT NULL DEFAULT 1,
    session_version INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_users_active_admin ON users(is_active, is_admin);
"""

_MIGRATIONS: list[str] = [
    "ALTER TABLE jobs ADD COLUMN model_name TEXT NOT NULL DEFAULT 'large-v3'",
    "ALTER TABLE jobs ADD COLUMN enable_diarization INTEGER NOT NULL DEFAULT 1",
    "ALTER TABLE jobs ADD COLUMN convert_to_traditional INTEGER NOT NULL DEFAULT 1",
    "ALTER TABLE jobs ADD COLUMN batch_id TEXT",
    "ALTER TABLE jobs ADD COLUMN source_url TEXT",
    "ALTER TABLE jobs ADD COLUMN llm_correction_enabled INTEGER NOT NULL DEFAULT 0",
    # owner_id is nullable so existing deployments with pre-auth jobs migrate
    # cleanly. Legacy rows stay NULL and remain visible only via the admin
    # /admin/jobs view (route-level filters use `WHERE owner_id = ?`, which
    # never matches NULL).
    "ALTER TABLE jobs ADD COLUMN owner_id INTEGER",
    "CREATE INDEX IF NOT EXISTS idx_jobs_owner_id ON jobs(owner_id)",
    # source_job_id links a re-transcribe version back to the root job it was
    # re-run from. Used by the job card to show a "version" badge; there is no
    # sibling-list query, so the column is left unindexed.
    "ALTER TABLE jobs ADD COLUMN source_job_id TEXT",
    # Denormalized batch display name (e.g. an expanded playlist's title).
    # Nullable: file-upload batches and pre-existing rows have none.
    "ALTER TABLE jobs ADD COLUMN batch_title TEXT",
    # Quality-gate warning for completed-but-degenerate transcripts
    # (hallucination loops). Nullable: clean jobs never set it.
    "ALTER TABLE jobs ADD COLUMN quality_warning TEXT",
    # idx_jobs_source_job_id shipped in v2.10.0-v2.11.0 and was removed from
    # this list (with its query) in v2.12.0 without a DROP, so installs that
    # upgraded through those releases still carry it. Drop it so migrated
    # and fresh schemas converge.
    "DROP INDEX IF EXISTS idx_jobs_source_job_id",
    # Hot-path indexes for the polled job list / dashboard / metrics and the
    # background sweeps, which filter on status and range-scan updated_at
    # (list_jobs_filtered, get_status_counts, daily_summary,
    # list_stale_active_job_ids) or filter on batch_id (list_jobs_by_batch).
    # owner_id is already covered by idx_jobs_owner_id. Cheap to maintain on a
    # write-light table; high-leverage as job history grows.
    "CREATE INDEX IF NOT EXISTS idx_jobs_status_updated_at ON jobs(status, updated_at)",
    "CREATE INDEX IF NOT EXISTS idx_jobs_batch_id ON jobs(batch_id)",
    # The polled per-user jobs list (list_jobs_filtered) runs
    # ``WHERE owner_id = ? [AND status = ?] ORDER BY created_at DESC`` every few
    # seconds. Without a created_at index SQLite range-scans + sorts the whole
    # owner's history on each poll; (owner_id, created_at) lets it satisfy the
    # equality filter and the ordering from the index. idx_jobs_status_updated_at
    # cannot serve this — its sort key is updated_at, not created_at.
    "CREATE INDEX IF NOT EXISTS idx_jobs_owner_created_at ON jobs(owner_id, created_at)",
    # Public transcript sharing: nullable opaque token, unique so a lookup by
    # token maps to at most one job.
    "ALTER TABLE jobs ADD COLUMN share_token TEXT",
    "CREATE UNIQUE INDEX IF NOT EXISTS idx_jobs_share_token ON jobs(share_token)",
    # API keys for programmatic /api/v1 access. Each key is stored as a
    # SHA-256 hash with a short prefix for fast lookup.
    """CREATE TABLE IF NOT EXISTS api_keys (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        key_hash TEXT NOT NULL,
        prefix TEXT NOT NULL,
        name TEXT NOT NULL DEFAULT 'default',
        is_active INTEGER NOT NULL DEFAULT 1,
        created_at TEXT NOT NULL,
        last_used_at TEXT,
        FOREIGN KEY (user_id) REFERENCES users(id)
    )""",
    "CREATE INDEX IF NOT EXISTS idx_api_keys_prefix ON api_keys(prefix)",
    "CREATE INDEX IF NOT EXISTS idx_api_keys_user_id ON api_keys(user_id)",
]


def init_db(conn: sqlite3.Connection) -> None:
    _ensure_sqlite_version()
    conn.executescript(SCHEMA_SQL)
    conn.commit()
    _run_migrations(conn)


def _ensure_sqlite_version() -> None:
    """Refuse to start when libsqlite is too old for the RETURNING clause.

    The recover_stale_jobs helper uses ``UPDATE ... RETURNING id`` so the
    recovered ids in its audit log are race-free with the UPDATE itself.
    Falling back to a SELECT-then-UPDATE pattern would silently lose that
    guarantee; raising here at startup makes a too-old deployment fail
    immediately instead of surfacing the issue only after the first
    stale recovery fires (60s into uptime by default).
    """
    current = sqlite3.sqlite_version_info[:3]
    if current < _MIN_SQLITE_VERSION:
        required = ".".join(str(p) for p in _MIN_SQLITE_VERSION)
        raise RuntimeError(
            f"Whisper-UI requires SQLite >= {required} (found {sqlite3.sqlite_version}). "
            "Upgrade the host's libsqlite3 or use the project's Docker image "
            "(python:3.13-slim ships with 3.40+)."
        )


def _run_migrations(conn: sqlite3.Connection) -> None:
    for sql in _MIGRATIONS:
        if _is_already_applied(conn, sql):
            logger.debug("schema migration already applied (skipped): %s", sql)
            continue
        try:
            conn.execute(sql)
            conn.commit()
            logger.info("schema migration applied: %s", sql)
        except sqlite3.OperationalError as e:
            if "duplicate column" in str(e).lower():
                logger.debug("schema migration already applied (skipped): %s", sql)
                continue
            raise


def _is_already_applied(conn: sqlite3.Connection, sql: str) -> bool:
    """Detect index migrations that would be silent no-ops.

    ``IF NOT EXISTS`` / ``IF EXISTS`` never raise, so without this check
    every connection (one per stage task) would re-log them as freshly
    applied — misleading INFO noise in an audit trail. Column migrations
    keep relying on the "duplicate column" error instead.
    """
    if match := _CREATE_TABLE_RE.match(sql):
        return _table_exists(conn, match.group(1))
    if match := _CREATE_INDEX_RE.match(sql):
        return _index_exists(conn, match.group(1))
    if match := _DROP_INDEX_RE.match(sql):
        return not _index_exists(conn, match.group(1))
    return False


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (name,)).fetchone()
    return row is not None


def _index_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute("SELECT 1 FROM sqlite_master WHERE type = 'index' AND name = ?", (name,)).fetchone()
    return row is not None
