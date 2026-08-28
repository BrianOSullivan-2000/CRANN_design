"""
Persistent comments on candidate/existing station locations.

Kept in a small SQLite file (not the in-memory session state in state.py) so notes survive
across sessions and server restarts, matching how your other tools use SQLite for anything
that needs to persist. Comments are keyed by rounded (east, north) rather than the session's
ephemeral station_id, so a note on an original network station is still there next time the
app starts, and a note on a candidate location survives even though the candidate marker
itself is only ever session-local.
"""
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path


def _db_path() -> Path:
    return Path(os.environ.get("STATION_DESIGN_COMMENTS_DB", "station_comments.db"))


def _connect():
    conn = sqlite3.connect(_db_path())
    conn.execute("""
        CREATE TABLE IF NOT EXISTS station_comments (
            east REAL NOT NULL,
            north REAL NOT NULL,
            comment TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (east, north)
        )
    """)
    return conn


def _key(east: float, north: float) -> str:
    return f"{round(east)}_{round(north)}"


def get_all_comments() -> dict:
    """Returns {"<east>_<north>": {"comment": ..., "updated_at": ...}}"""
    conn = _connect()
    try:
        rows = conn.execute(
            "SELECT east, north, comment, updated_at FROM station_comments"
        ).fetchall()
    finally:
        conn.close()
    return {
        _key(east, north): {"comment": comment, "updated_at": updated_at}
        for east, north, comment, updated_at in rows
    }


def get_comment(east: float, north: float):
    conn = _connect()
    try:
        row = conn.execute(
            "SELECT comment, updated_at FROM station_comments WHERE east=? AND north=?",
            (round(east), round(north)),
        ).fetchone()
    finally:
        conn.close()
    if row is None:
        return None
    return {"comment": row[0], "updated_at": row[1]}


def upsert_comment(east: float, north: float, comment: str) -> str:
    """Saves (or deletes, if comment is blank) the note for a location. Returns the new
    updated_at timestamp (or None if the comment was deleted)."""
    conn = _connect()
    comment = (comment or "").strip()
    try:
        if comment:
            now = datetime.now(timezone.utc).isoformat(timespec="seconds")
            conn.execute(
                """
                INSERT INTO station_comments (east, north, comment, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(east, north) DO UPDATE SET
                    comment=excluded.comment, updated_at=excluded.updated_at
                """,
                (round(east), round(north), comment, now),
            )
            conn.commit()
            return now
        else:
            conn.execute(
                "DELETE FROM station_comments WHERE east=? AND north=?",
                (round(east), round(north)),
            )
            conn.commit()
            return None
    finally:
        conn.close()
