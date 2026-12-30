"""
Team Notebook system for agents.

All notes are shared across all agents. Each note stores the author (the agent
name that last created or updated it). Storage is handled via SQLite in a
separate database from personal notebooks.

All tools are prefixed with team_notes_ and automatically tag every operation
with a system timestamp. The author field is always updated to the calling agent.
"""
import sqlite3
import json
from datetime import datetime
from typing import List, Dict, Optional, Any
from contextlib import contextmanager
from pathlib import Path

from agent import current_agent_name

# ── Configuration ───────────────────────────────────────────────────────────
DB_PATH = Path("team_notebooks.db")
TABLE_NAME = "team_notes"

# ── Internal DB helpers ────────────────────────────────────────────────────
@contextmanager
def _get_db():
    """Yield a SQLite connection with row factory set to sqlite3.Row."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
    finally:
        conn.close()


def _init_db() -> None:
    """Ensure the team notes table exists. Called automatically on first use."""
    with _get_db() as conn:
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                title       TEXT NOT NULL,
                content     TEXT NOT NULL DEFAULT '',
                tags        TEXT DEFAULT '[]',
                author      TEXT NOT NULL,
                created_at  TEXT NOT NULL,
                updated_at  TEXT NOT NULL
            )
        """)
        # Index for fast ordering and lookups
        conn.execute(f"""
            CREATE INDEX IF NOT EXISTS idx_updated ON {TABLE_NAME}(updated_at DESC)
        """)
        conn.commit()


def _now() -> str:
    """Return ISO-8601 system timestamp string."""
    return datetime.now().isoformat(sep=" ", timespec="seconds")


def _get_agent_name() -> str:
    """Resolve the calling agent's name from the ContextVar."""
    return current_agent_name.get() or "unknown"


# Initialize schema once on import
_init_db()


# ── Public tools (team_notes_*) ─────────────────────────────────────────────

def team_notes_create(title: str, content: str = "", tags: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Create a new shared team note.

    Args:
        title (str):   The note heading. Required.
        content (str): The body text. Defaults to empty string.
        tags (list):   Optional list of string tags, e.g. ["todo", "bug"].

    Returns:
        dict: The created note record including its new id, timestamps, and author.

    Example:
        >>> team_notes_create("Project plan", "Q4 roadmap", tags=["plan", "roadmap"])
    """
    agent = _get_agent_name()
    now = _now()
    tags_json = json.dumps(tags or [])

    with _get_db() as conn:
        cur = conn.execute(
            f"""
            INSERT INTO {TABLE_NAME} (title, content, tags, author, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (title, content, tags_json, agent, now, now),
        )
        conn.commit()
        note_id = cur.lastrowid

    return {
        "id": note_id,
        "title": title,
        "content": content,
        "tags": tags or [],
        "author": agent,
        "created_at": now,
        "updated_at": now,
    }


def team_notes_read(note_id: int) -> Optional[Dict[str, Any]]:
    """
    Retrieve a single team note by its id.

    Args:
        note_id (int): The primary key of the note.

    Returns:
        dict or None: The note record, or None if not found.

    Example:
        >>> team_notes_read(3)
    """
    with _get_db() as conn:
        row = conn.execute(
            f"""
            SELECT id, title, content, tags, author, created_at, updated_at
            FROM {TABLE_NAME}
            WHERE id = ?
            LIMIT 1
            """,
            (note_id,),
        ).fetchone()

    if not row:
        return None

    return {
        "id": row["id"],
        "title": row["title"],
        "content": row["content"],
        "tags": json.loads(row["tags"]),
        "author": row["author"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def team_notes_update(
    note_id: int,
    title: Optional[str] = None,
    content: Optional[str] = None,
    tags: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Modify an existing team note. The author is updated to the calling agent.

    Only the fields you provide are changed; others remain untouched.
    The updated_at timestamp is refreshed automatically.

    Args:
        note_id (int):     The note to edit.
        title (str):       New heading (optional).
        content (str):     New body (optional).
        tags (list):       New tag list (optional).

    Returns:
        dict or None: The updated record, or None if the note does not exist.

    Example:
        >>> team_notes_update(3, content="Updated body text")
    """
    agent = _get_agent_name()

    # Build dynamic SET clause
    fields: List[str] = []
    params: List[Any] = []

    if title is not None:
        fields.append("title = ?")
        params.append(title)
    if content is not None:
        fields.append("content = ?")
        params.append(content)
    if tags is not None:
        fields.append("tags = ?")
        params.append(json.dumps(tags))

    if not fields:
        # Nothing to change — just return current record
        return team_notes_read(note_id)

    now = _now()
    fields.append("author = ?")
    params.append(agent)
    fields.append("updated_at = ?")
    params.append(now)
    params.append(note_id)

    with _get_db() as conn:
        cur = conn.execute(
            f"""
            UPDATE {TABLE_NAME}
            SET {', '.join(fields)}
            WHERE id = ?
            """,
            params,
        )
        conn.commit()
        if cur.rowcount == 0:
            return None

    return team_notes_read(note_id)


def team_notes_delete(note_id: int) -> bool:
    """
    Remove a team note permanently.

    Args:
        note_id (int): The note to remove.

    Returns:
        bool: True if deleted, False if not found.

    Example:
        >>> team_notes_delete(3)
    """
    with _get_db() as conn:
        cur = conn.execute(
            f"DELETE FROM {TABLE_NAME} WHERE id = ?",
            (note_id,),
        )
        conn.commit()
        return cur.rowcount > 0


def team_notes_list(limit: int = 50, order_by: str = "updated_at DESC") -> List[Dict[str, Any]]:
    """
    List all team notes.

    Args:
        limit (int):     Maximum rows to return (default 50).
        order_by (str):  SQL ordering clause. Default is newest first.

    Returns:
        list[dict]: All matching note records.

    Example:
        >>> team_notes_list(limit=10)
        >>> team_notes_list(order_by="created_at ASC")
    """
    # Whitelist allowed columns to prevent injection via order_by
    allowed_orders = {
        "updated_at DESC", "updated_at ASC",
        "created_at DESC", "created_at ASC",
        "id DESC", "id ASC", "title ASC", "title DESC",
    }
    if order_by not in allowed_orders:
        order_by = "updated_at DESC"

    with _get_db() as conn:
        rows = conn.execute(
            f"""
            SELECT id, title, content, tags, author, created_at, updated_at
            FROM {TABLE_NAME}
            ORDER BY {order_by}
            LIMIT ?
            """,
            (limit,),
        ).fetchall()

    return [
        {
            "id": r["id"],
            "title": r["title"],
            "content": r["content"],
            "tags": json.loads(r["tags"]),
            "author": r["author"],
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
        }
        for r in rows
    ]


def team_notes_search(query: str, limit: int = 20) -> List[Dict[str, Any]]:
    """
    Full-text search across all team note titles and contents.

    Args:
        query (str):  Search string (case-insensitive).
        limit (int):  Max results (default 20).

    Returns:
        list[dict]: Matching notes, ordered by most recently updated first.

    Example:
        >>> team_notes_search("roadmap")
    """
    pattern = f"%{query}%"
    with _get_db() as conn:
        rows = conn.execute(
            f"""
            SELECT id, title, content, tags, author, created_at, updated_at
            FROM {TABLE_NAME}
            WHERE title LIKE ? OR content LIKE ?
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (pattern, pattern, limit),
        ).fetchall()

    return [
        {
            "id": r["id"],
            "title": r["title"],
            "content": r["content"],
            "tags": json.loads(r["tags"]),
            "author": r["author"],
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
        }
        for r in rows
    ]


def team_notes_get_tags() -> List[str]:
    """
    Return every unique tag used across all team notes.

    Returns:
        list[str]: Sorted, deduplicated tag strings.

    Example:
        >>> team_notes_get_tags()
        ['bug', 'idea', 'plan', 'todo']
    """
    with _get_db() as conn:
        rows = conn.execute(
            f"SELECT tags FROM {TABLE_NAME}",
        ).fetchall()

    all_tags: set = set()
    for r in rows:
        all_tags.update(json.loads(r["tags"]))
    return sorted(all_tags)