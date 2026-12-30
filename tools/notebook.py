"""
Personal Notebook system for agents.

Each agent has its own isolated notes based on their name from the shared
current_agent_name ContextVar (imported from agent.py). Storage is handled
via SQLite so no extra files are created per agent or per note.

All tools are prefixed with notebook_ and automatically tag every operation
with a system timestamp. Agents never see or manage other agents' notes.
"""
import sqlite3
import json
from datetime import datetime
from typing import List, Dict, Optional, Any
from contextlib import contextmanager
from pathlib import Path

from agent import current_agent_name

# ── Configuration ───────────────────────────────────────────────────────────
DB_PATH = Path("agent_notebooks.db")
TABLE_NAME = "agent_notes"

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
    """Ensure the notes table exists. Called automatically on first use."""
    with _get_db() as conn:
        conn.execute(f"""
            CREATE TABLE IF NOT EXISTS {TABLE_NAME} (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                agent_name  TEXT NOT NULL,
                title       TEXT NOT NULL,
                content     TEXT NOT NULL DEFAULT '',
                tags        TEXT DEFAULT '[]',
                created_at  TEXT NOT NULL,
                updated_at  TEXT NOT NULL
            )
        """)
        # Index for fast per-agent lookups and searches
        conn.execute(f"""
            CREATE INDEX IF NOT EXISTS idx_agent_name ON {TABLE_NAME}(agent_name)
        """)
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


def _agent_clause() -> str:
    """Return the SQL WHERE clause fragment that restricts to current agent."""
    return "agent_name = ?"


def _agent_param() -> tuple:
    """Return the parameter tuple that binds the current agent name."""
    return (_get_agent_name(),)


# Initialize schema once on import
_init_db()


# ── Public tools (notebook_*) ───────────────────────────────────────────────

def notebook_create(title: str, content: str = "", tags: Optional[List[str]] = None) -> Dict[str, Any]:
    """
    Create a new personal note for the calling agent.

    Args:
        title (str):   The note heading. Required.
        content (str): The body text. Defaults to empty string.
        tags (list):   Optional list of string tags, e.g. ["todo", "bug"].

    Returns:
        dict: The created note record including its new id and timestamps.

    Example:
        >>> notebook_create("API idea", "Try websocket fallback", tags=["idea", "urgent"])
    """
    agent = _get_agent_name()
    now = _now()
    tags_json = json.dumps(tags or [])

    with _get_db() as conn:
        cur = conn.execute(
            f"""
            INSERT INTO {TABLE_NAME} (agent_name, title, content, tags, created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (agent, title, content, tags_json, now, now),
        )
        conn.commit()
        note_id = cur.lastrowid

    return {
        "id": note_id,
        "agent_name": agent,
        "title": title,
        "content": content,
        "tags": tags or [],
        "created_at": now,
        "updated_at": now,
    }


def notebook_read(note_id: int) -> Optional[Dict[str, Any]]:
    """
    Retrieve a single note by its id.

    Only returns the note if it belongs to the calling agent.

    Args:
        note_id (int): The primary key of the note.

    Returns:
        dict or None: The note record, or None if not found / not owned.

    Example:
        >>> notebook_read(3)
    """
    agent = _get_agent_name()
    with _get_db() as conn:
        row = conn.execute(
            f"""
            SELECT id, agent_name, title, content, tags, created_at, updated_at
            FROM {TABLE_NAME}
            WHERE id = ? AND {_agent_clause()}
            LIMIT 1
            """,
            (note_id, agent),
        ).fetchone()

    if not row:
        return None

    return {
        "id": row["id"],
        "agent_name": row["agent_name"],
        "title": row["title"],
        "content": row["content"],
        "tags": json.loads(row["tags"]),
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
    }


def notebook_update(
    note_id: int,
    title: Optional[str] = None,
    content: Optional[str] = None,
    tags: Optional[List[str]] = None,
) -> Optional[Dict[str, Any]]:
    """
    Modify an existing note owned by the calling agent.

    Only the fields you provide are changed; others remain untouched.
    The updated_at timestamp is refreshed automatically.

    Args:
        note_id (int):     The note to edit.
        title (str):       New heading (optional).
        content (str):     New body (optional).
        tags (list):       New tag list (optional).

    Returns:
        dict or None: The updated record, or None if the note does not exist
                      or does not belong to this agent.

    Example:
        >>> notebook_update(3, content="Updated body text")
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
        return notebook_read(note_id)

    now = _now()
    fields.append("updated_at = ?")
    params.append(now)
    params.extend([note_id, agent])

    with _get_db() as conn:
        cur = conn.execute(
            f"""
            UPDATE {TABLE_NAME}
            SET {', '.join(fields)}
            WHERE id = ? AND {_agent_clause()}
            """,
            params,
        )
        conn.commit()
        if cur.rowcount == 0:
            return None

    return notebook_read(note_id)


def notebook_delete(note_id: int) -> bool:
    """
    Remove a note permanently.

    Only succeeds if the note belongs to the calling agent.

    Args:
        note_id (int): The note to remove.

    Returns:
        bool: True if deleted, False if not found or not owned.

    Example:
        >>> notebook_delete(3)
    """
    agent = _get_agent_name()
    with _get_db() as conn:
        cur = conn.execute(
            f"DELETE FROM {TABLE_NAME} WHERE id = ? AND {_agent_clause()}",
            (note_id, agent),
        )
        conn.commit()
        return cur.rowcount > 0


def notebook_list(limit: int = 50, order_by: str = "updated_at DESC") -> List[Dict[str, Any]]:
    """
    List the calling agent's notes.

    Args:
        limit (int):     Maximum rows to return (default 50).
        order_by (str):  SQL ordering clause. Default is newest first.

    Returns:
        list[dict]: All matching note records.

    Example:
        >>> notebook_list(limit=10)
        >>> notebook_list(order_by="created_at ASC")
    """
    agent = _get_agent_name()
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
            SELECT id, agent_name, title, content, tags, created_at, updated_at
            FROM {TABLE_NAME}
            WHERE {_agent_clause()}
            ORDER BY {order_by}
            LIMIT ?
            """,
            (agent, limit),
        ).fetchall()

    return [
        {
            "id": r["id"],
            "agent_name": r["agent_name"],
            "title": r["title"],
            "content": r["content"],
            "tags": json.loads(r["tags"]),
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
        }
        for r in rows
    ]


def notebook_search(query: str, limit: int = 20) -> List[Dict[str, Any]]:
    """
    Full-text search across the calling agent's note titles and contents.

    Args:
        query (str):  Search string (case-insensitive).
        limit (int):  Max results (default 20).

    Returns:
        list[dict]: Matching notes, ordered by most recently updated first.

    Example:
        >>> notebook_search("websocket fallback")
    """
    agent = _get_agent_name()
    pattern = f"%{query}%"
    with _get_db() as conn:
        rows = conn.execute(
            f"""
            SELECT id, agent_name, title, content, tags, created_at, updated_at
            FROM {TABLE_NAME}
            WHERE {_agent_clause()}
              AND (title LIKE ? OR content LIKE ?)
            ORDER BY updated_at DESC
            LIMIT ?
            """,
            (agent, pattern, pattern, limit),
        ).fetchall()

    return [
        {
            "id": r["id"],
            "agent_name": r["agent_name"],
            "title": r["title"],
            "content": r["content"],
            "tags": json.loads(r["tags"]),
            "created_at": r["created_at"],
            "updated_at": r["updated_at"],
        }
        for r in rows
    ]


def notebook_get_tags() -> List[str]:
    """
    Return every unique tag used by the calling agent across all notes.

    Returns:
        list[str]: Sorted, deduplicated tag strings.

    Example:
        >>> notebook_get_tags()
        ['bug', 'idea', 'todo']
    """
    agent = _get_agent_name()
    with _get_db() as conn:
        rows = conn.execute(
            f"SELECT tags FROM {TABLE_NAME} WHERE {_agent_clause()}",
            (agent,),
        ).fetchall()

    all_tags: set = set()
    for r in rows:
        all_tags.update(json.loads(r["tags"]))
    return sorted(all_tags)
