"""
Todo Tasks — multi-agent task orchestration for LLM agents.

A single SQLite database coordinates task lifecycles across any number of
cooperating LLM agents. Each agent has an inbox (tasks assigned to it);
orchestrators get a global board. Tasks form a forest (parent_id) with
dependency edges (DAG) and an append-only event log per task.

Design principles:
  * Agents-only. No human surface. Every non-underscore function is a tool.
  * Coerce on ingress, validate canonically, store strictly. LLM callers
    frequently serialize lists/bools/ints as strings or paraphrase enums;
    we normalize at the boundary so the rest of the code stays clean.
  * Atomic state transitions. Claim / complete / fail are single-statement.
  * Append-only log. Every meaningful mutation writes a log event.
  * Safe concurrency. WAL mode, busy_timeout, foreign_keys=ON.
  * UTC timestamps with microsecond precision for stable ordering.
  * Cycle-safe hierarchy and dependency graphs.
  * Explicit clearing via clear_* flags (no magic sentinels).
"""

from __future__ import annotations

import json
import sqlite3
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from agent import current_agent_name


# ─── Configuration ──────────────────────────────────────────────────────────

DB_PATH = Path("todo_tasks.db")
TABLE = "todo_tasks"
DEPS_TABLE = "todo_task_deps"
LOG_TABLE = "todo_task_log"

# Special agent name that marks a task as claimable by anyone.
UNASSIGNED = "unassigned"


# ─── Valid values ───────────────────────────────────────────────────────────

VALID_STATUSES = {"pending", "in_progress", "blocked", "done", "failed", "cancelled"}
VALID_PRIORITIES = {"low", "medium", "high", "urgent"}
VALID_LIST_SCOPES = {"assigned", "created", "any", "unassigned"}
VALID_SEARCH_SCOPES = {"assigned", "created", "any", "all"}
VALID_ACTIONS = {"add", "remove"}
VALID_DIRECTIONS = {"depends_on", "blocks", "both"}

TERMINAL_STATUSES = {"done", "failed", "cancelled"}


# ─── Synonym maps (LLMs paraphrase enums constantly) ────────────────────────

_STATUS_SYNONYMS = {
    "todo": "pending", "open": "pending", "new": "pending", "queued": "pending",
    "wip": "in_progress", "working": "in_progress", "active": "in_progress",
    "started": "in_progress", "doing": "in_progress", "inprogress": "in_progress",
    "complete": "done", "completed": "done", "finished": "done", "closed": "done",
    "success": "done", "ok": "done",
    "error": "failed", "failure": "failed", "errored": "failed", "broken": "failed",
    "canceled": "cancelled", "aborted": "cancelled", "dropped": "cancelled",
    "waiting": "blocked", "on_hold": "blocked", "hold": "blocked", "stuck": "blocked",
}

_PRIORITY_SYNONYMS = {
    "critical": "urgent", "blocker": "urgent", "p0": "urgent", "asap": "urgent",
    "p1": "high", "important": "high",
    "p2": "medium", "normal": "medium", "default": "medium", "moderate": "medium",
    "p3": "low", "minor": "low", "trivial": "low",
}

_LIST_SCOPE_SYNONYMS = {
    "mine": "assigned", "my": "assigned", "inbox": "assigned",
    "by_me": "created", "authored": "created", "owned": "created",
    "either": "any", "both": "any", "all_mine": "any",
    "pool": "unassigned", "shared": "unassigned", "available": "unassigned",
}

_SEARCH_SCOPE_SYNONYMS = dict(_LIST_SCOPE_SYNONYMS)
_SEARCH_SCOPE_SYNONYMS.update({
    "everyone": "all", "everything": "all", "global": "all", "unscoped": "all",
})


# ════════════════════════════════════════════════════════════════════════════
#  COERCION LAYER (LLM tolerance)
# ════════════════════════════════════════════════════════════════════════════
# Models send lists as comma-separated strings, ints as quoted digits, bools
# as "true"/"yes", enums as loose paraphrases. We normalize everything at the
# boundary so the validators downstream only ever see canonical types.

def _coerce_str(
    value: Any,
    *,
    field: str,
    allow_empty: bool = True,
    default: Optional[str] = None,
) -> str:
    """Coerce to a stripped string. Raise if empty and not allowed."""
    if value is None:
        if default is not None:
            return default
        if allow_empty:
            return ""
        raise ValueError(f"{field} is required and must be a non-empty string")
    s = value if isinstance(value, str) else str(value)
    s = s.strip()
    if not s and not allow_empty:
        raise ValueError(f"{field} is required and must be a non-empty string")
    return s


def _coerce_int(
    value: Any,
    *,
    field: str,
    default: Optional[int] = None,
) -> Optional[int]:
    """Coerce to int. Accepts ints and quoted digits. Empty -> default/None."""
    if value is None or value == "":
        return default
    if isinstance(value, bool):  # bool is a subclass of int
        raise ValueError(f"{field} must be an integer, got bool")
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError(f"{field} must be an integer, got {value!r}")
        return int(value)
    if isinstance(value, str):
        try:
            return int(value.strip())
        except ValueError:
            raise ValueError(f"{field} must be an integer, got {value!r}")
    raise ValueError(f"{field} must be an integer, got {type(value).__name__}")


def _coerce_bool(value: Any, *, field: str, default: bool = False) -> bool:
    """Coerce to bool. Accepts true/false, 1/0, yes/no, y/n."""
    if value is None or value == "":
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("true", "1", "yes", "y", "on"):   return True
        if v in ("false", "0", "no", "n", "off"):  return False
    raise ValueError(
        f"{field} must be a boolean (true/false), got {value!r}"
    )


def _coerce_list_of_str(value: Any, *, field: str) -> List[str]:
    """
    Accept list[str], comma-separated str, JSON-encoded list str, or None.

    Examples that all produce ["backend", "auth"]:
        ["backend", "auth"]
        "backend, auth"
        '["backend", "auth"]'
    """
    if value is None:
        return []
    if isinstance(value, list):
        return [str(x).strip() for x in value if str(x).strip()]
    if isinstance(value, tuple):
        return [str(x).strip() for x in value if str(x).strip()]
    if isinstance(value, str):
        s = value.strip()
        if not s:
            return []
        # Try JSON first (handles '["a","b"]')
        if s.startswith("["):
            try:
                parsed = json.loads(s)
                if isinstance(parsed, list):
                    return [str(x).strip() for x in parsed if str(x).strip()]
            except json.JSONDecodeError:
                pass  # fall through to comma-split
        return [p.strip() for p in s.split(",") if p.strip()]
    raise ValueError(
        f"{field} must be a list of strings, a comma-separated string, "
        f"or a JSON-encoded list (e.g. \"a, b, c\" or [\"a\",\"b\"]). "
        f"Got {type(value).__name__}: {value!r}"
    )


def _coerce_list_of_int(value: Any, *, field: str) -> List[int]:
    """
    Accept list[int], comma-separated str, JSON-encoded list str, or None.

    Examples that all produce [1, 2, 3]:
        [1, 2, 3]
        "1, 2, 3"
        "[1, 2, 3]"
    """
    if value is None:
        return []
    if isinstance(value, (list, tuple)):
        items = list(value)
    elif isinstance(value, str):
        s = value.strip()
        if not s:
            return []
        if s.startswith("["):
            try:
                items = json.loads(s)
                if not isinstance(items, list):
                    raise ValueError
            except (json.JSONDecodeError, ValueError):
                raise ValueError(
                    f"{field} looks like a JSON list but failed to parse: {value!r}"
                )
        else:
            items = [p.strip() for p in s.split(",") if p.strip()]
    else:
        raise ValueError(
            f"{field} must be a list of integers, a comma-separated string, "
            f"or a JSON-encoded list. Got {type(value).__name__}: {value!r}"
        )
    try:
        return [int(x) for x in items]
    except (TypeError, ValueError):
        raise ValueError(
            f"{field} must contain integers, got {items!r}"
        )


def _coerce_enum(
    value: Any,
    valid: set,
    synonyms: dict,
    *,
    field: str,
    default: Optional[str] = None,
) -> str:
    """Normalize + validate an enum-ish string."""
    if value is None or value == "":
        if default is not None:
            return default
        raise ValueError(f"{field} is required")
    v = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    v = synonyms.get(v, v)
    if v not in valid:
        aliases = sorted(k for k, target in synonyms.items() if target in valid)
        raise ValueError(
            f"{field}={value!r} not recognized. Valid values: {sorted(valid)}. "
            f"Common aliases also accepted: {aliases}"
        )
    return v


# ════════════════════════════════════════════════════════════════════════════
#  DATABASE LAYER
# ════════════════════════════════════════════════════════════════════════════

@contextmanager
def _db():
    """Yield a configured SQLite connection."""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False, timeout=30.0)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 30000")
        yield conn
    finally:
        conn.close()


def _init_db() -> None:
    """Create tables, indexes, and enable WAL. Idempotent."""
    with _db() as conn:
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(f"""
            CREATE TABLE IF NOT EXISTS {TABLE} (
                id              INTEGER PRIMARY KEY AUTOINCREMENT,
                title           TEXT NOT NULL,
                content         TEXT NOT NULL DEFAULT '',
                parent_id       INTEGER REFERENCES {TABLE}(id) ON DELETE CASCADE,
                assigned_agent  TEXT NOT NULL,
                created_by      TEXT NOT NULL,
                status          TEXT NOT NULL DEFAULT 'pending'
                                CHECK(status IN ('pending','in_progress','blocked','done','failed','cancelled')),
                priority        TEXT NOT NULL DEFAULT 'medium'
                                CHECK(priority IN ('low','medium','high','urgent')),
                due_date        TEXT DEFAULT NULL,
                tags            TEXT NOT NULL DEFAULT '[]',
                result          TEXT DEFAULT NULL,
                error           TEXT DEFAULT NULL,
                retry_count     INTEGER NOT NULL DEFAULT 0,
                max_retries     INTEGER NOT NULL DEFAULT 0,
                created_at      TEXT NOT NULL,
                updated_at      TEXT NOT NULL,
                started_at      TEXT DEFAULT NULL,
                completed_at    TEXT DEFAULT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_tasks_agent        ON {TABLE}(assigned_agent);
            CREATE INDEX IF NOT EXISTS idx_tasks_status       ON {TABLE}(status);
            CREATE INDEX IF NOT EXISTS idx_tasks_parent       ON {TABLE}(parent_id);
            CREATE INDEX IF NOT EXISTS idx_tasks_updated      ON {TABLE}(updated_at DESC);
            CREATE INDEX IF NOT EXISTS idx_tasks_agent_status ON {TABLE}(assigned_agent, status);
            CREATE INDEX IF NOT EXISTS idx_tasks_created_by   ON {TABLE}(created_by);

            CREATE TABLE IF NOT EXISTS {DEPS_TABLE} (
                task_id         INTEGER NOT NULL REFERENCES {TABLE}(id) ON DELETE CASCADE,
                depends_on_id   INTEGER NOT NULL REFERENCES {TABLE}(id) ON DELETE CASCADE,
                PRIMARY KEY (task_id, depends_on_id)
            );

            CREATE INDEX IF NOT EXISTS idx_deps_depends_on
                ON {DEPS_TABLE}(depends_on_id);

            CREATE TABLE IF NOT EXISTS {LOG_TABLE} (
                id          INTEGER PRIMARY KEY AUTOINCREMENT,
                task_id     INTEGER NOT NULL REFERENCES {TABLE}(id) ON DELETE CASCADE,
                agent       TEXT NOT NULL,
                kind        TEXT NOT NULL,
                message     TEXT NOT NULL DEFAULT '',
                created_at  TEXT NOT NULL
            );

            CREATE INDEX IF NOT EXISTS idx_log_task
                ON {LOG_TABLE}(task_id, created_at);
        """)
        conn.commit()


def _now() -> str:
    """UTC ISO-8601 timestamp with microsecond precision."""
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def _agent() -> str:
    """Resolve the calling agent's name."""
    return current_agent_name.get() or "unknown"


# ─── Canonical validators (post-coercion) ───────────────────────────────────

def _validate_due_date(due_date: Optional[str]) -> None:
    if due_date is None or due_date == "":
        return
    try:
        datetime.fromisoformat(str(due_date).replace("Z", "+00:00"))
    except (ValueError, TypeError):
        raise ValueError(
            f"due_date must be an ISO-8601 date or datetime string, "
            f"e.g. '2025-12-31' or '2025-12-31T15:00:00'. Got {due_date!r}"
        )


def _validate_agent_name(name: Optional[str], *, allow_unassigned: bool = True) -> None:
    if name is None:
        return
    if not isinstance(name, str) or not name.strip():
        raise ValueError(
            "agent name must be a non-empty string "
            "(pass \"unassigned\" for the shared pool)"
        )
    if not allow_unassigned and name == UNASSIGNED:
        raise ValueError(f"agent name cannot be {UNASSIGNED!r} here")


# ─── Row / dict helpers ─────────────────────────────────────────────────────

def _row_to_dict(row: sqlite3.Row, *, with_subtasks: bool = False) -> Optional[Dict[str, Any]]:
    if row is None:
        return None
    d = {k: row[k] for k in row.keys()}
    d["tags"] = json.loads(d.get("tags") or "[]")
    if with_subtasks:
        d["subtasks"] = []
    return d


def _can_write(row: sqlite3.Row) -> bool:
    """Write access: assigned to me OR created by me."""
    me = _agent()
    return row["assigned_agent"] == me or row["created_by"] == me


def _log_event(
    conn: sqlite3.Connection,
    task_id: int,
    kind: str,
    message: str = "",
    agent: Optional[str] = None,
) -> None:
    conn.execute(
        f"INSERT INTO {LOG_TABLE} (task_id, agent, kind, message, created_at) "
        f"VALUES (?, ?, ?, ?, ?)",
        (task_id, agent or _agent(), kind, message, _now()),
    )


# ─── Cycle & dependency helpers ─────────────────────────────────────────────

def _check_parent_cycle(conn: sqlite3.Connection, task_id: int, new_parent_id: int) -> None:
    if new_parent_id == task_id:
        raise ValueError("A task cannot be its own parent")
    visited = set()
    cursor = new_parent_id
    while cursor is not None:
        if cursor == task_id:
            raise ValueError(
                "Cycle detected: the proposed parent is a descendant of this task"
            )
        if cursor in visited:
            raise ValueError("Cycle detected: existing cycle in the hierarchy")
        visited.add(cursor)
        row = conn.execute(
            f"SELECT parent_id FROM {TABLE} WHERE id = ?", (cursor,)
        ).fetchone()
        if row is None:
            return
        cursor = row["parent_id"]


def _check_dep_cycle(conn: sqlite3.Connection, task_id: int, depends_on_id: int) -> None:
    if task_id == depends_on_id:
        raise ValueError("A task cannot depend on itself")
    visited = set()
    stack = [depends_on_id]
    while stack:
        cur = stack.pop()
        if cur == task_id:
            raise ValueError(
                f"Adding dependency {task_id} -> {depends_on_id} would create a cycle"
            )
        if cur in visited:
            continue
        visited.add(cur)
        rows = conn.execute(
            f"SELECT depends_on_id FROM {DEPS_TABLE} WHERE task_id = ?", (cur,)
        ).fetchall()
        for r in rows:
            stack.append(r["depends_on_id"])


def _refresh_blocked_status(conn: sqlite3.Connection, task_id: int) -> None:
    """Recompute pending/blocked for a task based on its dependencies."""
    row = conn.execute(
        f"SELECT status FROM {TABLE} WHERE id = ?", (task_id,)
    ).fetchone()
    if row is None:
        return
    if row["status"] not in ("pending", "blocked"):
        return
    unmet = conn.execute(
        f"""
        SELECT COUNT(*) AS c
        FROM {DEPS_TABLE} d
        JOIN {TABLE} t ON t.id = d.depends_on_id
        WHERE d.task_id = ? AND t.status != 'done'
        """,
        (task_id,),
    ).fetchone()["c"]
    new_status = "blocked" if unmet > 0 else "pending"
    if new_status != row["status"]:
        conn.execute(
            f"UPDATE {TABLE} SET status = ?, updated_at = ? WHERE id = ?",
            (new_status, _now(), task_id),
        )
        _log_event(
            conn, task_id, "status_changed",
            f"{row['status']} -> {new_status} (dependency check)",
        )


def _propagate_completion(conn: sqlite3.Connection, completed_task_id: int) -> None:
    """After a task reaches a terminal state, refresh its direct dependents."""
    rows = conn.execute(
        f"SELECT task_id FROM {DEPS_TABLE} WHERE depends_on_id = ?",
        (completed_task_id,),
    ).fetchall()
    for r in rows:
        _refresh_blocked_status(conn, r["task_id"])


# ─── Order-by handling ──────────────────────────────────────────────────────

_PRIORITY_CASE = (
    "CASE priority "
    "WHEN 'urgent' THEN 4 WHEN 'high' THEN 3 WHEN 'medium' THEN 2 "
    "WHEN 'low' THEN 1 ELSE 0 END"
)

_ORDER_MAP = {
    "updated_at_desc": "updated_at DESC",
    "updated_at_asc":  "updated_at ASC",
    "created_at_desc": "created_at DESC",
    "created_at_asc":  "created_at ASC",
    "priority_desc":   f"{_PRIORITY_CASE} DESC, created_at ASC",
    "priority_asc":    f"{_PRIORITY_CASE} ASC, created_at ASC",
    "due_date_asc":    "due_date IS NULL, due_date ASC",
    "due_date_desc":   "due_date IS NULL, due_date DESC",
    "id_desc":         "id DESC",
    "id_asc":          "id ASC",
}


def _order_by_sql(order_by: Any, default: str = "updated_at_desc") -> str:
    """Normalize an order_by string and return the SQL fragment."""
    if not order_by:
        return _ORDER_MAP[default]
    s = str(order_by).strip().lower().replace(" ", "_")
    return _ORDER_MAP.get(s, _ORDER_MAP[default])


# ─── Initialize schema on import ────────────────────────────────────────────

_init_db()


# ════════════════════════════════════════════════════════════════════════════
#  PUBLIC TOOLS
# ════════════════════════════════════════════════════════════════════════════

def todo_task_create(
    title: str,
    content: str = "",
    parent_id: Optional[int] = None,
    assigned_agent: Optional[str] = None,
    priority: str = "medium",
    due_date: Optional[str] = None,
    tags: Optional[List[str]] = None,
    depends_on: Optional[List[int]] = None,
    max_retries: int = 0,
) -> Dict[str, Any]:
    """
    Create a new task.

    By default the task is assigned to the calling agent. Pass assigned_agent
    to delegate to another agent (any string, including non-existent names),
    or pass "unassigned" to put it in the shared pool where any agent can
    claim it via todo_task_claim.

    Args:
        title:          Required. Short summary.
        content:        Body / instructions for the worker.
        parent_id:      Optional parent task ID for hierarchical decomposition.
        assigned_agent: Target agent. Defaults to caller. Use "unassigned"
                        for a claimable pool task.
        priority:       One of: low, medium, high, urgent.
        due_date:       Optional ISO-8601 date or datetime string.
        tags:           Optional list of string labels. Accepts a list,
                        a comma-separated string, or a JSON-encoded list.
        depends_on:     Optional list of task IDs that must be 'done' before
                        this task becomes claimable. Unmet deps set the task
                        status to 'blocked' automatically.
        max_retries:    How many times the task may be retried after failure.

    Returns:
        The created task record.

    Raises:
        ValueError: On invalid arguments or a cycle in parent/dependencies.
    """
    # ── Coerce ────────────────────────────────────────────────────────────
    title = _coerce_str(title, field="title", allow_empty=False)
    content = _coerce_str(content, field="content")
    parent_id = _coerce_int(parent_id, field="parent_id")
    priority = _coerce_enum(
        priority, VALID_PRIORITIES, _PRIORITY_SYNONYMS,
        field="priority", default="medium",
    )
    tags = _coerce_list_of_str(tags, field="tags")
    depends_on = _coerce_list_of_int(depends_on, field="depends_on")
    max_retries = _coerce_int(max_retries, field="max_retries", default=0) or 0
    if assigned_agent is not None:
        assigned_agent = _coerce_str(
            assigned_agent, field="assigned_agent", allow_empty=False,
        )

    # ── Validate ──────────────────────────────────────────────────────────
    _validate_due_date(due_date)
    _validate_agent_name(assigned_agent)
    if max_retries < 0:
        raise ValueError("max_retries must be >= 0")

    me = _agent()
    now = _now()
    tags_json = json.dumps(tags)
    target_agent = assigned_agent if assigned_agent is not None else me

    with _db() as conn:
        if parent_id is not None:
            if not conn.execute(
                f"SELECT 1 FROM {TABLE} WHERE id = ?", (parent_id,)
            ).fetchone():
                raise ValueError(f"parent_id {parent_id} does not exist")
            _check_parent_cycle(conn, 0, parent_id)  # 0 never matches a real id

        cur = conn.execute(
            f"""
            INSERT INTO {TABLE}
                (title, content, parent_id, assigned_agent, created_by, status,
                 priority, due_date, tags, retry_count, max_retries,
                 created_at, updated_at)
            VALUES (?, ?, ?, ?, ?, 'pending', ?, ?, ?, 0, ?, ?, ?)
            """,
            (title, content, parent_id, target_agent, me, priority,
             due_date or None, tags_json, max_retries, now, now),
        )
        task_id = cur.lastrowid
        _log_event(
            conn, task_id, "created",
            f"title={title!r} assigned={target_agent}",
        )

        if depends_on:
            for dep_id in depends_on:
                if dep_id == task_id:
                    raise ValueError("A task cannot depend on itself")
                if not conn.execute(
                    f"SELECT 1 FROM {TABLE} WHERE id = ?", (dep_id,)
                ).fetchone():
                    raise ValueError(f"depends_on id {dep_id} does not exist")
                _check_dep_cycle(conn, task_id, dep_id)
                conn.execute(
                    f"INSERT OR IGNORE INTO {DEPS_TABLE} (task_id, depends_on_id) "
                    f"VALUES (?, ?)",
                    (task_id, dep_id),
                )
                _log_event(conn, task_id, "dependency_added", f"depends_on={dep_id}")
            _refresh_blocked_status(conn, task_id)

        conn.commit()
        row = conn.execute(
            f"SELECT * FROM {TABLE} WHERE id = ?", (task_id,)
        ).fetchone()

    return _row_to_dict(row)


def todo_task_read(task_id: int) -> Optional[Dict[str, Any]]:
    """
    Read a single task by id (read access is transparent across agents).

    Returns None if the task does not exist.
    """
    task_id = _coerce_int(task_id, field="task_id")
    if task_id is None:
        raise ValueError("task_id is required")
    with _db() as conn:
        row = conn.execute(
            f"SELECT * FROM {TABLE} WHERE id = ?", (task_id,)
        ).fetchone()
    return _row_to_dict(row)


def todo_task_update(
    task_id: int,
    title: Optional[str] = None,
    content: Optional[str] = None,
    parent_id: Optional[int] = None,
    clear_parent: bool = False,
    priority: Optional[str] = None,
    due_date: Optional[str] = None,
    clear_due_date: bool = False,
    tags: Optional[List[str]] = None,
    clear_tags: bool = False,
    max_retries: Optional[int] = None,
) -> Optional[Dict[str, Any]]:
    """
    Update fields of a task you own (assigned to you, or created by you).

    Any parameter left as None means "do not modify this field".

    Clearing conventions:
      * To remove the parent:      clear_parent=True
      * To clear the due date:     clear_due_date=True   (or due_date="")
      * To clear tags:             clear_tags=True       (or tags=[])
      * To set an empty body:      content=""

    Returns the updated record, or None if not found.
    Raises PermissionError if you don't own the task.
    """
    # ── Coerce ────────────────────────────────────────────────────────────
    task_id = _coerce_int(task_id, field="task_id")
    if task_id is None:
        raise ValueError("task_id is required")

    if title is not None:
        title = _coerce_str(title, field="title", allow_empty=False)
    if content is not None:
        content = _coerce_str(content, field="content")

    parent_id = _coerce_int(parent_id, field="parent_id")
    clear_parent = _coerce_bool(clear_parent, field="clear_parent")

    if priority is not None:
        priority = _coerce_enum(
            priority, VALID_PRIORITIES, _PRIORITY_SYNONYMS, field="priority",
        )

    clear_due_date = _coerce_bool(clear_due_date, field="clear_due_date")
    if due_date == "":
        clear_due_date = True
        due_date = None

    clear_tags = _coerce_bool(clear_tags, field="clear_tags")
    if tags is not None:
        tags = _coerce_list_of_str(tags, field="tags")

    if max_retries is not None:
        max_retries = _coerce_int(max_retries, field="max_retries", default=0)

    # ── Validate ──────────────────────────────────────────────────────────
    if due_date is not None:
        _validate_due_date(due_date)
    if max_retries is not None and max_retries < 0:
        raise ValueError("max_retries must be >= 0")

    with _db() as conn:
        row = conn.execute(
            f"SELECT * FROM {TABLE} WHERE id = ?", (task_id,)
        ).fetchone()
        if row is None:
            return None
        if not _can_write(row):
            raise PermissionError(
                f"Agent {_agent()!r} cannot modify task {task_id} "
                f"(assigned to {row['assigned_agent']!r}, created by {row['created_by']!r})"
            )

        fields: List[str] = []
        params: List[Any] = []

        if title is not None:
            fields.append("title = ?"); params.append(title)
        if content is not None:
            fields.append("content = ?"); params.append(content)

        if clear_parent:
            fields.append("parent_id = ?"); params.append(None)
        elif parent_id is not None:
            if not conn.execute(
                f"SELECT 1 FROM {TABLE} WHERE id = ?", (parent_id,)
            ).fetchone():
                raise ValueError(f"parent_id {parent_id} does not exist")
            _check_parent_cycle(conn, task_id, parent_id)
            fields.append("parent_id = ?"); params.append(parent_id)

        if priority is not None:
            fields.append("priority = ?"); params.append(priority)

        if clear_due_date:
            fields.append("due_date = ?"); params.append(None)
        elif due_date is not None:
            fields.append("due_date = ?"); params.append(due_date)

        if clear_tags:
            fields.append("tags = ?"); params.append(json.dumps([]))
        elif tags is not None:
            fields.append("tags = ?"); params.append(json.dumps(tags))

        if max_retries is not None:
            fields.append("max_retries = ?"); params.append(max_retries)

        if not fields:
            return _row_to_dict(row)

        fields.append("updated_at = ?"); params.append(_now())
        params.append(task_id)
        conn.execute(
            f"UPDATE {TABLE} SET {', '.join(fields)} WHERE id = ?", params
        )
        changed = [f.split(" = ")[0] for f in fields[:-1]]
        _log_event(conn, task_id, "updated", f"fields={changed}")
        conn.commit()

        row = conn.execute(
            f"SELECT * FROM {TABLE} WHERE id = ?", (task_id,)
        ).fetchone()

    return _row_to_dict(row)


def todo_task_delete(task_id: int, recursive: bool = True) -> bool:
    """
    Delete a task. Descendants and dependencies are removed by CASCADE.

    Only allowed if you own the task (assigned to you, or created by you).
    If recursive=False and the task has subtasks, refuses with ValueError.

    Returns True if deleted, False if not found.
    Raises PermissionError if you don't own the task.
    """
    task_id = _coerce_int(task_id, field="task_id")
    if task_id is None:
        raise ValueError("task_id is required")
    recursive = _coerce_bool(recursive, field="recursive", default=True)

    with _db() as conn:
        row = conn.execute(
            f"SELECT * FROM {TABLE} WHERE id = ?", (task_id,)
        ).fetchone()
        if row is None:
            return False
        if not _can_write(row):
            raise PermissionError(
                f"Agent {_agent()!r} cannot delete task {task_id}"
            )

        if not recursive:
            n = conn.execute(
                f"SELECT COUNT(*) AS c FROM {TABLE} WHERE parent_id = ?",
                (task_id,),
            ).fetchone()["c"]
            if n:
                raise ValueError(
                    f"Task {task_id} has {n} subtask(s); pass recursive=True "
                    f"to delete them too"
                )

        conn.execute(f"DELETE FROM {TABLE} WHERE id = ?", (task_id,))
        conn.commit()
    return True


def todo_task_list(
    status: Optional[str] = None,
    priority: Optional[str] = None,
    scope: str = "assigned",
    order_by: str = "updated_at_desc",
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """
    List tasks in your inbox.

    Args:
        status:    Filter by status (pending/in_progress/blocked/done/failed/cancelled).
        priority:  Filter by priority (low/medium/high/urgent).
        scope:     "assigned" (default, assigned to me), "created" (created by me),
                   "any" (either), or "unassigned" (the shared pool).
        order_by:  One of: updated_at_desc, updated_at_asc, created_at_desc,
                   created_at_asc, priority_desc, priority_asc, due_date_asc,
                   due_date_desc, id_desc, id_asc.
        limit:     Max rows (default 50).
    """
    status = (
        _coerce_enum(status, VALID_STATUSES, _STATUS_SYNONYMS, field="status")
        if status else None
    )
    priority = (
        _coerce_enum(priority, VALID_PRIORITIES, _PRIORITY_SYNONYMS, field="priority")
        if priority else None
    )
    scope = _coerce_enum(
        scope, VALID_LIST_SCOPES, _LIST_SCOPE_SYNONYMS,
        field="scope", default="assigned",
    )
    limit = _coerce_int(limit, field="limit", default=50) or 50

    me = _agent()
    clauses: List[str] = []
    params: List[Any] = []

    if scope == "assigned":
        clauses.append("assigned_agent = ?"); params.append(me)
    elif scope == "created":
        clauses.append("created_by = ?"); params.append(me)
    elif scope == "any":
        clauses.append("(assigned_agent = ? OR created_by = ?)"); params.extend([me, me])
    elif scope == "unassigned":
        clauses.append("assigned_agent = ?"); params.append(UNASSIGNED)

    if status is not None:
        clauses.append("status = ?"); params.append(status)
    if priority is not None:
        clauses.append("priority = ?"); params.append(priority)

    where = " AND ".join(clauses)
    sql = (
        f"SELECT * FROM {TABLE} WHERE {where} "
        f"ORDER BY {_order_by_sql(order_by)} LIMIT ?"
    )

    with _db() as conn:
        rows = conn.execute(sql, params + [limit]).fetchall()
    return [_row_to_dict(r) for r in rows]


def todo_task_search(
    query: str,
    status: Optional[str] = None,
    priority: Optional[str] = None,
    scope: str = "assigned",
    limit: int = 20,
) -> List[Dict[str, Any]]:
    """
    Case-insensitive search over title and content.

    scope: "assigned" (default), "created", "any", or "all" (every task).
    """
    query = _coerce_str(query, field="query", allow_empty=False)
    status = (
        _coerce_enum(status, VALID_STATUSES, _STATUS_SYNONYMS, field="status")
        if status else None
    )
    priority = (
        _coerce_enum(priority, VALID_PRIORITIES, _PRIORITY_SYNONYMS, field="priority")
        if priority else None
    )
    scope = _coerce_enum(
        scope, VALID_SEARCH_SCOPES, _SEARCH_SCOPE_SYNONYMS,
        field="scope", default="assigned",
    )
    limit = _coerce_int(limit, field="limit", default=20) or 20

    me = _agent()
    pattern = f"%{query}%"
    clauses: List[str] = ["(title LIKE ? OR content LIKE ?)"]
    params: List[Any] = [pattern, pattern]

    if scope == "assigned":
        clauses.append("assigned_agent = ?"); params.append(me)
    elif scope == "created":
        clauses.append("created_by = ?"); params.append(me)
    elif scope == "any":
        clauses.append("(assigned_agent = ? OR created_by = ?)"); params.extend([me, me])
    # scope == "all" -> no extra filter

    if status is not None:
        clauses.append("status = ?"); params.append(status)
    if priority is not None:
        clauses.append("priority = ?"); params.append(priority)

    where = " AND ".join(clauses)
    sql = (
        f"SELECT * FROM {TABLE} WHERE {where} "
        f"ORDER BY updated_at DESC LIMIT ?"
    )

    with _db() as conn:
        rows = conn.execute(sql, params + [limit]).fetchall()
    return [_row_to_dict(r) for r in rows]


def todo_task_claim(task_id: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """
    Atomically claim a pending task and mark it in_progress.

    With task_id: claim that specific task (only if pending, assigned to you
    or unassigned, and dependencies are met).

    Without task_id: pick the best claimable task for you — highest priority,
    then oldest created_at.

    Returns the claimed task, or None if nothing was claimable.
    """
    task_id = _coerce_int(task_id, field="task_id")
    me = _agent()
    now = _now()

    with _db() as conn:
        if task_id is None:
            row = conn.execute(
                f"""
                SELECT id FROM {TABLE}
                WHERE status = 'pending'
                  AND (assigned_agent = ? OR assigned_agent = ?)
                  AND NOT EXISTS (
                      SELECT 1 FROM {DEPS_TABLE} d
                      JOIN {TABLE} t ON t.id = d.depends_on_id
                      WHERE d.task_id = {TABLE}.id AND t.status != 'done'
                  )
                ORDER BY {_PRIORITY_CASE} DESC, created_at ASC
                LIMIT 1
                """,
                (me, UNASSIGNED),
            ).fetchone()
            if row is None:
                return None
            task_id = row["id"]

        cur = conn.execute(
            f"""
            UPDATE {TABLE}
            SET status = 'in_progress',
                assigned_agent = ?,
                started_at = COALESCE(started_at, ?),
                updated_at = ?
            WHERE id = ?
              AND status = 'pending'
              AND (assigned_agent = ? OR assigned_agent = ?)
            """,
            (me, now, now, task_id, me, UNASSIGNED),
        )
        if cur.rowcount == 0:
            conn.rollback()
            return None
        _log_event(conn, task_id, "claimed", f"by {me}")
        conn.commit()
        row = conn.execute(
            f"SELECT * FROM {TABLE} WHERE id = ?", (task_id,)
        ).fetchone()

    return _row_to_dict(row)


def todo_task_complete(task_id: int, result: str = "") -> Optional[Dict[str, Any]]:
    """
    Mark a task as done and record an optional result string.

    Only the assigned agent can complete a task.
    Returns the updated record, or None if the task isn't yours / doesn't exist.
    Propagates dependency resolution to any tasks blocked on this one.
    """
    task_id = _coerce_int(task_id, field="task_id")
    if task_id is None:
        raise ValueError("task_id is required")
    result = _coerce_str(result, field="result")

    me = _agent()
    now = _now()
    with _db() as conn:
        row = conn.execute(
            f"SELECT * FROM {TABLE} WHERE id = ?", (task_id,)
        ).fetchone()
        if row is None or row["assigned_agent"] != me:
            return None
        if row["status"] == "done":
            return _row_to_dict(row)

        conn.execute(
            f"UPDATE {TABLE} SET status = 'done', result = ?, error = NULL, "
            f"completed_at = ?, updated_at = ? WHERE id = ?",
            (result or None, now, now, task_id),
        )
        _log_event(conn, task_id, "completed", result[:500] if result else "")
        _propagate_completion(conn, task_id)
        conn.commit()
        row = conn.execute(
            f"SELECT * FROM {TABLE} WHERE id = ?", (task_id,)
        ).fetchone()

    return _row_to_dict(row)


def todo_task_fail(
    task_id: int,
    error: str = "",
    retry: bool = False,
) -> Optional[Dict[str, Any]]:
    """
    Report a task failure.

    If retry=True and retry_count < max_retries, the task is reset to pending
    and its retry_count is incremented (started_at is cleared). Otherwise the
    task is marked 'failed' with the given error message.

    Only the assigned agent can fail a task.
    Returns the updated record, or None if not yours / not found.
    """
    task_id = _coerce_int(task_id, field="task_id")
    if task_id is None:
        raise ValueError("task_id is required")
    error = _coerce_str(error, field="error")
    retry = _coerce_bool(retry, field="retry")

    me = _agent()
    now = _now()
    with _db() as conn:
        row = conn.execute(
            f"SELECT * FROM {TABLE} WHERE id = ?", (task_id,)
        ).fetchone()
        if row is None or row["assigned_agent"] != me:
            return None

        can_retry = retry and row["retry_count"] < row["max_retries"]

        if can_retry:
            conn.execute(
                f"""UPDATE {TABLE}
                    SET status = 'pending', retry_count = retry_count + 1,
                        error = ?, started_at = NULL, updated_at = ?
                    WHERE id = ?""",
                (error or None, now, task_id),
            )
            _log_event(
                conn, task_id, "retry",
                f"attempt {row['retry_count'] + 1}/{row['max_retries']}: "
                f"{error[:500]}",
            )
        else:
            conn.execute(
                f"""UPDATE {TABLE}
                    SET status = 'failed', error = ?, completed_at = ?, updated_at = ?
                    WHERE id = ?""",
                (error or None, now, now, task_id),
            )
            _log_event(conn, task_id, "failed", error[:500] if error else "")
            _propagate_completion(conn, task_id)

        conn.commit()
        row = conn.execute(
            f"SELECT * FROM {TABLE} WHERE id = ?", (task_id,)
        ).fetchone()

    return _row_to_dict(row)


def todo_task_cancel(task_id: int, reason: str = "") -> Optional[Dict[str, Any]]:
    """
    Cancel a task (owner or creator only). Terminal.

    Returns the updated record, or None if not found / not permitted.
    """
    task_id = _coerce_int(task_id, field="task_id")
    if task_id is None:
        raise ValueError("task_id is required")
    reason = _coerce_str(reason, field="reason")

    with _db() as conn:
        row = conn.execute(
            f"SELECT * FROM {TABLE} WHERE id = ?", (task_id,)
        ).fetchone()
        if row is None or not _can_write(row):
            return None
        if row["status"] in TERMINAL_STATUSES:
            return _row_to_dict(row)

        now = _now()
        conn.execute(
            f"UPDATE {TABLE} SET status = 'cancelled', error = ?, "
            f"completed_at = ?, updated_at = ? WHERE id = ?",
            (reason or None, now, now, task_id),
        )
        _log_event(conn, task_id, "cancelled", reason[:500] if reason else "")
        _propagate_completion(conn, task_id)
        conn.commit()
        row = conn.execute(
            f"SELECT * FROM {TABLE} WHERE id = ?", (task_id,)
        ).fetchone()
    return _row_to_dict(row)


def todo_task_assign(task_id: int, assigned_agent: str) -> Optional[Dict[str, Any]]:
    """
    Reassign a task to another agent (including non-existent agents, or
    "unassigned" for the shared pool).

    Only the current assignee or the creator can reassign.
    Returns the updated record, or None if not found / not permitted.
    """
    task_id = _coerce_int(task_id, field="task_id")
    if task_id is None:
        raise ValueError("task_id is required")
    assigned_agent = _coerce_str(
        assigned_agent, field="assigned_agent", allow_empty=False,
    )
    _validate_agent_name(assigned_agent, allow_unassigned=True)

    with _db() as conn:
        row = conn.execute(
            f"SELECT * FROM {TABLE} WHERE id = ?", (task_id,)
        ).fetchone()
        if row is None or not _can_write(row):
            return None
        if row["assigned_agent"] == assigned_agent:
            return _row_to_dict(row)

        conn.execute(
            f"UPDATE {TABLE} SET assigned_agent = ?, updated_at = ? WHERE id = ?",
            (assigned_agent, _now(), task_id),
        )
        _log_event(
            conn, task_id, "assigned",
            f"{row['assigned_agent']} -> {assigned_agent}",
        )
        conn.commit()
        row = conn.execute(
            f"SELECT * FROM {TABLE} WHERE id = ?", (task_id,)
        ).fetchone()
    return _row_to_dict(row)


def todo_task_list_all(
    status: Optional[str] = None,
    priority: Optional[str] = None,
    assigned_agent: Optional[str] = None,
    order_by: str = "updated_at_desc",
    limit: int = 200,
) -> List[Dict[str, Any]]:
    """
    Global board view — every task, no agent scoping. Intended for orchestrators.
    """
    status = (
        _coerce_enum(status, VALID_STATUSES, _STATUS_SYNONYMS, field="status")
        if status else None
    )
    priority = (
        _coerce_enum(priority, VALID_PRIORITIES, _PRIORITY_SYNONYMS, field="priority")
        if priority else None
    )
    if assigned_agent is not None:
        assigned_agent = _coerce_str(
            assigned_agent, field="assigned_agent", allow_empty=False,
        )
    limit = _coerce_int(limit, field="limit", default=200) or 200

    clauses: List[str] = []
    params: List[Any] = []
    if status is not None:
        clauses.append("status = ?"); params.append(status)
    if priority is not None:
        clauses.append("priority = ?"); params.append(priority)
    if assigned_agent is not None:
        clauses.append("assigned_agent = ?"); params.append(assigned_agent)

    where = " AND ".join(clauses) if clauses else "1=1"
    sql = (
        f"SELECT * FROM {TABLE} WHERE {where} "
        f"ORDER BY {_order_by_sql(order_by)} LIMIT ?"
    )

    with _db() as conn:
        rows = conn.execute(sql, params + [limit]).fetchall()
    return [_row_to_dict(r) for r in rows]


def todo_task_ready(limit: int = 20) -> List[Dict[str, Any]]:
    """
    List tasks that are claimable by you right now: status='pending',
    assigned to you or unassigned, dependencies satisfied.
    """
    limit = _coerce_int(limit, field="limit", default=20) or 20
    me = _agent()
    with _db() as conn:
        rows = conn.execute(
            f"""
            SELECT * FROM {TABLE}
            WHERE status = 'pending'
              AND (assigned_agent = ? OR assigned_agent = ?)
              AND NOT EXISTS (
                  SELECT 1 FROM {DEPS_TABLE} d
                  JOIN {TABLE} t ON t.id = d.depends_on_id
                  WHERE d.task_id = {TABLE}.id AND t.status != 'done'
              )
            ORDER BY {_PRIORITY_CASE} DESC, created_at ASC
            LIMIT ?
            """,
            (me, UNASSIGNED, limit),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def todo_task_subtasks(task_id: int) -> List[Dict[str, Any]]:
    """List direct children of a task (one level, not recursive)."""
    task_id = _coerce_int(task_id, field="task_id")
    if task_id is None:
        raise ValueError("task_id is required")
    with _db() as conn:
        rows = conn.execute(
            f"SELECT * FROM {TABLE} WHERE parent_id = ? "
            f"ORDER BY {_PRIORITY_CASE} DESC, created_at ASC",
            (task_id,),
        ).fetchall()
    return [_row_to_dict(r) for r in rows]


def todo_task_tree(task_id: int) -> Optional[Dict[str, Any]]:
    """
    Return the full task tree rooted at task_id, with nested 'subtasks' keys.
    Uses a single recursive CTE — cycle-safe and O(n).
    """
    task_id = _coerce_int(task_id, field="task_id")
    if task_id is None:
        raise ValueError("task_id is required")
    with _db() as conn:
        root = conn.execute(
            f"SELECT * FROM {TABLE} WHERE id = ?", (task_id,)
        ).fetchone()
        if root is None:
            return None
        rows = conn.execute(
            f"""
            WITH RECURSIVE tree AS (
                SELECT * FROM {TABLE} WHERE id = ?
                UNION ALL
                SELECT t.* FROM {TABLE} t JOIN tree ON t.parent_id = tree.id
            )
            SELECT * FROM tree
            """,
            (task_id,),
        ).fetchall()

    nodes: Dict[int, Dict[str, Any]] = {
        r["id"]: _row_to_dict(r, with_subtasks=True) for r in rows
    }
    for r in rows:
        if r["id"] == task_id:
            continue
        parent = nodes.get(r["parent_id"])
        if parent is not None:
            parent["subtasks"].append(nodes[r["id"]])
    return nodes[task_id]


def todo_task_comment(task_id: int, message: str) -> Dict[str, Any]:
    """
    Append a free-form comment to a task's event log.

    Returns {"task_id": ..., "agent": ..., "created_at": ...}.
    """
    task_id = _coerce_int(task_id, field="task_id")
    if task_id is None:
        raise ValueError("task_id is required")
    message = _coerce_str(message, field="message", allow_empty=False)

    me = _agent()
    now = _now()
    with _db() as conn:
        if not conn.execute(
            f"SELECT 1 FROM {TABLE} WHERE id = ?", (task_id,)
        ).fetchone():
            raise ValueError(f"task {task_id} does not exist")
        _log_event(conn, task_id, "comment", message)
        conn.commit()
    return {
        "task_id": task_id, "agent": me, "created_at": now,
        "kind": "comment", "message": message,
    }


def todo_task_log(task_id: int, limit: int = 100) -> List[Dict[str, Any]]:
    """Return the event log for a task, most recent last."""
    task_id = _coerce_int(task_id, field="task_id")
    if task_id is None:
        raise ValueError("task_id is required")
    limit = _coerce_int(limit, field="limit", default=100) or 100

    with _db() as conn:
        rows = conn.execute(
            f"SELECT id, agent, kind, message, created_at FROM {LOG_TABLE} "
            f"WHERE task_id = ? ORDER BY id ASC LIMIT ?",
            (task_id, limit),
        ).fetchall()
    return [dict(r) for r in rows]


def todo_task_dependencies(
    task_id: int,
    direction: str = "depends_on",
) -> Dict[str, List[Dict[str, Any]]]:
    """
    Inspect dependency edges.

    direction:
      "depends_on" (default): tasks this task waits on.
      "blocks":               tasks that wait on this task.
      "both":                 both lists.

    Returns {"depends_on": [...], "blocks": [...]} with only the requested
    keys populated.
    """
    task_id = _coerce_int(task_id, field="task_id")
    if task_id is None:
        raise ValueError("task_id is required")
    direction = _coerce_enum(
        direction, VALID_DIRECTIONS, {}, field="direction", default="depends_on",
    )

    result: Dict[str, List[Dict[str, Any]]] = {}
    with _db() as conn:
        if direction in ("depends_on", "both"):
            rows = conn.execute(
                f"""SELECT t.* FROM {TABLE} t
                    JOIN {DEPS_TABLE} d ON d.depends_on_id = t.id
                    WHERE d.task_id = ?
                    ORDER BY t.id ASC""",
                (task_id,),
            ).fetchall()
            result["depends_on"] = [_row_to_dict(r) for r in rows]
        if direction in ("blocks", "both"):
            rows = conn.execute(
                f"""SELECT t.* FROM {TABLE} t
                    JOIN {DEPS_TABLE} d ON d.task_id = t.id
                    WHERE d.depends_on_id = ?
                    ORDER BY t.id ASC""",
                (task_id,),
            ).fetchall()
            result["blocks"] = [_row_to_dict(r) for r in rows]
    return result


def todo_task_link(
    task_id: int,
    depends_on_id: int,
    action: str = "add",
) -> bool:
    """
    Add or remove a dependency edge: task_id depends on depends_on_id.

    action: "add" (default) or "remove".

    Adding a dependency that would create a cycle raises ValueError.
    Returns True on success, False if the edge didn't exist (remove) or
    already existed (add).
    """
    task_id = _coerce_int(task_id, field="task_id")
    depends_on_id = _coerce_int(depends_on_id, field="depends_on_id")
    if task_id is None:
        raise ValueError("task_id is required")
    if depends_on_id is None:
        raise ValueError("depends_on_id is required")
    action = _coerce_enum(action, VALID_ACTIONS, {}, field="action", default="add")

    with _db() as conn:
        for tid in (task_id, depends_on_id):
            if not conn.execute(
                f"SELECT 1 FROM {TABLE} WHERE id = ?", (tid,)
            ).fetchone():
                raise ValueError(f"task {tid} does not exist")

        row = conn.execute(
            f"SELECT * FROM {TABLE} WHERE id = ?", (task_id,)
        ).fetchone()
        if not _can_write(row):
            raise PermissionError(
                f"Agent {_agent()!r} cannot modify task {task_id}"
            )

        if action == "add":
            _check_dep_cycle(conn, task_id, depends_on_id)
            cur = conn.execute(
                f"INSERT OR IGNORE INTO {DEPS_TABLE} (task_id, depends_on_id) "
                f"VALUES (?, ?)",
                (task_id, depends_on_id),
            )
            if cur.rowcount == 0:
                return False
            _log_event(
                conn, task_id, "dependency_added",
                f"depends_on={depends_on_id}",
            )
            _refresh_blocked_status(conn, task_id)
            conn.commit()
            return True

        cur = conn.execute(
            f"DELETE FROM {DEPS_TABLE} WHERE task_id = ? AND depends_on_id = ?",
            (task_id, depends_on_id),
        )
        if cur.rowcount == 0:
            return False
        _log_event(
            conn, task_id, "dependency_removed",
            f"depends_on={depends_on_id}",
        )
        _refresh_blocked_status(conn, task_id)
        conn.commit()
        return True


def todo_task_stats(assigned_agent: Optional[str] = None) -> Dict[str, Any]:
    """
    Aggregate counts. If assigned_agent is None, stats for the whole board;
    otherwise only for that agent's tasks.
    """
    if assigned_agent is not None:
        assigned_agent = _coerce_str(
            assigned_agent, field="assigned_agent", allow_empty=False,
        )

    with _db() as conn:
        where = ""
        params: List[Any] = []
        if assigned_agent is not None:
            where = "WHERE assigned_agent = ?"
            params.append(assigned_agent)

        by_status = {
            r["status"]: r["c"]
            for r in conn.execute(
                f"SELECT status, COUNT(*) AS c FROM {TABLE} {where} GROUP BY status",
                params,
            ).fetchall()
        }
        by_priority = {
            r["priority"]: r["c"]
            for r in conn.execute(
                f"SELECT priority, COUNT(*) AS c FROM {TABLE} {where} GROUP BY priority",
                params,
            ).fetchall()
        }
        total = conn.execute(
            f"SELECT COUNT(*) AS c FROM {TABLE} {where}", params
        ).fetchone()["c"]

        if assigned_agent is None:
            by_agent = {
                r["assigned_agent"]: r["c"]
                for r in conn.execute(
                    f"SELECT assigned_agent, COUNT(*) AS c FROM {TABLE} "
                    f"GROUP BY assigned_agent"
                ).fetchall()
            }
        else:
            by_agent = {assigned_agent: total}

    return {
        "total": total,
        "by_status": by_status,
        "by_priority": by_priority,
        "by_agent": by_agent,
    }
