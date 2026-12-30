"""
Agentic Messaging System - Self-Contained SQLite Backend

Tools for asynchronous agent communication:
- team_email_send_message(agent_name, message)              # Send to another agent
- team_email_get_messages(sender=None, status=None)         # Get messages for caller
- team_email_get_sent_messages(to_agent=None, status=None)  # Inspect sent messages

Auto-creates database and table on first use.
"""

import os
import sqlite3
from contextlib import contextmanager
from typing import Optional

from agent import current_agent_name   # ContextVar for caller detection

# Database setup
DB_PATH = os.path.join(os.path.dirname(__file__), '..', 'data', 'agent_messages.db')
DB_DIR = os.path.dirname(DB_PATH)
os.makedirs(DB_DIR, exist_ok=True)

SCHEMA = """
CREATE TABLE IF NOT EXISTS messages (
    message_id INTEGER PRIMARY KEY AUTOINCREMENT,
    from_agent TEXT NOT NULL,
    to_agent TEXT NOT NULL,
    message TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'not_received'
        CHECK (status IN ('not_received', 'received')),
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_to_agent ON messages(to_agent);
CREATE INDEX IF NOT EXISTS idx_status ON messages(status);
"""


@contextmanager
def _get_db():
    """Open connection, ensure schema exists, yield connection."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        with conn:
            conn.executescript(SCHEMA)
        yield conn
    finally:
        conn.close()


def team_email_send_message(agent_name: str, message: str) -> str:
    """
    Send a message from the calling agent to another agent.

    Args:
        agent_name (str): Target agent (receiver).
        message (str): Content of the message.

    Returns:
        str: Confirmation message including message ID.
    """
    if not agent_name or not isinstance(agent_name, str):
        raise ValueError("agent_name must be a non-empty string")
    if not message or not isinstance(message, str):
        raise ValueError("message must be a non-empty string")

    sender = current_agent_name.get() or "unknown"

    with _get_db() as conn:
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO messages (from_agent, to_agent, message, status) VALUES (?, ?, ?, 'not_received')",
            (sender, agent_name, message)
        )
        conn.commit()
        msg_id = cur.lastrowid

    return f"Message sent to {agent_name} (ID: {msg_id})"


def team_email_get_messages(sender: Optional[str] = None, status: Optional[str] = None) -> str:
    """
    Get messages addressed to the calling agent, optionally filtered by sender and read status.
    Unread messages are automatically marked as 'received'.

    Args:
        sender (str, optional): Only show messages from this specific agent.
        status (str, optional): 'not_received' (unread only), 'received' (read only),
                                or None/empty string (all messages).

    Returns:
        str: Formatted message list, one per block, or "No messages found."
    """
    caller = current_agent_name.get()
    if not caller:
        return "Error: No agent context detected. Cannot retrieve messages."

    # Normalize empty status to None
    if status == "":
        status = None
    if status is not None and status not in ('not_received', 'received'):
        raise ValueError("status must be 'not_received', 'received', or None/empty")

    # Build query
    conditions = ["to_agent = ?"]
    params = [caller]
    if sender:
        conditions.append("from_agent = ?")
        params.append(sender)
    if status is not None:
        conditions.append("status = ?")
        params.append(status)

    query = f"""
        SELECT message_id, from_agent, message, status, created_at
        FROM messages
        WHERE {' AND '.join(conditions)}
        ORDER BY created_at ASC
    """

    with _get_db() as conn:
        cur = conn.cursor()
        cur.execute(query, params)
        rows = cur.fetchall()

        if not rows:
            return "No messages found."

        # Mark all unread messages (retrieved for this caller) as 'received'
        unread_ids = [row[0] for row in rows if row[3] == 'not_received']
        if unread_ids:
            placeholders = ','.join('?' for _ in unread_ids)
            cur.execute(
                f"UPDATE messages SET status = 'received' WHERE message_id IN ({placeholders}) AND status = 'not_received'",
                unread_ids
            )
            conn.commit()

        # Format output
        output = []
        for _, from_agent, msg_text, msg_status, created_at in rows:
            output.append(f"From: {from_agent}")
            output.append(f"Message: {msg_text}")
            output.append(f"Status: {msg_status}")   # Original before update (if any)
            output.append(f"Sent: {created_at}")
            output.append("---")
        return "\n".join(output)


def team_email_get_sent_messages(to_agent: Optional[str] = None, status: Optional[str] = None) -> str:
    """
    Inspect messages sent by the calling agent. Enables review of outgoing correspondence
    and tracking of whether recipients have read them.

    Args:
        to_agent (str, optional): Only show messages sent to this specific agent.
        status (str, optional): 'not_received' (unread by recipient), 'received' (read by recipient),
                                or None/empty string (all messages).

    Returns:
        str: Formatted list of sent messages, or "No sent messages found."
    """
    caller = current_agent_name.get()
    if not caller:
        return "Error: No agent context detected. Cannot retrieve sent messages."

    if status == "":
        status = None
    if status is not None and status not in ('not_received', 'received'):
        raise ValueError("status must be 'not_received', 'received', or None/empty")

    conditions = ["from_agent = ?"]
    params = [caller]
    if to_agent:
        conditions.append("to_agent = ?")
        params.append(to_agent)
    if status is not None:
        conditions.append("status = ?")
        params.append(status)

    query = f"""
        SELECT message_id, to_agent, message, status, created_at
        FROM messages
        WHERE {' AND '.join(conditions)}
        ORDER BY created_at ASC
    """

    with _get_db() as conn:
        cur = conn.cursor()
        cur.execute(query, params)
        rows = cur.fetchall()

        if not rows:
            return "No sent messages found."

        output = []
        for _, to_agent_name, msg_text, msg_status, created_at in rows:
            output.append(f"To: {to_agent_name}")
            output.append(f"Message: {msg_text}")
            output.append(f"Status: {msg_status}")
            output.append(f"Sent: {created_at}")
            output.append("---")
        return "\n".join(output)
