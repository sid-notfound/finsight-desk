"""Durable LangGraph checkpointer: PostgreSQL (Neon) in production, SQLite locally.

A run paused at human review is stored here, so it survives an app restart.
"""

from __future__ import annotations

import sqlite3
from pathlib import Path

from .config import Settings


def open_checkpointer(settings: Settings):
    if settings.use_postgres:
        import psycopg
        from langgraph.checkpoint.postgres import PostgresSaver
        from psycopg.rows import dict_row

        conn = psycopg.connect(settings.database_url, autocommit=True, prepare_threshold=0, row_factory=dict_row)
        saver = PostgresSaver(conn)
        saver.setup()
        return saver
    from langgraph.checkpoint.sqlite import SqliteSaver

    path = Path(settings.checkpoint_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    saver = SqliteSaver(sqlite3.connect(str(path), check_same_thread=False))
    saver.setup()
    return saver
