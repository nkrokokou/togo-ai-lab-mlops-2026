"""Persist successful predictions in a local SQLite journal."""

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path


def initialize_journal(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with closing(sqlite3.connect(path, timeout=5)) as database:
        database.execute("PRAGMA journal_mode=WAL")
        with database:
            database.execute("""
                CREATE TABLE IF NOT EXISTS predictions (
                    prediction_id INTEGER PRIMARY KEY,
                    id_avis TEXT NOT NULL,
                    predicted_at_utc TEXT NOT NULL,
                    label TEXT NOT NULL CHECK (label IN ('negatif', 'neutre', 'positif')),
                    model_version TEXT NOT NULL,
                    text_length INTEGER NOT NULL CHECK (text_length > 0)
                )
            """)
            database.execute("""
                CREATE INDEX IF NOT EXISTS predictions_by_opinion
                ON predictions (id_avis, prediction_id)
            """)


def record_prediction(
    path: Path, *, id_avis: str, label: str, model_version: str, text_length: int
) -> int:
    predicted_at = datetime.now(timezone.utc).isoformat(timespec="milliseconds")
    with closing(sqlite3.connect(path, timeout=5)) as database, database:
        cursor = database.execute(
            """
            INSERT INTO predictions
                (id_avis, predicted_at_utc, label, model_version, text_length)
            VALUES (?, ?, ?, ?, ?)
            """,
            (id_avis, predicted_at, label, model_version, text_length),
        )
        return cursor.lastrowid
