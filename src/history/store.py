"""SQLite-backed Experiment History repository for saving and comparing runs."""

from __future__ import annotations

from contextlib import closing
import json
from pathlib import Path
import sqlite3
from typing import Any

from src.models import (
    ExecutionMode,
    ExperimentConfig,
    ExperimentRecord,
    PerformanceMetrics,
)
from src.monitoring.metrics import build_comparison_summary, enrich_records_with_speedup

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS experiments (
    experiment_id TEXT PRIMARY KEY,
    timestamp TEXT NOT NULL,
    group_id TEXT,
    algorithm TEXT NOT NULL,
    mode TEXT NOT NULL,
    dataset_size INTEGER NOT NULL,
    n_workers INTEGER NOT NULL,
    execution_time_sec REAL NOT NULL,
    config_json TEXT NOT NULL,
    metrics_json TEXT NOT NULL,
    result_summary_json TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_experiments_algorithm ON experiments(algorithm);
CREATE INDEX IF NOT EXISTS idx_experiments_mode ON experiments(mode);
CREATE INDEX IF NOT EXISTS idx_experiments_group_id ON experiments(group_id);
CREATE INDEX IF NOT EXISTS idx_experiments_timestamp ON experiments(timestamp);
"""


class ExperimentHistoryStore:
    """Persistent storage for past experiments using SQLite."""

    def __init__(self, db_path: str | Path = "data/experiments.db") -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.executescript(_SCHEMA_SQL)
            conn.commit()

    def save(self, record: ExperimentRecord) -> str:
        """Insert or update an ``ExperimentRecord`` and return its ``experiment_id``."""
        with closing(self._connect()) as conn:
            conn.execute(
                """
                INSERT OR REPLACE INTO experiments (
                    experiment_id, timestamp, group_id, algorithm, mode,
                    dataset_size, n_workers, execution_time_sec,
                    config_json, metrics_json, result_summary_json, notes
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.experiment_id,
                    record.timestamp,
                    record.group_id,
                    record.config.algorithm,
                    record.config.mode.value,
                    int(record.config.dataset_size),
                    int(record.metrics.n_workers),
                    float(record.metrics.execution_time_sec),
                    json.dumps(record.config.to_dict()),
                    json.dumps(record.metrics.to_dict()),
                    json.dumps(record.result_summary),
                    record.notes,
                ),
            )
            conn.commit()
        return record.experiment_id

    def save_many(self, records: list[ExperimentRecord]) -> list[str]:
        """Save multiple experiment records and return their IDs."""
        return [self.save(rec) for rec in records]

    def _row_to_record(self, row: sqlite3.Row) -> ExperimentRecord:
        return ExperimentRecord(
            experiment_id=row["experiment_id"],
            timestamp=row["timestamp"],
            group_id=row["group_id"],
            config=ExperimentConfig.from_dict(json.loads(row["config_json"])),
            metrics=PerformanceMetrics.from_dict(json.loads(row["metrics_json"])),
            result_summary=json.loads(row["result_summary_json"]),
            notes=row["notes"] or "",
        )

    def get(self, experiment_id: str) -> ExperimentRecord | None:
        """Fetch a single experiment by ID."""
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM experiments WHERE experiment_id = ?",
                (experiment_id,),
            ).fetchone()
        return self._row_to_record(row) if row is not None else None

    def list_all(
        self,
        algorithm: str | None = None,
        mode: ExecutionMode | str | None = None,
        group_id: str | None = None,
        limit: int | None = None,
    ) -> list[ExperimentRecord]:
        """Query stored experiments ordered from newest to oldest."""
        clauses: list[str] = []
        params: list[Any] = []

        if algorithm is not None:
            clauses.append("algorithm = ?")
            params.append(algorithm)
        if mode is not None:
            mode_val = mode.value if isinstance(mode, ExecutionMode) else str(mode)
            clauses.append("mode = ?")
            params.append(mode_val)
        if group_id is not None:
            clauses.append("group_id = ?")
            params.append(group_id)

        query = "SELECT * FROM experiments"
        if clauses:
            query += " WHERE " + " AND ".join(clauses)
        query += " ORDER BY timestamp DESC, rowid DESC"
        if limit is not None and limit > 0:
            query += " LIMIT ?"
            params.append(int(limit))

        with closing(self._connect()) as conn:
            rows = conn.execute(query, params).fetchall()
        return [self._row_to_record(r) for r in rows]

    def compare(self, experiment_ids: list[str]) -> dict[str, Any]:
        """Load selected experiments, compute speedup/efficiency, and return comparison summary."""
        records: list[ExperimentRecord] = []
        for eid in experiment_ids:
            rec = self.get(eid)
            if rec is not None:
                records.append(rec)

        enrich_records_with_speedup(records)
        summary = build_comparison_summary(records)
        summary["records"] = records
        return summary

    def delete(self, experiment_id: str) -> bool:
        """Delete an experiment record by ID. Returns True if a row was deleted."""
        with closing(self._connect()) as conn:
            cursor = conn.execute(
                "DELETE FROM experiments WHERE experiment_id = ?",
                (experiment_id,),
            )
            conn.commit()
            return cursor.rowcount > 0

    def clear(self) -> int:
        """Delete all stored experiments and return the number of rows removed."""
        with closing(self._connect()) as conn:
            cursor = conn.execute("DELETE FROM experiments")
            conn.commit()
            return cursor.rowcount

    def count(self) -> int:
        """Return total number of saved experiments."""
        with closing(self._connect()) as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM experiments").fetchone()
            return int(row["cnt"]) if row is not None else 0
