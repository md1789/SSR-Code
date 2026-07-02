from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .schema import SCHEMA_SQL


class SQLiteStore:
    def __init__(self, run_dir: str | Path, run_id: str, config: dict[str, Any]):
        self.run_dir = Path(run_dir)
        self.run_id = run_id
        self.run_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.run_dir / "run.sqlite"
        self.conn = sqlite3.connect(self.db_path)
        self.conn.executescript(SCHEMA_SQL)
        self.conn.execute(
            "INSERT OR REPLACE INTO runs(run_id, created_at, config_json) VALUES (?, ?, ?)",
            (run_id, _now(), json.dumps(config, indent=2, sort_keys=True)),
        )
        self.conn.commit()
        self.results_path = self.run_dir / "results.jsonl"

    def record_result(self, result: dict[str, Any]) -> None:
        status = result.get("status", "ERROR")
        patch_status = result.get("patch_status", "FAILED_PARSE")
        self.conn.execute(
            """
            INSERT INTO results(run_id, instance_id, method, status, patch_status, result_json, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.run_id,
                result.get("instance_id", ""),
                result.get("method", ""),
                status,
                patch_status,
                json.dumps(result, sort_keys=True),
                _now(),
            ),
        )
        self.conn.commit()
        with self.results_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(result, sort_keys=True) + "\n")

    def write_artifact(self, instance_id: str, method: str, name: str, content: Any) -> str:
        safe_instance = _safe(instance_id)
        safe_method = _safe(method)
        artifact_dir = self.run_dir / "artifacts" / safe_instance / safe_method
        artifact_dir.mkdir(parents=True, exist_ok=True)
        suffix = ".json" if isinstance(content, (dict, list)) else ".txt"
        path = artifact_dir / f"{_safe(name)}{suffix}"
        if isinstance(content, (dict, list)):
            path.write_text(json.dumps(content, indent=2, sort_keys=True), encoding="utf-8")
        else:
            path.write_text(str(content), encoding="utf-8")
        return str(path.relative_to(self.run_dir)).replace("\\", "/")

    def close(self) -> None:
        self.conn.close()


def _safe(value: str) -> str:
    return "".join(ch if ch.isalnum() or ch in "-_." else "_" for ch in value)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()

