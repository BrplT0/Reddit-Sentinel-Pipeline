from __future__ import annotations

import json
import os
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any
from uuid import uuid4

from src.core.timeutils import utc_now


class CheckpointStore:
    """Atomic JSON checkpoint store keyed by (stage, run_key) for crash-safe resumption."""

    def __init__(self, checkpoints_dir: Path | str) -> None:
        self.checkpoints_dir = Path(checkpoints_dir)
        self.checkpoints_dir.mkdir(parents=True, exist_ok=True)

    def _path_for(self, stage: str, run_key: str) -> Path:
        return self.checkpoints_dir / f"{stage}__{run_key}.json"

    def _load(self, stage: str, run_key: str) -> dict[str, Any]:
        path = self._path_for(stage, run_key)
        if not path.exists():
            return {
                "stage": stage,
                "run_key": run_key,
                "updated_at_utc": None,
                "completed": {},
            }
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        if not isinstance(data.get("completed"), dict):
            data["completed"] = {}
        return data

    def _save_atomic(self, stage: str, run_key: str, payload: dict[str, Any]) -> Path:
        target = self._path_for(stage, run_key)
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target.parent / f".{target.name}.{uuid4().hex}.tmp"
        payload["updated_at_utc"] = utc_now().isoformat()

        try:
            with tmp_path.open("w", encoding="utf-8") as fh:
                json.dump(payload, fh, indent=2, sort_keys=True)
            os.replace(tmp_path, target)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

        return target

    def get_completed_ids(self, stage: str, run_key: str) -> set[str]:
        return set(self._load(stage, run_key)["completed"].keys())

    def is_completed(self, stage: str, run_key: str, item_id: str) -> bool:
        return str(item_id) in self._load(stage, run_key)["completed"]

    def get_entry(self, stage: str, run_key: str, item_id: str) -> dict[str, Any] | None:
        entry = self._load(stage, run_key)["completed"].get(str(item_id))
        return dict(entry) if isinstance(entry, dict) else None

    def mark_completed(
        self,
        stage: str,
        run_key: str,
        item_id: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        payload = self._load(stage, run_key)
        entry: dict[str, Any] = {"completed_at_utc": utc_now().isoformat()}
        if metadata:
            entry.update(metadata)
        payload["completed"][str(item_id)] = entry
        self._save_atomic(stage, run_key, payload)

    def mark_batch_completed(
        self,
        stage: str,
        run_key: str,
        item_ids: Iterable[str],
    ) -> None:
        payload = self._load(stage, run_key)
        timestamp = utc_now().isoformat()
        for item_id in item_ids:
            payload["completed"][str(item_id)] = {"completed_at_utc": timestamp}
        self._save_atomic(stage, run_key, payload)

    def mark_batch_completed_with_metadata(
        self,
        stage: str,
        run_key: str,
        items: Mapping[str, dict[str, Any]],
    ) -> None:
        payload = self._load(stage, run_key)
        timestamp = utc_now().isoformat()
        for item_id, metadata in items.items():
            entry: dict[str, Any] = {"completed_at_utc": timestamp}
            entry.update(metadata)
            payload["completed"][str(item_id)] = entry
        self._save_atomic(stage, run_key, payload)

    def clear(self, stage: str, run_key: str) -> None:
        self._path_for(stage, run_key).unlink(missing_ok=True)
