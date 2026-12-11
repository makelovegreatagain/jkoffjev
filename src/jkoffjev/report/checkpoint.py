"""Resumable JSONL checkpointing for long-running directory scans."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class ScanCheckpoint:
    """Append-only JSONL state store enabling crash-safe resumable scans."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._records: dict[str, dict[str, Any]] = {}
        if self.path.is_file():
            self._load_existing()

    def _load_existing(self) -> None:
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    # Ignore truncated trailing line from an interrupted write.
                    continue
                fpath = rec.get("file_path")
                if fpath:
                    self._records[str(fpath)] = rec

    def has_completed(self, file_path: str | Path) -> bool:
        key = str(Path(file_path).resolve())
        rec = self._records.get(key)
        return rec is not None and rec.get("status") == "ok"

    def get(self, file_path: str | Path) -> dict[str, Any] | None:
        return self._records.get(str(Path(file_path).resolve()))

    def record(self, item: dict[str, Any]) -> None:
        fpath = str(item["file_path"])
        self._records[fpath] = item
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(item, ensure_ascii=False) + "\n")

    def all_records(self) -> list[dict[str, Any]]:
        return list(self._records.values())
