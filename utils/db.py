# Copyright (c) 2026 Khalil ElAjmi
# Licensed under the MIT License.
# See LICENSE file in the project root for full license information.

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np


class FaceDatabase:
    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.db_path.exists():
            self.db_path.write_text("{}", encoding="utf-8")
        self.data: Dict[str, Dict[str, List[List[float]]]] = {}
        self.load()

    def load(self) -> None:
        try:
            raw = self.db_path.read_text(encoding="utf-8").strip()
            self.data = json.loads(raw) if raw else {}
        except (json.JSONDecodeError, OSError):
            self.data = {}

    def save(self) -> None:
        self.db_path.write_text(json.dumps(self.data, indent=2), encoding="utf-8")

    def add_embedding(self, name: str, embedding: np.ndarray) -> None:
        if name not in self.data:
            self.data[name] = {"embeddings": []}
        self.data[name]["embeddings"].append(embedding.astype(float).tolist())
        self.save()

    def all_embeddings(self) -> List[Tuple[str, np.ndarray]]:
        records: List[Tuple[str, np.ndarray]] = []
        for person, payload in self.data.items():
            for emb in payload.get("embeddings", []):
                try:
                    vec = np.asarray(emb, dtype=np.float32)
                    if vec.size > 0:
                        records.append((person, vec))
                except Exception:
                    continue
        return records
