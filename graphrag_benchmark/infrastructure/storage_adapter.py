from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

from graphrag_benchmark.domain.entities import QAItem
from graphrag_benchmark.domain.interfaces import IDatasetStorage


class JsonlDatasetStorage(IDatasetStorage):
    def __init__(self, output_path: str) -> None:
        self._path = Path(output_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()

    async def append(self, item: QAItem) -> None:
        row = json.dumps(item.to_dict(), ensure_ascii=False)
        async with self._lock:
            with self._path.open("a", encoding="utf-8") as file:
                file.write(f"{row}\n")

    async def read_all(self) -> list[dict[str, Any]]:
        if not self._path.exists():
            return []
        rows: list[dict[str, Any]] = []
        async with self._lock:
            with self._path.open("r", encoding="utf-8") as file:
                for line in file:
                    line = line.strip()
                    if not line:
                        continue
                    rows.append(json.loads(line))
        return rows

    async def convert_to_json_array(self, output_path: str) -> None:
        dataset = await self.read_all()
        with Path(output_path).open("w", encoding="utf-8") as file:
            json.dump(dataset, file, ensure_ascii=False, indent=2)
