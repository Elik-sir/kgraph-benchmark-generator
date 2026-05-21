from __future__ import annotations

import asyncio
import json
from pathlib import Path

from graphrag_benchmark.domain.entities import ValidatedCypherItem


class JsonlCypherStorage:
    def __init__(self, output_path: str) -> None:
        self._path = Path(output_path)
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = asyncio.Lock()

    async def append(self, item: ValidatedCypherItem) -> None:
        row = json.dumps(item.to_dict(), ensure_ascii=False, default=str)
        async with self._lock:
            with self._path.open("a", encoding="utf-8") as file:
                file.write(f"{row}\n")
