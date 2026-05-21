from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path

from graphrag_benchmark.domain.entities import CypherQuery


class QueryDeduplicator:
    def __init__(self, existing_fingerprints: set[str] | None = None) -> None:
        self._seen = set(existing_fingerprints or [])
        self._lock = asyncio.Lock()

    @staticmethod
    def fingerprint(query: CypherQuery) -> str:
        normalized = re.sub(r"\s+", " ", query.query.strip())
        return f"{query.query_type}|{normalized}"

    @classmethod
    def load_existing_from_jsonl(cls, path: str) -> QueryDeduplicator:
        return cls.load_existing([path])

    @classmethod
    def load_existing(cls, paths: list[str]) -> QueryDeduplicator:
        fingerprints: set[str] = set()
        for path in paths:
            file_path = Path(path)
            if not file_path.exists():
                continue
            with file_path.open("r", encoding="utf-8") as file:
                for line in file:
                    line = line.strip()
                    if not line:
                        continue
                    row = json.loads(line)
                    cypher = str(row.get("cypher", "")).strip()
                    query_type = str(row.get("type", "")).strip()
                    if not cypher or not query_type:
                        continue
                    normalized = re.sub(r"\s+", " ", cypher)
                    fingerprints.add(f"{query_type}|{normalized}")
        return cls(existing_fingerprints=fingerprints)

    async def try_claim(self, query: CypherQuery) -> bool:
        key = self.fingerprint(query)
        async with self._lock:
            if key in self._seen:
                return False
            self._seen.add(key)
            return True

    async def release(self, query: CypherQuery) -> None:
        key = self.fingerprint(query)
        async with self._lock:
            self._seen.discard(key)
