from __future__ import annotations

from graphrag_benchmark.domain.entities import Node, Path
from graphrag_benchmark.domain.interfaces import INeo4jRepository


class PathExtractor:
    def __init__(self, repository: INeo4jRepository, min_hops: int = 3, max_hops: int = 4) -> None:
        self._repository = repository
        self._min_hops = min_hops
        self._max_hops = max_hops

    async def extract_for_anchor(self, anchor: Node) -> list[Path]:
        one_hop_paths = await self._repository.extract_paths(
            anchor_field=anchor.lookup_field,
            anchor_value=anchor.id,
            min_hops=1,
            max_hops=1,
        )
        multi_hop_min = max(self._min_hops, 2)
        multi_hop_paths: list[Path] = []
        if multi_hop_min <= self._max_hops:
            multi_hop_paths = await self._repository.extract_paths(
                anchor_field=anchor.lookup_field,
                anchor_value=anchor.id,
                min_hops=multi_hop_min,
                max_hops=self._max_hops,
            )
        return self._dedupe_paths(one_hop_paths + multi_hop_paths)

    @staticmethod
    def _dedupe_paths(paths: list[Path]) -> list[Path]:
        seen: set[tuple[str, ...]] = set()
        unique: list[Path] = []
        for path in paths:
            key = tuple(path.relations)
            if key in seen:
                continue
            seen.add(key)
            unique.append(path)
        return unique
