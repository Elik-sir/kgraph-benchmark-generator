from __future__ import annotations

import asyncio
import logging

from graphrag_benchmark.domain.entities import Node
from graphrag_benchmark.domain.interfaces import INeo4jRepository


logger = logging.getLogger(__name__)


class AnchorSampler:
    def __init__(self, repository: INeo4jRepository, anchors_per_label: int) -> None:
        self._repository = repository
        self._anchors_per_label = anchors_per_label

    async def sample(self) -> list[Node]:
        labels, _ = await self._repository.get_schema()
        if not labels:
            return []

        logger.info(
            "Sampling diversity-rich anchors for %s labels (top %s per label)",
            len(labels),
            self._anchors_per_label,
        )
        tasks = [
            self._repository.get_anchor_nodes(label=label, limit=self._anchors_per_label)
            for label in labels
        ]
        grouped_anchors = await asyncio.gather(*tasks)
        anchors = self._dedupe_anchors(
            [anchor for group in grouped_anchors for anchor in group]
        )
        logger.info("Collected %s unique anchor nodes", len(anchors))
        return anchors

    @staticmethod
    def _anchor_rank(anchor: Node) -> tuple[int, float, int]:
        return (
            anchor.anchor_rel_type_count,
            anchor.anchor_diversity_ratio,
            anchor.anchor_degree,
        )

    @classmethod
    def _dedupe_anchors(cls, anchors: list[Node]) -> list[Node]:
        best_by_key: dict[tuple[str, str], Node] = {}
        for anchor in anchors:
            key = (anchor.lookup_field, anchor.id)
            existing = best_by_key.get(key)
            if existing is None or cls._anchor_rank(anchor) > cls._anchor_rank(existing):
                best_by_key[key] = anchor
        return sorted(best_by_key.values(), key=cls._anchor_rank, reverse=True)
