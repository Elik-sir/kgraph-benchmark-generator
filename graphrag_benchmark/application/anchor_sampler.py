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
            "Sampling connectivity-rich anchors for %s labels (top %s per label)",
            len(labels),
            self._anchors_per_label,
        )
        tasks = [
            self._repository.get_anchor_nodes(label=label, limit=self._anchors_per_label)
            for label in labels
        ]
        grouped_anchors = await asyncio.gather(*tasks)
        anchors = [anchor for group in grouped_anchors for anchor in group]
        logger.info("Collected %s anchor nodes", len(anchors))
        return anchors
