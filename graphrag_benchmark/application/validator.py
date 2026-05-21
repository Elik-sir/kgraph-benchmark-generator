from __future__ import annotations

from typing import Any

from graphrag_benchmark.domain.entities import CypherQuery
from graphrag_benchmark.domain.interfaces import INeo4jRepository


class CypherValidator:
    def __init__(self, repository: INeo4jRepository) -> None:
        self._repository = repository

    async def validate(
        self,
        queries: list[CypherQuery],
        parameters: dict[str, Any] | None = None,
    ) -> list[tuple[CypherQuery, Any]]:
        valid: list[tuple[CypherQuery, Any]] = []
        for query in queries:
            result = await self._repository.validate_cypher(query.query, parameters=parameters)
            if result in (None, [], {}, ""):
                continue
            valid.append((query, result))
        return valid
