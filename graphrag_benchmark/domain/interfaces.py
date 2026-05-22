from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

from graphrag_benchmark.domain.entities import (
    CypherQuery,
    GeneratedQueryDraft,
    Node,
    OntologyPattern,
    Path,
    QAItem,
    SubgraphContext,
)


class INeo4jRepository(ABC):
    @abstractmethod
    async def get_schema(self) -> tuple[list[str], list[str]]:
        raise NotImplementedError

    @abstractmethod
    async def get_anchor_nodes(self, label: str, limit: int) -> list[Node]:
        raise NotImplementedError

    @abstractmethod
    async def extract_paths(
        self,
        anchor_field: str,
        anchor_value: str,
        min_hops: int,
        max_hops: int,
    ) -> list[Path]:
        raise NotImplementedError

    @abstractmethod
    async def extract_subgraph(
        self,
        anchor_field: str,
        anchor_value: str,
        relations: list[str],
    ) -> SubgraphContext | None:
        raise NotImplementedError

    @abstractmethod
    async def get_ontology_patterns(self, max_hops: int, limit_per_hop: int) -> list[OntologyPattern]:
        raise NotImplementedError

    @abstractmethod
    async def validate_cypher(self, query: str, parameters: dict[str, Any] | None = None) -> Any | None:
        raise NotImplementedError

    @abstractmethod
    async def close(self) -> None:
        raise NotImplementedError


class ILLMService(ABC):
    @abstractmethod
    async def translate(self, query: CypherQuery, db_result: Any) -> QAItem:
        raise NotImplementedError


class ILLMQueryGenerator(ABC):
    @abstractmethod
    async def generate(
        self,
        subgraph: SubgraphContext,
        query_type: str,
        schema_labels: list[str],
        schema_relations: list[str],
        feedback: str | None = None,
    ) -> GeneratedQueryDraft:
        raise NotImplementedError


class IDatasetStorage(ABC):
    @abstractmethod
    async def append(self, item: QAItem) -> None:
        raise NotImplementedError

    @abstractmethod
    async def read_all(self) -> list[dict[str, Any]]:
        raise NotImplementedError
