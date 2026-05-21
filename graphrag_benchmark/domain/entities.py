from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Node:
    id: str
    labels: list[str]
    lookup_field: str = "id"
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class Path:
    anchor_id: str
    anchor_name: str
    anchor_field: str
    nodes: list[str]
    relations: list[str]

    def to_context(self) -> str:
        if not self.relations:
            return f"Anchor entity: {self.anchor_name} ({self.anchor_field}={self.anchor_id})"
        rel_desc = " -> ".join(rel.replace("_", " ").lower() for rel in self.relations)
        return (
            f"Anchor entity: {self.anchor_name} ({self.anchor_field}={self.anchor_id}); "
            f"Business connection chain: {rel_desc}"
        )


@dataclass(slots=True)
class CypherQuery:
    query: str
    query_type: str
    path_context: str
    anchor_name: str = ""
    anchor_field: str = "id"
    anchor_value: str = ""
    relations: list[str] = field(default_factory=list)


@dataclass(slots=True)
class ValidatedCypherItem:
    type: str
    cypher: str
    path_context: str
    anchor_name: str
    anchor_field: str
    anchor_value: str
    relations: list[str]
    db_result: Any

    @classmethod
    def from_query(cls, query: CypherQuery, db_result: Any) -> ValidatedCypherItem:
        return cls(
            type=query.query_type,
            cypher=query.query,
            path_context=query.path_context,
            anchor_name=query.anchor_name,
            anchor_field=query.anchor_field,
            anchor_value=query.anchor_value,
            relations=list(query.relations),
            db_result=db_result,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "cypher": self.cypher,
            "path_context": self.path_context,
            "anchor_name": self.anchor_name,
            "anchor_field": self.anchor_field,
            "anchor_value": self.anchor_value,
            "relations": self.relations,
            "db_result": self.db_result,
        }


@dataclass(slots=True)
class QAItem:
    question: str
    cypher: str
    answer: str
    type: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "question": self.question,
            "cypher": self.cypher,
            "answer": self.answer,
        }
