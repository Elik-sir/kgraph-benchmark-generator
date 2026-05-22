from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class Node:
    id: str
    labels: list[str]
    lookup_field: str = "id"
    properties: dict[str, Any] = field(default_factory=dict)
    anchor_rel_type_count: int = 0
    anchor_diversity_ratio: float = 0.0
    anchor_degree: int = 0


@dataclass(slots=True)
class SubgraphNode:
    labels: list[str]
    name: str
    properties: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class SubgraphContext:
    anchor_name: str
    anchor_field: str
    anchor_value: str
    nodes: list[SubgraphNode]
    relations: list[str]

    def to_text(self) -> str:
        lines = [
            f"Anchor: {self.anchor_name} ({self.anchor_field}={self.anchor_value})",
            "Path:",
        ]
        for index, node in enumerate(self.nodes):
            label_text = "/".join(node.labels) if node.labels else "Node"
            lines.append(f"  [{index}] {label_text}: {node.name}")
            if node.properties:
                props = ", ".join(f"{key}={value}" for key, value in node.properties.items())
                lines.append(f"      properties: {props}")
            if index < len(self.relations):
                lines.append(f"      -[{self.relations[index]}]->")
        return "\n".join(lines)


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
class OntologyPattern:
    nodes: list[str]
    relations: list[str]
    frequency: int = 0

    def to_context(self) -> str:
        if not self.relations or not self.nodes:
            return "Ontology pattern: unknown"
        parts = [self.nodes[0]]
        for index, relation in enumerate(self.relations):
            parts.append(f"-[{relation}]->")
            if index + 1 < len(self.nodes):
                parts.append(self.nodes[index + 1])
        return "Ontology pattern: " + " ".join(parts)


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
class GeneratedQueryDraft:
    cypher: str
    question: str
    query_type: str
    path_context: str
    anchor_name: str
    anchor_field: str
    anchor_value: str
    relations: list[str] = field(default_factory=list)

    def to_cypher_query(self) -> CypherQuery:
        return CypherQuery(
            query=self.cypher,
            query_type=self.query_type,
            path_context=self.path_context,
            anchor_name=self.anchor_name,
            anchor_field=self.anchor_field,
            anchor_value=self.anchor_value,
            relations=list(self.relations),
        )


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
