from __future__ import annotations

import re
from typing import Any

from neo4j import AsyncGraphDatabase
from neo4j.graph import Node as Neo4jNode

from graphrag_benchmark.domain.entities import Node, Path
from graphrag_benchmark.domain.interfaces import INeo4jRepository


class Neo4jRepository(INeo4jRepository):
    _ANCHOR_FIELD_PRIORITY = ("id", "name", "title", "ticker", "symbol")
    _SAFE_PROPERTY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

    def __init__(self, uri: str, user: str, password: str, database: str) -> None:
        self._driver = AsyncGraphDatabase.driver(uri, auth=(user, password))
        self._database = database

    async def get_schema(self) -> tuple[list[str], list[str]]:
        apoc_query = "CALL apoc.meta.schema() YIELD value RETURN value"
        labels_query = "CALL db.labels() YIELD label RETURN collect(label) AS labels"
        rels_query = (
            "CALL db.relationshipTypes() YIELD relationshipType "
            "RETURN collect(relationshipType) AS rels"
        )
        async with self._driver.session(database=self._database) as session:
            try:
                apoc_result = await session.run(apoc_query)
                apoc_record = await apoc_result.single()
                schema_map = apoc_record["value"] if apoc_record else {}
                labels, rels = self._parse_apoc_schema(schema_map)
                if labels and rels:
                    return labels, rels
            except Exception:
                # Fallback when APOC is unavailable or restricted.
                pass

            labels_result = await session.run(labels_query)
            labels_record = await labels_result.single()
            rels_result = await session.run(rels_query)
            rels_record = await rels_result.single()
        labels = labels_record["labels"] if labels_record else []
        rels = rels_record["rels"] if rels_record else []
        return labels, rels

    async def get_anchor_nodes(self, label: str, limit: int) -> list[Node]:
        query = (
            f"MATCH (n:`{label}`) "
            "WHERE any(k IN ['id', 'name', 'title', 'ticker', 'symbol'] WHERE n[k] IS NOT NULL) "
            "OPTIONAL MATCH (n)-[r]-() "
            "WITH n, count(r) AS degree, count(DISTINCT type(r)) AS rel_type_count "
            "ORDER BY rel_type_count DESC, degree DESC "
            "LIMIT $limit "
            "RETURN n, labels(n) AS node_labels, rel_type_count, degree"
        )
        async with self._driver.session(database=self._database) as session:
            result = await session.run(query, limit=limit)
            records = await result.data()

        anchors: list[Node] = []
        for record in records:
            raw_node: Neo4jNode | dict[str, Any] = record["n"]
            node_properties = dict(raw_node)
            lookup = self._pick_anchor_lookup(node_properties)
            if lookup is None:
                continue
            lookup_field, lookup_value = lookup
            if isinstance(raw_node, dict):
                labels = [str(item) for item in record.get("node_labels", [label])]
            else:
                labels = [str(item) for item in raw_node.labels]
            anchors.append(
                Node(
                    id=lookup_value,
                    labels=labels,
                    lookup_field=lookup_field,
                    properties=node_properties,
                )
            )
        return anchors

    async def extract_paths(
        self,
        anchor_field: str,
        anchor_value: str,
        min_hops: int,
        max_hops: int,
    ) -> list[Path]:
        self._validate_property_name(anchor_field)
        query = (
            f"MATCH (a) WHERE toString(a.{anchor_field}) = $anchor_value "
            f"MATCH p=(a)-[*{min_hops}..{max_hops}]->(b) "
            "WITH a, p, [r IN relationships(p) | type(r)] AS rel_types "
            "WITH a, rel_types, collect(p)[0] AS p "
            "WITH a, p, rel_types, size(rel_types) AS hop_count "
            "ORDER BY hop_count DESC "
            "LIMIT 15 "
            "RETURN coalesce(toString(a.name), toString(a.title), toString(a.id)) AS anchor_name, "
            "[n IN nodes(p) | coalesce(head(labels(n)), 'Node')] AS node_labels, "
            "rel_types"
        )
        async with self._driver.session(database=self._database) as session:
            result = await session.run(query, anchor_value=anchor_value)
            records = await result.data()

        paths: list[Path] = []
        for record in records:
            paths.append(
                Path(
                    anchor_id=anchor_value,
                    anchor_name=str(record.get("anchor_name", anchor_value)),
                    anchor_field=anchor_field,
                    nodes=[str(item) for item in record["node_labels"]],
                    relations=[str(item) for item in record["rel_types"]],
                )
            )
        return paths

    async def validate_cypher(
        self,
        query: str,
        parameters: dict[str, Any] | None = None,
    ) -> Any | None:
        async with self._driver.session(database=self._database) as session:
            result = await session.run(query, **(parameters or {}))
            data = await result.data()
        if not data:
            return None
        return data

    async def close(self) -> None:
        await self._driver.close()

    def _pick_anchor_lookup(self, properties: dict[str, Any]) -> tuple[str, str] | None:
        for field in self._ANCHOR_FIELD_PRIORITY:
            value = properties.get(field)
            if value is None:
                continue
            value_as_text = str(value).strip()
            if value_as_text:
                return field, value_as_text
        return None

    def _validate_property_name(self, property_name: str) -> None:
        if not self._SAFE_PROPERTY_RE.match(property_name):
            raise ValueError(f"Unsafe property name for Cypher: {property_name}")

    def _parse_apoc_schema(self, schema_map: Any) -> tuple[list[str], list[str]]:
        if not isinstance(schema_map, dict):
            return [], []

        labels: set[str] = set()
        rels: set[str] = set()
        for key, meta in schema_map.items():
            if not isinstance(meta, dict):
                continue
            entry_type = str(meta.get("type", "")).upper()
            if entry_type == "NODE":
                labels.add(str(key))
                continue
            if entry_type == "RELATIONSHIP":
                rels.add(str(key))
        return sorted(labels), sorted(rels)
