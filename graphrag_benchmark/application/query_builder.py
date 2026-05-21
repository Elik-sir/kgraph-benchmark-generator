from __future__ import annotations

from graphrag_benchmark.domain.entities import CypherQuery, Path


class QueryBuilder:
    _ANCHOR_PROPERTY_CANDIDATES = ("name", "title", "ticker", "headquarters", "id", "symbol")

    @staticmethod
    def _quote_cypher_string(value: str) -> str:
        return value.replace("\\", "\\\\").replace("'", "\\'")

    @staticmethod
    def _safe_property_name(property_name: str) -> bool:
        return property_name.replace("_", "").isalnum()

    def build_anchor_properties(
        self,
        anchor_name: str,
        anchor_field: str,
        anchor_value: str,
        properties: dict,
    ) -> list[CypherQuery]:
        escaped_anchor_value = self._quote_cypher_string(anchor_value)
        anchor_match = f"MATCH (n0 {{{anchor_field}: '{escaped_anchor_value}'}})"
        queries: list[CypherQuery] = []

        for property_name in self._ANCHOR_PROPERTY_CANDIDATES:
            raw_value = properties.get(property_name)
            if raw_value is None or not self._safe_property_name(property_name):
                continue
            if property_name == anchor_field:
                continue
            queries.append(
                CypherQuery(
                    query=f"{anchor_match} RETURN n0.{property_name} AS value LIMIT 1",
                    query_type="simple",
                    path_context=(
                        f"Anchor entity: {anchor_name} ({anchor_field}={anchor_value}); "
                        f"Property: {property_name}"
                    ),
                    anchor_name=anchor_name,
                    anchor_field=anchor_field,
                    anchor_value=anchor_value,
                    relations=[],
                )
            )
        return queries

    def build(self, path: Path) -> list[CypherQuery]:
        if len(path.nodes) < 2:
            return []

        hops = len(path.relations)
        rel_pattern = "".join(
            f"-[:{rel}]->(n{idx + 1})" for idx, rel in enumerate(path.relations)
        )
        escaped_anchor_id = self._quote_cypher_string(path.anchor_id)
        anchor_match = f"MATCH (n0 {{{path.anchor_field}: '{escaped_anchor_id}'}})"
        query_meta = {
            "path_context": path.to_context(),
            "anchor_name": path.anchor_name,
            "anchor_field": path.anchor_field,
            "anchor_value": path.anchor_id,
            "relations": list(path.relations),
        }

        queries: list[CypherQuery] = []

        if hops == 1:
            relation = path.relations[0]
            one_hop_pattern = f"-[:{relation}]->(n1)"
            queries.append(
                CypherQuery(
                    query=(
                        f"{anchor_match} "
                        f"MATCH (n0){one_hop_pattern} "
                        "RETURN coalesce(n1.name, n1.title, n1.id) AS value LIMIT 1"
                    ),
                    query_type="simple",
                    path_context=(
                        f"Anchor entity: {path.anchor_name} "
                        f"({path.anchor_field}={path.anchor_id}); "
                        f"Business connection: {relation.replace('_', ' ').lower()}"
                    ),
                    anchor_name=path.anchor_name,
                    anchor_field=path.anchor_field,
                    anchor_value=path.anchor_id,
                    relations=[relation],
                )
            )

        if hops >= 2:
            target_index = len(path.nodes) - 1
            queries.append(
                CypherQuery(
                    query=(
                        f"{anchor_match} "
                        f"MATCH (n0){rel_pattern} "
                        f"RETURN coalesce(n{target_index}.name, n{target_index}.title, "
                        f"n{target_index}.id) AS value LIMIT 5"
                    ),
                    query_type=f"multi-hop-{hops}",
                    **query_meta,
                )
            )

        queries.append(
            CypherQuery(
                query=f"{anchor_match} MATCH (n0){rel_pattern} RETURN count(*) AS value",
                query_type="aggregation",
                **query_meta,
            )
        )
        queries.append(
            CypherQuery(
                query=(
                    f"{anchor_match} "
                    f"MATCH p=(n0){rel_pattern} "
                    "RETURN [n IN nodes(p)[1..] | coalesce(n.name, n.title, n.id)] "
                    "AS connected_entities LIMIT 3"
                ),
                query_type="analytics",
                **query_meta,
            )
        )
        return queries
