from __future__ import annotations

from graphrag_benchmark.domain.entities import CypherQuery, OntologyPattern


class OntologyQueryBuilder:
    @staticmethod
    def _is_safe_name(value: str) -> bool:
        return value.replace("_", "").isalnum()

    def _pattern_from_ontology(self, pattern: OntologyPattern) -> str:
        parts: list[str] = []
        for index, node_label in enumerate(pattern.nodes):
            if not self._is_safe_name(node_label):
                raise ValueError(f"Unsafe node label in ontology pattern: {node_label}")
            parts.append(f"(n{index}:`{node_label}`)")
            if index < len(pattern.relations):
                relation = pattern.relations[index]
                if not self._is_safe_name(relation):
                    raise ValueError(f"Unsafe relation in ontology pattern: {relation}")
                parts.append(f"-[:{relation}]->")
        return "".join(parts)

    def build(self, pattern: OntologyPattern) -> list[CypherQuery]:
        if not pattern.relations or len(pattern.nodes) != len(pattern.relations) + 1:
            return []

        hops = len(pattern.relations)
        cypher_pattern = self._pattern_from_ontology(pattern)
        path_context = pattern.to_context()
        queries: list[CypherQuery] = []

        if hops == 1:
            queries.append(
                CypherQuery(
                    query=(
                        f"MATCH {cypher_pattern} "
                        "RETURN coalesce(n1.name, n1.title, toString(n1.id)) AS value LIMIT 5"
                    ),
                    query_type="simple",
                    path_context=path_context,
                    relations=list(pattern.relations),
                )
            )
        elif hops in (2, 3, 4):
            target_index = len(pattern.nodes) - 1
            queries.append(
                CypherQuery(
                    query=(
                        f"MATCH {cypher_pattern} "
                        f"RETURN coalesce(n{target_index}.name, n{target_index}.title, "
                        f"toString(n{target_index}.id)) AS value LIMIT 5"
                    ),
                    query_type=f"multi-hop-{hops}",
                    path_context=path_context,
                    relations=list(pattern.relations),
                )
            )

        queries.append(
            CypherQuery(
                query=f"MATCH {cypher_pattern} RETURN count(*) AS value",
                query_type="aggregation",
                path_context=path_context,
                relations=list(pattern.relations),
            )
        )
        queries.append(
            CypherQuery(
                query=(
                    f"MATCH p={cypher_pattern} "
                    "RETURN [n IN nodes(p)[1..] | coalesce(n.name, n.title, toString(n.id))] "
                    "AS connected_entities LIMIT 3"
                ),
                query_type="analytics",
                path_context=path_context,
                relations=list(pattern.relations),
            )
        )
        return queries
