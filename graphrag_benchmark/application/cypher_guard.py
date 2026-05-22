from __future__ import annotations

import re


class CypherGuard:
    _FORBIDDEN_KEYWORDS = (
        "CREATE",
        "MERGE",
        "DELETE",
        "DETACH",
        "SET",
        "REMOVE",
        "DROP",
        "LOAD CSV",
        "FOREACH",
        "CALL DB.",
        "CALL DBMS.",
    )
    _FORBIDDEN_REGEX = re.compile(
        r"\b(CREATE|MERGE|DELETE|DETACH|SET|REMOVE|DROP|FOREACH)\b",
        re.IGNORECASE,
    )

    @classmethod
    def validate_read_only(cls, query: str) -> None:
        normalized = query.strip()
        if not normalized:
            raise ValueError("Cypher query is empty")
        if not normalized.upper().startswith(("MATCH", "WITH", "OPTIONAL MATCH", "RETURN")):
            raise ValueError("Cypher query must be read-only and start with MATCH/WITH")
        upper_query = normalized.upper()
        for keyword in cls._FORBIDDEN_KEYWORDS:
            if keyword in upper_query:
                raise ValueError(f"Cypher query contains forbidden keyword: {keyword}")
        if cls._FORBIDDEN_REGEX.search(normalized):
            raise ValueError("Cypher query contains write operations")
