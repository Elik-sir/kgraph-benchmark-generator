from __future__ import annotations

import re


class QuestionValidator:
    _NON_SELF_CONTAINED_PATTERNS = (
        "this person",
        "this company",
        "this entity",
        "anchor person",
        "anchor company",
        "anchor entity",
        "specified person",
        "specified company",
    )
    _TECHNICAL_QUESTION_PATTERNS = (
        "node label",
        "node labels",
        "relationship type",
        "relationship types",
        "target node",
        "entity type",
        "in the graph",
        "graph path",
        "path originating",
        "category of entities",
        "graph structure",
        "what ids",
        "what are the ids",
    )
    _TECHNICAL_QUESTION_REGEX = re.compile(
        r"via the [A-Z][A-Z0-9_]* relationship|connected to .+ via the [A-Z][A-Z0-9_]*",
        re.IGNORECASE,
    )

    @classmethod
    def validate(cls, question: str) -> None:
        lowered = question.lower()
        for pattern in cls._NON_SELF_CONTAINED_PATTERNS:
            if pattern in lowered:
                raise ValueError(f"Non-self-contained question generated: '{question}'")
        for pattern in cls._TECHNICAL_QUESTION_PATTERNS:
            if pattern in lowered:
                raise ValueError(f"Technical graph question generated: '{question}'")
        if cls._TECHNICAL_QUESTION_REGEX.search(question):
            raise ValueError(f"Technical graph question generated: '{question}'")
