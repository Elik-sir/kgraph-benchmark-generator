from __future__ import annotations

from graphrag_benchmark.domain.entities import SubgraphContext

STANDARD_QUERY_TYPES = (
    "simple",
    "multi-hop-2",
    "multi-hop-3",
    "multi-hop-4",
    "aggregation",
    "analytics",
)

_COMMON_CYPHER_RULES = (
    "1) Read-only: use MATCH/OPTIONAL MATCH/WITH/RETURN only.\n"
    "2) Use ONLY node labels, relationship types, entity names, and properties shown "
    "in the subgraph or schema.\n"
    "3) Anchor the query on the anchor entity using its lookup property/value.\n"
    "4) The query must return non-empty results on this graph.\n"
    "5) Return a single Cypher statement without comments or markdown."
)

_COMMON_QUESTION_RULES = (
    "1) Natural business question, self-contained, mentions the anchor entity by name.\n"
    "2) Do NOT mention graph internals, node labels, relationship types, or Cypher.\n"
    "3) Do NOT use phrases like 'this company' or 'anchor entity'.\n"
    "4) Do NOT use ambiguous references such as 'listed professionals', 'specified individuals', "
    "'referenced entities', 'provided dataset', or 'mentioned above'.\n"
    "5) The scope must be explicit in the question itself (for example, "
    "'companies mentioned in recent business news').\n"
    "6) Prefer interesting business facts over trivial geography-only questions."
)

_TYPE_INSTRUCTIONS: dict[str, str] = {
    "simple": (
        "Question type: simple\n"
        "Goal: ask for ONE direct fact about the anchor entity or its single-step neighbor.\n\n"
        "Cypher pattern:\n"
        "- One hop from the anchor OR a direct property lookup on the anchor node.\n"
        "- Example shape: MATCH (n0 {lookup: 'value'}) MATCH (n0)-[:REL]->(n1) "
        "RETURN coalesce(n1.name, n1.title, n1.id) AS value LIMIT 1\n"
        "- Or: MATCH (n0 {lookup: 'value'}) RETURN n0.property AS value LIMIT 1\n\n"
        "Question examples:\n"
        "- What sector does Apple Inc. belong to?\n"
        "- What is the ticker symbol of Tesla Inc.?"
    ),
    "multi-hop-2": (
        "Question type: multi-hop-2\n"
        "Goal: ask for a fact reachable from the anchor through exactly 2 relationships.\n\n"
        "Cypher pattern:\n"
        "- Follow the subgraph path with 2 hops.\n"
        "- Example shape: MATCH (n0 {lookup: 'value'}) MATCH (n0)-[:R1]->(n1)-[:R2]->(n2) "
        "RETURN coalesce(n2.name, n2.title, n2.id) AS value LIMIT 5\n\n"
        "Question examples:\n"
        "- Which news headlines mention companies partnered with Microsoft Corp.?\n"
        "- What products does a company in Pfizer's sector produce?"
    ),
    "multi-hop-3": (
        "Question type: multi-hop-3\n"
        "Goal: ask for a fact reachable from the anchor through exactly 3 relationships.\n\n"
        "Cypher pattern:\n"
        "- Follow the subgraph path with 3 hops.\n"
        "- Example shape: MATCH (n0 {lookup: 'value'}) MATCH (n0)-[:R1]->(n1)-[:R2]->(n2)-[:R3]->(n3) "
        "RETURN coalesce(n3.name, n3.title, n3.id) AS value LIMIT 5\n\n"
        "Question examples:\n"
        "- What technologies does Revvity require for its operations?\n"
        "- Which partners are involved in Merck's development agreements?"
    ),
    "multi-hop-4": (
        "Question type: multi-hop-4\n"
        "Goal: ask for a fact reachable from the anchor through exactly 4 relationships.\n\n"
        "Cypher pattern:\n"
        "- Follow the subgraph path with 4 hops.\n"
        "- Example shape: MATCH (n0 {lookup: 'value'}) MATCH (n0)-[:R1]->(n1)-[:R2]->(n2)-[:R3]->(n3)-[:R4]->(n4) "
        "RETURN coalesce(n4.name, n4.title, n4.id) AS value LIMIT 5\n\n"
        "Question examples:\n"
        "- Which countries contain facilities owned by subsidiaries of Blackrock Inc.?\n"
        "- What sectors do companies owned by major investors belong to?"
    ),
    "aggregation": (
        "Question type: aggregation\n"
        "Goal: ask HOW MANY related entities match a business condition along the path.\n\n"
        "Cypher pattern:\n"
        "- Count rows along the provided path pattern.\n"
        "- Example shape: MATCH (n0 {lookup: 'value'}) MATCH (n0)-[:R1]->(n1)... "
        "RETURN count(*) AS value\n\n"
        "Question examples:\n"
        "- How many news articles mention NVIDIA Corp.?\n"
        "- How many products does Pfizer Inc. produce?\n"
        "- Avoid questions where the answer is trivially always 1 unless the path can yield multiple results."
    ),
    "analytics": (
        "Question type: analytics\n"
        "Goal: ask for a LIST or descriptive set of connected entities along the path.\n\n"
        "Cypher pattern:\n"
        "- Return intermediate/target entities on the path.\n"
        "- Example shape: MATCH (n0 {lookup: 'value'}) MATCH p=(n0)-[:R1]->(n1)... "
        "RETURN [n IN nodes(p)[1..] | coalesce(n.name, n.title, n.id)] AS connected_entities LIMIT 3\n\n"
        "Question examples:\n"
        "- What core technologies does Revvity require?\n"
        "- Which development partners does Merck work with?\n"
        "- What news items mention Apple Inc.?"
    ),
}


def applicable_query_types(path_relations: list[str]) -> list[str]:
    hops = len(path_relations)
    if hops == 0:
        return ["simple"]
    types: list[str] = []
    if hops == 1:
        types.append("simple")
    if hops in (2, 3, 4):
        types.append(f"multi-hop-{hops}")
    types.extend(["aggregation", "analytics"])
    return types


def build_prompt(
    query_type: str,
    subgraph: SubgraphContext,
    schema_labels: list[str],
    schema_relations: list[str],
    feedback: str | None = None,
) -> str:
    if query_type not in _TYPE_INSTRUCTIONS:
        raise ValueError(f"Unsupported query type for LLM generation: {query_type}")

    feedback_block = ""
    if feedback:
        feedback_block = f"\nPrevious attempt failed:\n{feedback}\nFix the issue and try again.\n"

    return (
        "You are a GraphRAG benchmark dataset generator.\n"
        "Given a knowledge-graph subgraph, create ONE read-only Cypher query and a matching "
        "natural-language business question.\n"
        "Return strict JSON with keys: cypher, question.\n\n"
        f"{_TYPE_INSTRUCTIONS[query_type]}\n\n"
        "General Cypher rules:\n"
        f"{_COMMON_CYPHER_RULES}\n\n"
        "General question rules:\n"
        f"{_COMMON_QUESTION_RULES}\n"
        f"{feedback_block}\n"
        f"Graph schema labels: {', '.join(schema_labels)}\n"
        f"Graph schema relationship types: {', '.join(schema_relations)}\n\n"
        f"Subgraph:\n{subgraph.to_text()}"
    )
