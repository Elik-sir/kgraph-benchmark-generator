from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import dataclass
from typing import Any

import aiohttp
from neo4j import AsyncGraphDatabase
from neo4j.graph import Node as Neo4jNode

from graphrag_benchmark.infrastructure.config import Settings


IDENTIFIER_KEYS = ("id", "name", "title", "ticker", "symbol")
DEFAULT_EDGE_QUERY = (
    "MATCH p=(a)-[*1..2]->(b) "
    "UNWIND relationships(p) AS r "
    "RETURN DISTINCT startNode(r) AS src, type(r) AS rel_type, endNode(r) AS dst "
    "LIMIT $limit"
)


@dataclass(frozen=True)
class EdgeContext:
    text: str
    src_signature: str
    rel_type: str
    dst_signature: str


@dataclass(frozen=True)
class TeacherOutput:
    question: str
    answer: str


@dataclass(frozen=True)
class ExaminerOutput:
    verdict: str
    rationale: str


def _pick_identifier(node: Neo4jNode) -> tuple[str, str]:
    props = dict(node)
    for key in IDENTIFIER_KEYS:
        value = props.get(key)
        if value is None:
            continue
        text = str(value).strip()
        if text:
            return key, text
    return "elementId", str(node.element_id)


def _node_signature(node: Neo4jNode) -> str:
    label = next(iter(node.labels), "Node")
    field, value = _pick_identifier(node)
    return f"{label} {field}:{value}"


def format_record_to_context(record: Any) -> EdgeContext:
    src: Neo4jNode = record["src"]
    rel_type: str = str(record["rel_type"])
    dst: Neo4jNode = record["dst"]
    src_sig = _node_signature(src)
    dst_sig = _node_signature(dst)
    return EdgeContext(
        text=f"({src_sig}) -[{rel_type}]-> ({dst_sig})",
        src_signature=src_sig,
        rel_type=rel_type,
        dst_signature=dst_sig,
    )


def _parse_llm_json(content: str) -> dict[str, Any]:
    try:
        return json.loads(content)
    except json.JSONDecodeError:
        start = content.find("{")
        end = content.rfind("}")
        if start == -1 or end == -1 or end <= start:
            raise ValueError(f"LLM response is not valid JSON: {content}")
        return json.loads(content[start : end + 1])


class LLMClient:
    def __init__(self, settings: Settings) -> None:
        self._endpoint = f"{settings.llm_base_url.rstrip('/')}/chat/completions"
        self._base_url = settings.llm_base_url.rstrip("/")
        self._model_name = settings.llm_model_name
        self._temperature = settings.llm_temperature
        self._max_tokens = settings.llm_max_tokens
        self._api_key = settings.llm_api_key
        self._app_name = settings.llm_app_name
        self._site_url = settings.llm_site_url

    async def chat_json(self, system_prompt: str, user_prompt: str, temperature: float | None = None) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "model": self._model_name,
            "temperature": self._temperature if temperature is None else temperature,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if self._max_tokens is not None:
            payload["max_tokens"] = self._max_tokens
        if "openrouter.ai" in self._base_url:
            payload["response_format"] = {"type": "json_object"}

        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        if "openrouter.ai" in self._base_url:
            headers["X-Title"] = self._app_name
            if self._site_url:
                headers["HTTP-Referer"] = self._site_url

        async with aiohttp.ClientSession() as session:
            async with session.post(self._endpoint, headers=headers, json=payload, timeout=90) as response:
                response.raise_for_status()
                body = await response.json()
        content = str(body["choices"][0]["message"]["content"])
        return _parse_llm_json(content)


async def extract_edge_context(
    settings: Settings,
    edge_query: str,
    limit: int,
) -> list[EdgeContext]:
    driver = AsyncGraphDatabase.driver(
        settings.neo4j_uri,
        auth=(settings.neo4j_user, settings.neo4j_password),
    )
    try:
        async with driver.session(database=settings.neo4j_db_name) as session:
            result = await session.run(edge_query, limit=limit)
            records = [record async for record in result]
    finally:
        await driver.close()

    return [format_record_to_context(record) for record in records]


def _build_graph_context_text(edges: list[EdgeContext]) -> str:
    unique_lines = list(dict.fromkeys(edge.text for edge in edges))
    if not unique_lines:
        return "Graph edges: <empty>"
    lines = ["Graph edges (Cypher-like edge list):"]
    lines.extend(f"- {line}" for line in unique_lines)
    return "\n".join(lines)


async def run_teacher(llm: LLMClient, graph_text: str) -> TeacherOutput:
    system_prompt = (
        "You are a graph reasoning teacher. "
        "Given a directed edge list, generate one non-trivial topology question and its correct answer. "
        "Return strict JSON: {\"question\": \"...\", \"answer\": \"...\"}."
    )
    user_prompt = (
        f"{graph_text}\n\n"
        "Task:\n"
        "1) Generate exactly one tricky question that requires multi-step graph reasoning.\n"
        "2) The question must reference node identifiers from the provided graph.\n"
        "3) Provide a concise correct answer.\n"
        "Return JSON only."
    )
    data = await llm.chat_json(system_prompt=system_prompt, user_prompt=user_prompt, temperature=0.3)
    return TeacherOutput(
        question=str(data.get("question", "")).strip(),
        answer=str(data.get("answer", "")).strip(),
    )


async def run_student(llm: LLMClient, graph_text: str, question: str) -> str:
    system_prompt = (
        "You are a graph reasoning student. "
        "Solve the question only from the provided directed edge list. "
        "Return strict JSON: {\"answer\": \"...\"}."
    )
    user_prompt = (
        f"{graph_text}\n\n"
        f"Question: {question}\n\n"
        "Provide the final answer only. Return JSON only."
    )
    data = await llm.chat_json(system_prompt=system_prompt, user_prompt=user_prompt, temperature=0.0)
    return str(data.get("answer", "")).strip()


async def run_examiner(llm: LLMClient, question: str, expected: str, actual: str) -> ExaminerOutput:
    system_prompt = (
        "You are an examiner. Compare reference and student answers. "
        "Return strict JSON: {\"verdict\":\"VERNO|NEVERNO\", \"rationale\":\"...\"}."
    )
    user_prompt = (
        f"Question: {question}\n"
        f"Reference answer: {expected}\n"
        f"Student answer: {actual}\n\n"
        "If the student answer is semantically equivalent, verdict must be VERNO. "
        "Otherwise NEVERNO. Return JSON only."
    )
    data = await llm.chat_json(system_prompt=system_prompt, user_prompt=user_prompt, temperature=0.0)
    verdict = str(data.get("verdict", "")).strip().upper()
    if verdict not in {"VERNO", "NEVERNO"}:
        verdict = "NEVERNO"
    return ExaminerOutput(
        verdict=verdict,
        rationale=str(data.get("rationale", "")).strip(),
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Teacher-Student-Examiner graph benchmark: "
            "extract subgraph from Neo4j, generate a topology question, "
            "solve it in a fresh session, then grade."
        )
    )
    parser.add_argument(
        "--edge-query",
        default=DEFAULT_EDGE_QUERY,
        help=(
            "Cypher query returning columns: src (node), rel_type (string), dst (node). "
            "Query may use $limit parameter."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=30,
        help="Maximum number of edge records to include in context.",
    )
    parser.add_argument(
        "--output",
        default="",
        help="Optional path to save full run report as JSON.",
    )
    return parser.parse_args()


async def run() -> None:
    args = parse_args()
    if args.limit < 1:
        raise ValueError("--limit must be >= 1")

    settings = Settings()
    llm = LLMClient(settings=settings)
    edges = await extract_edge_context(
        settings=settings,
        edge_query=args.edge_query,
        limit=args.limit,
    )
    if not edges:
        raise RuntimeError("No edges extracted. Adjust --edge-query or --limit.")

    graph_text = _build_graph_context_text(edges)
    teacher = await run_teacher(llm=llm, graph_text=graph_text)
    if not teacher.question or not teacher.answer:
        raise RuntimeError("Teacher output is empty.")

    student_answer = await run_student(
        llm=llm,
        graph_text=graph_text,
        question=teacher.question,
    )
    examiner = await run_examiner(
        llm=llm,
        question=teacher.question,
        expected=teacher.answer,
        actual=student_answer,
    )

    report = {
        "graph_context": [edge.text for edge in edges],
        "teacher": {
            "question": teacher.question,
            "answer": teacher.answer,
        },
        "student": {
            "answer": student_answer,
        },
        "examiner": {
            "verdict": examiner.verdict,
            "rationale": examiner.rationale,
        },
    }

    print("=== Extracted Graph Context ===")
    for line in report["graph_context"]:
        print(line)
    print("\n=== Teacher ===")
    print(f"Question: {teacher.question}")
    print(f"Reference answer: {teacher.answer}")
    print("\n=== Student ===")
    print(f"Answer: {student_answer}")
    print("\n=== Examiner ===")
    print(f"Verdict: {examiner.verdict}")
    print(f"Rationale: {examiner.rationale}")

    output_path = str(args.output).strip()
    if output_path:
        with open(output_path, "w", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2)
        print(f"\nSaved report: {output_path}")


def main() -> None:
    asyncio.run(run())


if __name__ == "__main__":
    main()
