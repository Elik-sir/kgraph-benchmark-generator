from __future__ import annotations

import json
import re
from typing import Any

import aiohttp
from tenacity import retry, stop_after_attempt, wait_exponential

from graphrag_benchmark.application.llm_query_prompts import STANDARD_QUERY_TYPES, build_prompt
from graphrag_benchmark.application.question_validator import QuestionValidator
from graphrag_benchmark.domain.entities import GeneratedQueryDraft, SubgraphContext
from graphrag_benchmark.domain.interfaces import ILLMQueryGenerator


class OpenAICompatibleLLMQueryGenerator(ILLMQueryGenerator):
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model_name: str,
        temperature: float,
        max_tokens: int | None,
        app_name: str = "kg-bench",
        site_url: str = "",
    ) -> None:
        self._endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self._base_url = base_url.rstrip("/")
        self._api_key = api_key
        self._model_name = model_name
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._app_name = app_name
        self._site_url = site_url

    @retry(wait=wait_exponential(multiplier=1, min=1, max=8), stop=stop_after_attempt(3), reraise=True)
    async def generate(
        self,
        subgraph: SubgraphContext,
        query_type: str,
        schema_labels: list[str],
        schema_relations: list[str],
        feedback: str | None = None,
    ) -> GeneratedQueryDraft:
        if query_type not in STANDARD_QUERY_TYPES:
            raise ValueError(f"Unsupported query type: {query_type}")

        prompt = build_prompt(
            query_type=query_type,
            subgraph=subgraph,
            schema_labels=schema_labels,
            schema_relations=schema_relations,
            feedback=feedback,
        )
        payload: dict[str, Any] = {
            "model": self._model_name,
            "temperature": self._temperature,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        f"Generate a {query_type} benchmark Cypher query and matching business "
                        "question from subgraph context. Output JSON only."
                    ),
                },
                {"role": "user", "content": prompt},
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

        content = body["choices"][0]["message"]["content"]
        parsed = self._parse_llm_json(content)
        cypher = self._normalize_cypher(str(parsed.get("cypher", "")))
        question = str(parsed.get("question", "")).strip()
        if not cypher:
            raise ValueError("LLM returned an empty Cypher query")
        if not question:
            raise ValueError("LLM returned an empty question")
        QuestionValidator.validate(question)
        return GeneratedQueryDraft(
            cypher=cypher,
            question=question,
            query_type=query_type,
            path_context=subgraph.to_text(),
            anchor_name=subgraph.anchor_name,
            anchor_field=subgraph.anchor_field,
            anchor_value=subgraph.anchor_value,
            relations=list(subgraph.relations),
        )

    @classmethod
    def _normalize_cypher(cls, cypher: str) -> str:
        cleaned = cypher.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:cypher)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        return re.sub(r"\s+", " ", cleaned).strip()

    def _parse_llm_json(self, content: str) -> dict[str, Any]:
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            start = content.find("{")
            end = content.rfind("}")
            if start == -1 or end == -1 or end <= start:
                raise
            return json.loads(content[start : end + 1])
