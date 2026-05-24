from __future__ import annotations

import json
from typing import Any

import aiohttp
from tenacity import retry, stop_after_attempt, wait_exponential

from graphrag_benchmark.application.question_validator import QuestionValidator
from graphrag_benchmark.domain.entities import CypherQuery, QAItem
from graphrag_benchmark.domain.interfaces import ILLMService


class OpenAICompatibleLLMService(ILLMService):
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
    async def translate(self, query: CypherQuery, db_result: Any) -> QAItem:
        prompt = (
            "You are a GraphRAG benchmark question generator.\n"
            "Use ONLY the provided data.\n"
            "Return strict JSON with keys: question, answer.\n\n"
            "Question requirements:\n"
            "1) Write a natural business question that a human analyst would ask.\n"
            "2) The question must be self-contained. If context includes an anchor entity, mention it by name.\n"
            "3) Ask about real-world facts: companies, people, sectors, products, news, counts.\n"
            "4) Do NOT ask about graph internals: node labels, relationship types, paths, "
            "entity types, target nodes, or schema metadata.\n"
            "5) Do NOT mention Cypher relationship names like BELONGS_TO or CEO_OF in the question.\n"
            "6) Do NOT use phrases like 'this company', 'anchor entity', or 'in the graph'.\n"
            "7) Do NOT use ambiguous references like 'listed professionals', 'specified individuals', "
            "'referenced entities', 'provided dataset', or 'mentioned above'.\n"
            "8) The scope must be explicit in the question itself (e.g., 'companies in recent news', "
            "'companies owned by funds').\n"
            "9) Keep the question concise.\n\n"
            f"Question type: {query.query_type}\n"
            f"Context: {query.path_context}\n"
            f"Database result:\n{json.dumps(db_result, ensure_ascii=False)}"
        )
        payload: dict[str, Any] = {
            "model": self._model_name,
            "temperature": self._temperature,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Generate natural-language benchmark QA pairs about business facts "
                        "from graph query results. Never mention graph schema terminology."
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
            async with session.post(self._endpoint, headers=headers, json=payload, timeout=60) as response:
                response.raise_for_status()
                body = await response.json()

        content = body["choices"][0]["message"]["content"]
        parsed = self._parse_llm_json(content)
        question = str(parsed.get("question", "")).strip()
        QuestionValidator.validate(question)
        return QAItem(
            question=question,
            cypher=query.query,
            answer=str(parsed.get("answer", "")).strip(),
            type=query.query_type,
        )

    def _parse_llm_json(self, content: str) -> dict[str, Any]:
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            start = content.find("{")
            end = content.rfind("}")
            if start == -1 or end == -1 or end <= start:
                raise
            return json.loads(content[start : end + 1])
