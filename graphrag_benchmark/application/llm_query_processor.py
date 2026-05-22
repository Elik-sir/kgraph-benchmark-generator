from __future__ import annotations

import logging
from collections.abc import Awaitable, Callable

from graphrag_benchmark.application.answer_formatter import AnswerFormatter
from graphrag_benchmark.application.cypher_guard import CypherGuard
from graphrag_benchmark.application.llm_query_prompts import applicable_query_types
from graphrag_benchmark.application.question_deduplicator import QuestionDeduplicator
from graphrag_benchmark.application.query_deduplicator import QueryDeduplicator
from graphrag_benchmark.domain.entities import (
    CypherQuery,
    GeneratedQueryDraft,
    Node,
    Path,
    QAItem,
    SubgraphContext,
    SubgraphNode,
    ValidatedCypherItem,
)
from graphrag_benchmark.domain.interfaces import IDatasetStorage, ILLMQueryGenerator, INeo4jRepository
from graphrag_benchmark.infrastructure.cypher_storage_adapter import JsonlCypherStorage


logger = logging.getLogger(__name__)


ReserveQuota = Callable[[str], Awaitable[bool]]
ReleaseQuota = Callable[[str], Awaitable[None]]
IsTypeComplete = Callable[[str], Awaitable[bool]]


class _RetryableGenerationError(Exception):
    pass


class LLMQueryProcessor:
    def __init__(
        self,
        repository: INeo4jRepository,
        llm_query_generator: ILLMQueryGenerator,
        query_deduplicator: QueryDeduplicator,
        question_deduplicator: QuestionDeduplicator,
        dataset_storage: IDatasetStorage,
        cypher_storage: JsonlCypherStorage | None,
        schema_labels: list[str],
        schema_relations: list[str],
        max_retries: int = 3,
        try_reserve_quota: ReserveQuota | None = None,
        release_quota: ReleaseQuota | None = None,
        is_type_complete: IsTypeComplete | None = None,
    ) -> None:
        self._repository = repository
        self._llm_query_generator = llm_query_generator
        self._query_deduplicator = query_deduplicator
        self._question_deduplicator = question_deduplicator
        self._dataset_storage = dataset_storage
        self._cypher_storage = cypher_storage
        self._schema_labels = schema_labels
        self._schema_relations = schema_relations
        self._max_retries = max_retries
        self._try_reserve_quota = try_reserve_quota
        self._release_quota = release_quota
        self._is_type_complete = is_type_complete

    def bind_quota(
        self,
        *,
        try_reserve: ReserveQuota,
        release: ReleaseQuota,
        is_type_complete: IsTypeComplete,
    ) -> None:
        self._try_reserve_quota = try_reserve
        self._release_quota = release
        self._is_type_complete = is_type_complete

    async def process_anchor(self, anchor: Node) -> list[QAItem]:
        if await self._is_query_type_complete("simple"):
            return []

        anchor_name = str(
            anchor.properties.get("name")
            or anchor.properties.get("title")
            or anchor.id
        )
        subgraph = SubgraphContext(
            anchor_name=anchor_name,
            anchor_field=anchor.lookup_field,
            anchor_value=anchor.id,
            nodes=[
                SubgraphNode(
                    labels=list(anchor.labels),
                    name=anchor_name,
                    properties={
                        key: value
                        for key, value in anchor.properties.items()
                        if key in ("name", "title", "id", "ticker", "headquarters", "symbol")
                        and value is not None
                    },
                )
            ],
            relations=[],
        )
        item = await self._generate_for_type(subgraph=subgraph, query_type="simple")
        return [item] if item is not None else []

    async def process_path(self, path: Path) -> list[QAItem]:
        if not path.relations:
            return []

        subgraph = await self._repository.extract_subgraph(
            anchor_field=path.anchor_field,
            anchor_value=path.anchor_id,
            relations=path.relations,
        )
        if subgraph is None:
            logger.info(
                "Skipped LLM query generation: subgraph not found for path %s",
                " -> ".join(path.relations),
            )
            return []

        items: list[QAItem] = []
        for query_type in applicable_query_types(path.relations):
            if await self._is_query_type_complete(query_type):
                continue
            item = await self._generate_for_type(subgraph=subgraph, query_type=query_type)
            if item is not None:
                items.append(item)
        return items

    async def _is_query_type_complete(self, query_type: str) -> bool:
        if self._is_type_complete is None:
            return False
        return await self._is_type_complete(query_type)

    async def _generate_for_type(
        self,
        subgraph: SubgraphContext,
        query_type: str,
    ) -> QAItem | None:
        feedback: str | None = None
        for attempt in range(1, self._max_retries + 1):
            try:
                draft = await self._llm_query_generator.generate(
                    subgraph=subgraph,
                    query_type=query_type,
                    schema_labels=self._schema_labels,
                    schema_relations=self._schema_relations,
                    feedback=feedback,
                )
            except ValueError as error:
                feedback = str(error)
                logger.info(
                    "LLM draft rejected for %s on attempt %s: %s",
                    query_type,
                    attempt,
                    error,
                )
                continue
            except Exception as error:
                logger.exception(
                    "LLM query generation failed for %s on attempt %s: %s",
                    query_type,
                    attempt,
                    error,
                )
                return None

            try:
                return await self._validate_and_store(draft=draft, attempt=attempt)
            except _RetryableGenerationError as error:
                feedback = str(error)
                logger.info(
                    "LLM query attempt %s for %s failed validation: %s",
                    attempt,
                    query_type,
                    error,
                )
        return None

    async def _validate_and_store(self, draft: GeneratedQueryDraft, attempt: int) -> QAItem:
        query = draft.to_cypher_query()

        try:
            CypherGuard.validate_read_only(query.query)
        except ValueError as error:
            raise _RetryableGenerationError(str(error)) from error

        if not await self._query_deduplicator.try_claim(query):
            raise _RetryableGenerationError("Generated Cypher query is a duplicate")

        reserved = False
        if self._try_reserve_quota is not None:
            if not await self._try_reserve_quota(query.query_type):
                await self._query_deduplicator.release(query)
                raise _RetryableGenerationError("Generation quota reached")
            reserved = True

        question_claimed = False
        try:
            db_result = await self._repository.validate_cypher(query.query)
            if db_result in (None, [], {}, ""):
                raise _RetryableGenerationError("Cypher query returned empty result")

            answer = AnswerFormatter.format(db_result)
            if not answer:
                raise _RetryableGenerationError("Could not format a non-empty answer from DB result")

            if not await self._question_deduplicator.try_claim(draft.question):
                raise _RetryableGenerationError("Generated question is too similar to an existing one")
            question_claimed = True

            qa_item = QAItem(
                question=draft.question,
                cypher=query.query,
                answer=answer,
                type=query.query_type,
            )
            await self._store_outputs(query=query, db_result=db_result, qa_item=qa_item)
            logger.info(
                "Saved LLM-generated QA pair (%s) on attempt %s",
                query.query_type,
                attempt,
            )
            return qa_item
        except _RetryableGenerationError:
            await self._rollback(
                query=query,
                question=draft.question,
                reserved=reserved,
                question_claimed=question_claimed,
            )
            raise
        except Exception:
            await self._rollback(
                query=query,
                question=draft.question,
                reserved=reserved,
                question_claimed=question_claimed,
            )
            raise

    async def _rollback(
        self,
        query: CypherQuery,
        question: str,
        reserved: bool,
        question_claimed: bool,
    ) -> None:
        if question_claimed:
            await self._question_deduplicator.release(question)
        if reserved and self._release_quota is not None:
            await self._release_quota(query.query_type)
        await self._query_deduplicator.release(query)

    async def _store_outputs(self, query: CypherQuery, db_result: object, qa_item: QAItem) -> None:
        if self._cypher_storage is not None:
            item = ValidatedCypherItem.from_query(query=query, db_result=db_result)
            await self._cypher_storage.append(item)
            logger.info("Saved 1 validated LLM Cypher query (%s)", query.query_type)
        await self._dataset_storage.append(qa_item)
