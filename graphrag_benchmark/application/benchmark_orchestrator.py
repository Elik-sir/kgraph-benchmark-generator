from __future__ import annotations

import asyncio
import logging
from collections import defaultdict
from typing import Any

from graphrag_benchmark.application.anchor_sampler import AnchorSampler
from graphrag_benchmark.application.nl_translator import NLTranslator
from graphrag_benchmark.application.path_extractor import PathExtractor
from graphrag_benchmark.application.query_builder import QueryBuilder
from graphrag_benchmark.application.query_deduplicator import QueryDeduplicator
from graphrag_benchmark.application.question_deduplicator import DuplicateQuestionError
from graphrag_benchmark.application.validator import CypherValidator
from graphrag_benchmark.domain.entities import CypherQuery, Node, QAItem, ValidatedCypherItem
from graphrag_benchmark.infrastructure.cypher_storage_adapter import JsonlCypherStorage


logger = logging.getLogger(__name__)


class GenerationQuota:
    def __init__(self, targets: dict[str, int]) -> None:
        self._targets = targets
        self._produced: dict[str, int] = defaultdict(int)
        self._lock = asyncio.Lock()

    @property
    def enabled(self) -> bool:
        return bool(self._targets)

    async def is_complete(self) -> bool:
        if not self.enabled:
            return False
        async with self._lock:
            return all(self._produced.get(key, 0) >= value for key, value in self._targets.items())

    async def try_reserve(self, query_type: str) -> bool:
        if not self.enabled:
            return True
        async with self._lock:
            target = self._targets.get(query_type)
            if target is None:
                return False
            current = self._produced.get(query_type, 0)
            if current >= target:
                return False
            self._produced[query_type] = current + 1
            return True

    async def release(self, query_type: str) -> None:
        if not self.enabled:
            return
        async with self._lock:
            current = self._produced.get(query_type, 0)
            if current > 0:
                self._produced[query_type] = current - 1

    async def snapshot(self) -> dict[str, tuple[int, int]]:
        async with self._lock:
            return {
                query_type: (self._produced.get(query_type, 0), target)
                for query_type, target in self._targets.items()
            }


class BenchmarkOrchestrator:
    def __init__(
        self,
        anchor_sampler: AnchorSampler,
        path_extractor: PathExtractor,
        query_builder: QueryBuilder,
        validator: CypherValidator,
        translator: NLTranslator,
        concurrency_limit: int,
        generation_targets: dict[str, int] | None = None,
        query_deduplicator: QueryDeduplicator | None = None,
        cypher_storage: JsonlCypherStorage | None = None,
        skip_llm: bool = False,
    ) -> None:
        self._anchor_sampler = anchor_sampler
        self._path_extractor = path_extractor
        self._query_builder = query_builder
        self._validator = validator
        self._translator = translator
        self._semaphore = asyncio.Semaphore(concurrency_limit)
        self._quota = GenerationQuota(generation_targets or {})
        self._deduplicator = query_deduplicator or QueryDeduplicator()
        self._cypher_storage = cypher_storage
        self._skip_llm = skip_llm

    async def run(self) -> list[QAItem]:
        anchors = await self._anchor_sampler.sample()
        if not anchors:
            logger.warning("No anchors found. Nothing to process.")
            return []

        logger.info("Processing %s anchors", len(anchors))
        tasks = [self._process_anchor(anchor, index + 1, len(anchors)) for index, anchor in enumerate(anchors)]
        grouped_results = await asyncio.gather(*tasks, return_exceptions=True)

        all_items: list[QAItem] = []
        for result in grouped_results:
            if isinstance(result, Exception):
                logger.exception("Anchor processing failed: %s", result)
                continue
            all_items.extend(result)
        if self._quota.enabled:
            logger.info("Generation targets status: %s", await self._quota.snapshot())
        if self._skip_llm:
            logger.info("Pipeline completed in Cypher-only mode (SKIP_LLM=true)")
        else:
            logger.info("Pipeline completed with %s QA pairs", len(all_items))
        return all_items

    async def _process_anchor(self, anchor: Node, index: int, total: int) -> list[QAItem]:
        async with self._semaphore:
            if await self._quota.is_complete():
                return []
            logger.info("Processed %s/%s anchors (id=%s)", index, total, anchor.id)
            paths = await self._path_extractor.extract_for_anchor(anchor)
            property_queries = self._query_builder.build_anchor_properties(
                anchor_name=str(
                    anchor.properties.get("name")
                    or anchor.properties.get("title")
                    or anchor.id
                ),
                anchor_field=anchor.lookup_field,
                anchor_value=anchor.id,
                properties=anchor.properties,
            )

            qa_items: list[QAItem] = []
            translation_tasks: list[asyncio.Task[QAItem | None]] = []
            await self._process_queries(property_queries, translation_tasks)
            for path in paths:
                if await self._quota.is_complete():
                    break
                queries = self._query_builder.build(path)
                await self._process_queries(queries, translation_tasks)

            if translation_tasks:
                translated = await asyncio.gather(*translation_tasks, return_exceptions=True)
                for item in translated:
                    if isinstance(item, Exception):
                        logger.exception("Translation failed: %s", item)
                        continue
                    if item is not None:
                        qa_items.append(item)
            return qa_items

    async def _process_queries(
        self,
        queries: list[CypherQuery],
        translation_tasks: list[asyncio.Task[QAItem | None]],
    ) -> None:
        validated = await self._validator.validate(queries=queries)
        for query, db_result in validated:
            if await self._quota.is_complete():
                return
            if not await self._deduplicator.try_claim(query):
                continue
            if not await self._quota.try_reserve(query.query_type):
                await self._deduplicator.release(query)
                continue
            await self._store_cypher(query=query, db_result=db_result)
            if self._skip_llm:
                continue
            translation_tasks.append(
                asyncio.create_task(
                    self._translate_with_quota(query=query, db_result=db_result)
                )
            )

    async def _translate_with_quota(self, query: CypherQuery, db_result: Any) -> QAItem | None:
        try:
            return await self._translator.translate_and_store(query=query, db_result=db_result)
        except DuplicateQuestionError as error:
            await self._quota.release(query.query_type)
            await self._deduplicator.release(query)
            logger.info("Skipped similar question for %s: %s", query.query_type, error)
            return None
        except ValueError as error:
            await self._quota.release(query.query_type)
            await self._deduplicator.release(query)
            logger.info("Skipped unnatural question for %s: %s", query.query_type, error)
            return None
        except Exception:
            await self._quota.release(query.query_type)
            await self._deduplicator.release(query)
            raise

    async def _store_cypher(self, query: CypherQuery, db_result: Any) -> None:
        if self._cypher_storage is None:
            return
        item = ValidatedCypherItem.from_query(query=query, db_result=db_result)
        await self._cypher_storage.append(item)
        logger.info("Saved 1 validated Cypher query (%s)", query.query_type)
