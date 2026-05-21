from __future__ import annotations

import logging
from typing import Any

from graphrag_benchmark.application.question_deduplicator import DuplicateQuestionError, QuestionDeduplicator
from graphrag_benchmark.domain.entities import CypherQuery, QAItem
from graphrag_benchmark.domain.interfaces import IDatasetStorage, ILLMService


logger = logging.getLogger(__name__)


class NLTranslator:
    def __init__(
        self,
        llm_service: ILLMService,
        storage: IDatasetStorage,
        question_deduplicator: QuestionDeduplicator | None = None,
    ) -> None:
        self._llm_service = llm_service
        self._storage = storage
        self._question_deduplicator = question_deduplicator

    async def translate_and_store(self, query: CypherQuery, db_result: Any) -> QAItem:
        qa_item = await self._llm_service.translate(query=query, db_result=db_result)
        claimed = False
        if self._question_deduplicator is not None:
            if not await self._question_deduplicator.try_claim(qa_item.question):
                raise DuplicateQuestionError(
                    f"Similar question already exists: {qa_item.question!r}"
                )
            claimed = True
        try:
            await self._storage.append(qa_item)
        except Exception:
            if claimed and self._question_deduplicator is not None:
                await self._question_deduplicator.release(qa_item.question)
            raise
        logger.info("Saved 1 new QA pair (%s)", qa_item.type)
        return qa_item
