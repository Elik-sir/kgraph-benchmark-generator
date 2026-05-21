from __future__ import annotations

import asyncio
import json
import re
from pathlib import Path


class DuplicateQuestionError(Exception):
    pass


class QuestionDeduplicator:
    _STOP_WORDS = frozenset(
        {
            "a",
            "an",
            "the",
            "is",
            "are",
            "was",
            "were",
            "be",
            "been",
            "being",
            "what",
            "which",
            "who",
            "whom",
            "how",
            "many",
            "much",
            "does",
            "do",
            "did",
            "of",
            "in",
            "on",
            "at",
            "to",
            "for",
            "from",
            "with",
            "that",
            "this",
            "these",
            "those",
            "and",
            "or",
            "by",
            "through",
            "into",
            "about",
            "based",
            "provided",
            "query",
            "results",
            "ids",
            "id",
        }
    )

    def __init__(self, similarity_threshold: float = 0.82) -> None:
        self._similarity_threshold = similarity_threshold
        self._normalized_seen: set[str] = set()
        self._token_sets: list[frozenset[str]] = []
        self._lock = asyncio.Lock()

    @classmethod
    def load_existing_from_jsonl(
        cls,
        path: str,
        similarity_threshold: float = 0.82,
    ) -> QuestionDeduplicator:
        deduplicator = cls(similarity_threshold=similarity_threshold)
        file_path = Path(path)
        if not file_path.exists():
            return deduplicator

        with file_path.open("r", encoding="utf-8") as file:
            for line in file:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                question = str(row.get("question", "")).strip()
                if question:
                    deduplicator._register(question)
        return deduplicator

    @staticmethod
    def normalize(question: str) -> str:
        lowered = question.lower()
        lowered = re.sub(r"[^\w\s]", " ", lowered)
        return re.sub(r"\s+", " ", lowered).strip()

    @classmethod
    def tokenize(cls, question: str) -> frozenset[str]:
        normalized = cls.normalize(question)
        tokens = normalized.split()
        return frozenset(
            token for token in tokens if token not in cls._STOP_WORDS and len(token) > 1
        )

    @classmethod
    def similarity(cls, left: frozenset[str], right: frozenset[str]) -> float:
        if not left or not right:
            return 0.0
        intersection = len(left & right)
        union = len(left | right)
        return intersection / union if union else 0.0

    def _register(self, question: str) -> None:
        normalized = self.normalize(question)
        if normalized:
            self._normalized_seen.add(normalized)
        tokens = self.tokenize(question)
        if tokens:
            self._token_sets.append(tokens)

    def _is_duplicate(self, question: str) -> bool:
        normalized = self.normalize(question)
        if normalized and normalized in self._normalized_seen:
            return True

        candidate_tokens = self.tokenize(question)
        if not candidate_tokens:
            return False

        for existing_tokens in self._token_sets:
            if self.similarity(candidate_tokens, existing_tokens) >= self._similarity_threshold:
                return True
        return False

    async def try_claim(self, question: str) -> bool:
        async with self._lock:
            if self._is_duplicate(question):
                return False
            self._register(question)
            return True

    async def release(self, question: str) -> None:
        normalized = self.normalize(question)
        tokens = self.tokenize(question)
        async with self._lock:
            if normalized:
                self._normalized_seen.discard(normalized)
            if tokens:
                self._token_sets = [entry for entry in self._token_sets if entry != tokens]
