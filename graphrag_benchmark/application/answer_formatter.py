from __future__ import annotations

from typing import Any


class AnswerFormatter:
    @classmethod
    def format(cls, db_result: Any) -> str:
        if db_result in (None, [], {}, ""):
            return ""
        if isinstance(db_result, list):
            row_texts = [cls._format_row(row) for row in db_result]
            return "; ".join(text for text in row_texts if text)
        return cls._format_value(db_result)

    @classmethod
    def _format_row(cls, row: Any) -> str:
        if isinstance(row, dict):
            values = [cls._format_value(value) for value in row.values()]
            return "; ".join(value for value in values if value)
        return cls._format_value(row)

    @classmethod
    def _format_value(cls, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, list):
            items = [cls._format_value(item) for item in value]
            return ", ".join(item for item in items if item)
        if isinstance(value, dict):
            parts = [f"{key}: {cls._format_value(item)}" for key, item in value.items()]
            return ", ".join(part for part in parts if part)
        return str(value).strip()
