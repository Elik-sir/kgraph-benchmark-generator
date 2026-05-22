from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")

    neo4j_uri: str = Field(alias="NEO4J_URI")
    neo4j_user: str = Field(alias="NEO4J_USER")
    neo4j_password: str = Field(alias="NEO4J_PASSWORD")
    neo4j_db_name: str = Field(alias="NEO4J_DB_NAME")

    llm_base_url: str = Field(alias="LLM_BASE_URL")
    llm_api_key: str = Field(alias="LLM_API_KEY")
    llm_model_name: str = Field(alias="LLM_MODEL_NAME")
    llm_temperature: float = Field(alias="LLM_TEMPERATURE")
    llm_max_tokens: int | None = Field(default=None, alias="LLM_MAX_TOKENS")
    llm_app_name: str = Field(default="kg-bench", alias="LLM_APP_NAME")
    llm_site_url: str = Field(default="", alias="LLM_SITE_URL")

    min_hops: int = Field(default=3, alias="MIN_HOPS")
    max_hops: int = Field(default=4, alias="MAX_HOPS")
    anchors_per_label: int = Field(default=50, alias="ANCHORS_PER_LABEL")
    concurrency_limit: int = Field(default=10, alias="CONCURRENCY_LIMIT")
    dataset_output_path: str = Field(default="output_dataset.jsonl", alias="DATASET_OUTPUT_PATH")
    cypher_output_path: str = Field(default="cypher_queries.jsonl", alias="CYPHER_OUTPUT_PATH")
    skip_llm: bool = Field(default=False, alias="SKIP_LLM")
    llm_cypher_enabled: bool = Field(default=True, alias="LLM_CYPHER_ENABLED")
    llm_cypher_max_retries: int = Field(default=3, alias="LLM_CYPHER_MAX_RETRIES")
    llm_cypher_replace_path_templates: bool = Field(
        default=True,
        alias="LLM_CYPHER_REPLACE_PATH_TEMPLATES",
    )
    llm_cypher_replace_property_templates: bool = Field(
        default=True,
        alias="LLM_CYPHER_REPLACE_PROPERTY_TEMPLATES",
    )
    generation_mode: str = Field(default="hybrid", alias="GENERATION_MODE")
    ontology_enabled: bool = Field(default=True, alias="ONTOLOGY_ENABLED")
    ontology_max_hops: int = Field(default=3, alias="ONTOLOGY_MAX_HOPS")
    ontology_patterns_per_hop: int = Field(default=25, alias="ONTOLOGY_PATTERNS_PER_HOP")
    generation_targets: str = Field(default="", alias="GENERATION_TARGETS")
    question_similarity_threshold: float = Field(default=0.82, alias="QUESTION_SIMILARITY_THRESHOLD")

    def parse_generation_targets(self) -> dict[str, int]:
        raw = self.generation_targets.strip()
        if not raw:
            return {}

        targets: dict[str, int] = {}
        parts = [chunk.strip() for chunk in raw.split(",") if chunk.strip()]
        for part in parts:
            if "=" not in part:
                raise ValueError(
                    f"Invalid GENERATION_TARGETS entry '{part}'. Expected format: type=count"
                )
            key, value = part.split("=", maxsplit=1)
            type_name = key.strip()
            count_raw = value.strip()
            if not type_name:
                raise ValueError("GENERATION_TARGETS contains empty type name")
            try:
                count = int(count_raw)
            except ValueError as error:
                raise ValueError(
                    f"Invalid count '{count_raw}' for type '{type_name}' in GENERATION_TARGETS"
                ) from error
            if count < 0:
                raise ValueError(
                    f"Count for type '{type_name}' must be >= 0 in GENERATION_TARGETS"
                )
            targets[type_name] = count
        return targets

    def normalized_generation_mode(self) -> str:
        mode = self.generation_mode.strip().lower()
        if mode not in {"entity", "ontology", "hybrid"}:
            raise ValueError(
                "GENERATION_MODE must be one of: entity, ontology, hybrid"
            )
        return mode
