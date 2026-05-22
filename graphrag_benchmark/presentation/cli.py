from __future__ import annotations

import argparse
import asyncio
import logging

from graphrag_benchmark.application.anchor_sampler import AnchorSampler
from graphrag_benchmark.application.benchmark_orchestrator import BenchmarkOrchestrator
from graphrag_benchmark.application.llm_query_processor import LLMQueryProcessor
from graphrag_benchmark.application.nl_translator import NLTranslator
from graphrag_benchmark.application.ontology_query_builder import OntologyQueryBuilder
from graphrag_benchmark.application.path_extractor import PathExtractor
from graphrag_benchmark.application.query_builder import QueryBuilder
from graphrag_benchmark.application.query_deduplicator import QueryDeduplicator
from graphrag_benchmark.application.question_deduplicator import QuestionDeduplicator
from graphrag_benchmark.application.validator import CypherValidator
from graphrag_benchmark.infrastructure.config import Settings
from graphrag_benchmark.infrastructure.cypher_storage_adapter import JsonlCypherStorage
from graphrag_benchmark.infrastructure.llm_adapter import OpenAICompatibleLLMService
from graphrag_benchmark.infrastructure.llm_query_generator import OpenAICompatibleLLMQueryGenerator
from graphrag_benchmark.infrastructure.neo4j_adapter import Neo4jRepository
from graphrag_benchmark.infrastructure.storage_adapter import JsonlDatasetStorage


logger = logging.getLogger(__name__)


async def run_pipeline() -> None:
    settings = Settings()
    generation_mode = settings.normalized_generation_mode()
    entity_enabled = generation_mode in {"entity", "hybrid"}
    ontology_enabled = settings.ontology_enabled and generation_mode in {"ontology", "hybrid"}
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    generation_targets = settings.parse_generation_targets()
    query_deduplicator = QueryDeduplicator.load_existing(
        [settings.dataset_output_path, settings.cypher_output_path]
    )
    question_deduplicator = QuestionDeduplicator.load_existing_from_jsonl(
        settings.dataset_output_path,
        similarity_threshold=settings.question_similarity_threshold,
    )
    cypher_storage = JsonlCypherStorage(output_path=settings.cypher_output_path)

    repository = Neo4jRepository(
        uri=settings.neo4j_uri,
        user=settings.neo4j_user,
        password=settings.neo4j_password,
        database=settings.neo4j_db_name,
    )
    storage = JsonlDatasetStorage(output_path=settings.dataset_output_path)
    llm_service = OpenAICompatibleLLMService(
        base_url=settings.llm_base_url,
        api_key=settings.llm_api_key,
        model_name=settings.llm_model_name,
        temperature=settings.llm_temperature,
        max_tokens=settings.llm_max_tokens,
        app_name=settings.llm_app_name,
        site_url=settings.llm_site_url,
    )
    schema_labels, schema_relations = await repository.get_schema()
    ontology_query_builder = None
    ontology_patterns = []
    if ontology_enabled:
        ontology_patterns = await repository.get_ontology_patterns(
            max_hops=settings.ontology_max_hops,
            limit_per_hop=settings.ontology_patterns_per_hop,
        )
        ontology_query_builder = OntologyQueryBuilder()
    llm_query_processor = None
    if settings.llm_cypher_enabled and not settings.skip_llm:
        llm_query_processor = LLMQueryProcessor(
            repository=repository,
            llm_query_generator=OpenAICompatibleLLMQueryGenerator(
                base_url=settings.llm_base_url,
                api_key=settings.llm_api_key,
                model_name=settings.llm_model_name,
                temperature=settings.llm_temperature,
                max_tokens=settings.llm_max_tokens,
                app_name=settings.llm_app_name,
                site_url=settings.llm_site_url,
            ),
            query_deduplicator=query_deduplicator,
            question_deduplicator=question_deduplicator,
            dataset_storage=storage,
            cypher_storage=cypher_storage,
            schema_labels=schema_labels,
            schema_relations=schema_relations,
            max_retries=settings.llm_cypher_max_retries,
        )

    orchestrator = BenchmarkOrchestrator(
        anchor_sampler=AnchorSampler(repository, settings.anchors_per_label),
        path_extractor=PathExtractor(
            repository,
            min_hops=settings.min_hops,
            max_hops=settings.max_hops,
        ),
        query_builder=QueryBuilder(),
        validator=CypherValidator(repository),
        translator=NLTranslator(
            llm_service=llm_service,
            storage=storage,
            question_deduplicator=question_deduplicator,
        ),
        concurrency_limit=settings.concurrency_limit,
        generation_targets=generation_targets,
        query_deduplicator=query_deduplicator,
        cypher_storage=cypher_storage,
        skip_llm=settings.skip_llm,
        llm_query_processor=llm_query_processor,
        llm_cypher_replace_path_templates=settings.llm_cypher_replace_path_templates,
        llm_cypher_replace_property_templates=settings.llm_cypher_replace_property_templates,
        ontology_query_builder=ontology_query_builder,
        ontology_patterns=ontology_patterns,
        entity_enabled=entity_enabled,
    )

    try:
        await orchestrator.run()
    finally:
        await repository.close()


async def convert_jsonl_to_json(jsonl_path: str, output_json_path: str) -> None:
    storage = JsonlDatasetStorage(output_path=jsonl_path)
    await storage.convert_to_json_array(output_path=output_json_path)
    logger.info("Converted %s into %s", jsonl_path, output_json_path)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="GraphRAG benchmark dataset generator")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("run", help="Run full generation pipeline")
    convert_parser = subparsers.add_parser("convert", help="Convert JSONL to JSON array")
    convert_parser.add_argument("--jsonl", default="output_dataset.jsonl")
    convert_parser.add_argument("--json", default="output_dataset.json")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    if args.command == "run":
        asyncio.run(run_pipeline())
        return
    if args.command == "convert":
        asyncio.run(convert_jsonl_to_json(jsonl_path=args.jsonl, output_json_path=args.json))


if __name__ == "__main__":
    main()
