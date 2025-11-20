import logging
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Tuple

from llama_index.core.schema import BaseNode

from evaluation.quadrant_db import QuadrantDB
from ingest.ingestion_pipeline import IngestionPipeline
from ingest.llama_chunker import LlamaIndexChunker
from evaluation.ollama_embedder import OllamaEmbedder
from qa.qa_data import GoldenQACorpus
from utils.experiment_recorder import ExperimentRecorder
from utils.flushers import TxtFlusher
from utils.pipeline_config_loader import EvalRetrieverConfig, PipelineConfigLoader, ConfigError, EvaluationSettingsConfig


ChunkKey = Tuple[str, str, int, int, int]
EmbedKey = Tuple[ChunkKey, str]

SLEEP_TIME = 3

def _chunk_once(
    chunker: LlamaIndexChunker,
    documents: List[Any],
    cache: Dict[ChunkKey, List[BaseNode]],
) -> Tuple[ChunkKey, List[BaseNode]]:
    """
    Returns cached chunked documents for a chunker, chunking only once per unique configuration.
    """
    chunk_key: ChunkKey = (
        chunker.__class__.__name__,
        chunker.strategy,
        chunker.chunk_size,
        chunker.chunk_overlap,
        chunker.window_size,
    )

    if chunk_key not in cache:
        cache[chunk_key] = chunker.chunk(documents)

    return chunk_key, cache[chunk_key]


def _embed_once(
    chunk_key: ChunkKey,
    embedder: OllamaEmbedder,
    nodes: List[BaseNode],
    cache: Dict[EmbedKey, List[BaseNode]],
) -> List[BaseNode]:
    """
    Returns cached embeddings for a (chunker, embedder) pair, embedding only once per pair.
    """
    embed_key: EmbedKey = (chunk_key, embedder.model_name)

    if embed_key not in cache:
        nodes_to_embed = deepcopy(nodes)
        cache[embed_key] = embedder.embed_documents(nodes_to_embed)

    return cache[embed_key]

def run_experiments(
    corpus_path: str,
    golden_qa_path: str,
    chunkers: List[LlamaIndexChunker],
    embedders: List[OllamaEmbedder],
    retriever_configs: List[EvalRetrieverConfig],
    evaluation_settings: EvaluationSettingsConfig
):
    """
    Generates and iterates through all experimental combinations of chunker, embedder, and retriever.
    """
    total_runs = len(chunkers) * len(embedders) * len(retriever_configs)
    print(f"Queued {total_runs} experimental combinations.")

    corpus = IngestionPipeline.load(corpus_path)
    golden_qa = GoldenQACorpus.load(golden_qa_path)

    experiment_output = str(Path(golden_qa_path).parent / "experiments.txt")
    experiment_recorder = ExperimentRecorder(
        flusher=TxtFlusher(output_path=experiment_output)
    )
    chunk_cache: Dict[ChunkKey, List[BaseNode]] = {}
    embed_cache: Dict[EmbedKey, List[BaseNode]] = {}
    experiment_index = 0

    for chunker in chunkers:
        chunk_key, chunked_nodes = _chunk_once(chunker, corpus.documents, chunk_cache)

        for embedder in embedders:
            embedded_nodes = _embed_once(chunk_key, embedder, chunked_nodes, embed_cache)

            for retriever_conf in retriever_configs:
                experiment_index += 1
                experiment_recorder.set_context(
                    chunker=chunker.strategy,
                    embedder=embedder.model_name,
                    retriever=retriever_conf.id,
                    top_k=retriever_conf.top_k,
                    metric=retriever_conf.metric,
                    index=retriever_conf.index,
                )

                print(f"--- Running Experiment {experiment_index}/{total_runs} ---")
                print(f"Chunker: {chunker.strategy} (size={chunker.chunk_size}, overlap={chunker.chunk_overlap})")
                print(f"Embedder: {embedder.model_name}")
                print(f"Retriever: {retriever_conf.id} (k={retriever_conf.top_k})")

                vector_db = QuadrantDB(
                    collection_name="coffee_test",
                    vector_size=embedder.dimensions,
                    metric=retriever_conf.metric,
                )

                vector_db.add(embedded_nodes)

                for question in golden_qa.qa_pairs:
                    query = question.question
                    query_embedding = embedder.embed_query(query)

                    results = vector_db.retrieve(query_embedding, limit=retriever_conf.top_k)

                    for i, (node, score) in enumerate(results, 1):
                        print(f"\n--- Result {i} (score: {score:.4f}) ---")
                        print(f"Text: {node.get_content()}")
                        print(f"Metadata: {node.metadata}")
                        experiment_recorder.record(
                            content={
                                "result_index": i,
                                "score": score,
                                "text": node.get_content()[:200] + "...",
                                "metadata": node.metadata
                            },
                            label=f"result_{i}"
                        )
                    experiment_recorder.flush()

                    # TODO: Logic to evaluate the results
                    # 1. Check if the result is a valid answer
                    # 2. Check if the result is a valid answer
                    # 3. Check if the result is a valid answer
                    # 4. Check if the result is a valid answer

                # TODO: Logic to run the pipeline for this specific trio
                # 1. dataset = chunker.chunk(corpus)
                # 2. embeddings = embedder.embed(dataset)
                # 3. retriever = Retriever(config=retriever_conf, index=embeddings)
                # 4. results = evaluate(retriever, golden_qa)

                print("Sleeping 3 seconds before the next experiment...")
                time.sleep(SLEEP_TIME)
        
    print("All experiments completed.")

def main():
    try:
        config = PipelineConfigLoader.load("pipeline_config.yaml")
    except ConfigError as e:
        print(f"Failed to load configuration: {e}")
        return

    eval_config = config.evaluation

    # --- Chunkers ---
    chunkers = []
    for chunker_conf in eval_config.chunkers:
        chunker = LlamaIndexChunker(
            strategy=chunker_conf.kind,
            chunk_size=chunker_conf.chunk_size,
            chunk_overlap=chunker_conf.chunk_overlap,
            window_size=chunker_conf.window_size,
        )
        chunkers.append(chunker)

    # --- Embedders ---
    embedders = []
    for embedder_conf in eval_config.embedders:
        if embedder_conf.provider == "ollama":
            embedders.append(
                OllamaEmbedder(
                    model_name=embedder_conf.model
                )
            )
    # If provider is different, we currently skip

    # --- Retrievers ---
    # Using configs directly as requested since Retriever class is not yet implemented
    retrievers = eval_config.retrievers

    # --- Execution ---
    run_experiments(
        corpus_path=config.ingestion.raw_corpus_output,
        golden_qa_path=config.generation.qa_output,
        chunkers=chunkers,
        embedders=embedders,
        retriever_configs=retrievers,
        evaluation_settings=eval_config.evaluation
    )

if __name__ == "__main__":
    main()
