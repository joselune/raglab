import logging
import itertools
from pathlib import Path
from typing import List, Any

from evaluation.quadrant_db import QuadrantDB
from ingest.ingestion_pipeline import IngestionPipeline
from ingest.llama_chunker import LlamaIndexChunker
from evaluation.ollama_embedder import OllamaEmbedder
from qa.qa_data import GoldenQACorpus
from utils.experiment_recorder import ExperimentRecorder
from utils.flushers import TxtFlusher
from utils.pipeline_config_loader import EvalRetrieverConfig, PipelineConfigLoader, ConfigError, EvaluationSettingsConfig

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
    # Generate the combinations (The Queue)
    run_queue = list(itertools.product(chunkers, embedders, retriever_configs))
    
    print(f"Queued {len(run_queue)} experimental combinations.")

    corpus = IngestionPipeline.load(corpus_path)
    golden_qa = GoldenQACorpus.load(golden_qa_path)

    experiment_output = str(Path(golden_qa_path).parent / "experiments.txt")
    experiment_recorder = ExperimentRecorder(
        flusher=TxtFlusher(output_path=experiment_output)
    )
    for i, (chunker, embedder, retriever_conf) in enumerate(run_queue):
        experiment_recorder.set_context(
            chunker=chunker.strategy,
            embedder=embedder.model_name,
            retriever=retriever_conf.id,
            top_k=retriever_conf.top_k,
            metric=retriever_conf.metric,
            index=retriever_conf.index,
        )

        print(f"--- Running Experiment {i+1}/{len(run_queue)} ---")
        print(f"Chunker: {chunker.strategy} (size={chunker.chunk_size}, overlap={chunker.chunk_overlap})")
        print(f"Embedder: {embedder.model_name}")
        print(f"Retriever: {retriever_conf.id} (k={retriever_conf.top_k})")

        chunker_result = chunker.chunk(corpus.documents)

        embedder_result = embedder.embed_documents(chunker_result)

        vector_db = QuadrantDB(
            collection_name="coffee_test",
            vector_size=embedder.dimensions,
            metric=retriever_conf.metric,
        )

        vector_db.add(embedder_result)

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
