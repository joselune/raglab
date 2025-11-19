import logging
import itertools
from typing import List, Any

from ingest.llama_chunker import LlamaIndexChunker
from ingest.ollama_embedder import OllamaEmbedder
from utils.pipeline_config_loader import PipelineConfigLoader, ConfigError, EvaluationSettingsConfig

def run_experiments(
    chunkers: List[LlamaIndexChunker],
    embedders: List[OllamaEmbedder],
    retriever_configs: List[Any],
    evaluation_settings: EvaluationSettingsConfig
):
    """
    Generates and iterates through all experimental combinations of chunker, embedder, and retriever.
    """
    # Generate the combinations (The Queue)
    run_queue = list(itertools.product(chunkers, embedders, retriever_configs))
    
    print(f"Queued {len(run_queue)} experimental combinations.")
    
    for i, (chunker, embedder, retriever_conf) in enumerate(run_queue):
        print(f"--- Running Experiment {i+1}/{len(run_queue)} ---")
        print(f"Chunker: {chunker.strategy} (size={chunker.chunk_size}, overlap={chunker.chunk_overlap})")
        print(f"Embedder: {embedder.model_name}")
        print(f"Retriever: {retriever_conf.id} (k={retriever_conf.top_k})")
        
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
        chunkers=chunkers,
        embedders=embedders,
        retriever_configs=retrievers,
        evaluation_settings=eval_config.evaluation
    )

if __name__ == "__main__":
    main()
