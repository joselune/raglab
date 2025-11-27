import os
import random
from pathlib import Path

from ingest.ingestion_pipeline import IngestionPipeline
from ingest.llama_chunker import LlamaIndexChunker
from qa.generate_golden_qa import GoldenQAGenerator
from qa.llm import OllamaLLM
from system_prompts.loader import SystemPromptLoader
from utils.pipeline_config_loader import PipelineConfigLoader, ConfigError

def main():
    print("Loading pipeline configuration...")
    try:
        config = PipelineConfigLoader.load("pipeline_config.yaml")
    except ConfigError as e:
        print(f"Failed to load configuration: {e}")
        return

    # --- Ingestion ---
    raw_corpus_output = Path(config.ingestion.raw_corpus_output)
    if raw_corpus_output.exists():
        print(f"Loading existing corpus from {raw_corpus_output}...")
        corpus = IngestionPipeline.load(raw_corpus_output)
    else:
        print(f"Processing raw corpus from {config.ingestion.raw_corpus_location}...")
        corpus = IngestionPipeline.run(config.ingestion.raw_corpus_location)
        if config.ingestion.save_corpus:
            print(f"Saving corpus to {raw_corpus_output}...")
            # Ensure parent directory exists
            raw_corpus_output.parent.mkdir(parents=True, exist_ok=True)
            corpus.save(str(raw_corpus_output))
        
    print(f"Corpus loaded with {len(corpus)} documents.")

    # --- Chunking ---
    if not config.chunking.enabled:
        print("Chunking is disabled. Skipping...")
        return

    print("Initializing chunker...")
    if config.chunking.chunker_type != "LlamaIndexChunker":
        raise ValueError(f"Unsupported chunker type: {config.chunking.chunker_type}. Only 'LlamaIndexChunker' is supported.")

    chunker = LlamaIndexChunker(
        strategy=config.chunking.strategy,
        chunk_size=config.chunking.chunk_size,
        chunk_overlap=config.chunking.chunk_overlap,
        window_size=config.chunking.window_size or 3,
    )

    print("Generating chunks...")
    nodes = chunker.chunk(corpus.documents)
    print(f"Generated {len(nodes)} chunks.")

    # --- Generation ---
    if not config.generation.enabled:
        print("Generation is disabled. Skipping...")
        return

    print("Initializing LLM...")
    if config.generation.llm_provider != "ollama":
        raise ValueError(f"Unsupported LLM provider: {config.generation.llm_provider}. Only 'ollama' is supported.")

    llm = OllamaLLM(
        model=config.generation.llm_name,
        max_tokens=config.generation.max_tokens,
        temperature=config.generation.temperature
    )

    print("Initializing Golden QA Generator...")
    golden_qa_generator = GoldenQAGenerator(llm)

    system_prompt = SystemPromptLoader.load(config.generation.system_prompt)
    
    # Apply shuffle if seed is provided
    if config.generation.shuffle_seed is not None:
        print(f"Shuffling chunks with seed {config.generation.shuffle_seed}...")
        random.seed(config.generation.shuffle_seed)
        random.shuffle(nodes)

    # Apply sample size limit if specified
    generation_nodes = nodes
    if config.generation.sample_size is not None:
        print(f"Limiting generation to first {config.generation.sample_size} chunks.")
        generation_nodes = nodes[:config.generation.sample_size]

    print(f"Generating QA pairs to {config.generation.qa_output}...")
    golden_qa_generator.generate_from_chunks(
        chunks=generation_nodes, 
        corpus=corpus, 
        system_prompt=system_prompt, 
        output_path=config.generation.qa_output
    )
    print("Pipeline execution complete.")

if __name__ == "__main__":
    main()
