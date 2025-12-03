import gc
import logging
import shutil
import time
from copy import deepcopy
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from tqdm import tqdm
from llama_index.core.schema import BaseNode

from evaluation.quadrant_db import QuadrantDB
from evaluation.hit_rate_metric import HitRateMetric
from evaluation.mrr_metric import MRRMetric
from evaluation.ndcg_metric import NDCGMetric
from evaluation.precision_metric import PrecisionMetric
from ingest.ingestion_pipeline import IngestionPipeline
from ingest.llama_chunker import LlamaIndexChunker
from base_classes.base_embedder import BaseEmbedder
from evaluation.ollama_embedder import OllamaEmbedder
from qa.qa_data import GoldenQACorpus
from utils.experiment_recorder import ExperimentRecorder
from utils.flushers import JsonFlusher, TokenFlusher
from utils.pipeline_config_loader import EvalRetrieverConfig, PipelineConfigLoader, ConfigError, EvaluationSettingsConfig
from utils.pricing import PricingConfig
from utils.token_recorder import TokenRecorder


# Sleep time between retriever tests
SLEEP_TIME = 3  # Seconds between retriever configurations


ChunkKey = Tuple[str, str, int, int, int]
EmbedKey = Tuple[ChunkKey, str]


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
        logging.info(
            f"Chunker {chunker.strategy} (size={chunker.chunk_size}, overlap={chunker.chunk_overlap}) "
            f"→ {len(cache[chunk_key])} chunks"
        )

    return chunk_key, cache[chunk_key]


def _embed_once(
    chunk_key: ChunkKey,
    embedder: OllamaEmbedder,
    nodes: List[BaseNode],
    cache: Dict[EmbedKey, List[BaseNode]],
    corpus_usage_cache: Dict[EmbedKey, Dict[str, int]],
) -> Tuple[List[BaseNode], Dict[str, int]]:
    """
    Returns cached embeddings for a (chunker, embedder) pair, embedding only once per pair.
    Also returns corpus usage stats (from cache if already embedded).
    """
    embed_key: EmbedKey = (chunk_key, embedder.model_name)

    if embed_key not in cache:
        # Reset usage before embedding corpus
        embedder.reset_usage()
        
        nodes_to_embed = deepcopy(nodes)
        cache[embed_key] = embedder.embed_documents(nodes_to_embed)
        
        # Capture corpus usage
        corpus_usage_cache[embed_key] = embedder.get_usage()

    return cache[embed_key], corpus_usage_cache.get(embed_key, BaseEmbedder.empty_usage())


def run_experiments(
    corpus_path: str,
    golden_qa_path: str,
    chunkers: List[LlamaIndexChunker],
    embedders: List[OllamaEmbedder],
    retriever_configs: List[EvalRetrieverConfig],
    evaluation_settings: EvaluationSettingsConfig,
    config_path: Optional[str] = None,
    token_recorder: Optional[TokenRecorder] = None
):
    """
    Generates and iterates through all experimental combinations of chunker, embedder, and retriever.
    """
    total_runs = len(chunkers) * len(embedders) * len(retriever_configs)
    corpus = IngestionPipeline.load(corpus_path)
    golden_qa = GoldenQACorpus.load(golden_qa_path)

    experiment_output = str(Path(golden_qa_path).parent / "evaluations.json")
    experiment_recorder = ExperimentRecorder(
        flusher=JsonFlusher(output_path=experiment_output)
    )
    chunk_cache: Dict[ChunkKey, List[BaseNode]] = {}
    embed_cache: Dict[EmbedKey, List[BaseNode]] = {}
    corpus_usage_cache: Dict[EmbedKey, Dict[str, int]] = {}

    # Create main progress bar for all experiments
    with tqdm(total=total_runs, desc="Experiments", position=0, leave=True) as pbar_exp:
        for chunker in chunkers:
            chunk_key, chunked_nodes = _chunk_once(chunker, corpus.documents, chunk_cache)

            for embedder in embedders:
                embedded_nodes, corpus_usage = _embed_once(
                    chunk_key, embedder, chunked_nodes, embed_cache, corpus_usage_cache
                )

                for retriever_conf in retriever_configs:
                    experiment_id = f"{chunker.strategy}__{embedder.model_name}__{retriever_conf.id}"
                    
                    # Update progress bar description with current experiment
                    pbar_exp.set_description(
                        f"Exp: {chunker.strategy}|{embedder.model_name}|{retriever_conf.id}"
                    )
                    
                    experiment_recorder.set_context(
                        experiment_id=experiment_id,
                        chunker=chunker.strategy,
                        chunk_size=chunker.chunk_size,
                        chunk_overlap=chunker.chunk_overlap,
                        chunk_count=len(chunked_nodes),
                        embedder=embedder.model_name,
                        retriever=retriever_conf.id,
                        top_k=retriever_conf.top_k,
                        metric=retriever_conf.metric,
                        index=retriever_conf.index,
                    )
                    
                    # Start timer for experiment duration
                    experiment_start_time = time.time()
                    
                    # Reset embedder usage for query tracking
                    embedder.reset_usage()

                    # Validate retriever index type
                    # TODO: Implement BM25 and hybrid retrievers
                    # - BM25: Add a BM25Retriever class (e.g., using rank-bm25 or LlamaIndex BM25)
                    # - Hybrid: Combine vector + BM25 results using the alpha parameter from config
                    #   (alpha=1.0 = full vector, alpha=0.0 = full BM25, alpha=0.5 = balanced)
                    if retriever_conf.index != "vector":
                        raise NotImplementedError(
                            f"Retriever index type '{retriever_conf.index}' is not implemented. "
                            f"Currently only 'vector' index is supported. "
                            f"BM25 and hybrid retrievers are not yet implemented."
                        )

                    # Initialize metrics for this experiment
                    metrics = [
                        HitRateMetric(),
                        MRRMetric(),
                        NDCGMetric(),
                        PrecisionMetric(),
                    ]

                    vector_db = QuadrantDB(
                        collection_name="coffee_test",
                        vector_size=embedder.dimensions,
                        metric=retriever_conf.metric,
                    )

                    vector_db.add(embedded_nodes)

                    # Create nested progress bar for questions
                    with tqdm(
                        golden_qa.qa_pairs, 
                        desc="Questions", 
                        position=1, 
                        leave=False
                    ) as pbar_questions:
                        for question in pbar_questions:
                            query = question.question
                            query_embedding = embedder.embed_query(query)

                            results = vector_db.retrieve(query_embedding, limit=retriever_conf.top_k)

                            # Build retrieved list - just store raw retrieval data
                            retrieved = []
                            for i, (node, score) in enumerate(results, 1):
                                # Extract doc_id from node metadata
                                node_doc_id = node.metadata.get("doc_id", node.metadata.get("document_id"))
                                
                                retrieved.append({
                                    "rank": i,
                                    "doc_id": node_doc_id,
                                    "score": float(score)
                                })

                            # Store raw retrieval data
                            experiment_recorder.record(
                                content={
                                    "question_id": question.chunk_id,
                                    "golden_doc_id": question.doc_id,
                                    "retrieved": retrieved
                                },
                                label="retrieval"
                            )
                            
                            # Feed data to metrics (stateful accumulation)
                            for metric in metrics:
                                metric.add(question.doc_id, retrieved)
                    
                    # Get query usage after questions loop
                    query_usage = embedder.get_usage()
                    
                    # Record token usage if recorder is provided
                    if token_recorder:
                        token_recorder.record_embedding(
                            id=experiment_id,
                            provider=embedder.provider_name,
                            model=embedder.model_name,
                            corpus_tokens=corpus_usage["corpus_tokens"],
                            corpus_calls=corpus_usage["corpus_calls"],
                            query_tokens=query_usage["query_tokens"],
                            query_calls=query_usage["query_calls"],
                            experiment_id=experiment_id
                        )
                        
                        # Add token summary to experiment context
                        token_summary = token_recorder.get_summary_for_experiment(experiment_id)
                        experiment_recorder.current_context.update(token_summary)
                    
                    # After all questions: compute aggregate metrics and add to context
                    tqdm.write(f"\n=== Metrics for {experiment_id} ===")
                    for metric in metrics:
                        metric_value = metric.compute()
                        experiment_recorder.current_context[metric.metric_id] = metric_value
                        tqdm.write(f"{metric.metric_id}: {metric_value:.4f}")
                    
                    # Calculate and add experiment duration to context
                    duration_seconds = time.time() - experiment_start_time
                    experiment_recorder.current_context["duration_seconds"] = round(duration_seconds, 2)
                    tqdm.write(f"duration: {duration_seconds:.2f}s")
                    
                    # Log token usage
                    if token_recorder:
                        total_tokens = corpus_usage["corpus_tokens"] + query_usage["query_tokens"]
                        tqdm.write(f"tokens: {total_tokens:,} (corpus: {corpus_usage['corpus_tokens']:,}, queries: {query_usage['query_tokens']:,})")
                    
                    # Flush once per experiment (all questions + aggregate metrics)
                    experiment_recorder.flush()
                    
                    # Update main progress bar
                    pbar_exp.update(1)
                    
                    # Sleep between experiments
                    time.sleep(SLEEP_TIME)
    
    # Flush token recorder at end
    if token_recorder:
        token_recorder.flush()
        
    print("\n✓ All experiments completed.")
    
    # Copy config file to experiments folder for reproducibility
    if config_path:
        config_source = Path(config_path)
        if config_source.exists():
            output_folder = Path(golden_qa_path).parent
            config_dest = output_folder / config_source.name
            shutil.copy2(config_source, config_dest)
            print(f"✓ Config copied to {config_dest}")


def run_single_experiment(
    chunker_id: str,
    embedder_model: str,
    config_path: str = "pipeline_config.yaml",
    token_recorder: Optional[TokenRecorder] = None
) -> None:
    """
    Run all retrievers for a single chunker+embedder combination.
    
    This function is designed to run in an isolated process. It filters
    the configuration to a specific chunker and embedder, then runs all
    retrievers for that combination.
    
    Args:
        chunker_id: Chunker ID from config (e.g., "recursive_256_64")
        embedder_model: Model name (e.g., "nomic-embed-text")
        config_path: Path to pipeline config (default: "pipeline_config.yaml")
        token_recorder: Optional token recorder for tracking usage
        
    Raises:
        ValueError: If chunker_id or embedder_model not found in config
        ConfigError: If configuration file is invalid
    """
    # Load configuration
    try:
        config = PipelineConfigLoader.load(config_path)
    except ConfigError as e:
        raise ConfigError(f"Failed to load configuration: {e}") from e
    
    # Set verbose logging flag based on config
    from evaluation.ollama_embedder import set_verbose_logging
    set_verbose_logging(config.logging.verbose)
    
    eval_config = config.evaluation
    
    # Find matching chunker
    chunker_conf = None
    for conf in eval_config.chunkers:
        if conf.id == chunker_id:
            chunker_conf = conf
            break
    
    if chunker_conf is None:
        raise ValueError(
            f"Chunker '{chunker_id}' not found in config. "
            f"Available chunkers: {[c.id for c in eval_config.chunkers]}"
        )
    
    # Find matching embedder
    embedder_conf = None
    for conf in eval_config.embedders:
        if conf.model == embedder_model:
            embedder_conf = conf
            break
    
    if embedder_conf is None:
        raise ValueError(
            f"Embedder '{embedder_model}' not found in config. "
            f"Available embedders: {[e.model for e in eval_config.embedders]}"
        )
    
    # Build single-item lists
    chunker = LlamaIndexChunker(
        strategy=chunker_conf.kind,
        chunk_size=chunker_conf.chunk_size,
        chunk_overlap=chunker_conf.chunk_overlap,
        window_size=chunker_conf.window_size,
    )
    chunkers = [chunker]
    
    embedder = OllamaEmbedder(model_name=embedder_conf.model)
    embedders = [embedder]
    
    # Use all retrievers for this chunker+embedder combination
    retrievers = eval_config.retrievers
    
    # Create token recorder if not provided
    if token_recorder is None:
        output_dir = Path(config.generation.qa_output).parent
        pricing_path = output_dir / "pricing.json"
        pricing = PricingConfig.load_or_create(pricing_path)
        
        token_usage_path = output_dir / "token_usage.json"
        token_flusher = TokenFlusher(output_path=str(token_usage_path))
        token_recorder = TokenRecorder(flusher=token_flusher, pricing=pricing)
    
    verbose = config.logging.verbose
    logging.info(f"Running experiment: chunker={chunker_id}, embedder={embedder_model}")
    if verbose:
        logging.info(f"Will test {len(retrievers)} retriever configurations")
        logging.info(f"Verbose logging: enabled")
    
    # Run experiments
    try:
        run_experiments(
            corpus_path=config.ingestion.raw_corpus_output,
            golden_qa_path=config.generation.qa_output,
            chunkers=chunkers,
            embedders=embedders,
            retriever_configs=retrievers,
            evaluation_settings=eval_config.evaluation,
            config_path=config_path,
            token_recorder=token_recorder
        )
    finally:
        # Cleanup: explicitly delete embedder and force garbage collection
        # This helps release Ollama connections and memory
        verbose = config.logging.verbose
        if verbose:
            logging.info("Starting cleanup...")
        del embedders
        del embedder
        gc.collect()
        
        # Brief pause to let Ollama clean up its internal state
        if verbose:
            logging.info("Waiting for Ollama to release resources...")
        time.sleep(2)
        if verbose:
            logging.info("Cleanup complete")
