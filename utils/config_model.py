from pathlib import Path
from typing import List, Literal

import yaml
from pydantic import BaseModel


class DatasetConfig(BaseModel):
    corpus_path: str
    qa_golden_path: str
    sample_size: int


class ChunkerConfig(BaseModel):
    id: str
    kind: Literal[
        "recursive",  # Chunks text recursively based on a list of separators.
        "tokens",  # Chunks text based on a fixed number of tokens.
    ]
    chunk_size: int
    chunk_overlap: int


class EmbedderConfig(BaseModel):
    provider: Literal[
        "ollama",  # For local embedding models (e.g., running on Ollama).
        "chatgpt",  # For cloud-based embedding models (e.g., OpenAI's embeddings).
    ]
    model: str
    batch_size: int
    normalize: bool


class RetrieverConfig(BaseModel):
    id: str
    index: Literal[
        "faiss",  # Currently supports FAISS for vector similarity search.
        "bm25",  # Future: BM25 for keyword-based retrieval.
        "tfidf",  # Future: TF-IDF for keyword-based retrieval.
    ]
    metric: Literal[
        "cosine",  # Measures the cosine of the angle between vectors (direction).
        "l2",  # Euclidean distance (straight-line distance).
        "dot",  # Dot product (combines direction and magnitude).
        "jaccard",  # Jaccard similarity (for sparse data/sets).
    ]  # For now, only "cosine" is fully supported.
    top_k: int


class GenerationConfig(BaseModel):
    enabled: bool  # Not yet supported


class EvaluationConfig(BaseModel):
    retrieval_metrics: List[
        Literal[
            "overlap_with_golden_span",  # Check overlap with golden span
            "same_chunk_id_as_golden",  # if chunk id is the same as the golden chunk id
            "chunk_start_end_overlap",  # if chunk start is less or equal to golden start (same for end)
            "found_right_chunk_at_all",  # Did we find the right chunk at all?
            "top_k_overlap",  # Retrieve top-k chunks and see if any overlap with the gold span.
            "first_relevant_rank",  # First relevant rank test (how high did we find it?)
            "coverage_test",  # Coverage test (does retrieved context actually cover the answer text?)
            "within_retrieved_chunks_coverage",  # Within all retrieved chunks, check how much of the gold span is covered.
        ]
    ]
    answer_metrics: List[str]  # Not Yet supported
    log_per_question: bool


class RagConfig(BaseModel):
    experiment_name: str
    description: str
    dataset: DatasetConfig
    chunkers: List[ChunkerConfig]
    embedder: EmbedderConfig
    retrievers: List[RetrieverConfig]
    generation: GenerationConfig
    evaluation: EvaluationConfig

    def print_summary(self):
        for field_name, field_value in self.model_dump().items():
            print(f"{field_name}: {field_value}")

    def to_yaml(self) -> str:
        return yaml.dump(self.model_dump(), indent=2)

    def save_config_yaml(self, path: str | Path) -> None:
        """Serialize the config to YAML and persist it to the provided path."""
        destination = Path(path)
        destination.write_text(self.to_yaml(), encoding="utf-8")
