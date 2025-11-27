from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, ValidationError


class LoggingConfig(BaseModel):
    verbose: bool = False  # Default to minimal logging


class IngestionConfig(BaseModel):
    raw_corpus_location: str
    raw_corpus_output: str
    save_corpus: bool = True


class ChunkingConfig(BaseModel):
    chunker_type: str
    strategy: Literal["sentence", "token", "window"]
    chunk_size: int
    chunk_overlap: int
    window_size: Optional[int] = 3
    enabled: bool = True


class GenerationConfig(BaseModel):
    llm_provider: str
    llm_name: str
    system_prompt: str
    qa_output: str
    enabled: bool = True
    sample_size: Optional[int] = None
    shuffle_seed: Optional[int] = None
    max_tokens: Optional[int] = None
    temperature: Optional[float] = 0.7


class EvalChunkerConfig(BaseModel):
    id: str
    kind: Literal["sentence", "token", "window"]
    chunk_size: int
    chunk_overlap: int
    window_size: Optional[int] = None


class EvalEmbedderConfig(BaseModel):
    provider: Literal["ollama", "chatgpt"]
    model: str


class EvalRetrieverConfig(BaseModel):
    id: str
    index: Literal["vector", "bm25", "hybrid"]
    metric: Literal["cosine", "l2", "dot", "jaccard", "none"]
    top_k: int
    alpha: Optional[float] = 0.5


class EvalGenerationConfig(BaseModel):
    enabled: bool
    provider: Optional[str] = None
    model: Optional[str] = None


class EvaluationSettingsConfig(BaseModel):
    retrieval_metrics: List[str]
    answer_metrics: List[str]
    log_per_question: bool


class EvaluationConfig(BaseModel):
    chunkers: List[EvalChunkerConfig]
    embedders: List[EvalEmbedderConfig]
    retrievers: List[EvalRetrieverConfig]
    generation: EvalGenerationConfig
    evaluation: EvaluationSettingsConfig


class PipelineConfig(BaseModel):
    logging: LoggingConfig = LoggingConfig()  # Default to non-verbose
    ingestion: IngestionConfig
    chunking: ChunkingConfig
    generation: GenerationConfig
    evaluation: EvaluationConfig


class ConfigError(Exception):
    pass


class PipelineConfigLoader:
    """
    Handles loading and parsing of the pipeline configuration.
    """

    @staticmethod
    def load_yaml(path: str | Path) -> Dict[str, Any]:
        """Loads a YAML file and returns its content as a dictionary."""
        path = Path(path)
        try:
            with path.open("r", encoding="utf-8") as f:
                data = yaml.safe_load(f)
                if data is None:
                    return {}
                if not isinstance(data, dict):
                    raise ConfigError(f"YAML content in {path} is not a dictionary.")
                return data
        except FileNotFoundError as e:
            raise ConfigError(f"Configuration file not found at {path}") from e
        except yaml.YAMLError as e:
            raise ConfigError(f"YAML syntax error in {path}: {e}") from e

    @staticmethod
    def parse_config(config_dict: Dict[str, Any]) -> PipelineConfig:
        """
        Validates a dictionary against the PipelineConfig model.
        Raises ConfigError if validation fails.
        """
        # Handle the case where the config is wrapped in a 'pipeline' key
        if "pipeline" in config_dict:
            config_dict = config_dict["pipeline"]

        try:
            return PipelineConfig.model_validate(config_dict)
        except ValidationError as e:
            raise ConfigError(f"Configuration validation error: {e}") from e

    @classmethod
    def load(cls, path: str | Path = "pipeline_config.yaml") -> PipelineConfig:
        """Loads and parses the pipeline YAML config file."""
        config_dict = cls.load_yaml(path)
        return cls.parse_config(config_dict)
