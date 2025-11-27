"""
Pricing configuration for token cost calculation.

This module provides a central, exportable pricing configuration that:
- Separates embedding models from LLM models for different metrics
- Supports wildcard patterns (e.g., "ollama/*" matches any ollama model)
- Has default costs for unknown models
- Can be loaded/saved per experiment folder
- Is fully self-parsing with to_dict()/from_dict()
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Union


# Default embedding model pricing per 1M tokens
DEFAULT_EMBEDDING_MODELS = {
    # Local models (free)
    "ollama/*": {"input": 0.0},
    # OpenAI
    "openai/text-embedding-3-small": {"input": 0.02},
    "openai/text-embedding-3-large": {"input": 0.13},
    # Cohere
    "cohere/embed-english-v3.0": {"input": 0.10},
    # Voyage
    "voyage/voyage-3": {"input": 0.06},
}

# Default LLM pricing per 1M tokens
DEFAULT_LLM_MODELS = {
    # Local models (free)
    "ollama/*": {"input": 0.0, "output": 0.0},
    # OpenAI
    "openai/gpt-4o": {"input": 2.50, "output": 10.00},
    "openai/gpt-4o-mini": {"input": 0.15, "output": 0.60},
    "openai/gpt-5.1-nano": {"input": 0.05, "output": 0.40},
    # Anthropic
    "anthropic/claude-sonnet-4-20250514": {"input": 3.00, "output": 15.00},
    "anthropic/claude-3.5-haiku": {"input": 0.80, "output": 4.00},
    # Google
    "google/gemini-1.5-flash": {"input": 0.075, "output": 0.30},
}

DEFAULT_LLM_COST = {"input": 0.0, "output": 0.0}
DEFAULT_EMBEDDING_COST = {"input": 0.0}


@dataclass
class PricingConfig:
    """
    Encapsulated, exportable pricing configuration.
    
    Separates embedding models (input only) from LLM models (input + output).
    
    Supports:
    - Exact matches: "openai/gpt-4o-mini"
    - Wildcard patterns: "ollama/*" matches any ollama model
    - Default fallbacks for unknown models
    """
    
    embedding_models: Dict[str, Dict[str, float]] = field(default_factory=lambda: DEFAULT_EMBEDDING_MODELS.copy())
    llm_models: Dict[str, Dict[str, float]] = field(default_factory=lambda: DEFAULT_LLM_MODELS.copy())
    default_llm: Dict[str, float] = field(default_factory=lambda: DEFAULT_LLM_COST.copy())
    default_embedding: Dict[str, float] = field(default_factory=lambda: DEFAULT_EMBEDDING_COST.copy())
    
    def get_cost(
        self,
        provider: str,
        model: str,
        input_tokens: int,
        output_tokens: int = 0,
        is_embedding: bool = False
    ) -> float:
        """
        Calculate cost for token usage.
        
        Args:
            provider: Provider name (e.g., "ollama", "openai")
            model: Model name (e.g., "gpt-4o-mini", "nomic-embed-text")
            input_tokens: Number of input/prompt tokens
            output_tokens: Number of output/completion tokens (0 for embeddings)
            is_embedding: Whether this is an embedding model
            
        Returns:
            Cost in USD (based on per 1M token pricing)
        """
        key = f"{provider}/{model}"
        pricing = self._lookup_pricing(key, is_embedding)
        
        input_cost = (input_tokens / 1_000_000) * pricing.get("input", 0.0)
        output_cost = (output_tokens / 1_000_000) * pricing.get("output", 0.0)
        
        return round(input_cost + output_cost, 6)
    
    def _lookup_pricing(self, key: str, is_embedding: bool = False) -> Dict[str, float]:
        """
        Look up pricing for a model key, supporting wildcards.
        
        Lookup order:
        1. Exact match in appropriate dict (embedding_models or llm_models)
        2. Wildcard match: "ollama/*"
        3. Default (llm or embedding)
        """
        models = self.embedding_models if is_embedding else self.llm_models
        default = self.default_embedding if is_embedding else self.default_llm
        
        # Try exact match first
        if key in models:
            return models[key]
        
        # Try wildcard match (provider/*)
        provider = key.split("/")[0]
        wildcard_key = f"{provider}/*"
        if wildcard_key in models:
            return models[wildcard_key]
        
        # Fall back to defaults
        return default
    
    # ─── Self-parsing ───
    
    def to_dict(self) -> Dict:
        """Export configuration as dictionary."""
        return {
            "embedding_models": self.embedding_models,
            "llm_models": self.llm_models,
            "default_llm": self.default_llm,
            "default_embedding": self.default_embedding
        }
    
    @classmethod
    def from_dict(cls, data: Dict) -> "PricingConfig":
        """
        Create instance from dictionary.
        
        Supports both new format (embedding_models/llm_models) and
        legacy format (models) for backwards compatibility.
        """
        # Check for new format
        if "embedding_models" in data or "llm_models" in data:
            return cls(
                embedding_models=data.get("embedding_models", DEFAULT_EMBEDDING_MODELS.copy()),
                llm_models=data.get("llm_models", DEFAULT_LLM_MODELS.copy()),
                default_llm=data.get("default_llm", DEFAULT_LLM_COST.copy()),
                default_embedding=data.get("default_embedding", DEFAULT_EMBEDDING_COST.copy())
            )
        
        # Legacy format migration: split "models" into embedding vs llm
        if "models" in data:
            legacy_models = data["models"]
            embedding_models = {}
            llm_models = {}
            
            for key, pricing in legacy_models.items():
                # Embedding models have output=0 or no output key
                if pricing.get("output", 0) == 0:
                    embedding_models[key] = {"input": pricing.get("input", 0.0)}
                else:
                    llm_models[key] = pricing
            
            return cls(
                embedding_models=embedding_models,
                llm_models=llm_models,
                default_llm=data.get("default_llm", DEFAULT_LLM_COST.copy()),
                default_embedding=data.get("default_embedding", DEFAULT_EMBEDDING_COST.copy())
            )
        
        # Fallback to defaults
        return cls()
    
    # ─── File I/O ───
    
    def save(self, path: Union[str, Path]) -> None:
        """Save configuration to JSON file."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)
    
    @classmethod
    def load(cls, path: Union[str, Path]) -> "PricingConfig":
        """Load configuration from JSON file."""
        path = Path(path)
        
        if not path.exists():
            return cls()  # Return defaults if file doesn't exist
        
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        return cls.from_dict(data)
    
    @classmethod
    def load_or_create(cls, path: Union[str, Path]) -> "PricingConfig":
        """
        Load from file if exists, otherwise create with defaults and save.
        
        Useful for ensuring pricing.json exists in experiment folders.
        """
        path = Path(path)
        
        if path.exists():
            return cls.load(path)
        
        config = cls()
        config.save(path)
        return config
    
    @classmethod
    def export_defaults(cls, path: Union[str, Path]) -> "PricingConfig":
        """
        Create a new pricing.json with default values.
        
        Always overwrites existing file.
        """
        config = cls()
        config.save(path)
        return config
