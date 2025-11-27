"""
Token usage data structures.

This module provides dataclasses for token usage records with self-parsing
methods (to_dict/from_dict) for serialization.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any, Dict, Union


class TokenStage(Enum):
    """Pipeline stages that consume tokens."""
    GENERATION = "generation"
    EMBEDDING = "embedding"


@dataclass
class TokenRun:
    """
    Single token usage record.
    
    Supports both LLM generation and embedding stages.
    All fields are optional except id, stage, and model.
    """
    
    id: str
    stage: TokenStage
    model: str  # Format: "provider/model_name" (e.g., "ollama/gemma3:4b")
    
    # Generation fields (LLM)
    prompt: int = 0
    completion: int = 0
    
    # Embedding fields
    corpus_tokens: int = 0
    corpus_calls: int = 0
    query_tokens: int = 0
    query_calls: int = 0
    
    # Common fields
    cost: float = 0.0
    meta: Dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=lambda: datetime.utcnow().isoformat() + "Z")
    
    @property
    def total_tokens(self) -> int:
        """Total tokens for this run."""
        if self.stage == TokenStage.GENERATION:
            return self.prompt + self.completion
        return self.corpus_tokens + self.query_tokens
    
    # ─── Self-parsing ───
    
    def to_dict(self) -> Dict[str, Any]:
        """Export as dictionary."""
        return {
            "id": self.id,
            "stage": self.stage.value,  # Serialize enum to string
            "model": self.model,
            "prompt": self.prompt,
            "completion": self.completion,
            "corpus_tokens": self.corpus_tokens,
            "corpus_calls": self.corpus_calls,
            "query_tokens": self.query_tokens,
            "query_calls": self.query_calls,
            "cost": self.cost,
            "meta": self.meta,
            "created_at": self.created_at
        }
    
    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "TokenRun":
        """Create instance from dictionary."""
        # Parse stage from string to enum
        stage_value = data["stage"]
        if isinstance(stage_value, TokenStage):
            stage = stage_value
        else:
            stage = TokenStage(stage_value)
        
        return cls(
            id=data["id"],
            stage=stage,
            model=data["model"],
            prompt=data.get("prompt", 0),
            completion=data.get("completion", 0),
            corpus_tokens=data.get("corpus_tokens", 0),
            corpus_calls=data.get("corpus_calls", 0),
            query_tokens=data.get("query_tokens", 0),
            query_calls=data.get("query_calls", 0),
            cost=data.get("cost", 0.0),
            meta=data.get("meta", {}),
            created_at=data.get("created_at", datetime.utcnow().isoformat() + "Z")
        )
