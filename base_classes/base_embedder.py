import logging
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Tuple

from llama_index.core.schema import BaseNode


class BaseEmbedder(ABC):
    """
    Abstract base class for all embedders.
    
    Includes:
    - Safeguards to prevent crashes from oversized chunks
    - Token usage tracking for cost estimation
    
    All embedders must implement the abstract methods and should
    use the provided safeguard and tracking methods.
    """

    def __init__(
        self, 
        max_safe_chars: int = 2000,
        skip_oversized: bool = True
    ):
        """
        Initialize embedder with safeguard configuration.
        
        Args:
            max_safe_chars: Maximum characters per chunk before triggering safeguard
                           (default: 2000 ≈ 600-800 tokens)
            skip_oversized: If True, skip oversized chunks; if False, truncate them
        """
        self.max_safe_chars = max_safe_chars
        self.skip_oversized = skip_oversized
        
        # Token usage tracking
        self._corpus_chars = 0
        self._corpus_calls = 0
        self._query_chars = 0
        self._query_calls = 0

    # ─── Abstract Properties ───

    @property
    @abstractmethod
    def model_name(self) -> str:
        """
        Returns the model name (e.g., "nomic-embed-text", "text-embedding-3-small").
        """
        pass

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """
        Returns the provider name (e.g., "ollama", "openai").
        """
        pass

    # ─── Abstract Methods ───
    
    @abstractmethod
    def embed_documents(self, nodes: List[BaseNode]) -> List[BaseNode]:
        """
        Generates embeddings for a list of nodes and assigns them to the nodes.
        Returns the updated list of nodes.
        
        Implementations should:
        - Use validate_chunk_size() before embedding
        - Call _track_corpus_usage() for each embedded document
        """
        pass

    @abstractmethod
    def embed_query(self, query: str) -> List[float]:
        """
        Generates an embedding for a query string.
        
        Implementations should call _track_query_usage() for each query.
        """
        pass

    @property
    @abstractmethod
    def dimensions(self) -> int:
        """
        Returns the dimension of the embeddings.
        """
        pass

    # ─── Token Usage Tracking ───

    def _estimate_tokens(self, chars: int) -> int:
        """
        Estimate token count from character count.
        
        Default is chars // 4 (roughly 4 chars per token for English).
        Subclasses can override with provider-specific estimation.
        """
        return chars // 4

    def _track_corpus_usage(self, chars: int):
        """
        Track corpus embedding usage. Call this for each document embedded.
        
        Args:
            chars: Number of characters in the embedded text
        """
        self._corpus_chars += chars
        self._corpus_calls += 1

    def _track_query_usage(self, chars: int):
        """
        Track query embedding usage. Call this for each query embedded.
        
        Args:
            chars: Number of characters in the query
        """
        self._query_chars += chars
        self._query_calls += 1

    def reset_usage(self):
        """Reset all usage counters."""
        self._corpus_chars = 0
        self._corpus_calls = 0
        self._query_chars = 0
        self._query_calls = 0

    @staticmethod
    def empty_usage() -> Dict[str, Any]:
        """
        Returns an empty/default usage structure.
        
        Use this instead of hardcoding default values elsewhere.
        """
        return {
            "corpus_tokens": 0,
            "corpus_calls": 0,
            "query_tokens": 0,
            "query_calls": 0,
            "total_tokens": 0,
            "total_calls": 0
        }

    def get_usage(self) -> Dict[str, Any]:
        """
        Get current token usage statistics.
        
        Returns:
            Dict with corpus and query statistics:
            - corpus_tokens: Estimated tokens for corpus embeddings
            - corpus_calls: Number of corpus embedding API calls
            - query_tokens: Estimated tokens for query embeddings
            - query_calls: Number of query embedding API calls
            - total_tokens: Total estimated tokens
            - total_calls: Total API calls
        """
        corpus_tokens = self._estimate_tokens(self._corpus_chars)
        query_tokens = self._estimate_tokens(self._query_chars)
        
        return {
            "corpus_tokens": corpus_tokens,
            "corpus_calls": self._corpus_calls,
            "query_tokens": query_tokens,
            "query_calls": self._query_calls,
            "total_tokens": corpus_tokens + query_tokens,
            "total_calls": self._corpus_calls + self._query_calls
        }

    # ─── Safeguards ───
    
    def validate_chunk_size(self, text: str, chunk_idx: int = 0, total: int = 0) -> Tuple[bool, str]:
        """
        Validates if a text chunk is within safe size limits.
        
        Args:
            text: The text to validate
            chunk_idx: Index of chunk being processed (for logging)
            total: Total number of chunks (for logging)
            
        Returns:
            Tuple of (is_valid, processed_text)
            - is_valid: True if chunk is safe to embed, False if should be skipped
            - processed_text: Original text or truncated text (if truncate mode enabled)
        """
        text_length = len(text)
        
        if text_length <= self.max_safe_chars:
            return True, text
        
        # Chunk exceeds safe limits
        estimated_tokens = int(text_length / 2.5)
        
        if self.skip_oversized:
            # Skip this chunk
            logging.warning(
                f"Skipping oversized chunk {chunk_idx+1}/{total}: "
                f"{text_length} chars (~{estimated_tokens} tokens) "
                f"exceeds safe limit of {self.max_safe_chars} chars"
            )
            return False, text
        else:
            # Truncate with warning
            logging.warning(
                f"Truncating oversized chunk {chunk_idx+1}/{total}: "
                f"{text_length} chars -> {self.max_safe_chars} chars"
            )
            return True, text[:self.max_safe_chars]
    
    def report_skipped_chunks(self, skipped_chunks: List[Dict], total: int) -> None:
        """
        Logs a summary of chunks that were skipped due to size constraints.
        
        Args:
            skipped_chunks: List of dicts with 'node_id', 'length', 'estimated_tokens'
            total: Total number of chunks processed
        """
        if not skipped_chunks:
            return
        
        skipped_count = len(skipped_chunks)
        max_length = max(c['length'] for c in skipped_chunks)
        max_tokens = max(int(c['estimated_tokens']) for c in skipped_chunks)
        
        logging.warning(
            f"Skipped {skipped_count}/{total} oversized chunks. "
            f"Max size observed: {max_length} chars (~{max_tokens} tokens)"
        )
