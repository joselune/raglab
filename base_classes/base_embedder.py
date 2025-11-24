import logging
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple

from llama_index.core.schema import BaseNode


class BaseEmbedder(ABC):
    """
    Abstract base class for all embedders.
    
    Includes safeguards to prevent crashes from oversized chunks.
    All embedders must implement the abstract methods and should
    use the provided safeguard methods.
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
    
    @abstractmethod
    def embed_documents(self, nodes: List[BaseNode]) -> List[BaseNode]:
        """
        Generates embeddings for a list of nodes and assigns them to the nodes.
        Returns the updated list of nodes.
        
        Implementations should use validate_chunk_size() before embedding.
        """
        pass

    @abstractmethod
    def embed_query(self, query: str) -> List[float]:
        """
        Generates an embedding for a query string.
        """
        pass

    @property
    @abstractmethod
    def dimensions(self) -> int:
        """
        Returns the dimension of the embeddings.
        """
        pass
    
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
