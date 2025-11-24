import logging
import time
from typing import List

from llama_index.core.schema import BaseNode
from llama_index.embeddings.ollama import OllamaEmbedding

from base_classes.base_embedder import BaseEmbedder


# Global flag for verbose logging (set by runner)
_VERBOSE_LOGGING = False

# Adaptive per-item delays based on chunk size
LARGE_CHUNK_THRESHOLD = 1000  # Character length threshold (~400+ tokens)
LARGE_CHUNK_DELAY = 0.3  # Delay between large chunk embeddings (seconds)
NORMAL_CHUNK_DELAY = 0.1  # Delay between normal chunk embeddings (seconds)

# Retry configuration
MAX_RETRY_ATTEMPTS = 3  # Maximum number of retry attempts on failure
RETRY_BACKOFF_FACTOR = 2.0  # Exponential backoff multiplier
INITIAL_RETRY_WAIT = 2.0  # Initial wait time before first retry (seconds)


def set_verbose_logging(enabled: bool):
    """Set whether to enable verbose logging for embedding operations."""
    global _VERBOSE_LOGGING
    _VERBOSE_LOGGING = enabled


class OllamaEmbedder(BaseEmbedder):
    """
    Concrete implementation of BaseEmbedder using Ollama.
    """

    def __init__(
        self,
        model_name: str = "nomic-embed-text",
        base_url: str = "http://localhost:11434",
    ) -> None:
        """
        Initialize the Ollama embedder.
        
        Args:
            model_name: The name of the model to use.
            base_url: The URL of the Ollama server.
        """
        self.model_name = model_name
        self.base_url = base_url
        self._embed_model = OllamaEmbedding(
            model_name=model_name,
            base_url=base_url,
        )
        self._dimensions = self._get_dimension()

    def _get_dimension(self) -> int:
        """
        Dynamically checks the model's vector size by embedding a dummy token.
        This is safer than hardcoding because models change.
        """
        dummy_vector = self.embed_query("test")
        return len(dummy_vector)

    def embed_documents(self, nodes: List[BaseNode]) -> List[BaseNode]:
        """
        Generates embeddings for a list of nodes using Ollama.
        
        Uses adaptive delays between embeddings based on chunk size to prevent
        server overload. Updates the nodes in-place and returns them.
        
        Args:
            nodes: List of nodes to embed
            
        Returns:
            The same list of nodes with embeddings added
        """
        total = len(nodes)
        
        if _VERBOSE_LOGGING:
            logging.info(f"Embedding {total} documents with adaptive throttling")
        
        for idx, node in enumerate(nodes):
            # get_content with metadata_mode="embed" ensures we embed what we expect
            text_to_embed = node.get_content(metadata_mode="embed")
            
            # Use retry wrapper for embedding
            embedding = self._embed_with_retry(text_to_embed)
            node.embedding = embedding
            
            # Adaptive delay based on text length to prevent server overload
            # Larger texts require more processing and longer recovery time
            if idx < total - 1:  # Don't sleep after last item
                text_length = len(text_to_embed)
                if text_length > LARGE_CHUNK_THRESHOLD:
                    time.sleep(LARGE_CHUNK_DELAY)
                else:
                    time.sleep(NORMAL_CHUNK_DELAY)
        
        if _VERBOSE_LOGGING:
            logging.info(f"Completed embedding {total} documents")
        return nodes

    def embed_query(self, query: str) -> List[float]:
        """
        Generates an embedding for a query string with retry logic.
        """
        return self._embed_with_retry(query, is_query=True)
    
    def _embed_with_retry(
        self,
        text: str,
        is_query: bool = False,
        max_retries: int = MAX_RETRY_ATTEMPTS,
        backoff_factor: float = RETRY_BACKOFF_FACTOR
    ) -> List[float]:
        """
        Embed text with exponential backoff retry on failure.
        
        Args:
            text: Text to embed
            is_query: If True, use query embedding; otherwise use text embedding
            max_retries: Maximum number of retry attempts
            backoff_factor: Multiplier for wait time between retries
            
        Returns:
            Embedding vector as list of floats
            
        Raises:
            Exception: If all retries are exhausted
        """
        wait_time = INITIAL_RETRY_WAIT
        
        for attempt in range(max_retries):
            try:
                if is_query:
                    return self._embed_model.get_query_embedding(text)
                else:
                    return self._embed_model.get_text_embedding(text)
                    
            except Exception as e:
                if attempt == max_retries - 1:
                    # Last attempt, re-raise the exception
                    logging.error(f"Embedding failed after {max_retries} attempts: {e}")
                    raise
                
                logging.warning(
                    f"Embedding failed (attempt {attempt + 1}/{max_retries}): {e}. "
                    f"Retrying in {wait_time:.1f}s..."
                )
                time.sleep(wait_time)
                wait_time *= backoff_factor
        
        # This should never be reached due to the raise in the loop
        raise RuntimeError("Retry logic error")

    @property
    def dimensions(self) -> int:
        """
        Returns the dimension of the embeddings.
        """
        return self._dimensions

