from abc import ABC, abstractmethod
from typing import List, Any, Tuple

from llama_index.core.schema import BaseNode

class BaseVectorDB(ABC):
    """
    Abstract base class for Vector Databases.
    """

    @abstractmethod
    def add(self, nodes: List[BaseNode]) -> None:
        """
        Stores chunks (nodes) with their embeddings and metadata in the vector database.

        Args:
            nodes: List of BaseNode objects, each containing text, metadata, and embedding.
        """
        pass

    @abstractmethod
    def retrieve(self, query_embedding: List[float], limit: int = 5) -> List[Tuple[BaseNode, float]]:
        """
        Retrieves the most similar chunks for a given query embedding.

        Args:
            query_embedding: The embedding vector of the query.
            limit: The maximum number of results to return.

        Returns:
            List[Tuple[BaseNode, float]]: A list of (node, score) tuples.
        """
        pass

