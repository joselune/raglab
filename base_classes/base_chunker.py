from abc import ABC, abstractmethod
from typing import Any, List

from ingest.ingest_data import Document


class BaseChunker(ABC):
    """
    Abstract base class acting as a Protocol for all chunkers.
    """

    @abstractmethod
    def chunk(self, documents: List[Document]) -> List[Any]:
        """
        Splits a list of documents into chunks.

        Args:
            documents: List of internal Document objects.

        Returns:
            List[Any]: List of chunk objects (e.g., LlamaIndex BaseNodes or custom Chunks).
        """
        pass
