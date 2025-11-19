from abc import ABC, abstractmethod
from typing import List

from llama_index.core.schema import BaseNode


class BaseEmbedder(ABC):
    """
    Abstract base class for all embedders.
    """

    @abstractmethod
    def get_embeddings(self, nodes: List[BaseNode]) -> List[BaseNode]:
        """
        Generates embeddings for a list of nodes and assigns them to the nodes.
        Returns the updated list of nodes.
        """
        pass

