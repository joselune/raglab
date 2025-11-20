from typing import List

from llama_index.core.schema import BaseNode
from llama_index.embeddings.ollama import OllamaEmbedding

from base_classes.base_embedder import BaseEmbedder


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
        Updates the nodes in-place and returns them.
        """
        for node in nodes:
            # get_content with metadata_mode="embed" ensures we embed what we expect
            text_to_embed = node.get_content(metadata_mode="embed")
            # LlamaIndex OllamaEmbedding has get_text_embedding
            embedding = self._embed_model.get_text_embedding(text_to_embed)
            node.embedding = embedding
        return nodes

    def embed_query(self, query: str) -> List[float]:
        """
        Generates an embedding for a query string.
        """
        return self._embed_model.get_query_embedding(query)

    @property
    def dimensions(self) -> int:
        """
        Returns the dimension of the embeddings.
        """
        return self._dimensions

