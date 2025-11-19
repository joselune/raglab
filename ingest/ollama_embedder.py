from typing import List

from llama_index.core.schema import BaseNode
from llama_index.embeddings.ollama import OllamaEmbedding

from base_classes.base_embedder import BaseEmbedder


class OllamaEmbedder(BaseEmbedder):
    """
    Concrete implementation of BaseEmbedder using Ollama.
    """

    def __init__(
        self, model_name: str = "nomic-embed-text", base_url: str = "http://localhost:11434"
    ) -> None:
        """
        Initialize the Ollama embedder.

        Args:
            model_name: The name of the model to use (default: "nomic-embed-text").
            base_url: The URL of the Ollama server.
        """
        self.model_name = model_name
        self.base_url = base_url
        self._embed_model = OllamaEmbedding(
            model_name=model_name,
            base_url=base_url,
        )

    def get_embeddings(self, nodes: List[BaseNode]) -> List[BaseNode]:
        """
        Generates embeddings for a list of nodes using Ollama.
        Updates the nodes in-place and returns them.
        """
        for node in nodes:
            # LlamaIndex nodes usually have get_content() or just use node.text / node.get_content(metadata_mode="embed")
            text_to_embed = node.get_content(metadata_mode="embed")
            embedding = self._embed_model.get_text_embedding(text_to_embed)
            node.embedding = embedding
        
        return nodes

