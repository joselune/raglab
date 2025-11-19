from typing import List, Literal, Optional, Union

from llama_index.core import Document as LlamaDocument
from llama_index.core.node_parser import (
    SentenceSplitter,
    TokenTextSplitter,
    SentenceWindowNodeParser,
    SemanticSplitterNodeParser,
)
from llama_index.core.schema import BaseNode

from base_classes.base_chunker import BaseChunker
from ingest.ingest_data import Document
from ingest.ollama_embedder import OllamaEmbedder


class LlamaIndexChunker(BaseChunker):
    """
    A concrete implementation of BaseChunker using LlamaIndex.
    Supports 'sentence', 'token', 'window', and 'semantic' strategies.
    """

    def __init__(
        self,
        strategy: Literal["sentence", "token", "window", "semantic"] = "sentence",
        chunk_size: int = 1024,
        chunk_overlap: int = 20,
        window_size: int = 3,
        embedder: Optional[OllamaEmbedder] = None,
    ) -> None:
        """
        Initialize the LlamaIndex chunker.

        Args:
            strategy: One of "sentence", "token", "window", or "semantic".
            chunk_size: Size of chunks (tokens). Used for sentence and token strategies.
            chunk_overlap: Overlap between chunks. Used for sentence and token strategies.
            window_size: Number of sentences to include in the window (for 'window' strategy).
            embedder: An OllamaEmbedder instance (required for 'semantic' strategy).
        """
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.window_size = window_size
        self.embedder = embedder

        if strategy == "sentence":
            self.splitter = SentenceSplitter(
                chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
        elif strategy == "token":
            self.splitter = TokenTextSplitter(
                chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
        elif strategy == "window":
            self.splitter = SentenceWindowNodeParser(
                window_size=window_size,
                window_metadata_key="window",
                original_text_metadata_key="original_text",
            )
        elif strategy == "semantic":
            if not embedder:
                raise ValueError("Embedder is required for semantic splitting strategy.")
            # We need the raw LlamaIndex embedding model from our wrapper
            self.splitter = SemanticSplitterNodeParser(
                buffer_size=1,
                breakpoint_percentile_threshold=95,
                embed_model=embedder._embed_model,
            )
        else:
            raise ValueError(
                f"Unknown strategy: {strategy}. Use 'sentence', 'token', 'window', or 'semantic'."
            )

    def _to_llama_documents(self, documents: List[Document]) -> List[LlamaDocument]:
        """
        Convert internal Document objects to LlamaIndex Document objects.
        """
        llama_docs = []
        for doc in documents:
            llama_doc = LlamaDocument(
                text=doc.text,
                doc_id=doc.id,
                metadata={"file_name": doc.file_name, "full_path": doc.full_path},
            )
            llama_docs.append(llama_doc)
        return llama_docs

    def chunk(self, documents: List[Document]) -> List[BaseNode]:
        """
        Split documents into LlamaIndex nodes.
        """
        llama_docs = self._to_llama_documents(documents)
        nodes = self.splitter.get_nodes_from_documents(llama_docs)
        return nodes
