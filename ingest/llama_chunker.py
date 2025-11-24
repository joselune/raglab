from typing import List, Literal

from llama_index.core import Document as LlamaDocument
from llama_index.core.node_parser import (
    SentenceSplitter,
    TokenTextSplitter,
    SentenceWindowNodeParser,
)
from llama_index.core.schema import BaseNode

from base_classes.base_chunker import BaseChunker
from ingest.ingest_data import Document


class LlamaIndexChunker(BaseChunker):
    """
    A concrete implementation of BaseChunker using LlamaIndex.
    Supports 'sentence', 'token', and 'window' strategies.
    """

    def __init__(
        self,
        strategy: Literal["sentence", "token", "window"] = "sentence",
        chunk_size: int = 1024,
        chunk_overlap: int = 20,
        window_size: int = 3,
    ) -> None:
        """
        Initialize the LlamaIndex chunker.

        Args:
            strategy: One of "sentence", "token", or "window".
            chunk_size: Size of chunks (characters). Used for all strategies.
                       For 'window' strategy, controls the base chunk size before windowing.
            chunk_overlap: Overlap between chunks. Used for sentence and token strategies.
            window_size: Number of chunks to include in the window context (for 'window' strategy).
        """
        self.strategy = strategy
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.window_size = window_size

        if strategy == "sentence":
            self.splitter = SentenceSplitter(
                chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
        elif strategy == "token":
            self.splitter = TokenTextSplitter(
                chunk_size=chunk_size, chunk_overlap=chunk_overlap
            )
        elif strategy == "window":
            # Configure base sentence splitter with size limits to prevent huge chunks
            # The window parser composes on top of this base splitter
            sentence_splitter = SentenceSplitter(
                chunk_size=chunk_size,
                chunk_overlap=0  # No overlap for window base chunks
            )
            
            self.splitter = SentenceWindowNodeParser(
                window_size=window_size,
                window_metadata_key="window",
                original_text_metadata_key="original_text",
                sentence_splitter=sentence_splitter.split_text
            )
        else:
            raise ValueError(
                f"Unknown strategy: {strategy}. Use 'sentence', 'token', or 'window'."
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
                metadata={"file_name": doc.file_name, "full_path": doc.full_path, "doc_id": doc.id},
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
