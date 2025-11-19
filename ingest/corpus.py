from typing import Dict, List, Optional, Tuple, Any

import pandas as pd

from ingest.ingest_data import Document


class Corpus:
    """
    A collection class for managing multiple Document objects.
    Provides utility methods for retrieval and data export.
    """

    def __init__(self, documents: Optional[List[Document]] = None) -> None:
        """
        Initializes the Corpus.

        Args:
            documents (Optional[List[Document]]): A list of initial Document objects.
        """
        # Dictionary for fast lookups by ID: {doc_id: Document_object}
        self._documents_by_id: Dict[str, Document] = {}

        if documents:
            for doc in documents:
                self._documents_by_id[doc.id] = doc

    @property
    def documents(self) -> List[Document]:
        """Returns all Document objects in the corpus."""
        return list(self._documents_by_id.values())

    def add_document(self, doc: Document):
        self._documents_by_id[doc.id] = doc

    # --- Retrieval Methods ---

    def get_corpus_by_id(self, doc_id: str) -> Optional[Document]:
        """
        Retrieves a single Document object using its unique ID.
        """
        return self._documents_by_id.get(doc_id)

    def get_corpus_by_document_name(self, file_name: str) -> List[Document]:
        """
        Retrieves a list of Document objects that match the given file_name.
        Note: Filenames are not guaranteed to be unique.
        """
        matching_docs: List[Document] = []
        for doc in self._documents_by_id.values():
            if doc.file_name == file_name:
                matching_docs.append(doc)
        return matching_docs

    def get_all_documents(self) -> List[Document]:
        """
        Returns a list containing all Document objects in the corpus.
        (Same as the documents property, provided for explicit method access.)
        """
        return self.documents

    def to_dict_list(self) -> List[Dict]:
        return [doc.to_dict() for doc in self.documents]

    def save(self, output_path: str, format: str = "jsonl") -> None:
        """
        Saves the ingested corpus to disk.

        Args:
            output_path: The file path (e.g., 'data/corpus.parquet')
            format: 'parquet' or 'jsonl'
        """
        data = self.to_dict_list()
        df = pd.DataFrame(data)

        if format == "jsonl":
            df.to_json(output_path, orient="records", lines=True)
        else:
            raise ValueError("Format must be 'parquet' or 'jsonl'")
    
    def get_text_slice(self, doc_id: str, start: int, end: int) -> Optional[str]:
        """
        Retrieves a slice of text from a specific document.

        Args:
            doc_id: The ID of the document.
            start: The starting character index (inclusive).
            end: The ending character index (exclusive).

        Returns:
            str: The text slice if found, else None.
        """
        doc = self.get_corpus_by_id(doc_id)
        if not doc:
            return None
            
        # Basic bounds checking
        if start < 0 or end > len(doc.text) or start > end:
            return None
            
        return doc.text[start:end]

    def resolve_chunk_indices(self, chunk_text: str, doc_id: str, start_char_idx: Optional[int] = None, end_char_idx: Optional[int] = None) -> Tuple[int, int]:
        """
        Resolves or validates the start and end indices of a chunk within its parent document.
        
        If start_char_idx/end_char_idx are provided (as LlamaIndex often does), this verifies 
        they match the text in the parent document.
        
        If they are NOT provided, it attempts to find the chunk_text within the parent document.
        
        Args:
            chunk_text: The text of the chunk.
            doc_id: The ID of the parent document.
            start_char_idx: Optional expected start index.
            end_char_idx: Optional expected end index.
            
        Returns:
            Tuple[int, int]: (start_index, end_index) in the parent document.
                             Returns (-1, -1) if not found or validation fails.
        """
        doc = self.get_corpus_by_id(doc_id)
        if not doc:
            print(f"Warning: Parent document {doc_id} not found.")
            return -1, -1

        parent_text = doc.text

        # 1. If indices provided, verify them
        if start_char_idx is not None and end_char_idx is not None:
            # Basic bounds check
            if start_char_idx < 0 or end_char_idx > len(parent_text):
                pass # Will fall through to search or fail
            else:
                # Check if text matches at these coordinates
                slice_text = parent_text[start_char_idx:end_char_idx]
                # LlamaIndex text might be slightly cleaned or different, but let's check equality
                if slice_text == chunk_text:
                    return start_char_idx, end_char_idx
        
        # 2. Fallback: Search for the text in the parent document
        # precise match
        found_start = parent_text.find(chunk_text)
        if found_start != -1:
            return found_start, found_start + len(chunk_text)
            
        return -1, -1

    def __len__(self) -> int:
        """Returns the total number of documents in the corpus."""
        return len(self._documents_by_id)
