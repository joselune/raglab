import uuid
from pathlib import Path
from typing import List, Optional, Union

from typing_extensions import Dict
from unstructured.cleaners.core import (
    clean_bullets,
    clean_dashes,
    clean_extra_whitespace,
    clean_non_ascii_chars,
    clean_ordered_bullets,
    group_broken_paragraphs,
    remove_punctuation,
)
from unstructured.partition.auto import partition


class Document:
    """
    Represents a single document ingested into the RAG pipeline.
    Stores the file_name, raw text content, and a unique document ID.
    """

    def __init__(
        self,
        file_name: str,
        text: str,
        path: Optional[str] = None,
        doc_id: Optional[str] = None,
    ) -> None:
        """
        Initializes the Document object.

        Args:
            file_name (str): The name of the original source file.
            text (str): The cleaned, raw text content of the document.
            doc_id (Optional[str]): An optional pre-generated ID.
                                     If None, a new UUID is generated.
        """
        self.full_path = path
        self.file_name: str = file_name
        self.text: str = text

        if doc_id:
            self.id = doc_id
        else:
            self.id = str(uuid.uuid4())

    @classmethod
    def from_dict(cls, data: Dict) -> "Document":
        return cls(
            file_name=data["file_name"],
            text=data["text"],
            path=data["full_path"],
            doc_id=data["id"],
        )

    def to_dict(self) -> dict:
        """Helper to convert all documents to a list of dictionaries."""
        return {
            "id": self.id,
            "full_path": self.full_path,
            "file_name": self.file_name,
            "text": self.text,
        }


class IngestData:
    def __init__(self, directory: Union[str, Path]) -> None:
        """
        Initializes the Ingestor by validating the provided directory path.
        """
        self.path = Path(directory)
        self.documents: List[Document]

        if not self.path.exists():
            raise FileNotFoundError(f"Path does not exist: {self.path}")

        if self.path.is_dir():
            self.documents = self._load_directory_files(self.path)

        elif self.path.is_file():
            doc = self._partition(self.path)
            if doc:
                self.documents = [doc]
        else:
            raise ValueError(f"Path is neither a directory nor a file: {self.path}")

    def _load_directory_files(self, dir: Path) -> List[Document]:
        documents: List[Document] = []
        for file_path in dir.iterdir():
            if file_path.is_file():
                doc = self._partition(file_path)
                if doc:
                    documents.append(doc)
        return documents

    def _clean_element_text(self, text: str) -> str:
        """
        Applies a cleaning pipeline to a raw text string.
        Returns an empty string if the text is invalid or removed during cleaning.
        """
        cleaning_pipeline = [
            clean_extra_whitespace,
            clean_non_ascii_chars,
            group_broken_paragraphs,
            clean_ordered_bullets,
            clean_dashes,
            clean_bullets,
            remove_punctuation,
            clean_extra_whitespace,  # Final pass
        ]
        for cleaner in cleaning_pipeline:
            if not text:
                return ""
            text = cleaner(text)

        return text

    def _partition(self, file_path: Path) -> Optional[Document]:
        try:
            results = partition(filename=str(file_path), languages=["en"])
        except Exception as e:
            print(f"Warning: Could not partition {file_path.name}. Error: {e}")
            return None

        raw_text = []
        for element in results:
            text = self._clean_element_text(element.text)
            if text:
                raw_text.append(text)

        full_text = "\n\n".join(raw_text)

        if not full_text:
            return None

        return Document(file_name=file_path.name, text=full_text, path=str(file_path))
