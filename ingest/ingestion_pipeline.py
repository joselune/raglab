import json
from pathlib import Path
from typing import Union

from ingest.corpus import Corpus
from ingest.ingest_data import Document, IngestData


class IngestionPipeline:
    """
    Orchestrates the loading, cleaning, and creation of the Corpus.
    """

    @classmethod
    def run(cls, source: Union[str, Path]) -> Corpus:
        """
        Main Entry Point: Takes a file or folder path and returns a fully populated Corpus.
        """
        data = IngestData(source)
        return Corpus(documents=data.documents)

    @classmethod
    def load(cls, corpus_path: Union[str, Path]) -> Corpus:
        """
        Factory method: Creates a Corpus instance by loading a JSONL file.
        """
        corpus = Corpus()
        path_obj = Path(corpus_path)
        if not path_obj.exists():
            raise FileNotFoundError(f"Corpus file not found at: {path_obj}")

        with open(corpus_path, "r", encoding="utf-8") as f:
            for i, line in enumerate(f):
                if not line.strip():
                    continue
                try:
                    data = json.loads(line)
                    doc = Document.from_dict(data)
                    corpus.add_document(doc)
                except json.JSONDecodeError:
                    print(f"Warning: Skipped invalid JSON at line {i + 1}")
                except KeyError as e:
                    print(f"Warning: Skipped line {i + 1} due to missing key: {e}")
        return corpus
