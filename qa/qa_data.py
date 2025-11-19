from dataclasses import dataclass
from typing import List, Dict, Optional
import json
import os

@dataclass
class QAPair:
    """
    Data class representing a single Question-Answer pair with positioning information.
    """
    doc_id: str
    chunk_id: str
    chunk_start: int
    chunk_end: int
    question: str
    answer: str
    answer_start_in_chunk: int
    answer_end_in_chunk: int
    answer_start_global: int
    answer_end_global: int
    
    def to_dict(self) -> Dict:
        """Converts the QAPair to a dictionary."""
        return {
            "doc_id": self.doc_id,
            "chunk_id": self.chunk_id,
            "chunk_start": self.chunk_start,
            "chunk_end": self.chunk_end,
            "question": self.question,
            "answer": self.answer,
            "answer_start_in_chunk": self.answer_start_in_chunk,
            "answer_end_in_chunk": self.answer_end_in_chunk,
            "answer_start_global": self.answer_start_global,
            "answer_end_global": self.answer_end_global
        }

class GoldenQACorpus:
    """
    Manages a collection of Golden QA pairs.
    """
    
    def __init__(self, qa_pairs: Optional[List[QAPair]] = None):
        self.qa_pairs = qa_pairs or []
        
    def add(self, qa_pair: QAPair) -> None:
        """Adds a QAPair to the corpus."""
        self.qa_pairs.append(qa_pair)
        
    def __len__(self) -> int:
        return len(self.qa_pairs)
        
    @classmethod
    def load(cls, file_path: str) -> 'GoldenQACorpus':
        """
        Loads a GoldenQACorpus from a JSONL file.
        
        Args:
            file_path: Path to the JSONL file.
            
        Returns:
            GoldenQACorpus: A new instance containing the loaded QA pairs.
        """
        qa_pairs = []
        if os.path.exists(file_path):
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    data = json.loads(line)
                    qa_pairs.append(QAPair(**data))
                    
        return cls(qa_pairs)
    
    def save(self, file_path: str) -> None:
        """
        Saves the corpus to a JSONL file.
        
        Args:
            file_path: Destination path for the JSONL file.
        """
        os.makedirs(os.path.dirname(os.path.abspath(file_path)), exist_ok=True)
        with open(file_path, 'w', encoding='utf-8') as f:
            for qa_pair in self.qa_pairs:
                f.write(json.dumps(qa_pair.to_dict()) + '\n')

