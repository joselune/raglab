"""
Base metric class for evaluation metrics.

All evaluation metrics should inherit from BaseMetric and implement
the required abstract methods.
"""

from abc import ABC, abstractmethod
from typing import List, Dict, Any


class BaseMetric(ABC):
    """
    Stateful metric that accumulates results internally.
    
    Each metric processes questions one by one via add() and 
    computes final aggregate value via compute().
    
    Usage:
        metric = HitRateMetric()
        for question in questions:
            metric.add(golden_doc_id, retrieved_results)
        
        final_score = metric.compute()
    """
    
    def __init__(self) -> None:
        """Initialize metric with empty results list."""
        self._results: List[Any] = []
    
    @property
    @abstractmethod
    def metric_id(self) -> str:
        """
        Unique identifier for this metric (e.g., 'hit_rate', 'mrr').
        
        This ID is used as the key when storing metrics in the evaluation results.
        
        Returns:
            String identifier for the metric
        """
        pass
    
    @abstractmethod
    def add(self, golden_doc_id: str, retrieved: List[Dict[str, Any]]) -> None:
        """
        Process one question and accumulate result internally.
        
        Args:
            golden_doc_id: Expected/correct document ID
            retrieved: List of retrieved documents, each dict containing:
                - rank: int (1-indexed position)
                - doc_id: str (document identifier)
                - score: float (similarity/relevance score)
        """
        pass
    
    @abstractmethod
    def compute(self) -> float:
        """
        Compute final aggregate metric value from accumulated results.
        
        This method is called after all questions have been processed via add().
        
        Returns:
            Float metric value (typically returns 0.0 if no results accumulated)
        """
        pass
    
    def reset(self) -> None:
        """Clear accumulated results to start fresh."""
        self._results.clear()
    
    def __repr__(self) -> str:
        """String representation of the metric."""
        return f"{self.__class__.__name__}(metric_id='{self.metric_id}')"

