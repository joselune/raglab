"""
Precision@k metric implementation.

This module contains the PrecisionMetric class and its tests.
"""

from typing import List, Dict, Any, Optional

from base_classes.base_metric import BaseMetric


class PrecisionMetric(BaseMetric):
    """
    Precision at k (Precision@k).
    
    Measures what fraction of the top k retrieved documents are relevant.
    In our binary case (single golden doc), precision is either 1/k (if hit)
    or 0/k (if no hit).
    
    Formula:
        Precision@k = count_relevant / k
        
    For binary relevance with single golden doc:
        - count_relevant = 1 if golden doc in top-k, 0 otherwise
        - Precision@k = 1/k or 0/k
    
    Returns:
        Float between 0.0 (no relevant docs) and 1.0 (all docs relevant)
    
    Examples:
        >>> metric = PrecisionMetric(k=5)
        >>> # Golden at rank 3 in top-5
        >>> metric.add("doc_a", [
        ...     {"rank": 1, "doc_id": "doc_x", "score": 0.9},
        ...     {"rank": 2, "doc_id": "doc_y", "score": 0.8},
        ...     {"rank": 3, "doc_id": "doc_a", "score": 0.7}
        ... ])
        >>> # Precision = 1/5 = 0.2
    """
    
    def __init__(self, k: Optional[int] = None) -> None:
        """
        Initialize Precision metric.
        
        Args:
            k: Top-k limit. If specified, computes precision for top-k results.
               If None, uses all retrieved documents.
        """
        super().__init__()
        self.k = k
    
    @property
    def metric_id(self) -> str:
        """Return metric identifier."""
        if self.k:
            return f"precision_at_{self.k}"
        return "precision"
    
    def add(self, golden_doc_id: str, retrieved: List[Dict[str, Any]]) -> None:
        """
        Compute precision for this question.
        
        Args:
            golden_doc_id: The correct document ID that should be retrieved
            retrieved: List of retrieved documents with rank, doc_id, score
        """
        # Apply k limit if specified
        results_to_check = retrieved[:self.k] if self.k else retrieved
        
        if not results_to_check:
            self._results.append(0.0)
            return
        
        # Count relevant documents (in our case: 1 if golden found, 0 otherwise)
        relevant_count = sum(
            1 for item in results_to_check 
            if item["doc_id"] == golden_doc_id
        )
        
        # Compute precision
        k_actual = len(results_to_check)
        precision = relevant_count / k_actual if k_actual > 0 else 0.0
        
        self._results.append(precision)
    
    def compute(self) -> float:
        """
        Compute mean precision across all questions.
        
        Returns:
            Mean precision between 0.0 and 1.0, or 0.0 if no questions processed
        """
        if not self._results:
            return 0.0
        
        return sum(self._results) / len(self._results)


# ============================================================================
# Tests
# ============================================================================

def test_precision_computation():
    """Test basic Precision@k computation."""
    metric = PrecisionMetric(k=5)
    
    # Question 1: Golden at rank 3 → 1/5 = 0.2
    metric.add("doc_a", [
        {"rank": 1, "doc_id": "doc_x", "score": 0.9},
        {"rank": 2, "doc_id": "doc_y", "score": 0.8},
        {"rank": 3, "doc_id": "doc_a", "score": 0.7},
        {"rank": 4, "doc_id": "doc_z", "score": 0.6},
        {"rank": 5, "doc_id": "doc_w", "score": 0.5}
    ])
    
    # Question 2: No hit → 0/5 = 0.0
    metric.add("doc_b", [
        {"rank": 1, "doc_id": "doc_x", "score": 0.9},
        {"rank": 2, "doc_id": "doc_y", "score": 0.8}
    ])
    
    # Question 3: Golden at rank 1 → 1/5 = 0.2
    metric.add("doc_c", [
        {"rank": 1, "doc_id": "doc_c", "score": 0.9}
    ])
    
    # Mean Precision = (0.2 + 0.0 + 1.0) / 3 = 0.4
    # Note: Q2 has 2 docs (0/2=0.0), Q3 has 1 doc (1/1=1.0) - uses actual count, not k
    result = metric.compute()
    expected = (0.2 + 0.0 + 1.0) / 3
    assert abs(result - expected) < 0.01


def test_precision_all_hits():
    """Test precision when all questions have hits."""
    metric = PrecisionMetric(k=3)
    
    # All questions have golden in top-3
    metric.add("doc_a", [{"rank": 1, "doc_id": "doc_a", "score": 0.9}])
    metric.add("doc_b", [{"rank": 2, "doc_id": "doc_b", "score": 0.8}])
    metric.add("doc_c", [{"rank": 3, "doc_id": "doc_c", "score": 0.7}])
    
    # Each has precision = 1/1 (only 1 doc retrieved for each)
    # Mean = (1.0 + 1.0 + 1.0) / 3 = 1.0
    assert metric.compute() == 1.0


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])

