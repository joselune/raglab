"""
Normalized Discounted Cumulative Gain (NDCG@k) metric implementation.

This module contains the NDCGMetric class and its tests.
"""

import math
from typing import List, Dict, Any, Optional

from base_classes.base_metric import BaseMetric


class NDCGMetric(BaseMetric):
    """
    Normalized Discounted Cumulative Gain at k (NDCG@k).
    
    Measures how well the retriever ranks all relevant documents.
    Assesses the entire ranking quality, with higher-ranked relevant
    documents contributing more to the score.
    
    Formula:
        DCG = sum(relevance_i / log2(rank_i + 1)) for i in top-k
        IDCG = DCG if all relevant docs were at top positions
        NDCG = DCG / IDCG
    
    For binary relevance (our case):
        - relevance = 1 if doc is golden, 0 otherwise
        - IDCG = 1 / log2(2) = 1.0 (golden at rank 1)
    
    Returns:
        Float between 0.0 (golden not retrieved or at bottom) and 1.0 (golden at rank 1)
    
    Examples:
        >>> metric = NDCGMetric()
        >>> # Golden at rank 2
        >>> metric.add("doc_a", [
        ...     {"rank": 1, "doc_id": "doc_x", "score": 0.9},
        ...     {"rank": 2, "doc_id": "doc_a", "score": 0.8}
        ... ])
        >>> # DCG = 0 + 1/log2(3) = 0.631, IDCG = 1.0, NDCG = 0.631
    """
    
    def __init__(self, k: Optional[int] = None) -> None:
        """
        Initialize NDCG metric.
        
        Args:
            k: Top-k limit. If specified, only considers first k retrieved
               documents. If None, considers all retrieved documents.
        """
        super().__init__()
        self.k = k
    
    @property
    def metric_id(self) -> str:
        """Return metric identifier."""
        if self.k:
            return f"ndcg_at_{self.k}"
        return "ndcg"
    
    def add(self, golden_doc_id: str, retrieved: List[Dict[str, Any]]) -> None:
        """
        Compute NDCG score for this question.
        
        Args:
            golden_doc_id: The correct document ID that should be retrieved
            retrieved: List of retrieved documents with rank, doc_id, score
        """
        # Apply k limit if specified
        results_to_check = retrieved[:self.k] if self.k else retrieved
        
        if not results_to_check:
            self._results.append(0.0)
            return
        
        # Compute DCG (Discounted Cumulative Gain)
        dcg = 0.0
        for item in results_to_check:
            relevance = 1.0 if item["doc_id"] == golden_doc_id else 0.0
            rank = item["rank"]
            # DCG formula: relevance / log2(rank + 1)
            dcg += relevance / math.log2(rank + 1)
        
        # Compute IDCG (Ideal DCG) - best possible DCG if golden was at rank 1
        # For binary relevance with single golden doc: IDCG = 1 / log2(1 + 1) = 1.0
        idcg = 1.0 / math.log2(2)  # = 1.0
        
        # Compute NDCG
        if idcg > 0:
            ndcg = dcg / idcg
        else:
            ndcg = 0.0
        
        self._results.append(ndcg)
    
    def compute(self) -> float:
        """
        Compute mean NDCG across all questions.
        
        Returns:
            Mean NDCG between 0.0 and 1.0, or 0.0 if no questions processed
        """
        if not self._results:
            return 0.0
        
        return sum(self._results) / len(self._results)


# ============================================================================
# Tests
# ============================================================================

def test_ndcg_computation():
    """Test basic NDCG computation with golden at different positions."""
    metric = NDCGMetric()
    
    # Golden at rank 1: DCG = 1/log2(2) = 1.0, IDCG = 1.0, NDCG = 1.0
    metric.add("doc_a", [{"rank": 1, "doc_id": "doc_a", "score": 0.9}])
    
    # Golden at rank 2: DCG = 1/log2(3) ≈ 0.631, IDCG = 1.0, NDCG ≈ 0.631
    metric.add("doc_b", [
        {"rank": 1, "doc_id": "doc_x", "score": 0.9},
        {"rank": 2, "doc_id": "doc_b", "score": 0.8}
    ])
    
    # No hit: DCG = 0, NDCG = 0
    metric.add("doc_c", [{"rank": 1, "doc_id": "doc_x", "score": 0.8}])
    
    result = metric.compute()
    expected = (1.0 + 0.631 + 0.0) / 3  # ≈ 0.544
    assert abs(result - expected) < 0.01  # Allow small floating point error


def test_ndcg_perfect_ranking():
    """Test NDCG when all golden docs are at rank 1 (perfect score)."""
    metric = NDCGMetric()
    
    metric.add("doc_a", [{"rank": 1, "doc_id": "doc_a", "score": 0.9}])
    metric.add("doc_b", [{"rank": 1, "doc_id": "doc_b", "score": 0.8}])
    
    # All at rank 1, NDCG = 1.0 for each
    assert metric.compute() == 1.0


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])

