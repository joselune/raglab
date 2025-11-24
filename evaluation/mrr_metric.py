"""
Mean Reciprocal Rank (MRR) metric implementation.

This module contains the MRRMetric class and its tests.
"""

from typing import List, Dict, Any, Optional

from base_classes.base_metric import BaseMetric


class MRRMetric(BaseMetric):
    """
    Mean Reciprocal Rank (MRR).
    
    Measures how high the correct document is ranked on average.
    Penalizes systems that bury relevant results lower in the list,
    focusing on the rank of the first correct hit.
    
    Formula:
        For each question: reciprocal_rank = 1/rank (if hit) or 0 (if no hit)
        MRR = mean(reciprocal_ranks)
    
    Returns:
        Float between 0.0 (no hits) and 1.0 (all hits at rank 1)
    
    Examples:
        >>> metric = MRRMetric()
        >>> # Golden at rank 2
        >>> metric.add("doc_a", [
        ...     {"rank": 1, "doc_id": "doc_x", "score": 0.9},
        ...     {"rank": 2, "doc_id": "doc_a", "score": 0.8}
        ... ])
        >>> # Golden at rank 1
        >>> metric.add("doc_b", [{"rank": 1, "doc_id": "doc_b", "score": 0.9}])
        >>> metric.compute()
        0.75  # (0.5 + 1.0) / 2
    """
    
    def __init__(self, k: Optional[int] = None) -> None:
        """
        Initialize MRR metric.
        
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
            return f"mrr_at_{self.k}"
        return "mrr"
    
    def add(self, golden_doc_id: str, retrieved: List[Dict[str, Any]]) -> None:
        """
        Find rank of first hit and compute reciprocal rank.
        
        Args:
            golden_doc_id: The correct document ID that should be retrieved
            retrieved: List of retrieved documents with rank, doc_id, score
        """
        # Apply k limit if specified
        results_to_check = retrieved[:self.k] if self.k else retrieved
        
        # Find first hit and compute reciprocal rank
        for item in results_to_check:
            if item["doc_id"] == golden_doc_id:
                reciprocal_rank = 1.0 / item["rank"]
                self._results.append(reciprocal_rank)
                return
        
        # No hit found
        self._results.append(0.0)
    
    def compute(self) -> float:
        """
        Compute mean reciprocal rank.
        
        Returns:
            MRR between 0.0 and 1.0, or 0.0 if no questions processed
        """
        if not self._results:
            return 0.0
        
        return sum(self._results) / len(self._results)


# ============================================================================
# Tests
# ============================================================================

def test_mrr_computation():
    """Test basic MRR computation with hits at different ranks."""
    metric = MRRMetric()
    
    # Golden at rank 2: 1/2 = 0.5
    metric.add("doc_a", [
        {"rank": 1, "doc_id": "doc_x", "score": 0.9},
        {"rank": 2, "doc_id": "doc_a", "score": 0.8}
    ])
    
    # Golden at rank 1: 1/1 = 1.0
    metric.add("doc_b", [{"rank": 1, "doc_id": "doc_b", "score": 0.9}])
    
    # No hit: 0.0
    metric.add("doc_c", [{"rank": 1, "doc_id": "doc_x", "score": 0.8}])
    
    # MRR = (0.5 + 1.0 + 0.0) / 3 = 0.5
    assert metric.compute() == 0.5


def test_mrr_all_rank_one():
    """Test MRR when all hits are at rank 1 (perfect score)."""
    metric = MRRMetric()
    
    metric.add("doc_a", [{"rank": 1, "doc_id": "doc_a", "score": 0.9}])
    metric.add("doc_b", [{"rank": 1, "doc_id": "doc_b", "score": 0.8}])
    metric.add("doc_c", [{"rank": 1, "doc_id": "doc_c", "score": 0.7}])
    
    # MRR = (1.0 + 1.0 + 1.0) / 3 = 1.0
    assert metric.compute() == 1.0


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])

