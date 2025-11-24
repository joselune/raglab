"""
Hit Rate (Recall@k) metric implementation.

This module contains the HitRateMetric class and its tests.
"""

from typing import List, Dict, Any, Optional

from base_classes.base_metric import BaseMetric


class HitRateMetric(BaseMetric):
    """
    Hit Rate at k (also known as Recall@k).
    
    Measures the fraction of questions where the golden document
    appears in the top-k retrieved results. This is a key metric
    for evaluating whether the retrieval system can find relevant
    documents within the top results.
    
    Formula: 
        hit_rate = (number of questions with hits) / (total questions)
        
    Where a "hit" means the golden document appears in the retrieved set.
    
    Returns:
        Float between 0.0 (no hits) and 1.0 (all hits)
    
    Examples:
        >>> metric = HitRateMetric()
        >>> metric.add("doc_abc", [{"rank": 1, "doc_id": "doc_abc", "score": 0.9}])
        >>> metric.add("doc_xyz", [{"rank": 1, "doc_id": "doc_def", "score": 0.8}])
        >>> metric.compute()
        0.5  # 1 out of 2 questions had a hit
        
        >>> metric = HitRateMetric(k=3)
        >>> # Only checks top 3 results
    """
    
    def __init__(self, k: Optional[int] = None) -> None:
        """
        Initialize Hit Rate metric.
        
        Args:
            k: Top-k limit. If specified, only checks the first k retrieved
               documents. If None, checks all retrieved documents.
        """
        super().__init__()
        self.k = k
    
    @property
    def metric_id(self) -> str:
        """Return metric identifier."""
        if self.k:
            return f"hit_rate_at_{self.k}"
        return "hit_rate"
    
    def add(self, golden_doc_id: str, retrieved: List[Dict[str, Any]]) -> None:
        """
        Check if golden doc appears in top-k results and record hit/miss.
        
        Args:
            golden_doc_id: The correct document ID that should be retrieved
            retrieved: List of retrieved documents with rank, doc_id, score
        """
        # Apply k limit if specified
        results_to_check = retrieved[:self.k] if self.k else retrieved
        
        # Check for hit: does golden doc appear in retrieved set?
        hit = any(r["doc_id"] == golden_doc_id for r in results_to_check)
        
        # Store boolean result
        self._results.append(hit)
    
    def compute(self) -> float:
        """
        Compute hit rate as fraction of questions with hits.
        
        Returns:
            Hit rate between 0.0 and 1.0, or 0.0 if no questions processed
        """
        if not self._results:
            return 0.0
        
        # Count number of True values (hits) and divide by total
        return sum(self._results) / len(self._results)


# ============================================================================
# Tests
# ============================================================================

def test_hit_rate_computation():
    """Test basic hit rate computation: 2 hits out of 4 questions = 0.5"""
    metric = HitRateMetric()
    
    metric.add("doc_a", [{"rank": 1, "doc_id": "doc_a", "score": 0.9}])  # Hit
    metric.add("doc_b", [{"rank": 1, "doc_id": "doc_x", "score": 0.8}])  # Miss
    metric.add("doc_c", [{"rank": 1, "doc_id": "doc_c", "score": 0.7}])  # Hit
    metric.add("doc_d", [{"rank": 1, "doc_id": "doc_y", "score": 0.6}])  # Miss
    
    assert metric.compute() == 0.5


def test_all_hits():
    """Test perfect hit rate: 1.0"""
    metric = HitRateMetric()
    
    metric.add("doc_a", [{"rank": 1, "doc_id": "doc_a", "score": 0.9}])
    metric.add("doc_b", [{"rank": 2, "doc_id": "doc_b", "score": 0.8}])
    
    assert metric.compute() == 1.0


def test_no_hits():
    """Test zero hit rate: 0.0"""
    metric = HitRateMetric()
    
    metric.add("doc_a", [{"rank": 1, "doc_id": "doc_x", "score": 0.9}])
    metric.add("doc_b", [{"rank": 1, "doc_id": "doc_y", "score": 0.8}])
    
    assert metric.compute() == 0.0


def test_k_parameter():
    """Test that k parameter limits search to top-k results."""
    metric = HitRateMetric(k=2)
    
    # Hit within top-2
    metric.add("doc_a", [
        {"rank": 1, "doc_id": "doc_x", "score": 0.9},
        {"rank": 2, "doc_id": "doc_a", "score": 0.8}
    ])
    
    # Hit beyond top-2 (should not count)
    metric.add("doc_b", [
        {"rank": 1, "doc_id": "doc_x", "score": 0.9},
        {"rank": 2, "doc_id": "doc_y", "score": 0.8},
        {"rank": 3, "doc_id": "doc_b", "score": 0.7}
    ])
    
    assert metric.compute() == 0.5


if __name__ == "__main__":
    import pytest
    pytest.main([__file__, "-v"])

