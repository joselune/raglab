"""
Token usage recorder.

Records token usage across pipeline stages and delegates to flusher for persistence.
Follows the same pattern as ExperimentRecorder.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional

from utils.flushers import BaseFlusher
from utils.pricing import PricingConfig
from utils.token_usage import TokenRun, TokenStage


class TokenRecorder:
    """
    Records token usage across pipeline stages.
    
    Follows the same pattern as ExperimentRecorder:
    - Buffer records until flush() is called
    - Delegate to flusher for file I/O
    - Provide extraction methods for other classes
    """
    
    def __init__(self, flusher: BaseFlusher, pricing: Optional[PricingConfig] = None):
        """
        Initialize the token recorder.
        
        Args:
            flusher: Flusher instance (typically TokenFlusher)
            pricing: Pricing configuration for cost calculation (optional)
        """
        self.flusher = flusher
        self.pricing = pricing or PricingConfig()
        self.buffer: List[TokenRun] = []
    
    # ─── Recording Methods ───
    
    def record_generation(
        self,
        id: str,
        provider: str,
        model: str,
        prompt: int,
        completion: int,
        **meta
    ) -> TokenRun:
        """
        Record a generation (LLM) token usage.
        
        Args:
            id: Unique identifier for this run
            provider: Provider name (e.g., "ollama", "openai")
            model: Model name (e.g., "gemma3:4b", "gpt-4o-mini")
            prompt: Number of prompt/input tokens
            completion: Number of completion/output tokens
            **meta: Additional metadata (e.g., chunks, qa_pairs)
            
        Returns:
            The created TokenRun instance
        """
        cost = self.pricing.get_cost(
            provider=provider,
            model=model,
            input_tokens=prompt,
            output_tokens=completion,
            is_embedding=False
        )
        
        run = TokenRun(
            id=id,
            stage=TokenStage.GENERATION,
            model=f"{provider}/{model}",
            prompt=prompt,
            completion=completion,
            cost=cost,
            meta=meta,
            created_at=datetime.utcnow().isoformat() + "Z"
        )
        
        self.buffer.append(run)
        return run
    
    def record_embedding(
        self,
        id: str,
        provider: str,
        model: str,
        corpus_tokens: int = 0,
        corpus_calls: int = 0,
        query_tokens: int = 0,
        query_calls: int = 0,
        **meta
    ) -> TokenRun:
        """
        Record an embedding token usage.
        
        Args:
            id: Unique identifier for this run (typically experiment_id)
            provider: Provider name (e.g., "ollama", "openai")
            model: Model name (e.g., "nomic-embed-text", "text-embedding-3-small")
            corpus_tokens: Estimated tokens for corpus embedding
            corpus_calls: Number of corpus embedding API calls
            query_tokens: Estimated tokens for query embedding
            query_calls: Number of query embedding API calls
            **meta: Additional metadata (e.g., experiment_id)
            
        Returns:
            The created TokenRun instance
        """
        total_tokens = corpus_tokens + query_tokens
        cost = self.pricing.get_cost(
            provider=provider,
            model=model,
            input_tokens=total_tokens,
            output_tokens=0,
            is_embedding=True
        )
        
        run = TokenRun(
            id=id,
            stage=TokenStage.EMBEDDING,
            model=f"{provider}/{model}",
            corpus_tokens=corpus_tokens,
            corpus_calls=corpus_calls,
            query_tokens=query_tokens,
            query_calls=query_calls,
            cost=cost,
            meta=meta,
            created_at=datetime.utcnow().isoformat() + "Z"
        )
        
        self.buffer.append(run)
        return run
    
    # ─── Flush ───
    
    def flush(self):
        """Write buffered records to file via flusher."""
        if not self.buffer:
            return
        
        # Convert TokenRun instances to dicts for flusher
        entries = [run.to_dict() for run in self.buffer]
        
        # TokenFlusher doesn't use context, pass empty dict
        self.flusher.flush({}, entries)
        
        # Clear buffer after successful flush
        self.buffer = []
    
    # ─── Extraction (for other classes) ───
    
    def get_last_run(self) -> Optional[TokenRun]:
        """Get the most recent buffered run."""
        return self.buffer[-1] if self.buffer else None
    
    def get_by_id(self, run_id: str) -> Optional[TokenRun]:
        """Get a specific run by ID from the buffer."""
        for run in self.buffer:
            if run.id == run_id:
                return run
        return None
    
    def get_summary_for_experiment(self, run_id: str) -> Dict[str, Any]:
        """
        Get minimal summary for adding to experiment context.
        
        Returns dict with:
        - token_usage_id: Reference to the full record in token_usage.json
        - embed_tokens: Total tokens used
        - embed_calls: Total API calls
        - embed_cost: Cost in USD
        
        Returns empty dict if run_id not found.
        """
        run = self.get_by_id(run_id)
        if not run:
            return {}
        
        return {
            "token_usage_id": run.id,
            "embed_tokens": run.total_tokens,
            "embed_calls": run.corpus_calls + run.query_calls,
            "embed_cost": run.cost
        }
