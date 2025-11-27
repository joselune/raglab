from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List
import json


class BaseFlusher(ABC):
    """
    Abstract base class for experiment flushers.
    Handles writing experiment data to different formats.
    """

    def __init__(self, output_path: str):
        """
        Initialize the flusher.
        
        Args:
            output_path: Path to the output file
        """
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

    @abstractmethod
    def flush(self, context: Dict[str, Any], entries: List[Dict[str, Any]]):
        """
        Write the experiment context and entries to file.
        
        Args:
            context: Experiment configuration/metadata
            entries: List of recorded entries, each with timestamp, label, and content
        """
        pass


class TxtFlusher(BaseFlusher):
    """
    Flusher that writes experiments in human-readable text format.
    """

    def flush(self, context: Dict[str, Any], entries: List[Dict[str, Any]]):
        """
        Append experiment to text file in readable format.
        """
        if not entries:
            return  # Nothing to write

        with open(self.output_path, "a", encoding="utf-8") as f:
            # Write experiment header
            f.write("\n" + "=" * 80 + "\n")
            f.write(f"EXPERIMENT - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n")

            # Write context
            if context:
                f.write("\nConfiguration:\n")
                f.write("-" * 40 + "\n")
                for key, value in context.items():
                    f.write(f"  {key}: {value}\n")
                f.write("\n")

            # Write entries
            f.write("Results:\n")
            f.write("-" * 40 + "\n")
            for entry in entries:
                timestamp = entry["timestamp"]
                label = entry.get("label")
                content = entry["content"]

                # Format the entry header
                if label:
                    f.write(f"[{timestamp}] [{label.upper()}]\n")
                else:
                    f.write(f"[{timestamp}]\n")

                # Write content based on type
                if isinstance(content, dict):
                    for k, v in content.items():
                        f.write(f"  {k}: {v}\n")
                elif isinstance(content, (list, tuple)):
                    for item in content:
                        f.write(f"  - {item}\n")
                else:
                    f.write(f"  {content}\n")

                f.write("\n")

            f.write("\n")


class JsonFlusher(BaseFlusher):
    """
    Flusher that writes experiments to a single JSON file in array format.
    All experiments are stored in one file for easy migration to SQLite/Parquet.
    """

    def flush(self, context: Dict[str, Any], entries: List[Dict[str, Any]]):
        """
        Append experiment record to JSON array file with atomic write.
        
        The file contains an array of experiment records, where each record has:
        - experiment_id: Unique identifier for this experiment
        - context: Experiment configuration metadata
        - created_at: Timestamp when experiment was created
        - results: Array of evaluation results (one per question)
        """
        if not entries:
            return  # Nothing to write

        # Build experiment record
        # Note: Aggregate metrics (hit_rate, mrr, ndcg, precision) are already
        # included in the context, computed by eval.py before flushing
        experiment_record = {
            "experiment_id": context.get("experiment_id", "unknown"),
            "context": context,  # Contains experiment config + aggregate metrics
            "created_at": datetime.utcnow().isoformat() + "Z",
            "results": [entry["content"] for entry in entries],
        }

        # Read existing experiments array (or create empty array)
        experiments = []
        if self.output_path.exists():
            try:
                with open(self.output_path, 'r', encoding='utf-8') as f:
                    experiments = json.load(f)
                    if not isinstance(experiments, list):
                        experiments = []
            except (json.JSONDecodeError, IOError):
                # If file is corrupted or empty, start fresh
                experiments = []

        # Append new experiment
        experiments.append(experiment_record)

        # Write atomically using temp file + rename pattern
        temp_path = self.output_path.with_suffix('.tmp')
        with open(temp_path, 'w', encoding='utf-8') as f:
            json.dump(experiments, f, indent=2, ensure_ascii=False)

        # Atomic rename
        temp_path.replace(self.output_path)


class TokenFlusher(BaseFlusher):
    """
    Flusher for token usage data.
    
    Maintains a JSON structure with:
    - runs: Array of token usage records
    - summary: Aggregated statistics (by_stage, by_model, totals)
    
    Summary is recomputed on each flush to ensure consistency.
    """

    def flush(self, context: Dict[str, Any], entries: List[Dict[str, Any]]):
        """
        Append token usage entries and update summary.
        
        Args:
            context: Unused for token tracking (kept for interface compatibility)
            entries: List of token run records (as dicts)
        """
        if not entries:
            return

        # Load existing data or initialize
        data = {"runs": [], "summary": {}}
        if self.output_path.exists():
            try:
                with open(self.output_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    if not isinstance(data, dict):
                        data = {"runs": [], "summary": {}}
            except (json.JSONDecodeError, IOError):
                data = {"runs": [], "summary": {}}

        # Append new runs
        data["runs"].extend(entries)

        # Recompute summary
        data["summary"] = self._compute_summary(data["runs"])

        # Atomic write
        temp_path = self.output_path.with_suffix('.tmp')
        with open(temp_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        temp_path.replace(self.output_path)

    def _compute_summary(self, runs: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Compute aggregated summary from all runs.
        
        Returns:
            Dictionary with by_stage, by_model, total_tokens, total_cost, last_updated
        """
        by_stage: Dict[str, Dict[str, Any]] = {}
        by_model: Dict[str, Dict[str, Any]] = {}
        total_tokens = 0
        total_cost = 0.0

        for run in runs:
            stage = run.get("stage", "unknown")
            model = run.get("model", "unknown")
            
            # Calculate tokens based on stage
            if stage == "generation":
                tokens = run.get("prompt", 0) + run.get("completion", 0)
            else:
                tokens = run.get("corpus_tokens", 0) + run.get("query_tokens", 0)
            
            cost = run.get("cost", 0.0)
            total_tokens += tokens
            total_cost += cost

            # Aggregate by stage
            if stage not in by_stage:
                by_stage[stage] = {"tokens": 0, "cost": 0.0, "runs": 0}
            by_stage[stage]["tokens"] += tokens
            by_stage[stage]["cost"] += cost
            by_stage[stage]["runs"] += 1

            # Aggregate by model
            if model not in by_model:
                by_model[model] = {"tokens": 0, "cost": 0.0, "runs": 0}
            by_model[model]["tokens"] += tokens
            by_model[model]["cost"] += cost
            by_model[model]["runs"] += 1

        return {
            "by_stage": by_stage,
            "by_model": by_model,
            "total_tokens": total_tokens,
            "total_cost": round(total_cost, 6),
            "last_updated": datetime.utcnow().isoformat() + "Z"
        }
