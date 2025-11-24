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
