from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List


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

