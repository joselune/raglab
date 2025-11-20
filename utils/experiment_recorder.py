from datetime import datetime
from typing import Any, Dict, Optional

from utils.flushers import BaseFlusher


class ExperimentRecorder:
    """
    Records experiment runs and their results to a single file.
    Allows setting context per experiment and flushing results independently.
    """

    def __init__(self, flusher: BaseFlusher):
        """
        Initialize the recorder.
        
        Args:
            flusher: Flusher instance that handles writing to file
        """
        self.flusher = flusher
        self.current_context: Dict[str, Any] = {}
        self.buffer: list = []
        
    def set_context(self, **kwargs):
        """
        Set the context for the current experiment.
        
        Args:
            **kwargs: Key-value pairs describing the experiment configuration
                     (e.g., chunker="sentence", chunk_size=128, embedder="nomic")
        """
        self.current_context = kwargs
        self.buffer = []  # Clear buffer for new experiment
        
    def record(self, content: Any, label: Optional[str] = None):
        """
        Record an entry for the current experiment.
        Entries are buffered until flush() is called.
        
        Args:
            content: The data to record (dict, string, number, list, etc.)
            label: Optional label/category for this entry (e.g., "metrics", "result", "error")
        """
        entry = {
            "timestamp": datetime.now().isoformat(),
            "label": label,
            "content": content
        }
        self.buffer.append(entry)
        
    def flush(self):
        """
        Write the current experiment context and all buffered entries to file.
        Delegates actual writing to the flusher.
        """
        if not self.buffer:
            return  # Nothing to flush
        
        self.flusher.flush(self.current_context, self.buffer)
        
        # Clear buffer after successful flush
        self.buffer = []
        
    def clear_context(self):
        """Clear the current experiment context and buffer."""
        self.current_context = {}
        self.buffer = []

