"""
Experiment registry for managing experiment state with JSON persistence.

This module provides a registry system that tracks the status of experiments
(PENDING, RUNNING, COMPLETED, FAILED) and persists state to JSON for crash recovery.
"""

import json
import logging
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel

from utils.pipeline_config_loader import PipelineConfigLoader


class ExperimentStatus(str, Enum):
    """Possible states for an experiment."""
    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"


class ExperimentEntry(BaseModel):
    """Single experiment entry in the registry."""
    id: str
    chunker_id: str
    embedder_provider: str
    embedder_model: str
    status: ExperimentStatus
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    error_message: Optional[str] = None
    attempt_count: int = 0


class RegistryData(BaseModel):
    """Root structure of the registry JSON file."""
    version: str = "1.0"
    created_at: str
    config_source: str
    experiments: List[ExperimentEntry]


class ExperimentRegistry:
    """
    Manages experiment state with JSON persistence.
    
    The registry tracks all experiments in a matrix (chunker × embedder combinations)
    and persists their status to a JSON file. This enables crash recovery and progress
    tracking across multiple runs.
    """
    
    def __init__(self, registry_path: str = "experiments_registry.json"):
        """
        Load existing registry from file.
        
        Args:
            registry_path: Path to the registry JSON file
            
        Raises:
            FileNotFoundError: If registry file doesn't exist
            ValueError: If registry file is invalid
        """
        self.registry_path = Path(registry_path)
        self._data: Optional[RegistryData] = None
        self._load()
    
    @classmethod
    def from_config(
        cls,
        config_path: str = "pipeline_config.yaml",
        registry_path: str = "experiments_registry.json"
    ) -> "ExperimentRegistry":
        """
        Generate a new registry from pipeline_config.yaml.
        
        Creates all chunker × embedder combinations and initializes them as PENDING.
        
        Args:
            config_path: Path to pipeline configuration file
            registry_path: Path where registry JSON will be saved
            
        Returns:
            ExperimentRegistry instance with generated experiments
            
        Raises:
            FileExistsError: If registry file already exists
        """
        registry_file = Path(registry_path)
        if registry_file.exists():
            raise FileExistsError(
                f"Registry file already exists at {registry_path}. "
                "Delete it first or use ExperimentRegistry(registry_path) to load it."
            )
        
        # Load pipeline config
        config = PipelineConfigLoader.load(config_path)
        
        # Generate all experiment combinations
        experiments = []
        for chunker_conf in config.evaluation.chunkers:
            for embedder_conf in config.evaluation.embedders:
                experiment_id = f"{chunker_conf.id}__{embedder_conf.model}"
                
                experiments.append(ExperimentEntry(
                    id=experiment_id,
                    chunker_id=chunker_conf.id,
                    embedder_provider=embedder_conf.provider,
                    embedder_model=embedder_conf.model,
                    status=ExperimentStatus.PENDING
                ))
        
        # Create registry data
        registry_data = RegistryData(
            created_at=datetime.utcnow().isoformat() + "Z",
            config_source=config_path,
            experiments=experiments
        )
        
        # Create instance and save
        instance = cls.__new__(cls)
        instance.registry_path = registry_file
        instance._data = registry_data
        instance._save()
        
        logging.info(f"Created new registry with {len(experiments)} experiments at {registry_path}")
        return instance
    
    def get_next_pending(self) -> Optional[ExperimentEntry]:
        """
        Get the next PENDING experiment to run.
        
        Returns:
            Next PENDING experiment, or None if all are done
        """
        for exp in self._data.experiments:
            if exp.status == ExperimentStatus.PENDING:
                return exp
        return None
    
    def mark_running(self, experiment_id: str) -> None:
        """
        Mark an experiment as RUNNING with current timestamp.
        
        Args:
            experiment_id: ID of the experiment
            
        Raises:
            ValueError: If experiment not found or not in PENDING state
        """
        exp = self._find_experiment(experiment_id)
        
        if exp.status != ExperimentStatus.PENDING:
            raise ValueError(
                f"Cannot mark experiment {experiment_id} as RUNNING: "
                f"current status is {exp.status}, expected PENDING"
            )
        
        exp.status = ExperimentStatus.RUNNING
        exp.started_at = datetime.utcnow().isoformat() + "Z"
        exp.attempt_count += 1
        
        self._save()
        logging.info(f"Marked experiment {experiment_id} as RUNNING (attempt {exp.attempt_count})")
    
    def mark_completed(self, experiment_id: str) -> None:
        """
        Mark an experiment as COMPLETED with current timestamp.
        
        Args:
            experiment_id: ID of the experiment
            
        Raises:
            ValueError: If experiment not found or not in RUNNING state
        """
        exp = self._find_experiment(experiment_id)
        
        if exp.status != ExperimentStatus.RUNNING:
            raise ValueError(
                f"Cannot mark experiment {experiment_id} as COMPLETED: "
                f"current status is {exp.status}, expected RUNNING"
            )
        
        exp.status = ExperimentStatus.COMPLETED
        exp.completed_at = datetime.utcnow().isoformat() + "Z"
        
        self._save()
        logging.info(f"Marked experiment {experiment_id} as COMPLETED")
    
    def mark_failed(self, experiment_id: str, error: str) -> None:
        """
        Mark an experiment as FAILED with error message.
        
        Args:
            experiment_id: ID of the experiment
            error: Error message describing the failure
            
        Raises:
            ValueError: If experiment not found or not in RUNNING state
        """
        exp = self._find_experiment(experiment_id)
        
        if exp.status != ExperimentStatus.RUNNING:
            raise ValueError(
                f"Cannot mark experiment {experiment_id} as FAILED: "
                f"current status is {exp.status}, expected RUNNING"
            )
        
        exp.status = ExperimentStatus.FAILED
        exp.completed_at = datetime.utcnow().isoformat() + "Z"
        exp.error_message = error
        
        self._save()
        logging.error(f"Marked experiment {experiment_id} as FAILED: {error}")
    
    def get_status_summary(self) -> Dict[str, int]:
        """
        Get counts of experiments by status.
        
        Returns:
            Dictionary mapping status names to counts
            Example: {"PENDING": 2, "RUNNING": 0, "COMPLETED": 5, "FAILED": 1}
        """
        summary = {status.value: 0 for status in ExperimentStatus}
        
        for exp in self._data.experiments:
            summary[exp.status.value] += 1
        
        return summary
    
    def reset_running_to_pending(self) -> int:
        """
        Reset any RUNNING experiments back to PENDING.
        
        This is used for crash recovery - if experiments were marked RUNNING
        but the process died, we reset them so they can be retried.
        
        Returns:
            Number of experiments that were reset
        """
        reset_count = 0
        
        for exp in self._data.experiments:
            if exp.status == ExperimentStatus.RUNNING:
                exp.status = ExperimentStatus.PENDING
                exp.started_at = None
                reset_count += 1
        
        if reset_count > 0:
            self._save()
            logging.warning(f"Reset {reset_count} RUNNING experiments to PENDING (crash recovery)")
        
        return reset_count
    
    def _find_experiment(self, experiment_id: str) -> ExperimentEntry:
        """
        Find an experiment by ID.
        
        Args:
            experiment_id: ID of the experiment
            
        Returns:
            ExperimentEntry object
            
        Raises:
            ValueError: If experiment not found
        """
        for exp in self._data.experiments:
            if exp.id == experiment_id:
                return exp
        
        raise ValueError(f"Experiment {experiment_id} not found in registry")
    
    def _save(self) -> None:
        """
        Save registry to JSON file with atomic write.
        
        Uses a temporary file + rename pattern to ensure atomic writes.
        """
        # Write to temporary file first
        temp_path = self.registry_path.with_suffix('.tmp')
        
        with temp_path.open('w', encoding='utf-8') as f:
            json.dump(
                self._data.model_dump(mode='python'),
                f,
                indent=2,
                ensure_ascii=False
            )
        
        # Atomic rename
        temp_path.replace(self.registry_path)
    
    def _load(self) -> None:
        """
        Load registry from JSON file.
        
        Raises:
            FileNotFoundError: If registry file doesn't exist
            ValueError: If registry file is invalid JSON or schema
        """
        if not self.registry_path.exists():
            raise FileNotFoundError(
                f"Registry file not found at {self.registry_path}. "
                "Use ExperimentRegistry.from_config() to create a new one."
            )
        
        try:
            with self.registry_path.open('r', encoding='utf-8') as f:
                data = json.load(f)
            
            self._data = RegistryData.model_validate(data)
            logging.info(f"Loaded registry from {self.registry_path} with {len(self._data.experiments)} experiments")
            
        except json.JSONDecodeError as e:
            raise ValueError(f"Invalid JSON in registry file: {e}") from e
        except Exception as e:
            raise ValueError(f"Failed to load registry: {e}") from e

