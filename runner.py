#!/usr/bin/env python3
"""
Experiment runner with process isolation for stress reduction.

This orchestrator runs experiments in isolated processes to prevent Ollama
server crashes from sustained load. Each process gets fresh memory and
connections, with automatic cleanup between runs.

Usage:
    python runner.py
"""

import logging
import multiprocessing
import sys
import time
from pathlib import Path

from utils.experiment_registry import ExperimentRegistry
from utils.pipeline_config_loader import PipelineConfigLoader
from utils.pricing import PricingConfig


# Configuration
DEFAULT_CONFIG_PATH = "pipeline_config.yaml"
COOLDOWN_SECONDS = 5  # Seconds to wait between experiments for Ollama recovery


def run_worker(experiment_id: str, chunker_id: str, embedder_model: str, config_path: str, output_dir: Path) -> None:
    """
    Worker function that runs in an isolated process.
    
    This function is the process entry point. It imports eval here
    to ensure fresh imports in each process with clean memory state.
    
    Args:
        experiment_id: ID of the experiment (for logging)
        chunker_id: Chunker ID from config
        embedder_model: Embedder model name from config
        config_path: Path to pipeline config file
        output_dir: Directory where logs should be saved
    """
    # Configure logging for this worker process - write to both file and console
    log_file = output_dir / f"worker_{experiment_id}.log"
    logging.basicConfig(
        level=logging.INFO,
        format=f'[{experiment_id}] %(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ],
        force=True
    )
    
    # Reduce noise from HTTP request logging
    logging.getLogger("httpx").setLevel(logging.WARNING)
    logging.getLogger("httpcore").setLevel(logging.WARNING)
    logging.getLogger("llama_index").setLevel(logging.WARNING)
    
    logging.info(f"Starting experiment in isolated process (PID: {multiprocessing.current_process().pid})")
    logging.info(f"Worker log file: {log_file}")
    
    try:
        # Import eval module here to ensure fresh imports
        from eval import run_single_experiment
        
        # Run the experiment (token recorder is created inside run_single_experiment)
        run_single_experiment(chunker_id, embedder_model, config_path)
        
        logging.info("Experiment completed successfully")
        
    except Exception as e:
        logging.error(f"Experiment failed: {e}", exc_info=True)
        raise


def main(config_path: str = None):
    """Main orchestration loop."""
    if config_path is None:
        config_path = DEFAULT_CONFIG_PATH
    
    # Load config to determine output directory
    try:
        config = PipelineConfigLoader.load(config_path)
    except Exception as e:
        print(f"Failed to load configuration: {e}")
        sys.exit(1)
    
    # Get parent directory of raw_corpus_output as the working directory
    raw_corpus_path = Path(config.ingestion.raw_corpus_output)
    output_dir = raw_corpus_path.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Define paths relative to output directory
    registry_path = output_dir / "experiments_registry.json"
    pricing_path = output_dir / "pricing.json"
    token_usage_path = output_dir / "token_usage.json"
    
    # Ensure pricing.json exists before workers start (for consistency)
    PricingConfig.load_or_create(pricing_path)
    
    # Setup logging
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(message)s',
        handlers=[
            logging.StreamHandler()
        ]
    )
    
    logging.info("=" * 70)
    logging.info("EXPERIMENT RUNNER - Process Isolation Mode")
    logging.info("=" * 70)
    logging.info(f"Config: {config_path}")
    logging.info(f"Output directory: {output_dir}")
    logging.info(f"Registry: {registry_path}")
    logging.info(f"Pricing: {pricing_path}")
    logging.info(f"Token usage: {token_usage_path}")
    logging.info(f"Cooldown: {COOLDOWN_SECONDS}s between experiments")
    logging.info("")
    
    # Initialize or load registry
    if not registry_path.exists():
        logging.info(f"Registry not found. Generating new registry from {config_path}...")
        try:
            registry = ExperimentRegistry.from_config(config_path, str(registry_path))
        except Exception as e:
            logging.error(f"Failed to generate registry: {e}", exc_info=True)
            sys.exit(1)
    else:
        logging.info(f"Loading existing registry from {registry_path}...")
        try:
            registry = ExperimentRegistry(str(registry_path))
        except Exception as e:
            logging.error(f"Failed to load registry: {e}", exc_info=True)
            sys.exit(1)
    
    # Crash recovery: reset any RUNNING experiments to PENDING
    reset_count = registry.reset_running_to_pending()
    if reset_count > 0:
        logging.warning(
            f"Crash recovery: Reset {reset_count} RUNNING experiment(s) to PENDING. "
            "These will be retried."
        )
    
    # Show status summary
    summary = registry.get_status_summary()
    logging.info("Experiment status:")
    for status, count in summary.items():
        logging.info(f"  {status}: {count}")
    logging.info("")
    
    # Main orchestration loop
    completed_count = 0
    failed_count = 0
    start_time = time.time()
    
    while True:
        experiment = registry.get_next_pending()
        
        if experiment is None:
            logging.info("All experiments completed!")
            break
        
        logging.info("=" * 70)
        logging.info(f"Starting experiment: {experiment.id}")
        logging.info(f"  Chunker: {experiment.chunker_id}")
        logging.info(f"  Embedder: {experiment.embedder_provider}/{experiment.embedder_model}")
        logging.info(f"  Attempt: {experiment.attempt_count + 1}")
        
        # Mark as running
        try:
            registry.mark_running(experiment.id)
        except Exception as e:
            logging.error(f"Failed to mark experiment as RUNNING: {e}")
            continue
        
        # Launch in isolated process
        process = multiprocessing.Process(
            target=run_worker,
            args=(experiment.id, experiment.chunker_id, experiment.embedder_model, config_path, output_dir),
            name=f"worker-{experiment.id}"
        )
        
        experiment_start = time.time()
        process.start()
        process.join()  # Wait for completion
        experiment_duration = time.time() - experiment_start
        
        # Check exit code
        if process.exitcode == 0:
            try:
                registry.mark_completed(experiment.id)
                completed_count += 1
                logging.info(f"✓ Experiment {experiment.id} completed successfully in {experiment_duration:.1f}s")
            except Exception as e:
                logging.error(f"Failed to mark experiment as COMPLETED: {e}")
        else:
            worker_log_path = output_dir / f"worker_{experiment.id}.log"
            error_msg = f"Process exited with code {process.exitcode}. Check {worker_log_path} for details."
            try:
                registry.mark_failed(experiment.id, error_msg)
                failed_count += 1
                logging.error(f"✗ Experiment {experiment.id} failed: {error_msg}")
                
                # Try to read and log the last few lines of the worker log
                if worker_log_path.exists():
                    try:
                        with worker_log_path.open('r') as f:
                            lines = f.readlines()
                            last_lines = lines[-10:] if len(lines) > 10 else lines
                            logging.error(f"Last lines from worker log:")
                            for line in last_lines:
                                logging.error(f"  {line.rstrip()}")
                    except Exception as read_err:
                        logging.error(f"Could not read worker log: {read_err}")
                        
            except Exception as e:
                logging.error(f"Failed to mark experiment as FAILED: {e}")
        
        # Cooldown before next experiment (if there is one)
        next_exp = registry.get_next_pending()
        if next_exp is not None:
            logging.info(f"Cooldown: {COOLDOWN_SECONDS}s (Ollama recovery time)...")
            time.sleep(COOLDOWN_SECONDS)
            logging.info("")
    
    # Final summary
    total_duration = time.time() - start_time
    
    logging.info("=" * 70)
    logging.info("FINAL RESULTS")
    logging.info("=" * 70)
    logging.info(f"  Completed: {completed_count}")
    logging.info(f"  Failed: {failed_count}")
    logging.info(f"  Total: {completed_count + failed_count}")
    logging.info(f"  Duration: {total_duration:.1f}s ({total_duration / 60:.1f} minutes)")
    logging.info(f"  Token usage saved to: {token_usage_path}")
    
    if failed_count > 0:
        logging.warning(f"⚠️  {failed_count} experiment(s) failed. Check logs for details.")
        logging.info(f"Registry saved at: {registry_path}")
        sys.exit(1)
    else:
        logging.info(f"✓ All experiments completed successfully!")
        logging.info(f"All outputs saved in: {output_dir}")
        sys.exit(0)


if __name__ == "__main__":
    # Ensure proper multiprocessing behavior on all platforms
    multiprocessing.set_start_method('spawn', force=True)
    main()
