#!/usr/bin/env python3
"""
RAG Lab CLI - Terminal interface for running experiments.

Usage:
    python cli.py ingest --config path/to/config.yaml
    python cli.py validate --config path/to/config.yaml  
    python cli.py dashboard [--project path/to/experiment/folder]
"""

import argparse
import subprocess
import sys
from pathlib import Path


def run_ingest(config_path: str):
    """Run ingestion and golden QA generation."""
    config_file = Path(config_path)
    if not config_file.exists():
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)
    
    print(f"Running ingestion with config: {config_path}")
    print("=" * 60)
    
    from pipeline import main as pipeline_main
    pipeline_main(config_path)


def run_validate(config_path: str):
    """Run validation/evaluation experiments."""
    config_file = Path(config_path)
    if not config_file.exists():
        print(f"Error: Config file not found: {config_path}")
        sys.exit(1)
    
    print(f"Running validation with config: {config_path}")
    print("=" * 60)
    
    # Import here to ensure fresh state
    import multiprocessing
    multiprocessing.set_start_method('spawn', force=True)
    
    from runner import main as runner_main
    runner_main(config_path)


def run_dashboard(project_path: str = None):
    """Run the Streamlit dashboard."""
    print("Starting RAG Lab Dashboard...")
    print("=" * 60)
    
    dashboard_script = Path(__file__).parent / "dashboard" / "app.py"
    
    if not dashboard_script.exists():
        print(f"Error: Dashboard not found at {dashboard_script}")
        sys.exit(1)
    
    cmd = [sys.executable, "-m", "streamlit", "run", str(dashboard_script)]
    
    # Set up environment with project path
    import os
    env = os.environ.copy()
    
    if project_path:
        # Resolve to absolute path
        project_abs = Path(project_path).resolve()
        if project_abs.exists():
            print(f"Loading project: {project_abs}")
            env["RAGLAB_PROJECT"] = str(project_abs)
        else:
            print(f"Warning: Project path not found: {project_path}")
            print("Dashboard will start without pre-loaded project.")
    
    print()
    subprocess.run(cmd, env=env)


def main():
    parser = argparse.ArgumentParser(
        prog="raglab",
        description="RAG Lab CLI - Experiment management for RAG pipelines",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python cli.py ingest --config pipeline_config.yaml
  python cli.py validate --config pipeline_config.yaml
  python cli.py dashboard
  python cli.py dashboard --project _coffee_experiment
        """
    )
    
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Ingest command
    ingest_parser = subparsers.add_parser(
        "ingest", 
        help="Ingest corpus and generate golden QA pairs"
    )
    ingest_parser.add_argument(
        "--config", "-c", 
        required=True, 
        help="Path to pipeline config YAML file"
    )
    
    # Validate command
    validate_parser = subparsers.add_parser(
        "validate", 
        help="Run validation experiments across all configurations"
    )
    validate_parser.add_argument(
        "--config", "-c", 
        required=True, 
        help="Path to pipeline config YAML file"
    )
    
    # Dashboard command
    dashboard_parser = subparsers.add_parser(
        "dashboard", 
        help="Launch the analysis dashboard"
    )
    dashboard_parser.add_argument(
        "--project", "-p", 
        help="Optional: Path to experiment folder to load on start"
    )
    
    args = parser.parse_args()
    
    if args.command is None:
        parser.print_help()
        print()
        print("Choose a command: ingest, validate, or dashboard")
        sys.exit(0)
    
    if args.command == "ingest":
        run_ingest(args.config)
    elif args.command == "validate":
        run_validate(args.config)
    elif args.command == "dashboard":
        run_dashboard(getattr(args, 'project', None))


if __name__ == "__main__":
    main()

