from pathlib import Path
from typing import Any, Dict

import yaml
from pydantic import ValidationError

from .config_model import RagConfig


class ConfigError(Exception):
    pass


def load_yaml(path: str | Path) -> Dict[str, Any]:
    """Loads a YAML file and returns its content as a dictionary."""
    path = Path(path)
    try:
        with path.open("r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
            if data is None:
                return {}
            if not isinstance(data, dict):
                raise ConfigError(f"YAML content in {path} is not a dictionary.")
            return data
    except FileNotFoundError as e:
        raise ConfigError(f"Configuration file not found at {path}") from e
    except yaml.YAMLError as e:
        raise ConfigError(f"YAML syntax error in {path}: {e}") from e


def parse_config(config_dict: Dict[str, Any]) -> RagConfig:
    """
    Validates a dictionary against the RagConfig model.
    Raises ConfigError if validation fails.
    """
    try:
        return RagConfig.model_validate(config_dict)
    except ValidationError as e:
        raise ConfigError(f"Configuration validation error: {e}") from e


def load_config(path: str | Path = "config.yaml") -> RagConfig:
    """Loads and parses the YAML config file."""
    config_dict = load_yaml(path)
    return parse_config(config_dict)
