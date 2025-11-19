from abc import ABC, abstractmethod
from typing import Optional, Dict, Any, Union, List

class BaseLLM(ABC):
    """
    Abstract base class acting as a Protocol for all LLM wrappers.
    """

    @abstractmethod
    def generate(self, prompt: str, system: str = None) -> str:
        """
        Generates a text response for a given prompt and optional system prompt.

        Args:
            prompt: The user prompt.
            system: Optional system prompt to guide the behavior.

        Returns:
            str: The generated response text.
        """
        pass

    @abstractmethod
    def generate_json(self, prompt: str, system: str = None) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        """
        Generates a structured JSON response for a given prompt and optional system prompt.

        Args:
            prompt: The user prompt.
            system: Optional system prompt to guide the behavior.

        Returns:
            Union[Dict[str, Any], List[Dict[str, Any]]]: The parsed JSON response (dict or list).
        """
        pass

