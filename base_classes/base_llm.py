from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Union


@dataclass
class LLMResult:
    """
    Result from an LLM generation with token usage.
    
    Returned by generate_with_usage() and generate_json_with_usage() methods.
    """
    content: Union[str, Dict[str, Any], List[Dict[str, Any]]]
    prompt_tokens: int
    completion_tokens: int
    
    @property
    def total_tokens(self) -> int:
        """Total tokens used in this generation."""
        return self.prompt_tokens + self.completion_tokens


class BaseLLM(ABC):
    """
    Abstract base class acting as a Protocol for all LLM wrappers.
    
    All implementations must provide:
    - generate() / generate_json() - basic generation methods
    - generate_with_usage() / generate_json_with_usage() - generation with token tracking
    - model_name / provider_name properties - for identification
    """

    @property
    @abstractmethod
    def model_name(self) -> str:
        """
        Returns the model name (e.g., "gemma3:4b", "gpt-4o-mini").
        """
        pass

    @property
    @abstractmethod
    def provider_name(self) -> str:
        """
        Returns the provider name (e.g., "ollama", "openai", "anthropic").
        """
        pass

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

    @abstractmethod
    def generate_with_usage(self, prompt: str, system: str = None) -> LLMResult:
        """
        Generates a text response with token usage tracking.

        Args:
            prompt: The user prompt.
            system: Optional system prompt to guide the behavior.

        Returns:
            LLMResult: The generated response with token counts.
        """
        pass

    @abstractmethod
    def generate_json_with_usage(self, prompt: str, system: str = None) -> LLMResult:
        """
        Generates a structured JSON response with token usage tracking.

        Args:
            prompt: The user prompt.
            system: Optional system prompt to guide the behavior.

        Returns:
            LLMResult: The parsed JSON response with token counts.
        """
        pass
