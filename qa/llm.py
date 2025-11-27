import json
from typing import Any, Dict, List, Optional, Union

import ollama

from base_classes.base_llm import BaseLLM, LLMResult


class OllamaLLM(BaseLLM):
    """
    Concrete implementation of BaseLLM using the native Ollama Python library.
    """

    def __init__(
        self, 
        model: str = "llama3", 
        host: Optional[str] = "http://localhost:11434", 
        temperature: float = 0.7,
        max_tokens: Optional[int] = None
    ) -> None:
        """
        Initialize the Ollama LLM wrapper.

        Args:
            model: The name of the model to use (default: "llama3").
            host: The host URL of the Ollama server (optional).
            temperature: The temperature for generation (default: 0.7).
            max_tokens: Maximum tokens to generate (optional, prevents runaway generation).
        """
        self._model = model
        self.host = host
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        # Configure client if host is provided, otherwise use default environment config
        if self.host:
            self.client = ollama.Client(host=self.host)
        else:
            self.client = ollama

    # ─── Properties ───

    @property
    def model_name(self) -> str:
        """Returns the model name."""
        return self._model

    @property
    def provider_name(self) -> str:
        """Returns the provider name."""
        return "ollama"
    
    # Keep 'model' for backwards compatibility
    @property
    def model(self) -> str:
        """Alias for model_name (backwards compatibility)."""
        return self._model

    # ─── Basic Generation Methods ───

    def generate(self, prompt: str, system: str = None) -> str:
        """
        Generates a text response using Ollama.

        Args:
            prompt: The user prompt.
            system: Optional system prompt.

        Returns:
            str: The generated response text.
        """
        options = {
            "temperature": self.temperature
        }
        if self.max_tokens:
            options["num_predict"] = self.max_tokens
        
        response = self.client.generate(
            model=self._model,
            prompt=prompt,
            system=system,
            options=options,
            stream=False
        )
        
        return response['response']

    def generate_json(self, prompt: str, system: str = None) -> Union[Dict[str, Any], List[Dict[str, Any]]]:
        """
        Generates a structured JSON response using Ollama.

        Args:
            prompt: The user prompt.
            system: Optional system prompt.

        Returns:
            Union[Dict[str, Any], List[Dict[str, Any]]]: The parsed JSON response (dict or list).
        """
        options = {
            "temperature": self.temperature
        }
        if self.max_tokens:
            options["num_predict"] = self.max_tokens
        
        response = self.client.generate(
            model=self._model,
            prompt=prompt,
            system=system,
            format='json',
            options=options,
            stream=False
        )
        
        # Parse the JSON string from the response
        try:
            return json.loads(response['response'])
        except json.JSONDecodeError:
            raise ValueError(f"Failed to parse JSON response: {response['response']}")

    # ─── Token-Aware Generation Methods ───

    def generate_with_usage(self, prompt: str, system: str = None) -> LLMResult:
        """
        Generates a text response with token usage tracking.

        Args:
            prompt: The user prompt.
            system: Optional system prompt.

        Returns:
            LLMResult: The generated response with token counts.
        """
        options = {
            "temperature": self.temperature
        }
        if self.max_tokens:
            options["num_predict"] = self.max_tokens
        
        response = self.client.generate(
            model=self._model,
            prompt=prompt,
            system=system,
            options=options,
            stream=False
        )
        
        return LLMResult(
            content=response['response'],
            prompt_tokens=response.get('prompt_eval_count', 0),
            completion_tokens=response.get('eval_count', 0)
        )

    def generate_json_with_usage(self, prompt: str, system: str = None) -> LLMResult:
        """
        Generates a structured JSON response with token usage tracking.

        Args:
            prompt: The user prompt.
            system: Optional system prompt.

        Returns:
            LLMResult: The parsed JSON response with token counts.
        """
        options = {
            "temperature": self.temperature
        }
        if self.max_tokens:
            options["num_predict"] = self.max_tokens
        
        response = self.client.generate(
            model=self._model,
            prompt=prompt,
            system=system,
            format='json',
            options=options,
            stream=False
        )
        
        # Parse the JSON string from the response
        try:
            content = json.loads(response['response'])
        except json.JSONDecodeError:
            raise ValueError(f"Failed to parse JSON response: {response['response']}")
        
        return LLMResult(
            content=content,
            prompt_tokens=response.get('prompt_eval_count', 0),
            completion_tokens=response.get('eval_count', 0)
        )
