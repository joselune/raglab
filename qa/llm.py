import json
from typing import Optional, Dict, Any, Union, List
import ollama
from base_classes.base_llm import BaseLLM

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
        self.model = model
        self.host = host
        self.temperature = temperature
        self.max_tokens = max_tokens
        
        # Configure client if host is provided, otherwise use default environment config
        if self.host:
            self.client = ollama.Client(host=self.host)
        else:
            self.client = ollama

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
            model=self.model,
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
            model=self.model,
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
            # Fallback or re-raise depending on desired behavior. 
            # For now, we'll return the raw response in a dict if parsing fails, 
            # or raise the error. Raising is safer for "generate_json" contract.
            raise ValueError(f"Failed to parse JSON response: {response['response']}")

