from abc import ABC, abstractmethod
from typing import List, Optional, Dict, Any

class LLMProvider(ABC):
    """Abstract base class for LLM providers."""
    
    @abstractmethod
    async def generate(self, prompt: str, **kwargs) -> str:
        """Generate a completion for a single prompt."""
        pass

    @abstractmethod
    async def generate_messages(self, messages: List[Dict[str, str]], **kwargs) -> str:
        """Generate a completion for a list of messages (conversation)."""
        pass
    
    @abstractmethod
    async def generate_batch(self, prompts: List[str], **kwargs) -> List[str]:
        """Generate completions for a batch of prompts."""
        pass

    @property
    @abstractmethod
    def name(self) -> str:
        """Return the name of the provider."""
        pass
