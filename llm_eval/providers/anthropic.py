import asyncio
from typing import List, Optional, Dict, Any
from .base import LLMProvider
from ..core.registry import PROVIDERS
import os

@PROVIDERS.register("anthropic")
class AnthropicProvider(LLMProvider):
    """Provider for Anthropic Messages API."""
    
    def __init__(
        self, 
        model: str = "claude-3-haiku-20240307",
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        **kwargs
    ):
        from anthropic import AsyncAnthropic
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self._client = AsyncAnthropic(api_key=self._api_key)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_kwargs = kwargs

    @property
    def name(self) -> str:
        return f"anthropic:{self.model}"

    async def generate(self, prompt: str, **kwargs) -> str:
        params = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            "temperature": kwargs.get("temperature", self.temperature),
            **self.extra_kwargs
        }
        
        response = await self._client.messages.create(**params)
        return response.content[0].text

    async def generate_batch(self, prompts: List[str], **kwargs) -> List[str]:
        tasks = [self.generate(prompt, **kwargs) for prompt in prompts]
        return await asyncio.gather(*tasks)
