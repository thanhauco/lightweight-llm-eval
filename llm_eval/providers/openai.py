import asyncio
from typing import List, Optional, Dict, Any
from .base import LLMProvider
from openai import AsyncOpenAI
from ..core.registry import PROVIDERS
import os

@PROVIDERS.register("openai")
class OpenAIProvider(LLMProvider):
    """Provider for OpenAI Chat Completions API."""
    
    def __init__(
        self, 
        model: str = "gpt-4o-mini",
        api_key: Optional[str] = None,
        base_url: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        **kwargs
    ):
        self._api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._client = AsyncOpenAI(api_key=self._api_key, base_url=base_url)
        self.model = model
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_kwargs = kwargs

    @property
    def name(self) -> str:
        return f"openai:{self.model}"

    async def generate(self, prompt: str, **kwargs) -> str:
        return await self.generate_messages([{"role": "user", "content": prompt}], **kwargs)

    async def generate_messages(self, messages: List[Dict[str, str]], **kwargs) -> str:
        params = {
            "model": self.model,
            "messages": messages,
            "temperature": kwargs.get("temperature", self.temperature),
            "max_tokens": kwargs.get("max_tokens", self.max_tokens),
            **self.extra_kwargs
        }
        
        response = await self._client.chat.completions.create(**params)
        return response.choices[0].message.content

    async def generate_batch(self, prompts: List[str], **kwargs) -> List[str]:
        tasks = [self.generate(prompt, **kwargs) for prompt in prompts]
        return await asyncio.gather(*tasks)
