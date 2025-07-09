import asyncio
import httpx
from typing import List, Optional, Dict, Any
from .base import LLMProvider
from ..core.registry import PROVIDERS

@PROVIDERS.register("local")
class LocalProvider(LLMProvider):
    """Provider for local models (Ollama, vLLM, etc.) via OpenAI-compatible or custom API."""
    
    def __init__(
        self, 
        model: str,
        base_url: str = "http://localhost:11434/v1",
        api_key: str = "not-needed",
        provider_type: str = "openai-compatible",  # or 'ollama'
        temperature: float = 0.0,
        max_tokens: int = 512,
        **kwargs
    ):
        self.model = model
        self.base_url = base_url
        self.api_key = api_key
        self.provider_type = provider_type
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.extra_kwargs = kwargs

    @property
    def name(self) -> str:
        return f"local:{self.model}"

    async def generate(self, prompt: str, **kwargs) -> str:
        if self.provider_type == "openai-compatible":
            from openai import AsyncOpenAI
            client = AsyncOpenAI(api_key=self.api_key, base_url=self.base_url)
            params = {
                "model": self.model,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": kwargs.get("temperature", self.temperature),
                "max_tokens": kwargs.get("max_tokens", self.max_tokens),
                **self.extra_kwargs
            }
            response = await client.chat.completions.create(**params)
            return response.choices[0].message.content
        
        elif self.provider_type == "ollama":
            # Direct Ollama API
            url = f"{self.base_url.rstrip('/v1')}/api/generate"
            async with httpx.AsyncClient() as client:
                data = {
                    "model": self.model,
                    "prompt": prompt,
                    "stream": False,
                    "options": {
                        "temperature": kwargs.get("temperature", self.temperature),
                        "num_predict": kwargs.get("max_tokens", self.max_tokens),
                    }
                }
                response = await client.post(url, json=data, timeout=None)
                response.raise_for_status()
                return response.json()["response"]
        
        else:
            raise ValueError(f"Unsupported local provider type: {self.provider_type}")

    async def generate_batch(self, prompts: List[str], **kwargs) -> List[str]:
        tasks = [self.generate(prompt, **kwargs) for prompt in prompts]
        return await asyncio.gather(*tasks)
