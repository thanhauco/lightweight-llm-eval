import asyncio
import os
from typing import List, Optional, Dict, Any
import google.generativeai as genai
from .base import LLMProvider
from ..core.registry import PROVIDERS

@PROVIDERS.register("google")
@PROVIDERS.register("gemini")
class GeminiProvider(LLMProvider):
    """Provider for Google Gemini API."""
    
    def __init__(
        self, 
        model: str = "gemini-1.5-flash",
        api_key: Optional[str] = None,
        temperature: float = 0.0,
        max_tokens: int = 512,
        **kwargs
    ):
        self._api_key = api_key or os.environ.get("GOOGLE_API_KEY")
        if self._api_key:
            genai.configure(api_key=self._api_key)
        
        self.model_name = model
        self.generation_config = {
            "temperature": temperature,
            "max_output_tokens": max_tokens,
            **kwargs
        }
        self._model = genai.GenerativeModel(model_name=self.model_name)

    @property
    def name(self) -> str:
        return f"google:{self.model_name}"

    async def generate(self, prompt: str, **kwargs) -> str:
        # Use sync method in thread since google-generativeai doesn't have a native async client 
        # that is as simple to use as the OpenAI one in the current light version.
        config = self.generation_config.copy()
        if "temperature" in kwargs: config["temperature"] = kwargs["temperature"]
        if "max_tokens" in kwargs: config["max_output_tokens"] = kwargs["max_tokens"]
        
        response = await asyncio.to_thread(
            self._model.generate_content,
            prompt,
            generation_config=config
        )
        return response.text

    async def generate_messages(self, messages: List[Dict[str, str]], **kwargs) -> str:
        # Map roles and convert messages to Gemini format
        chat = self._model.start_chat(history=[])
        
        # Gemini history excludes the latest message which is passed to send_message
        history = []
        for msg in messages[:-1]:
            role = "user" if msg["role"] == "user" else "model"
            history.append({"role": role, "parts": [msg["content"]]})
        
        chat = self._model.start_chat(history=history)
        
        config = self.generation_config.copy()
        if "temperature" in kwargs: config["temperature"] = kwargs["temperature"]
        if "max_tokens" in kwargs: config["max_output_tokens"] = kwargs["max_tokens"]

        last_msg = messages[-1]["content"]
        response = await asyncio.to_thread(
            chat.send_message,
            last_msg,
            generation_config=config
        )
        return response.text

    async def generate_batch(self, prompts: List[str], **kwargs) -> List[str]:
        tasks = [self.generate(prompt, **kwargs) for prompt in prompts]
        return await asyncio.gather(*tasks)
