from .base import Metric
from ..providers.base import LLMProvider
from typing import Optional, Dict, Any
import asyncio
import re

class LLMJudge(Metric):
    """LLM-as-judge metric for qualitative evaluation."""
    
    DEFAULT_PROMPT = """
    Evaluation Criteria: {criteria}
    
    Reference Answer: {reference}
    Model Prediction: {prediction}
    
    Rate the model prediction on a scale of 0 to 1 based on the criteria.
    Provide your response in the following format:
    Score: [0.0 to 1.0]
    Explanation: [brief explanation]
    """

    def __init__(
        self, 
        judge_provider: LLMProvider,
        criteria: str = "Accuracy and completeness of the answer.",
        prompt_template: Optional[str] = None
    ):
        self.judge = judge_provider
        self.criteria = criteria
        self.prompt_template = prompt_template or self.DEFAULT_PROMPT

    @property
    def name(self) -> str:
        return f"llm_judge:{self.judge.name}"

    def compute(self, prediction: str, reference: str) -> float:
        """
        Note: This is synchronous in the interface, but the judge is async.
        In a real scenario, we'd want to batch these or use a bridge.
        For simplicity in this lightweight version, we run it in a loop.
        """
        loop = asyncio.get_event_loop()
        if loop.is_running():
            # This is tricky in an async runner. 
            # In Phase 4 we should refactor Metric to support async compute.
            return self._compute_sync(prediction, reference)
        else:
            return loop.run_until_complete(self._compute_async(prediction, reference))

    async def _compute_async(self, prediction: str, reference: str) -> float:
        prompt = self.prompt_template.format(
            criteria=self.criteria,
            reference=reference,
            prediction=prediction
        )
        
        response = await self.judge.generate(prompt)
        
        # Extract score using regex
        match = re.search(r"Score:\s*([\d\.]+)", response)
        if match:
            try:
                score = float(match.group(1))
                return max(0.0, min(1.0, score))
            except ValueError:
                return 0.0
        return 0.0

    def _compute_sync(self, prediction: str, reference: str) -> float:
        # Fallback for when we're already in an event loop
        # This is not ideal but works for initial implementation
        import nest_asyncio
        nest_asyncio.apply()
        return asyncio.run(self._compute_async(prediction, reference))
