from .base import Metric
from ..providers.base import LLMProvider
from ..core.registry import METRICS
from typing import Optional, Dict, Any
import asyncio
import re

@METRICS.register("llm_judge")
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

    def compute(self, prediction: str, reference: str, **kwargs) -> float:
        loop = asyncio.get_event_loop()
        if loop.is_running():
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
        
        match = re.search(r"Score:\s*([\d\.]+)", response)
        if match:
            try:
                score = float(match.group(1))
                return max(0.0, min(1.0, score))
            except ValueError:
                return 0.0
        return 0.0

    def _compute_sync(self, prediction: str, reference: str) -> float:
        import nest_asyncio
        nest_asyncio.apply()
        return asyncio.run(self._compute_async(prediction, reference))
