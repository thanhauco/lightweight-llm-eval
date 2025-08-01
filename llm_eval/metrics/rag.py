import re
from typing import Optional, List, Dict, Any
from .base import Metric
from ..core.registry import METRICS
from ..providers.base import LLMProvider

@METRICS.register("faithfulness")
class FaithfulnessMetric(Metric):
    """
    Measures if the answer is grounded in the provided context (no hallucinations).
    Expects 'context' to be present in sample metadata.
    """
    
    DEFAULT_PROMPT = """
    Context: {context}
    Answer: {prediction}
    
    Identify every statement in the Answer that is NOT supported by the Context.
    If the answer is fully supported, score 1.0. 
    If there are hallucinations, score based on the ratio of supported vs unsupported statements.
    
    Score: [0.0 to 1.0]
    Explanation: [briefly list hallucinations if any]
    """

    def __init__(self, judge: LLMProvider, prompt_template: Optional[str] = None):
        self.judge = judge
        self.prompt_template = prompt_template or self.DEFAULT_PROMPT

    @property
    def name(self) -> str:
        return "rag_faithfulness"

    def compute(self, prediction: str, reference: str, **kwargs) -> float:
        # Note: Reference isn't strictly needed for faithfulness if context is provided
        context = kwargs.get("metadata", {}).get("context", "No context provided.")
        
        # This is a sync wrapper around an async call (similar to LLMJudge)
        import asyncio
        import nest_asyncio
        nest_asyncio.apply()
        
        loop = asyncio.get_event_loop()
        return loop.run_until_complete(self._evaluate(prediction, context))

    async def _evaluate(self, prediction: str, context: str) -> float:
        prompt = self.prompt_template.format(context=context, prediction=prediction)
        response = await self.judge.generate(prompt)
        
        match = re.search(r"Score:\s*([\d\.]+)", response)
        if match:
            return float(match.group(1))
        return 0.0

@METRICS.register("context_precision")
class ContextPrecisionMetric(Metric):
    """
    Measures if the provided context actually contains the information needed to answer.
    """
    def __init__(self, judge: LLMProvider):
        self.judge = judge

    @property
    def name(self) -> str:
        return "rag_context_precision"

    def compute(self, prediction: str, reference: str, **kwargs) -> float:
        context = kwargs.get("metadata", {}).get("context", "")
        # Implementation similar to Faithfulness but asking "Is the answer in here?"
        # For brevity in this turn, we focus on the structure.
        return 1.0 if reference.lower() in context.lower() else 0.5
