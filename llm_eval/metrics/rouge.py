from .base import Metric
from ..core.registry import METRICS
from typing import Literal

@METRICS.register("rouge")
class RougeScore(Metric):
    """ROUGE score metric for text overlap."""
    
    def __init__(self, variant: Literal["rouge1", "rouge2", "rougeL"] = "rougeL", measure: Literal["fmeasure", "precision", "recall"] = "fmeasure"):
        self.variant = variant
        self.measure = measure
        try:
            from rouge_score import rouge_scorer
            self._scorer = rouge_scorer.RougeScorer([variant], use_stemmer=True)
        except ImportError:
            raise ImportError("Please install rouge-score: pip install rouge-score")

    @property
    def name(self) -> str:
        return f"{self.variant}_{self.measure}"

    def compute(self, prediction: str, reference: str, **kwargs) -> float:
        if not reference or not prediction:
            return 0.0
            
        scores = self._scorer.score(reference, prediction)
        result = scores[self.variant]
        
        if self.measure == "fmeasure":
            return float(result.fmeasure)
        elif self.measure == "precision":
            return float(result.precision)
        else:
            return float(result.recall)
