from abc import ABC, abstractmethod
from typing import List, Dict, Any

class Metric(ABC):
    """Abstract base class for evaluation metrics."""
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Return the name of the metric."""
        pass

    @abstractmethod
    def compute(self, prediction: str, reference: str, **kwargs) -> float:
        """Compute the metric score for a single sample."""
        pass

    def aggregate(self, scores: List[float]) -> Dict[str, float]:
        """Aggregate scores across samples."""
        import statistics
        if not scores:
            return {}
        return {
            "mean": statistics.mean(scores),
            "max": max(scores),
            "min": min(scores)
        }
