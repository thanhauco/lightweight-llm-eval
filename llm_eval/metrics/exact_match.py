from .base import Metric
from ..core.registry import METRICS
from typing import List, Optional
import re

@METRICS.register("exact_match")
class ExactMatch(Metric):
    """Exact string match metric with normalization options."""
    
    def __init__(self, normalize: bool = True, case_sensitive: bool = False):
        self.normalize = normalize
        self.case_sensitive = case_sensitive

    @property
    def name(self) -> str:
        return "exact_match"

    def compute(self, prediction: str, reference: str, **kwargs) -> float:
        if not reference:
            return 0.0
            
        p = prediction
        r = reference
        
        if self.normalize:
            p = self._normalize(p)
            r = self._normalize(r)
            
        if not self.case_sensitive:
            p = p.lower()
            r = r.lower()
            
        return 1.0 if p.strip() == r.strip() else 0.0

    def _normalize(self, text: str) -> str:
        """Lowercases, removes punctuation, and extra whitespace."""
        text = text.lower()
        text = re.sub(r'[^\w\s]', '', text)
        text = " ".join(text.split())
        return text
