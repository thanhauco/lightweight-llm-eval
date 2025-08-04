from .base import Metric
from ..core.registry import METRICS
from typing import List, Optional

@METRICS.register("bleu")
class BleuScore(Metric):
    """BLEU score metric for text similarity."""
    
    def __init__(self, n_grams: int = 4):
        self.n_grams = n_grams
        try:
            import nltk
            from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
            self._sentence_bleu = sentence_bleu
            self._smoothing = SmoothingFunction().method1
            # Download punkt if not available
            try:
                nltk.data.find('tokenizers/punkt')
            except LookupError:
                nltk.download('punkt')
            try:
                nltk.data.find('tokenizers/punkt_tab')
            except LookupError:
                nltk.download('punkt_tab')
        except ImportError:
            raise ImportError("Please install nltk: pip install nltk")

    @property
    def name(self) -> str:
        return f"bleu-{self.n_grams}"

    def compute(self, prediction: str, reference: str, **kwargs) -> float:
        if not reference or not prediction:
            return 0.0
            
        from nltk.tokenize import word_tokenize
        
        ref_tokens = [word_tokenize(reference.lower())]
        pred_tokens = word_tokenize(prediction.lower())
        
        weights = tuple([1.0/self.n_grams] * self.n_grams)
        return float(self._sentence_bleu(ref_tokens, pred_tokens, weights=weights, smoothing_function=self._smoothing))
