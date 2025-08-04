from .base import Metric
from ..core.registry import METRICS
from typing import Optional
import numpy as np

@METRICS.register("semantic_similarity")
class SemanticSimilarity(Metric):
    """Semantic similarity using sentence embeddings."""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer, util
        self.model_name = model_name
        self._model = SentenceTransformer(model_name)
        self._util = util

    @property
    def name(self) -> str:
        return f"semantic_similarity:{self.model_name}"

    def compute(self, prediction: str, reference: str, **kwargs) -> float:
        if not reference or not prediction:
            return 0.0
            
        embeddings1 = self._model.encode(prediction, convert_to_tensor=True)
        embeddings2 = self._model.encode(reference, convert_to_tensor=True)
        
        cosine_scores = self._util.cos_sim(embeddings1, embeddings2)
        return float(cosine_scores.item())
