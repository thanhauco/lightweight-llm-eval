from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field
from datetime import datetime

class Message(BaseModel):
    role: str # user, assistant, system
    content: str

class EvalSample(BaseModel):
    """A single input sample for evaluation."""
    id: str = Field(default_factory=lambda: datetime.now().isoformat())
    input: Optional[str] = None
    messages: Optional[List[Message]] = None
    reference: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

class EvalResult(BaseModel):
    """The result of evaluating a single sample."""
    sample_id: str
    input: str
    prediction: str
    reference: Optional[str] = None
    scores: Dict[str, float] = Field(default_factory=dict)
    latency_ms: float = 0.0
    token_usage: Dict[str, int] = Field(default_factory=dict)
    error: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)

class MetricSummary(BaseModel):
    """Aggregated statistics for a specific metric."""
    mean: float
    min: float
    max: float
    std_dev: Optional[float] = None

class EvalReport(BaseModel):
    """Complete report of an evaluation run."""
    run_name: str
    timestamp: datetime = Field(default_factory=datetime.now)
    config: Dict[str, Any]
    results: List[EvalResult]
    summary: Dict[str, MetricSummary]
    total_samples: int
    successful_samples: int
    total_latency_ms: float
    total_tokens: Optional[Dict[str, int]] = None
