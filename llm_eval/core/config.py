from typing import Any, Dict, List, Optional, Union
from pydantic import BaseModel, Field, validator
import yaml
import os

class DatasetConfig(BaseModel):
    type: str  # json, jsonl, csv, hf
    path: str
    input_field: str = "input"
    output_field: str = "output"
    limit: Optional[int] = None
    kwargs: Dict[str, Any] = Field(default_factory=dict)

class ProviderConfig(BaseModel):
    type: str  # openai, anthropic, local
    model: str
    temperature: float = 0.0
    max_tokens: int = 512
    api_key: Optional[str] = None
    base_url: Optional[str] = None
    kwargs: Dict[str, Any] = Field(default_factory=dict)

class MetricConfig(BaseModel):
    type: str
    kwargs: Dict[str, Any] = Field(default_factory=dict)

class ExecutionConfig(BaseModel):
    batch_size: int = 10
    max_concurrent: int = 5
    rate_limit: Optional[int] = None  # requests per minute
    retry_attempts: int = 3

class OutputConfig(BaseModel):
    path: str = "./results"
    formats: List[str] = ["console"]

class PerturbationConfig(BaseModel):
    enabled: bool = False
    methods: List[str] = ["typo", "lowercase", "noise"]
    samples_per_perturbation: int = 1

class EvalConfig(BaseModel):
    name: str
    description: Optional[str] = None
    dataset: DatasetConfig
    provider: ProviderConfig
    prompt_template: str = "{{ input }}"
    metrics: List[MetricConfig]
    execution: ExecutionConfig = Field(default_factory=ExecutionConfig)
    output: OutputConfig = Field(default_factory=OutputConfig)
    perturbation: PerturbationConfig = Field(default_factory=PerturbationConfig)

    @classmethod
    def from_yaml(cls, path: str) -> "EvalConfig":
        with open(path, "r") as f:
            data = yaml.safe_load(f)
        
        # Simple environment variable interpolation
        def interpolate(obj):
            if isinstance(obj, str) and obj.startswith("${") and obj.endswith("}"):
                env_var = obj[2:-1]
                return os.environ.get(env_var, obj)
            elif isinstance(obj, dict):
                return {k: interpolate(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [interpolate(v) for v in obj]
            return obj

        data = interpolate(data)
        return cls(**data)
