import asyncio
import time
from typing import List, Dict, Any, Optional
from datetime import datetime
import statistics

from .types import EvalSample, EvalResult, EvalReport, MetricSummary
from .config import EvalConfig
from ..loaders.base import DataLoader
from ..providers.base import LLMProvider
from ..metrics.base import Metric
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

class EvalRunner:
    """Main orchestrator for running evaluations."""
    
    def __init__(
        self, 
        config: EvalConfig,
        loader: DataLoader,
        provider: LLMProvider,
        metrics: List[Metric]
    ):
        self.config = config
        self.loader = loader
        self.provider = provider
        self.metrics = metrics
        self.results: List[EvalResult] = []

    async def run(self) -> EvalReport:
        """Run the evaluation across all samples."""
        samples = list(self.loader.load())
        total = len(samples)
        
        semaphore = asyncio.Semaphore(self.config.execution.max_concurrent)
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            transient=True
        ) as progress:
            task = progress.add_task(f"Evaluating {self.config.name}...", total=total)
            
            async def evaluate_with_semaphore(sample: EvalSample):
                async with semaphore:
                    result = await self._evaluate_sample(sample)
                    self.results.append(result)
                    progress.advance(task)
                    return result

            # Run in batches
            batch_size = self.config.execution.batch_size
            for i in range(0, total, batch_size):
                batch = samples[i:i + batch_size]
                await asyncio.gather(*[evaluate_with_semaphore(s) for s in batch])
                
        return self._generate_report()

    async def _evaluate_sample(self, sample: EvalSample) -> EvalResult:
        """Evaluate a single sample."""
        start_time = time.perf_counter()
        prompt = self.config.prompt_template.format(input=sample.input, **sample.metadata)
        
        try:
            prediction = await self.provider.generate(prompt)
            latency = (time.perf_counter() - start_time) * 1000
            
            scores = {}
            for metric in self.metrics:
                scores[metric.name] = metric.compute(prediction, sample.reference or "")
                
            return EvalResult(
                sample_id=sample.id,
                input=sample.input,
                prediction=prediction,
                reference=sample.reference,
                scores=scores,
                latency_ms=latency,
                metadata=sample.metadata
            )
        except Exception as e:
            return EvalResult(
                sample_id=sample.id,
                input=sample.input,
                prediction="",
                reference=sample.reference,
                error=str(e),
                metadata=sample.metadata
            )

    def _generate_report(self) -> EvalReport:
        """Aggregate results and generate the final report."""
        successful = [r for r in self.results if not r.error and r.scores]
        summary = {}
        
        if successful:
            metric_names = successful[0].scores.keys()
            for name in metric_names:
                scores = [r.scores[name] for r in successful if name in r.scores]
                if scores:
                    summary[name] = MetricSummary(
                        mean=statistics.mean(scores),
                        min=min(scores),
                        max=max(scores),
                        std_dev=statistics.stdev(scores) if len(scores) > 1 else 0.0
                    )
        
        return EvalReport(
            run_name=self.config.name,
            config=self.config.dict(),
            results=self.results,
            summary=summary,
            total_samples=len(self.results),
            successful_samples=len(successful),
            total_latency_ms=sum(r.latency_ms for r in self.results)
        )
