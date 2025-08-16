import asyncio
import time
import statistics
import logging
from typing import List, Dict, Any, Optional
from datetime import datetime

from .types import EvalSample, EvalResult, EvalReport, MetricSummary
from .config import EvalConfig
from ..loaders.base import DataLoader
from ..providers.base import LLMProvider
from ..metrics.base import Metric
from ..prompts.templates import PromptTemplate
from .cache import CompletionCache
from .cost import CostTracker
from .perturbation import PromptPerturber
from rich.progress import Progress, SpinnerColumn, TextColumn, BarColumn, TaskProgressColumn

logger = logging.getLogger(__name__)

class EvalRunner:
    """Main orchestrator for running evaluations with robustness."""
    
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
        self.template = PromptTemplate(config.prompt_template)
        self.cache = CompletionCache()
        self.cost_tracker = CostTracker()

    async def run(self) -> EvalReport:
        """Run the evaluation across all samples."""
        base_samples = list(self.loader.load())
        
        final_samples = []
        if self.config.perturbation.enabled:
            for sample in base_samples:
                final_samples.append(sample) # Original
                for method in self.config.perturbation.methods:
                    for i in range(self.config.perturbation.samples_per_perturbation):
                        perturbed_input = PromptPerturber.perturb(sample.input or "", method)
                        # Create clone with perturbed input
                        p_sample = sample.copy(deep=True)
                        p_sample.input = perturbed_input
                        p_sample.id = f"{sample.id}-perturb-{method}-{i}"
                        p_sample.metadata["perturbation_method"] = method
                        final_samples.append(p_sample)
        else:
            final_samples = base_samples

        total = len(final_samples)
        
        # Concurrency control
        semaphore = asyncio.Semaphore(self.config.execution.max_concurrent)
        
        # Rate limiting (token/request level - simplified for this framework)
        # We use a simple Sleep-based rate limiter if rate_limit is set (req/min)
        interval = 60.0 / self.config.execution.rate_limit if self.config.execution.rate_limit else 0
        
        with Progress(
            SpinnerColumn(),
            TextColumn("[progress.description]{task.description}"),
            BarColumn(),
            TaskProgressColumn(),
            transient=True
        ) as progress:
            task = progress.add_task(f"Evaluating {self.config.name}...", total=total)
            
            async def evaluate_task(sample: EvalSample, index: int):
                async with semaphore:
                    if interval > 0:
                        await asyncio.sleep(interval * index / self.config.execution.max_concurrent)
                    
                    result = await self._evaluate_sample_with_retry(sample)
                    self.results.append(result)
                    progress.advance(task)
                    return result

            # Launch all tasks
            await asyncio.gather(*[evaluate_task(s, i) for i, s in enumerate(final_samples)])
                
        return self._generate_report()

    async def _evaluate_sample_with_retry(self, sample: EvalSample) -> EvalResult:
        """Evaluate a single sample with retry logic."""
        attempts = self.config.execution.retry_attempts
        last_error = None
        
        for attempt in range(attempts):
            try:
                return await self._evaluate_sample(sample)
            except Exception as e:
                last_error = str(e)
                logger.warning(f"Attempt {attempt + 1}/{attempts} failed for sample {sample.id}: {e}")
                if attempt < attempts - 1:
                    await asyncio.sleep(2 ** attempt) # Exponential backoff
        
        return EvalResult(
            sample_id=sample.id,
            input=sample.input,
            prediction="",
            reference=sample.reference,
            error=f"Failed after {attempts} attempts. Last error: {last_error}",
            metadata=sample.metadata
        )

    async def _evaluate_sample(self, sample: EvalSample) -> EvalResult:
        """Inner evaluation logic for a single sample."""
        start_time = time.perf_counter()
        
        if sample.messages:
            prediction = await self.provider.generate_messages([m.dict() for m in sample.messages])
            input_text = sample.messages[-1].content # Use last message as input for result
        else:
            input_text = sample.input or ""
            prompt = self.template.format(input_text=input_text, **sample.metadata)
            
            # Check Cache
            cached_res = self.cache.get(self.provider.name, self.provider.model, prompt)
            if cached_res:
                prediction = cached_res
            else:
                prediction = await self.provider.generate(prompt)
                self.cache.set(self.provider.name, self.provider.model, prompt, prediction)
            
        latency = (time.perf_counter() - start_time) * 1000
        
        # Track simulated usage (Real usage would come from provider response mapping)
        # For now we use rough estimation techniques
        self.cost_tracker.add_usage(
            self.provider.name, 
            len(str(sample.input or "").split()) * 2, # Estimated tokens
            len(prediction.split()) * 2
        )
        
        scores = {}
        for metric in self.metrics:
            try:
                scores[metric.name] = metric.compute(prediction, sample.reference or "", metadata=sample.metadata)
            except Exception as e:
                logger.error(f"Error computing metric {metric.name}: {e}")
                
        return EvalResult(
            sample_id=sample.id,
            input=input_text,
            prediction=prediction,
            reference=sample.reference,
            scores=scores,
            latency_ms=latency,
            metadata=sample.metadata
        )

    def _generate_report(self) -> EvalReport:
        """Aggregate results and generate the final report."""
        successful = [r for r in self.results if not r.error and r.scores]
        summary = {}
        
        if successful:
            # Get union of all metric names
            metric_names = set()
            for r in successful:
                metric_names.update(r.scores.keys())
                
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
            total_latency_ms=sum(r.latency_ms for r in self.results),
            total_tokens=self.cost_tracker.get_summary()
        )
