import typer
import asyncio
from typing import Optional
import os

from .core.config import EvalConfig
from .core.runner import EvalRunner
from .core.registry import LOADERS, PROVIDERS, METRICS
from .reporters.console import ConsoleReporter
from .reporters.html import HtmlReporter

# Import all plugins to ensure they are registered
from .loaders import json_loader, csv_loader, hf_loader
from .providers import openai, anthropic, local, google
from .metrics import exact_match, semantic, bleu, rouge, llm_judge, code

app = typer.Typer(help="LLM Evaluation Framework")

@app.command()
def run(
    config_path: str = typer.Argument(..., help="Path to evaluation config YAML"),
    openai_key: Optional[str] = typer.Option(None, "--openai-key", envvar="OPENAI_API_KEY"),
    google_key: Optional[str] = typer.Option(None, "--google-key", envvar="GOOGLE_API_KEY")
):
    """Run an evaluation based on the provided configuration."""
    if openai_key:
        os.environ["OPENAI_API_KEY"] = openai_key
    if google_key:
        os.environ["GOOGLE_API_KEY"] = google_key

    config = EvalConfig.from_yaml(config_path)
    
    # Initialize components using Registries
    loader = LOADERS.create(
        config.dataset.type,
        path=config.dataset.path,
        input_field=config.dataset.input_field,
        output_field=config.dataset.output_field,
        limit=config.dataset.limit,
        **config.dataset.kwargs
    )

    provider = PROVIDERS.create(
        config.provider.type,
        model=config.provider.model,
        temperature=config.provider.temperature,
        max_tokens=config.provider.max_tokens,
        **config.provider.kwargs
    )

    metrics = []
    for m_cfg in config.metrics:
        # Special handling for LLM Judge which needs a provider
        if m_cfg.type == "llm_judge":
            judge_provider_cfg = m_cfg.kwargs.get("judge_provider")
            if judge_provider_cfg:
                # If nested config provided, create specific provider
                # For simplicity, we assume 'provider' is used if not specified
                pass
            m_cfg.kwargs["judge_provider"] = provider
            
        metrics.append(METRICS.create(m_cfg.type, **m_cfg.kwargs))

    runner = EvalRunner(config, loader, provider, metrics)
    
    async def _run():
        report = await runner.run()
        reporter = ConsoleReporter()
        reporter.report(report)
        
        if "json" in config.output.formats:
            os.makedirs(config.output.path, exist_ok=True)
            output_file = os.path.join(config.output.path, f"{config.name.replace(' ', '_').lower()}_results.json")
            with open(output_file, "w") as f:
                f.write(report.json(indent=2))
            typer.echo(f"JSON report saved to: {output_file}")
            
        if "html" in config.output.formats:
            os.makedirs(config.output.path, exist_ok=True)
            output_file = os.path.join(config.output.path, f"{config.name.replace(' ', '_').lower()}_report.html")
            html_reporter = HtmlReporter()
            html_reporter.report(report, output_file)
            typer.echo(f"HTML report saved to: {output_file}")

    asyncio.run(_run())

@app.command()
def validate(config_path: str):
    """Validate an evaluation configuration file."""
    try:
        config = EvalConfig.from_yaml(config_path)
        typer.echo(f"Config '{config.name}' is valid!")
    except Exception as e:
        typer.echo(f"Invalid config: {e}", err=True)
        raise typer.Exit(1)

if __name__ == "__main__":
    app()
