import typer
import asyncio
from typing import Optional
from .core.config import EvalConfig
from .core.runner import EvalRunner
from .loaders.json_loader import JsonLoader
from .providers.openai import OpenAIProvider
from .metrics.exact_match import ExactMatch
from .metrics.semantic import SemanticSimilarity
from .reporters.console import ConsoleReporter
import os

app = typer.Typer(help="LLM Evaluation Framework")

@app.command()
def run(
    config_path: str = typer.Argument(..., help="Path to evaluation config YAML"),
    openai_key: Optional[str] = typer.Option(None, "--openai-key", envvar="OPENAI_API_KEY")
):
    """Run an evaluation based on the provided configuration."""
    if openai_key:
        os.environ["OPENAI_API_KEY"] = openai_key

    config = EvalConfig.from_yaml(config_path)
    
    # Initialize components based on config
    # For now, we hardcode some initialization logic for Phase 2
    # In Phase 3, we'll implement a proper factory/registry system
    
    if config.dataset.type in ["json", "jsonl"]:
        loader = JsonLoader(
            path=config.dataset.path,
            input_field=config.dataset.input_field,
            output_field=config.dataset.output_field,
            limit=config.dataset.limit
        )
    else:
        typer.echo(f"Unsupported dataset type: {config.dataset.type}", err=True)
        raise typer.Exit(1)

    if config.provider.type == "openai":
        provider = OpenAIProvider(
            model=config.provider.model,
            temperature=config.provider.temperature,
            max_tokens=config.provider.max_tokens,
            **config.provider.kwargs
        )
    else:
        typer.echo(f"Unsupported provider type: {config.provider.type}", err=True)
        raise typer.Exit(1)

    metrics = []
    for m_cfg in config.metrics:
        if m_cfg.type == "exact_match":
            metrics.append(ExactMatch(**m_cfg.kwargs))
        elif m_cfg.type == "semantic_similarity":
            metrics.append(SemanticSimilarity(**m_cfg.kwargs))
        else:
            typer.echo(f"Warning: Unsupported metric type {m_cfg.type}")

    runner = EvalRunner(config, loader, provider, metrics)
    
    async def _run():
        report = await runner.run()
        reporter = ConsoleReporter()
        reporter.report(report)
        
        # Save JSON report if requested
        if "json" in config.output.formats:
            os.makedirs(config.output.path, exist_ok=True)
            output_file = os.path.join(config.output.path, f"{config.name.replace(' ', '_').lower()}_results.json")
            with open(output_file, "w") as f:
                f.write(report.json(indent=2))
            typer.echo(f"\nFull report saved to: {output_file}")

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
