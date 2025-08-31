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
from .metrics import exact_match, semantic, bleu, rouge, llm_judge, code, rag

app = typer.Typer(help="Lightweight LLM Eval Framework")

@app.command()
def list_providers():
    """List all registered LLM providers."""
    typer.echo("Registered Providers:")
    for key in PROVIDERS.list():
        typer.echo(f"  - {key}")

@app.command()
def list_metrics():
    """List all registered evaluation metrics."""
    typer.echo("Registered Metrics:")
    for key in METRICS.list():
        typer.echo(f"  - {key}")

@app.command()
def list_loaders():
    """List all registered data loaders."""
    typer.echo("Registered Loaders:")
    for key in LOADERS.list():
        typer.echo(f"  - {key}")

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
        # Special handling for metrics that need a judge
        if m_cfg.type in ["llm_judge", "faithfulness", "context_precision"]:
            m_cfg.kwargs["judge"] = provider # Use current provider as judge for simplicity
            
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

@app.command()
def verify(
    results_path: str = typer.Argument(..., help="Path to results JSON"),
    thresholds_path: str = typer.Argument(..., help="Path to thresholds YAML/JSON")
):
    """Verify evaluation results against provided thresholds (CI/CD utility)."""
    import json
    import yaml
    
    with open(results_path, "r") as f:
        results = json.load(f)
    
    with open(thresholds_path, "r") as f:
        if thresholds_path.endswith(".yaml") or thresholds_path.endswith(".yml"):
            thresholds = yaml.safe_load(f)
        else:
            thresholds = json.load(f)
            
    summary = results.get("summary", {})
    failed = []
    
    for metric, min_score in thresholds.items():
        if metric not in summary:
            typer.echo(f"Warning: Metric '{metric}' not found in results.", err=True)
            continue
            
        actual_score = summary[metric]["mean"]
        if actual_score < min_score:
            failed.append(f"{metric}: expected >= {min_score}, got {actual_score:.4f}")
            
    if failed:
        typer.echo("❌ Verification failed:")
        for msg in failed:
            typer.echo(f"  - {msg}")
        raise typer.Exit(1)
    else:
        typer.echo("✅ All metrics passed thresholds!")

@app.command()
def review(
    results_path: str = typer.Argument(..., help="Path to evaluation results JSON")
):
    """Launch the interactive result reviewer (local web UI)."""
    from .reporters.ui import run_ui
    typer.echo(f"Starting review UI for: {results_path}")
    run_ui(results_path)

if __name__ == "__main__":
    app()
