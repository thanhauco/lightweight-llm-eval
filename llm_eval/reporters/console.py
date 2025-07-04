from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from ..core.types import EvalReport
from ..core.registry import REPORTERS
import json
import os

@REPORTERS.register("console")
class ConsoleReporter:
    """Reporter for presenting results in the console."""
    
    def __init__(self):
        self.console = Console()

    def report(self, report: EvalReport):
        self.console.print(Panel(
            f"[bold blue]Evaluation Summary: {report.run_name}[/bold blue]\n"
            f"Timestamp: {report.timestamp}\n"
            f"Total Samples: {report.total_samples}\n"
            f"Successful: {report.successful_samples}\n"
            f"Total Latency: {report.total_latency_ms:.2f}ms",
            title="Summary",
            expand=False
        ))

        if report.summary:
            table = Table(title="Metrics")
            table.add_column("Metric", style="cyan")
            table.add_column("Mean", justify="right", style="green")
            table.add_column("Min", justify="right")
            table.add_column("Max", justify="right")
            table.add_column("Std Dev", justify="right")

            for name, stats in report.summary.items():
                table.add_row(
                    name,
                    f"{stats.mean:.4f}",
                    f"{stats.min:.4f}",
                    f"{stats.max:.4f}",
                    f"{stats.std_dev:.4f}"
                )
            
            self.console.print(table)
        
        self.console.print("\n[bold]Sample Results (First 5):[/bold]")
        for i, res in enumerate(report.results[:5]):
            self.console.print(f"\n[dim]Sample {i+1}[/dim]")
            self.console.print(f"[bold]Input:[/bold] {res.input[:100]}...")
            if res.error:
                self.console.print(f"[red]Error: {res.error}[/red]")
            else:
                self.console.print(f"[bold]Prediction:[/bold] [green]{res.prediction[:100]}...[/green]")
                self.console.print(f"[bold]Reference:[/bold] {res.reference[:100] if res.reference else 'N/A'}...")
                self.console.print(f"[bold]Scores:[/bold] {json.dumps(res.scores, indent=2)}")
        
        if len(report.results) > 5:
            self.console.print(f"\n... and {len(report.results) - 5} more results available in full report.")
