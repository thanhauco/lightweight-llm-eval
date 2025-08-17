from rich.live import Live
from rich.table import Table
from rich.panel import Panel
from rich.layout import Layout
from rich.console import Console
from datetime import datetime
from typing import Dict, Any, List

class LiveDashboard:
    """Real-time terminal dashboard for monitoring active evaluations."""
    
    def __init__(self, run_name: str, total_samples: int):
        self.console = Console()
        self.run_name = run_name
        self.total_samples = total_samples
        self.processed = 0
        self.successful = 0
        self.errors = 0
        self.latest_results: List[Dict[str, Any]] = []
        self.start_time = datetime.now()
        self.metrics_summary: Dict[str, List[float]] = {}

    def update(self, result: Any):
        self.processed += 1
        if result.error:
            self.errors += 1
        else:
            self.successful += 1
            for metric, score in result.scores.items():
                if metric not in self.metrics_summary:
                    self.metrics_summary[metric] = []
                self.metrics_summary[metric].append(score)
        
        # Keep last 3 results
        self.latest_results.append({
            "id": result.sample_id,
            "input": result.input[:40] + "...",
            "status": "✅" if not result.error else "❌",
            "latency": f"{result.latency_ms:.0f}ms"
        })
        self.latest_results = self.latest_results[-3:]

    def _generate_layout(self) -> Layout:
        layout = Layout()
        layout.split_column(
            Layout(name="header", size=3),
            Layout(name="main"),
            Layout(name="footer", size=7)
        )
        
        # Header
        elapsed = datetime.now() - self.start_time
        layout["header"].update(Panel(
            f"[bold blue]Evaluating: {self.run_name}[/bold blue] | Elapsed: {str(elapsed).split('.')[0]}",
            border_style="blue"
        ))
        
        # Main - Statistics
        table = Table(title="Progress Statistics", expand=True)
        table.add_column("Category", style="cyan")
        table.add_column("Value", justify="right")
        
        table.add_row("Total Samples", str(self.total_samples))
        table.add_row("Processed", str(self.processed))
        table.add_row("Successful", f"[green]{self.successful}[/green]")
        table.add_row("Errors", f"[red]{self.errors}[/red]")
        
        if self.metrics_summary:
            import statistics
            for metric, scores in self.metrics_summary.items():
                mean = statistics.mean(scores) if scores else 0
                table.add_row(f"Avg {metric}", f"{mean:.4f}")

        layout["main"].update(table)
        
        # Footer - Activity Log
        log_table = Table(title="Live Activity (Last 3)", expand=True)
        log_table.add_column("Sample ID")
        log_table.add_column("Input Pref")
        log_table.add_column("Latency")
        log_table.add_column("Status")
        
        for res in self.latest_results:
            log_table.add_row(res["id"], res["input"], res["latency"], res["status"])
            
        layout["footer"].update(log_table)
        return layout

    def get_renderable(self):
        return self._generate_layout()
