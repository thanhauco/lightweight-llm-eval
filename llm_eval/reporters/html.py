import os
import json
from datetime import datetime
from jinja2 import Template
from ..core.types import EvalReport
from ..core.registry import REPORTERS

@REPORTERS.register("html")
class HtmlReporter:
    """Reporter for generating interactive HTML reports."""
    
    TEMPLATE = """
    <!DOCTYPE html>
    <html lang="en">
    <head>
        <meta charset="UTF-8">
        <meta name="viewport" content="width=device-width, initial-scale=1.0">
        <title>Eval Report: {{ report.run_name }}</title>
        <script src="https://cdn.jsdelivr.net/npm/chart.js"></script>
        <style>
            body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; line-height: 1.6; color: #333; max-width: 1200px; margin: 0 auto; padding: 20px; background: #f9f9f9; }
            .header { background: #fff; padding: 20px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 20px; }
            .summary-cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(200px, 1fr)); gap: 20px; margin-bottom: 20px; }
            .card { background: #fff; padding: 15px; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); text-align: center; }
            .card h3 { margin: 0; font-size: 0.9em; color: #666; text-transform: uppercase; }
            .card p { margin: 10px 0 0; font-size: 1.5em; font-weight: bold; color: #2563eb; }
            .metrics-table { width: 100%; border-collapse: collapse; background: #fff; border-radius: 8px; overflow: hidden; box-shadow: 0 1px 3px rgba(0,0,0,0.05); margin-bottom: 20px; }
            .metrics-table th, .metrics-table td { padding: 12px 15px; text-align: left; border-bottom: 1px solid #eee; }
            .metrics-table th { background: #f8fafc; font-weight: 600; }
            .sample { background: #fff; padding: 20px; border-radius: 8px; border-left: 4px solid #2563eb; margin-bottom: 15px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); }
            .sample h4 { margin-top: 0; }
            .pre { background: #f1f5f9; padding: 10px; border-radius: 4px; overflow-x: auto; white-space: pre-wrap; font-family: monospace; font-size: 0.9em; }
            .label { font-weight: bold; display: block; margin-top: 10px; margin-bottom: 5px; color: #64748b; font-size: 0.8em; text-transform: uppercase; }
            .score-badge { display: inline-block; padding: 2px 8px; border-radius: 12px; font-size: 0.8em; font-weight: bold; background: #dcfce7; color: #166534; }
            .chart-container { background: #fff; padding: 20px; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.05); margin-bottom: 20px; height: 400px; }
        </style>
    </head>
    <body>
        <div class="header">
            <h1>Evaluation Report: {{ report.run_name }}</h1>
            <p>Generated at: {{ timestamp }}</p>
        </div>

        <div class="summary-cards">
            <div class="card">
                <h3>Total Samples</h3>
                <p>{{ report.total_samples }}</p>
            </div>
            <div class="card">
                <h3>Success Rate</h3>
                <p>{{ (report.successful_samples / report.total_samples * 100) | round(1) }}%</p>
            </div>
            <div class="card">
                <h3>Avg Latency</h3>
                <p>{{ (report.total_latency_ms / report.total_samples) | round(2) }}ms</p>
            </div>
        </div>

        <div class="chart-container">
            <canvas id="metricsChart"></canvas>
        </div>

        <table class="metrics-table">
            <thead>
                <tr>
                    <th>Metric</th>
                    <th>Mean Score</th>
                    <th>Min</th>
                    <th>Max</th>
                    <th>Std Dev</th>
                </tr>
            </thead>
            <tbody>
                {% for name, stats in report.summary.items() %}
                <tr>
                    <td>{{ name }}</td>
                    <td><strong>{{ stats.mean | round(4) }}</strong></td>
                    <td>{{ stats.min | round(4) }}</td>
                    <td>{{ stats.max | round(4) }}</td>
                    <td>{{ stats.std_dev | round(4) }}</td>
                </tr>
                {% endfor %}
            </tbody>
        </table>

        <h2>Sample Results</h2>
        {% for res in report.results %}
        <div class="sample">
            <h4>Sample ID: {{ res.sample_id }}</h4>
            <span class="label">Input:</span>
            <div class="pre">{{ res.input }}</div>
            
            <span class="label">Prediction:</span>
            <div class="pre">{{ res.prediction }}</div>
            
            {% if res.reference %}
            <span class="label">Reference:</span>
            <div class="pre">{{ res.reference }}</div>
            {% endif %}
            
            <span class="label">Scores:</span>
            <div>
                {% for m, s in res.scores.items() %}
                <span class="score-badge">{{ m }}: {{ s | round(4) }}</span>
                {% endfor %}
            </div>
        </div>
        {% endfor %}

        <script>
            const ctx = document.getElementById('metricsChart').getContext('2d');
            const data = {
                labels: {{ metric_names | tojson }},
                datasets: [{
                    label: 'Mean Metric Scores',
                    data: {{ metric_values | tojson }},
                    backgroundColor: 'rgba(37, 99, 235, 0.5)',
                    borderColor: 'rgb(37, 99, 235)',
                    borderWidth: 1
                }]
            };
            new Chart(ctx, {
                type: 'bar',
                data: data,
                options: {
                    responsive: true,
                    maintainAspectRatio: false,
                    scales: {
                        y: { beginAtZero: true, max: 1.0 }
                    }
                }
            });
        </script>
    </body>
    </html>
    """

    def report(self, report: EvalReport, output_path: str):
        template = Template(self.TEMPLATE)
        
        metric_names = list(report.summary.keys())
        metric_values = [stats.mean for stats in report.summary.values()]
        
        html_content = template.render(
            report=report,
            timestamp=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            metric_names=metric_names,
            metric_values=metric_values
        )
        
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w") as f:
            f.write(html_content)
