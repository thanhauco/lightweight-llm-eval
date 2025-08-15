import json
import os
from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from jinja2 import Template

app = FastAPI()

# Simple embedded template for the UI
UI_TEMPLATE = """
<!DOCTYPE html>
<html>
<head>
    <title>Eval Reviewer</title>
    <style>
        body { font-family: sans-serif; margin: 40px; background: #f4f4f9; }
        .sample { background: white; padding: 20px; margin-bottom: 20px; border-radius: 8px; box-shadow: 0 2px 5px rgba(0,0,0,0.1); }
        .score { font-weight: bold; color: #2563eb; }
        .controls { margin-top: 10px; }
        button { padding: 8px 15px; border: none; border-radius: 4px; cursor: pointer; }
        .up { background: #dcfce7; color: #166534; }
        .down { background: #fee2e2; color: #991b1b; }
    </style>
</head>
<body>
    <h1>Evaluation Result Reviewer</h1>
    <div id="samples">
        {% for sample in results.results %}
        <div class="sample">
            <h3>Sample {{ sample.sample_id }}</h3>
            <p><strong>Input:</strong> {{ sample.input }}</p>
            <p><strong>Prediction:</strong> {{ sample.prediction }}</p>
            <p><strong>Reference:</strong> {{ sample.reference }}</p>
            <div class="scores">
                {% for k, v in sample.scores.items() %}
                <span class="score">{{ k }}: {{ v|round(4) }}</span>
                {% endfor %}
            </div>
            <div class="controls">
                <button class="up">Correct ✅</button>
                <button class="down">Incorrect ❌</button>
            </div>
        </div>
        {% endfor %}
    </div>
</body>
</html>
"""

RESULTS_DATA = {}

@app.get("/", response_class=HTMLResponse)
async def get_ui():
    template = Template(UI_TEMPLATE)
    return template.render(results=RESULTS_DATA)

def run_ui(results_path: str):
    global RESULTS_DATA
    with open(results_path, "r") as f:
        RESULTS_DATA = json.load(f)
    
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
