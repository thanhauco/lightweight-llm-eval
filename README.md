# Chrono Tyson (LLM Eval)

A lightweight, modular, and extensible evaluation framework for Large Language Models.

## Features

- **Multiple Providers**: OpenAI, Anthropic, Google Gemini, and Local models (Ollama, vLLM).
- **Extensible Metrics**: Exact Match, Semantic Similarity, BLEU, ROUGE, and LLM-as-Judge.
- **Flexible Loaders**: Support for JSON, JSONL, CSV, and HuggingFace datasets.
- **Async Execution**: Robust batch processing with configurable concurrency and rate limiting.
- **Rich Reporting**: Beautiful console output and interactive HTML reports with charts.
- **YAML Configuration**: Clean, declarative evaluation definitions.

## Quick Start

### Installation

```bash
pip install -e .
```

### Run an Evaluation

1. Prepare a dataset (e.g., `examples/qa_dataset.jsonl`):

```json
{ "question": "What is 1+1?", "answer": "2" }
```

2. Create a config (e.g., `configs/qa_eval.yaml`):

```yaml
name: "Math Test"
dataset:
  type: jsonl
  path: "./examples/qa_dataset.jsonl"
provider:
  type: openai
  model: "gpt-4o-mini"
metrics:
  - type: exact_match
```

3. Execute:

```bash
export OPENAI_API_KEY=your_key
llm-eval run configs/qa_eval.yaml

# Or for Gemini
export GOOGLE_API_KEY=your_key
llm-eval run configs/gemini_eval.yaml
```

## Advanced Usage

### LLM-as-Judge

Use another LLM to grade your model's performance:

```yaml
metrics:
  - type: llm_judge
    kwargs:
      criteria: "Is the answer helpful and polite?"
```

### Local Models

Evaluate models running locally via Ollama:

```yaml
provider:
  type: local
  model: "llama3"
  base_url: "http://localhost:11434/v1"
```

## Project Structure

- `llm_eval/core/`: Execution engine and configuration.
- `llm_eval/loaders/`: Data loading logic.
- `llm_eval/providers/`: LLM API adapters.
- `llm_eval/metrics/`: Evaluation scoring functions.
- `llm_eval/reporters/`: Result presentation (Console, HTML, JSON).

## License

MIT
