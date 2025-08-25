# Implementation Plan: Lightweight LLM Eval Framework

This document outlines the phased development of the **Lightweight LLM Eval** Framework, a lightweight and extensible tool for benchmarking Large Language Models.

## Phase 1: Foundation & Data Modeling

- [x] **Project Scaffolding**: Setup `pyproject.toml`, `.gitignore`, and directory structure.
- [x] **Core Types**: Define `EvalSample`, `EvalResult`, and `EvalReport` using Pydantic.
- [x] **Configuration System**: Implement YAML-based configuration with environment variable interpolation.

## Phase 2: Core Data & Inference

- [x] **Plugin Registry**: Create a global `Registry` system for modular component management.
- [x] **Data Loaders**: Implement `JsonLoader` (JSON/JSONL) and `CsvLoader`.
- [x] **Provider Interface**: Define abstract `LLMProvider` and implement `OpenAIProvider`.
- [x] **Async Runner**: Develop the core execution engine with concurrency control.

## Phase 3: Extended Metrics & Providers

- [x] **Standard Metrics**: Implement `ExactMatch`, `BLEU`, and `ROUGE`.
- [x] **Semantic Evaluation**: Add `SemanticSimilarity` using sentence-transformers.
- [x] **Multi-Provider Support**: Add `AnthropicProvider` (Claude) and `LocalProvider` (Ollama/vLLM).
- [x] **Rich CLI**: Build the `Typer` CLI with `run`, `validate`, and listing commands.

## Phase 4: Advanced qualitative Evals

- [x] **LLM-as-Judge**: Implement the `LLMJudge` metric for qualitative grading using a second LLM.
- [x] **Interactive Reporting**: Develop an `HtmlReporter` with Chart.js for data visualization.
- [x] **Console UI**: Enhance terminal output with `rich` tables and progress bars.

## Phase 5: Reliability & Sophistication

- [x] **Prompt Templating**: Integrate Jinja2 for dynamic prompt construction and metadata injection.
- [x] **Multi-turn Chat**: Update `EvalSample` and Runner to support conversational history.
- [x] **Code Evals**: Add specialized metrics for `python_syntax_check` and `code_execution`.
- [x] **Robustness**: Implement exponential backoff retry logic and safe metric aggregation.

## Phase 6: Ecosystem Expansion (Gemini)

- [x] **Google Gemini Support**: Implement `GeminiProvider` using the `google-generativeai` SDK.
- [x] **Environment Integration**: Add CLI flags and secret management for multiple API keys.
- [x] **Final Polish**: Comprehensive README update and example configurations for all scenarios.

## Phase 7: Advanced Governance & RAG Specialization

- [x] **Completion Caching**: Implement SQLite-based caching to avoid redundant API calls and save costs.
- [x] **Cost & Token Estimation**: Add real-time tracking and pre-run estimation for token usage and USD costs.
- [x] **RAG Metrics**: Implement Faithfulness and Context Precision metrics for specialized RAG evaluation.
- [x] **Prompt Perturbation**: Automated robustness testing via input variants (typos, casing, etc.).
- [x] **Interactive Dashboard**: A live terminal-based progress board for real-time monitoring.

---

\_Created and maintained by Thanh Vu
