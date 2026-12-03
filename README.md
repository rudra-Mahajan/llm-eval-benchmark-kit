# 📊 LLM Eval & Latency Benchmark Kit

Lightweight evaluation harness for **foundation model accuracy**, **HumanEval unbiased `Pass@k`**, and **streaming inference telemetry** (TTFT P50/P95 & Tokens/sec).

## Features
- Exact-match & task runner abstraction for custom model endpoints (vLLM, Ollama, OpenAI-compatible)
- Exact unbiased `Pass@k` combinatorial estimator
- Markdown leaderboard table generator for CI regression tracking

## Quickstart
```bash
pip install -r requirements.txt
pytest -v
```
