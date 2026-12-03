"""LLM evaluation harness with accuracy metrics, Pass@k estimation, and TTFT/ITL latency percentiles."""

from __future__ import annotations

import math
import statistics
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, List, Sequence


@dataclass
class EvalCase:
    case_id: str
    prompt: str
    expected: str


@dataclass
class InferenceSample:
    case_id: str
    prediction: str
    ttft_ms: float
    total_ms: float
    output_tokens: int


def percentile(values: Sequence[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * (p / 100.0)
    f = math.floor(k)
    c = math.ceil(k)
    if f == c:
        return round(ordered[int(k)], 2)
    return round(ordered[f] + (ordered[c] - ordered[f]) * (k - f), 2)


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased HumanEval estimator: 1 - C(n-c, k) / C(n, k)."""
    if n - c < k:
        return 1.0
    return round(1.0 - math.comb(n - c, k) / math.comb(n, k), 4)


def run_benchmark(
    model_name: str,
    cases: Sequence[EvalCase],
    infer_fn: Callable[[EvalCase], InferenceSample],
) -> Dict[str, object]:
    correct = 0
    ttfts: List[float] = []
    tps_list: List[float] = []
    for case in cases:
        sample = infer_fn(case)
        if sample.prediction.strip().lower() == case.expected.strip().lower():
            correct += 1
        ttfts.append(sample.ttft_ms)
        gen_ms = max(1.0, sample.total_ms - sample.ttft_ms)
        tps_list.append(sample.output_tokens / (gen_ms / 1000.0))

    n = max(1, len(cases))
    return {
        "model": model_name,
        "accuracy": round(correct / n, 4),
        "ttft_p50_ms": percentile(ttfts, 50),
        "ttft_p95_ms": percentile(ttfts, 95),
        "avg_tokens_per_sec": round(statistics.mean(tps_list) if tps_list else 0.0, 2),
    }


def format_markdown_leaderboard(results: Iterable[Dict[str, object]]) -> str:
    lines = [
        "| Model | Accuracy | TTFT P50 (ms) | TTFT P95 (ms) | Throughput (tok/s) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for r in results:
        lines.append(
            f"| {r['model']} | {float(r['accuracy']) * 100:.1f}% | {r['ttft_p50_ms']} | {r['ttft_p95_ms']} | {r['avg_tokens_per_sec']} |"
        )
    return "\n".join(lines)
