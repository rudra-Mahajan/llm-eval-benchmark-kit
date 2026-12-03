from eval_harness import EvalCase, InferenceSample, format_markdown_leaderboard, pass_at_k, run_benchmark


def test_pass_at_k_and_benchmark_leaderboard():
    assert pass_at_k(10, 2, 1) == 0.2
    cases = [
        EvalCase("c1", "2+2", "4"),
        EvalCase("c2", "3*5", "15"),
    ]
    res = run_benchmark(
        "Qwen-2.5-7B",
        cases,
        lambda c: InferenceSample(c.case_id, c.expected, ttft_ms=14.0, total_ms=114.0, output_tokens=10),
    )
    assert res["accuracy"] == 1.0
    assert res["avg_tokens_per_sec"] == 100.0
    md = format_markdown_leaderboard([res])
    assert "Qwen-2.5-7B" in md
