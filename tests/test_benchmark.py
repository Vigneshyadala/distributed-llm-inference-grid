import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location("benchmark", Path(__file__).resolve().parents[1] / "scripts" / "benchmark.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


def test_percentile():
    assert benchmark.percentile([], 50) is None
    assert benchmark.percentile([3], 95) == 3
    assert benchmark.percentile([1, 2, 3, 4], 50) == 2.5


def test_prompts_are_repeatable_and_in_range():
    a = benchmark.make_prompts(5, 7, 96)
    assert a == benchmark.make_prompts(5, 7, 96) and a != benchmark.make_prompts(5, 7, 96, seed=1)
    assert len(a) == 5 and all(len(p) == 7 and all(0 <= t < 96 for t in p) for p in a)


def test_every_setup_gives_identical_tokens_and_a_readable_report():
    report = benchmark.benchmark(clients=4, prompt_len=5, max_new=4, batch=3, repeats=1)
    assert report["identical"] is True
    one, two = report["cases"]["1 worker"]["median"], report["cases"]["2 threads"]["median"]
    procs = report["cases"]["2 processes"]["median"]
    assert one["tokens"] == two["tokens"] == procs["tokens"] == 16
    assert procs["backend"] == "process" and len(procs["compute_ms"]) == 2
    assert "compute_ms" not in one and len(two["compute_ms"]) == len(two["reduce_ms"]) == 2
    assert two["steps"] > 0 and two["wall_s"] > 0
    text = benchmark.render(report)
    assert text.startswith("# Benchmark: one worker, two threads, two processes")
    assert "| 1 worker |" in text and "| 2 threads |" in text and "| 2 processes |" in text and "identical on every run and every worker count: **yes**" in text
