"""Run the same requests on one worker, two thread workers and two process workers, and report what happened.

    python scripts/benchmark.py
    python scripts/benchmark.py --clients 16 --max-new 24 --repeats 3 --out docs/benchmark-results.md

For each setup it builds a fresh engine on the real tiny transformer (`--model tiny`), sends
the same prompts, and measures, from the engine's own step events: time per step, tokens per second
for the whole run, time to first token, and (with two workers) how long each worker spent computing
and how long inside all-reduces. It also checks that both runs produced exactly the same tokens.

The engine is used directly, with no network, so the numbers do not include the gateway. The workers
share whatever CPU this machine has (as threads of this process, or as processes): read the numbers as
a measurement of the splitting and the communication, not as a promise of a speed-up. The report says
which machine produced them.
"""
import argparse
import asyncio
import os
import platform
import random
import statistics
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from grid.gateway import build_engine  # noqa: E402
from grid.tinymodel import tiny_config  # noqa: E402


def percentile(values, q):
    ordered = sorted(values)
    if not ordered:
        return None
    pos = (len(ordered) - 1) * q / 100
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (pos - low)


def make_prompts(clients, prompt_len, vocab, seed=0):
    rng = random.Random(seed)
    return [[rng.randrange(vocab) for _ in range(prompt_len)] for _ in range(clients)]


async def run_once(workers, backend, prompts, max_new, batch):
    """One fresh engine, all prompts at once. Returns the measurements of this run."""
    engine = build_engine(blocks=256, model="tiny", workers=workers, backend=backend, max_batch_size=batch,
                          max_waiting=max(64, len(prompts)))
    await engine.start()
    feed = engine.subscribe(maxsize=100000)
    try:
        warm = await engine.submit(len(prompts[0]), 2, prompt_ids=prompts[0]).result()   # first-call costs
        assert warm["status"] == "done", warm
        while not feed.empty():
            feed.get_nowait()

        started = time.perf_counter()
        first, finish = {}, {}
        tokens = {}

        async def consume(index, job):
            async for event in job.events():
                if event["type"] == "token":
                    first.setdefault(index, time.perf_counter() - started)
                    tokens.setdefault(index, []).append(event["token"])
                else:
                    finish[index] = (event["type"], time.perf_counter() - started)

        jobs = [engine.submit(len(p), max_new, prompt_ids=p) for p in prompts]
        await asyncio.gather(*(consume(i, job) for i, job in enumerate(jobs)))
        wall = time.perf_counter() - started
        bad = [kind for kind, _ in finish.values() if kind != "done"]
        if bad:
            raise RuntimeError(f"{len(bad)} requests did not finish: {bad[:3]}")

        steps = []
        while not feed.empty():
            event = feed.get_nowait()
            if event["type"] == "step":
                steps.append(event)
    finally:
        engine.unsubscribe(feed)
        await engine.stop()

    produced = sum(len(t) for t in tokens.values())
    result = {"workers": workers, "backend": backend, "wall_s": wall, "tokens": produced, "tokens_per_s": produced / wall,
              "steps": len(steps), "step_ms": statistics.mean(s["ms"] for s in steps),
              "ttft_ms": [1000 * first[i] for i in sorted(first)],
              "outputs": [tokens[i] for i in range(len(prompts))]}
    timed = [s["workers"] for s in steps if "workers" in s]
    if timed:
        count = len(timed[0]["compute_ms"])
        result["compute_ms"] = [statistics.mean(t["compute_ms"][r] for t in timed) for r in range(count)]
        result["reduce_ms"] = [statistics.mean(t["reduce_ms"][r] for t in timed) for r in range(count)]
    return result


SETUPS = (("1 worker", 1, "thread"), ("2 threads", 2, "thread"), ("2 processes", 2, "process"))


def benchmark(clients=12, prompt_len=24, max_new=16, batch=8, repeats=3, setups=SETUPS):
    """Every setup, `repeats` times each; the run with the median tokens per second represents it."""
    vocab = tiny_config()["vocab"]
    prompts = make_prompts(clients, prompt_len, vocab)
    cases = {}
    for label, workers, backend in setups:
        runs = [asyncio.run(run_once(workers, backend, prompts, max_new, batch)) for _ in range(repeats)]
        runs.sort(key=lambda r: r["tokens_per_s"])
        cases[label] = {"median": runs[len(runs) // 2], "all": runs}
    outputs = [case["median"]["outputs"] for case in cases.values()]
    identical = all(o == outputs[0] for o in outputs[1:]) and all(
        run["outputs"] == outputs[0] for case in cases.values() for run in case["all"])
    return {"settings": {"clients": clients, "prompt_len": prompt_len, "max_new": max_new, "batch": batch,
                         "repeats": repeats},
            "cases": cases, "identical": identical, "machine": machine_description()}


def machine_description():
    return {"cpu_threads": os.cpu_count(), "processor": platform.processor() or platform.machine(),
            "os": f"{platform.system()} {platform.release()}", "python": platform.python_version(),
            "numpy": np.__version__}


def render(report):
    s, m = report["settings"], report["machine"]
    lines = ["# Benchmark: one worker, two threads, two processes", "",
             f"Machine: {m['os']}, {m['cpu_threads']} CPU threads, Python {m['python']}, numpy {m['numpy']}.",
             f"Settings: {s['clients']} requests at once, {s['prompt_len']}-token prompts, {s['max_new']} new tokens each, "
             f"batch of up to {s['batch']}, median of {s['repeats']} runs. The tiny random-weight transformer, run through "
             "the engine directly (no network).", "",
             "| Setup | Wall time | Tokens/s | Steps | Mean step | TTFT p50 | TTFT p95 | Compute per worker | In all-reduces per worker |",
             "|---|---|---|---|---|---|---|---|---|"]
    for label, case in report["cases"].items():
        r = case["median"]
        compute = " / ".join(f"{x:.2f} ms" for x in r.get("compute_ms", [])) or "-"
        reduce = " / ".join(f"{x:.2f} ms" for x in r.get("reduce_ms", [])) or "-"
        lines.append(f"| {label} | {r['wall_s']:.2f} s | {r['tokens_per_s']:.0f} | {r['steps']} | {r['step_ms']:.2f} ms | "
                     f"{percentile(r['ttft_ms'], 50):.0f} ms | {percentile(r['ttft_ms'], 95):.0f} ms | {compute} | {reduce} |")
    lines += ["", f"Tokens identical on every run and every worker count: **{'yes' if report['identical'] else 'NO'}**.", "",
              "How to read it:", "",
              "- Compute is the time a worker spent in its own maths each step; the all-reduce column is the time it spent inside "
              "all-reduces, which includes waiting for the slower worker.",
              "- The workers share this machine's CPU, and the model is tiny, so the all-reduces and the hand-offs between workers "
              "can cost as much as, or more than, the maths they split. Two workers being slower here is expected, and says "
              "nothing about a real grid with separate machines and a large model.",
              "- Threads hand work over in memory; processes pass each step's plan through queues and the all-reduce through shared "
              "memory, which costs more per step but lets the workers compute on separate cores without sharing one interpreter, "
              "and keeps a crashing worker from taking the engine down.",
              "- What this does show is that the split is exact (same tokens) and that the communication cost is measurable.", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description="Compare one worker, two thread workers and two process workers on the tiny model.")
    parser.add_argument("--clients", type=int, default=12)
    parser.add_argument("--prompt-len", type=int, default=24)
    parser.add_argument("--max-new", type=int, default=16)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--out", metavar="FILE", help="also write the report to this Markdown file")
    args = parser.parse_args()
    report = benchmark(args.clients, args.prompt_len, args.max_new, args.batch, args.repeats)
    text = render(report)
    print(text)
    if args.out:
        with open(args.out, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(text)
    return 0 if report["identical"] else 1


if __name__ == "__main__":
    sys.exit(main())
