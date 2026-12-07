# Benchmark: one worker and two

Machine: Windows 10, 4 CPU threads, Python 3.14.0, numpy 2.5.5.
Settings: 12 requests at once, 24-token prompts, 16 new tokens each, batch of up to 8, median of 3 runs. The tiny random-weight transformer, run through the engine directly (no network).

| Workers | Wall time | Tokens/s | Steps | Mean step | TTFT p50 | TTFT p95 | Compute per worker | In all-reduces per worker |
|---|---|---|---|---|---|---|---|---|
| 1 | 0.21 s | 914 | 32 | 6.37 ms | 13 ms | 143 ms | - | - |
| 2 | 0.68 s | 282 | 32 | 21.04 ms | 50 ms | 477 ms | 8.56 ms / 8.65 ms | 11.80 ms / 11.30 ms |

Tokens identical on every run and every worker count: **yes**.

How to read it:

- Compute is the time a worker spent in its own maths each step; the all-reduce column is the time it spent inside all-reduces, which includes waiting for the slower worker.
- The workers are threads of one process and share this machine's CPU, and the model is tiny, so the all-reduces and the thread hand-offs can cost as much as, or more than, the maths they split. Two workers being slower here is expected, and says nothing about a real grid with separate machines and a large model.
- What this does show is that the split is exact (same tokens) and that the communication cost is measurable.
