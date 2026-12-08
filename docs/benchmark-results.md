# Benchmark: one worker, two threads, two processes

Machine: Windows 10, 4 CPU threads, Python 3.14.0, numpy 2.5.5.
Settings: 12 requests at once, 24-token prompts, 16 new tokens each, batch of up to 8, median of 3 runs. The tiny random-weight transformer, run through the engine directly (no network).

| Setup | Wall time | Tokens/s | Steps | Mean step | TTFT p50 | TTFT p95 | Compute per worker | In all-reduces per worker |
|---|---|---|---|---|---|---|---|---|
| 1 worker | 0.22 s | 856 | 32 | 6.79 ms | 14 ms | 145 ms | - | - |
| 2 threads | 0.68 s | 283 | 32 | 20.99 ms | 43 ms | 476 ms | 8.29 ms / 8.10 ms | 11.78 ms / 12.03 ms |
| 2 processes | 0.52 s | 368 | 32 | 16.08 ms | 37 ms | 365 ms | 7.58 ms / 7.58 ms | 7.38 ms / 7.39 ms |

Tokens identical on every run and every worker count: **yes**.

How to read it:

- Compute is the time a worker spent in its own maths each step; the all-reduce column is the time it spent inside all-reduces, which includes waiting for the slower worker.
- The workers share this machine's CPU, and the model is tiny, so the all-reduces and the hand-offs between workers can cost as much as, or more than, the maths they split. Two workers being slower here is expected, and says nothing about a real grid with separate machines and a large model.
- Threads hand work over in memory; processes pass each step's plan through queues and the all-reduce through shared memory, which costs more per step but lets the workers compute on separate cores without sharing one interpreter, and keeps a crashing worker from taking the engine down.
- What this does show is that the split is exact (same tokens) and that the communication cost is measurable.
