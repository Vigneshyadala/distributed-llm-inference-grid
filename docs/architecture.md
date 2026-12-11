# Architecture (as built)

This is the architecture of the Distributed Memory Grid as it stands on 11 December: what exists and is
tested, how the parts fit together, why they are shaped this way, and what is not built yet. Where the
text says "design intent", it describes something that is not built.

## In one picture

```mermaid
flowchart LR
    client([client]) -- "HTTP / WebSocket" --> gateway
    subgraph engine_process [one Python process]
        gateway[gateway<br/>FastAPI] -- submit --> engine[engine loop<br/>asyncio]
        engine -- "next_step / complete_step" --> scheduler[scheduler<br/>continuous batching]
        scheduler --- cache[(paged KV cache<br/>block pool)]
        engine -- "execute(plan) in a thread" --> model
        subgraph model [tensor-parallel model]
            w0[worker 0<br/>half of the heads]
            w1[worker 1<br/>half of the heads]
            w0 <-- "all-reduce<br/>2 per layer" --> w1
        end
    end
    engine -- "events (WebSocket)" --> dashboard([dashboard])
    gateway -- "tokens" --> client
```

## What is built, and where

| Part | Code | Status |
|------|------|--------|
| Master and workers over gRPC (`Hello`, `Ping`, topology check) | `master.py`, `worker.py`, `rpc/`, `proto/` | built; control messages only |
| Weight loading with memory-mapping and shard plan | `weights.py` | built, tested on a tiny checkpoint |
| Tensor-parallel layers, MLP and attention blocks | `tp.py`, `blocks.py`, `ops.py` | built; numpy and torch (gloo) |
| Paged KV cache | `kvcache.py` | built |
| Continuous-batching scheduler | `scheduler.py` | built |
| Engine loop, back-pressure, failure isolation | `engine.py` | built |
| HTTP and WebSocket gateway, event feed | `gateway.py` | built |
| Live dashboard | `web/` | built |
| A real transformer behind the engine | `model.py` (`TransformerModel`) | built; tiny random-weight model |
| Tensor-parallel workers inside the engine | `model.py` (`TensorParallelModel`) | built; two threads in one process |
| Workers as separate OS processes inside the engine | `procmodel.py` (`ProcessTensorParallelModel`) | built; `--backend process`, see [process-workers.md](process-workers.md) |
| Workers on separate machines inside the engine | | **not built** |
| A real checkpoint (Qwen2.5-0.5B) and its tokenizer | | **not built** |
| Docker image and a Docker Swarm stack (one gateway service) | `Dockerfile`, `deploy/stack.yml` | built, run and smoke-tested on Windows with Docker Desktop (single node); see [deployment.md](deployment.md) |
| NCCL backend | | switchable in design, **cannot be run on this hardware** |

## A request, from start to finish

1. The client sends a prompt to `POST /v1/generate` or opens the WebSocket `/v1/stream`. The gateway turns
   the prompt into token ids (a stand-in tokenizer for now) and asks the engine to queue it. A request that
   could never fit in the cache gets HTTP 413; if too many are already waiting, 503 with `Retry-After`.
2. The engine loop asks the scheduler for the next step. The scheduler admits waiting requests in arrival
   order while the cache can hold their whole reply, and returns a plan: which requests prefill (their
   whole prompt goes in) and which decode (one more token each).
3. The engine runs `execute(plan)` in a worker thread so the loop stays free to accept requests. The model
   returns one token per request. The scheduler records them, finishes the requests that are done and gives
   their blocks back.
4. Each client receives its tokens as events as soon as the step completes. Every step is also published on
   the event feed, which the dashboard draws.

A step in which the model raises an error fails only the requests in that step (their blocks are freed);
the engine and everyone else carry on.

## Tensor parallelism

Linear layers are split in pairs so a block needs one communication, not one per layer:

- **Column-parallel** layers (`q/k/v_proj`, `gate_proj`, `up_proj`) keep a block of the output rows. They
  need the full input and communicate with nobody.
- **Row-parallel** layers (`o_proj`, `down_proj`) keep a block of the input columns and produce a partial
  result of full size. The partial results are summed by an all-reduce, and the bias is added once after it.

Attention is cut on whole-head boundaries, so each worker owns whole query heads and whole key/value
heads and runs their attention locally. A model whose heads do not divide by the number of workers is
refused with a clear error (Qwen2.5-0.5B has 14 query and 2 key/value heads, so it runs on 1 or 2 workers).

The communication group is a small interface with three implementations: `SoloGroup` (one worker),
`ThreadGroup` (workers as threads, used inside the engine and in tests) and `TorchGroup` (worker
processes through `torch.distributed` with the gloo backend, used by `scripts/tp_check.py`).

**What is split and what is not.** In the engine today the attention and MLP weights are split. The
embedding table, the output head and the norms are replicated on every worker. Splitting the vocabulary
needs an all-gather and is not built.

## Weights

Weights are read from safetensors files with memory-mapping. A worker asks for its own slice of a tensor and
the rest of the file is never read, so no node needs the whole model in memory. The shard plan lists, for
every tensor, whether it is split by rows or columns, by whole heads, or replicated.

## KV cache

Generating a token needs the keys and values of every earlier token, so they are stored. The cache is a
pool of equal-sized blocks; a sequence owns a table of block numbers and takes one more block only when
its last one is full, and returns them all when it finishes. No memory is reserved for tokens that may never
exist and no gaps appear when sequences of different lengths finish in a different order. The waste is
bounded by the unused part of each sequence's last block.

- Memory per token is `2 x layers x kv_heads x head_dim x bytes per value`. For Qwen2.5-0.5B (24 layers, 2
  key/value heads, head size 64) that is 24 KiB in float32, so a 4096-token sequence needs 96 MiB.
- Each worker keeps a cache for only its own key/value heads. Blocks are handed out lowest-number-first, so
  workers that perform the same operations get identical block tables, and the scheduler can plan the layout
  once. The engine keeps the workers' caches in step at the start of every step and a test checks the block
  tables stay identical.

## Continuous batching

The scheduler works one step at a time. A finished request leaves at once and a waiting one takes its place on
the very next step, so new requests never wait for a whole group to finish. A request is admitted only when
the cache can hold its whole reply, which means a running request can never run out of memory half-way.
`scripts/batch_demo.py` shows eight requests needing 10 steps instead of 13 with a batch of 4 (82% of slots
doing work instead of 63%).

## Engine, gateway and observability

- **Back-pressure.** At most `max_waiting` requests may wait; more get 503, so overload is visible instead of
  growing a queue without bound.
- **Cancellation.** A client that goes away aborts its request before the next step and frees its blocks.
- **Observability.** `GET /stats` returns scheduler and cache counters. `/ws/events` streams every submission,
  step and finish; a slow subscriber loses its oldest events instead of slowing the engine. With two workers
  each step also carries per-worker compute and all-reduce times, and the same split for every layer.
- **Dashboard.** Draws the request path, a swimlane per request, the block map, a live terminal, and with
  two workers the all-reduce link, the slower worker and a per-layer bar of compute against all-reduce time. It shows which model is running and falls back to a
  recorded real run when no server is live.

## How correctness is shown

- Sharded layers and blocks match the single-process result within a stated tolerance.
- The cache returns exactly what was stored, across block boundaries, and reuses freed blocks.
- Tokens from the engine, on one worker and on two, equal those of an independent numpy implementation that
  works in float64 on the whole sequence, with no cache, blocks or batching; this also holds when several
  requests share batches. Deliberately breaking the rotary setting, the cache synchronisation or the
  recovery from a failed worker makes the tests fail.
- A worker that fails in the middle of a step fails only its request, the other worker is released from its
  all-reduce, and the next request works.
- `scripts/benchmark.py` checks that one and two workers produce identical tokens on every run.

## Design decisions

| Decision | Why | Cost |
|----------|-----|------|
| Reserve a request's whole reply when admitting it | A running request cannot run out of blocks half-way | Holds some memory a little early |
| Lowest free block first | Equal operations give equal block tables on every worker | None noticed |
| First-come first-served admission | Simple and fair; easy to reason about and test | A long request at the front can delay later short ones |
| The model runs in a thread | The loop keeps accepting requests during a step | A thread hand-off per step |
| Workers as threads first | The splitting, the all-reduce and the bookkeeping can be tested exactly in one process | No real speed-up; see below |
| Greedy token choice | The same prompt always gives the same tokens, which makes the tests exact | No sampling yet |

## Honest limits

- **No multi-node run yet.** The two workers are threads (or, with `--backend process`, processes) on one machine and one CPU. The all-reduce is real,
  but it is a barrier and shared memory, not a network. Separate machines (the gloo group already exists) are the next step;
  the Docker Swarm stack is written for one node.
- **The measured result is a slowdown.** On the laptop's two cores with a tiny model, two workers are slower
  than one: the thread hand-offs and the all-reduces cost more than the maths they split. `docs/benchmark-results.md`
  holds the measured numbers. A speed-up needs a model large enough that the maths dominates, and real
  communication between machines to measure.
- **The model is tiny and random.** The tokens are numbers, not language. A real checkpoint and its tokenizer
  are not connected.
- **Requests in a step run one after another** inside the model. The scheduler batches who runs; stacking them
  into one matrix multiplication is not built.
- **NCCL** cannot run on this hardware (no NVIDIA GPU), so the final report states the gloo results only.

## Deployment

One image for the gateway (with its process workers) and a one-service Swarm stack with a health check, resource limits and a
restart policy: [deployment.md](deployment.md). Separate worker images with placement constraints, for workers on different machines,
are design intent and not built. Development and all tests run without Docker.
