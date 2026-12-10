# Tensor-parallel workers inside the engine

```
python scripts/serve.py --model tiny --workers 2 --port 23456
```

The same tiny transformer as in [model.md](model.md), now split across two workers that run side by side
inside the engine. `TensorParallelModel` (`src/grid/model.py`) is the model; the layers it uses are the
tensor-parallel blocks from [tensor-parallel.md](tensor-parallel.md).

## How a step runs

1. The scheduler plans a step as before: which requests prefill, which decode.
2. The plan goes to both workers at once. Each worker is a thread that owns half of the attention heads
   (the tiny model has 4 query and 2 key/value heads, so 2 and 1 per worker), half of every MLP, and its own
   paged KV cache that holds only its own key/value head.
3. In every block the workers meet in one real all-reduce (`grid.tp.ThreadGroup`: two threads, a barrier and
   shared memory) and add up their partial results. That is 2 all-reduces per layer, one for the attention
   and one for the MLP.
4. After the last block both workers hold identical activations, pick the same token, and the engine
   checks that they agree. If they ever disagreed the step would fail loudly instead of returning a wrong token.

The scheduler's cache is worker 0's cache. The other worker's cache is kept in step with it at the start of
every step, so both use the same block numbers for the same request: the block map on the dashboard is
true for both. Each worker's cache holds half of the heads, so the memory per token on one worker is half of
what a single worker needs.

## What the dashboard shows

With `--workers 2` the engine adds the timings of the last step to every step event:

| Field | Meaning |
|-------|---------|
| `compute_ms` | per worker: time spent in its own maths |
| `reduce_ms` | per worker: time spent inside all-reduces, which includes waiting for the slower worker |
| `reduces` | all-reduces in the step (4 for each request in it: 2 layers x attention and MLP) |

The dashboard writes each worker's compute time on its box, flashes the link between the workers at every
step, and makes the slower worker glow amber when the two differ by more than 10%. All of these are real
measurements; nothing is drawn from made-up numbers.

## How it is checked

`tests/test_tp_engine.py`:

- one request, and five requests sharing batches, give exactly the tokens of the plain numpy reference
  (the same reference the one-worker model is checked against);
- each worker's cache holds half of the heads and both use identical block tables at every step;
- every block is given back on both workers;
- a worker that fails in the middle of a step fails only that request, the stuck worker is released, and
  the next request works;
- bad requests fail before any worker starts; stopping the engine stops the worker threads;
- two workers cannot be asked for a model whose key/value heads do not divide evenly (3 workers for 2 heads).

## Time per layer

Besides the totals, every step reports the time of each layer on each worker, split into computing and time inside the
all-reduces (waiting for the slower worker included). `TransformerModel.last_layers` holds it for one worker; the thread and
process models gather it into `last_step["layers"]`, and the engine puts it in every step event under `workers.layers` as
`compute_ms` and `reduce_ms`, each a list per worker of one number per layer. The dashboard draws it as two bars per layer
(worker 0 above worker 1) on one scale, smoothed over recent steps, with the exact numbers on hover.

The split accounts for the totals: summed over layers, the all-reduce time equals the worker's all-reduce time (every all-reduce
is inside a layer), and the layers' compute time is the worker's compute time minus the embedding and the output head. A test checks
both for the thread workers and the process workers.

## Honest limits

- The two workers are threads of one process on one CPU, and the model is tiny. This proves the splitting, the
  communication and the bookkeeping, not a speed-up. With so little work per step, the time inside the all-reduces
  is as large as the maths they split; the step timings show it.
- Embedding and output head are replicated on both workers, so only attention and MLP are split. Splitting
  the vocabulary needs an all-gather and comes later.
- Each request in a step runs on its own, one after another.
- Separate processes or machines (gRPC between nodes, then Docker Swarm) come next. They use the same blocks
  with a different communication group.
