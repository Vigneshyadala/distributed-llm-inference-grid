# Workers as separate processes

`python scripts/serve.py --model tiny --workers 2 --backend process` runs each tensor-parallel worker as
its own operating-system process. The split of the model, the all-reduce in every block and the tokens are
the same as with threads ([tp-engine.md](tp-engine.md)); what changes is where the workers live.

## Why processes

- Workers compute at the same time on separate cores, each in its own interpreter.
- A worker that crashes or is killed does not take the engine with it. The engine notices within a fraction of
  a second, fails the request with "worker process died", and answers later requests with "the workers are
  down; restart the server" instead of hanging.
- It is the shape a multi-machine grid needs: workers that share nothing but messages.

## How it works

| Engine process | Worker process 0 .. N-1 |
|---|---|
| Scheduler and a block-table-only cache | its own paged KV cache for its share of the heads |
| Sends each step's plan to every worker | Runs the transformer on its shard of every layer |
| Waits for N answers and checks they agree | Adds up partial results with the other workers |

- **All-reduce through shared memory.** Each worker writes its partial result into its own slot, all wait at a
  barrier, each reads every slot and adds them in rank order (so all get bit-for-bit the same sum), and they meet at
  the barrier again before a slot is reused. Only the standard library and numpy are needed, so it works on Windows,
  Linux and macOS. Workers are started with `spawn`, so the same code runs on Windows.
- **The scheduler's cache holds block tables only** (`PagedKVCache(store=False)`). After a step succeeds, the engine
  calls `advance` for each request, which takes blocks exactly as the workers' own `extend` calls did (same
  operations, lowest free block first), so the scheduler's block map is the workers' block map. The tests compare them.
- **Every step lists the live sequences.** A worker adds or drops sequences to match, so a failed step leaves nothing
  behind and finished requests free their blocks on every worker.
- **A failing worker releases the others.** It aborts the barrier, so a worker waiting in an all-reduce gets an error
  at once rather than after the 30-second timeout; the engine then mends the barrier and the next request works.

## What is tested

`tests/test_proc_engine.py` (13 tests): tokens equal the numpy reference, alone and in shared batches; the
scheduler's block tables equal each worker's; a worker raising mid-step; a killed worker; clean shutdown with the
shared memory freed; bad requests refused before any worker starts; the all-reduce on its own across two processes,
with and without a failing rank. Deliberately breaking the sum, the cache mirroring, the barrier reset, the abort or
the sequence clean-up makes a test fail.

## Limits

- One machine. Shared memory does not cross machines; a multi-machine grid will use `torch.distributed` (gloo),
  which `scripts/tp_check.py` already exercises.
- The full weights are sent to each worker process at start, which is fine for the tiny model. A real checkpoint will
  be loaded by each worker from disk instead (the sharded loader exists).
- Each step costs queue hand-offs on top of the all-reduces, so with a tiny model on a laptop two workers are slower
  than one. Run `python scripts/benchmark.py` to see one worker, two threads and two processes side by side.
- A dead worker is not restarted; the server has to be restarted.
