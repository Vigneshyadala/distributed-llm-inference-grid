# Final Review checklist

What is done, how to show it, and what to say about what is not. Every command runs from the repository
root with the virtual environment active. The architecture report is [architecture.md](architecture.md).

## Plan items

| Item | Status | Evidence |
|------|--------|----------|
| Distributed inference engine generating tokens across multiple nodes | **partly**: real tokens from a real transformer on two tensor-parallel workers, and the workers can be separate OS processes (`--backend process`), but on one machine, not separate nodes | `python scripts/serve.py --model tiny --workers 2 --backend process`, [process-workers.md](process-workers.md) |
| Continuous batching and KV-cache optimisation verified | done | `python scripts/batch_demo.py --check`, `python scripts/kv_demo.py --check`, [batching.md](batching.md), [kv-cache.md](kv-cache.md) |
| Final architectural report | drafted, as built | [architecture.md](architecture.md) |
| Deployment scripts (Docker Swarm) | **partly**: Dockerfile, Swarm stack file and smoke test written; stack accepted by a real single-node Swarm; image build not yet run | [deployment.md](deployment.md), `deploy/stack.yml`, `python deploy/smoke.py` |
| Load tests (time to first token, inter-node latency) | time to first token and tokens per second done; inter-node latency needs separate nodes | `python scripts/load_test.py`, `python scripts/benchmark.py` |

## A five-minute demo, in order

1. **Tests.** `python -m pytest -q`: everything passes.
2. **Exactness.** Two workers give the same tokens as one, and both match an independent numpy
   implementation (`tests/test_model.py`, `tests/test_tp_engine.py`).
3. **Live.** `python scripts/serve.py --model tiny --workers 2`, open the page, press "Send 4 requests":
   the swimlanes, the block map, each worker's compute time, the all-reduce link flashing, and the slower
   worker glowing amber.
4. **Numbers.** `python scripts/load_test.py --url ws://127.0.0.1:8765 --clients 32` for the gateway, and
   `python scripts/benchmark.py` for one worker against two.
5. **The report.** Open [architecture.md](architecture.md) and walk down the "built" table and the
   "Honest limits".

## Honest limits to state up front

- The two workers are threads or processes on one machine; there is no multi-node run yet, and the Docker image
  has not yet been built and run (only the stack file and the server's dependencies were checked).
- On this laptop (2 CPU cores, no GPU) with a tiny model, two workers are slower than one; the benchmark
  measures that and the report explains why.
- The model has random weights, so its tokens are numbers, not language. A real checkpoint is not connected.
- NCCL cannot run on this hardware; the results are gloo on CPU.
