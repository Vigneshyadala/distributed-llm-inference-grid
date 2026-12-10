"""The tensor-parallel transformer with every worker in its own OS process.

`TensorParallelModel` (grid.model) runs its workers as threads. This runs the same workers as
separate processes, so they really compute at the same time on separate cores and a worker
that crashes cannot take the engine with it.

How the pieces fit:

    engine process                          worker process 0 .. N-1
    --------------                          -----------------------
    Scheduler + a block-table-only cache    its own PagedKVCache for its share of the heads
    sends each step's plan to every worker  runs the transformer on its shard of every layer
    waits for N answers, checks agreement   sums partial results with the other workers

The all-reduce goes through shared memory: each worker writes its partial result into its own slot,
all wait at a barrier, each reads every slot and adds them up in rank order (so every worker gets
bit-for-bit the same sum), and they meet at the barrier again before a slot is reused. That needs
nothing but the standard library and numpy, so it works on Windows, Linux and macOS alike.
A torch/gloo group (`grid.tp.TorchGroup`) is what a grid of separate machines will use.

The scheduler's cache holds block tables only. After a step succeeds it is advanced by the tokens
the step stored, which gives it exactly the block tables the workers' own caches now have (same
operations, lowest-free-block-first). Each step also carries the list of live sequences, and a worker
adds or drops sequences to match, so a failed step leaves nothing behind.
"""
import multiprocessing as mp
import queue
import sys
import threading
import time
from multiprocessing import shared_memory
from types import SimpleNamespace

import numpy as np

from grid.tp import Group


def _attach(name):
    """Open a shared-memory block created by the engine process, without taking ownership of it."""
    try:
        return shared_memory.SharedMemory(name=name, track=False)         # Python 3.13+
    except TypeError:
        block = shared_memory.SharedMemory(name=name)
        if sys.platform != "win32":                                        # older Pythons would unlink it at exit
            from multiprocessing import resource_tracker
            resource_tracker.unregister(block._name, "shared_memory")
        return block


class ProcessGroup(Group):
    """One worker process's end of a group that all-reduces through shared memory."""

    def __init__(self, rank, world_size, names, capacity, barrier, timeout=30.0):
        super().__init__(rank, world_size)
        self.capacity, self.timeout, self._barrier = capacity, timeout, barrier
        self._blocks = [_attach(name) for name in names]

    def barrier(self):
        self._barrier.wait(self.timeout)

    def _sum(self, x):
        x = np.ascontiguousarray(x)
        if x.nbytes > self.capacity:
            raise ValueError(f"an all-reduce of {x.nbytes} bytes does not fit the {self.capacity}-byte slots")
        view = lambda rank: np.ndarray(x.shape, x.dtype, buffer=self._blocks[rank].buf)  # noqa: E731
        view(self.rank)[...] = x
        self._barrier.wait(self.timeout)
        total = view(0) + view(1)
        for rank in range(2, self.world_size):
            total = total + view(rank)
        self._barrier.wait(self.timeout)          # nobody overwrites a slot before everyone has read
        return total

    def abort(self):
        self._barrier.abort()

    def close(self):
        for block in self._blocks:
            try:
                block.close()
            except BufferError:
                pass


def _worker_main(*args):
    """Entry point of a worker process (top level so it can be started by `spawn`, as on Windows).

    Ctrl+C in the terminal reaches every process of the server; a worker simply leaves, quietly.
    """
    try:
        _serve(*args)
    except KeyboardInterrupt:
        pass


def _serve(rank, world_size, names, capacity, barrier, tensors, config, cache_shape, jobs, results, timeout):
    from grid.kvcache import PagedKVCache
    from grid.model import TransformerModel

    try:
        group = ProcessGroup(rank, world_size, names, capacity, barrier, timeout)
        cache = PagedKVCache(*cache_shape)
        model = TransformerModel.from_tensors(cache, tensors, config, group=group)
        del tensors                                     # this worker keeps only its own shard
    except BaseException as exc:  # noqa: BLE001 - reported to the engine
        results.put(("ready", rank, False, repr(exc)))
        return
    results.put(("ready", rank, True, None))
    fail_next = False
    parent = mp.parent_process()
    while True:
        try:
            job = jobs.get(timeout=1.0)
        except queue.Empty:
            if parent is not None and not parent.is_alive():   # the engine died without telling us: do not linger
                break
            continue
        if job is None:
            break
        kind = job[0]
        if kind == "fail_next":                         # fault injection for tests: this worker's next step raises
            fail_next = True
            continue
        if kind == "tables":                            # for tests and debugging: the block tables
            results.put(("tables", rank, {s: cache.blocks_of(s) for s in cache.sequence_ids()}))
            continue
        _, prefill, decode, wanted = job
        try:
            for sequence in cache.sequence_ids():
                if sequence not in wanted:
                    cache.free_sequence(sequence)
            for sequence in wanted:
                if not cache.has_sequence(sequence):
                    cache.add_sequence(sequence)
            plan = SimpleNamespace(prefill=[SimpleNamespace(id=i, prompt_ids=ids) for i, ids in prefill],
                                   decode=[SimpleNamespace(id=i) for i in decode])
            before, started = group.reduce_seconds, time.perf_counter()
            if fail_next:
                fail_next = False
                raise RuntimeError(f"worker {rank} was told to fail")
            tokens = model(plan)
            elapsed, waited = time.perf_counter() - started, group.reduce_seconds - before
            results.put(("step", rank, True, tokens, 1000 * (elapsed - waited), 1000 * waited, group.reduce_calls,
                         model.last_layers))
        except BaseException as exc:  # noqa: BLE001 - reported to the engine, never swallowed
            group.abort()                               # release workers that are waiting for this one
            results.put(("step", rank, False, exc, 0.0, 0.0, 0, None))
        group.reset_stats()
    group.close()


class ProcessTensorParallelModel:
    """The tiny transformer split across `world_size` worker processes. Same interface as TensorParallelModel."""

    name = "tiny-llama"

    def __init__(self, tensors, config, world_size, block_size, num_blocks, timeout=30.0, start_timeout=60.0):
        from grid.kvcache import PagedKVCache

        if world_size < 2:
            raise ValueError("a tensor-parallel model needs at least two workers; use TransformerModel for one")
        if config["kv_heads"] % world_size:
            raise ValueError(f"{config['kv_heads']} key/value heads cannot be split across {world_size} workers")
        self.world_size, self.vocab, self.last_step = world_size, tensors["model.embed_tokens.weight"].shape[0], None
        self.cache = PagedKVCache(config["layers"], config["kv_heads"] // world_size, config["head_dim"],
                                  block_size, num_blocks, store=False)
        self.caches = [self.cache]
        self._broken = None
        capacity = num_blocks * block_size * config["hidden"] * 4       # float32 [1, tokens, hidden], most a request can hold
        self._slots = [shared_memory.SharedMemory(create=True, size=capacity) for _ in range(world_size)]
        context = mp.get_context("spawn")
        self._barrier = context.Barrier(world_size)
        self._results = context.Queue()
        self._jobs = [context.Queue() for _ in range(world_size)]
        shape = (config["layers"], config["kv_heads"] // world_size, config["head_dim"], block_size, num_blocks)
        names = [slot.name for slot in self._slots]
        self._processes = [context.Process(
            target=_worker_main, daemon=True, name=f"grid-worker-{rank}",
            args=(rank, world_size, names, capacity, self._barrier, tensors, config, shape,
                  self._jobs[rank], self._results, timeout)) for rank in range(world_size)]
        try:
            for process in self._processes:
                process.start()
            for message in self._collect("ready", world_size, start_timeout):
                if not message[2]:
                    raise RuntimeError(f"worker {message[1]} failed to start: {message[3]}")
        except BaseException:
            self.close()
            raise

    # ------------------------------------------------------------------ talking to workers

    def _collect(self, kind, count, timeout):
        """Wait for `count` messages of `kind`; notice at once if a worker process has died."""
        messages, deadline = [], time.monotonic() + timeout
        while len(messages) < count:
            try:
                message = self._results.get(timeout=0.2)
            except queue.Empty:
                dead = [p.name for p in self._processes if not p.is_alive()]
                if dead:
                    self._broken = f"worker process died: {', '.join(dead)}"
                    raise RuntimeError(self._broken)
                if time.monotonic() > deadline:
                    self._broken = f"workers did not answer within {timeout:g} s"
                    raise RuntimeError(self._broken)
                continue
            if message[0] == kind:
                messages.append(message)
        return sorted(messages, key=lambda m: m[1])

    def _check(self, plan):
        for request in plan.prefill:
            ids = getattr(request, "prompt_ids", None)
            if ids is None:
                raise ValueError(f"{request.id} has no token ids; this model needs the prompt's token ids")
            if min(ids) < 0 or max(ids) >= self.vocab:
                raise ValueError(f"token ids must be between 0 and {self.vocab - 1}")

    def __call__(self, plan):
        if self._broken:
            raise RuntimeError(f"the workers are down ({self._broken}); restart the server")
        self._check(plan)                                      # a bad request fails before any worker starts
        job = ("step", [(r.id, list(r.prompt_ids)) for r in plan.prefill], [r.id for r in plan.decode],
               set(self.cache.sequence_ids()))
        for jobs in self._jobs:
            jobs.put(job)
        replies = self._collect("step", self.world_size, 60.0)
        if not all(reply[2] for reply in replies):
            self._barrier.reset()                              # a broken step leaves the barrier broken; mend it
            errors = [reply[3] for reply in replies if not reply[2]]
            real = [e for e in errors if not isinstance(e, threading.BrokenBarrierError)]
            raise (real or errors)[0]
        answers = [reply[3] for reply in replies]
        if any(answer != answers[0] for answer in answers[1:]):
            raise RuntimeError(f"workers disagree on the next tokens: {answers}")
        for request in plan.prefill:                           # mirror what the workers' caches now hold
            self.cache.advance(request.id, request.prompt_len)
        for request in plan.decode:
            self.cache.advance(request.id, 1)
        self.last_step = {"compute_ms": [round(r[4], 3) for r in replies],
                          "reduce_ms": [round(r[5], 3) for r in replies], "reduces": replies[0][6],
                          "layers": {"compute_ms": [r[7]["compute_ms"] for r in replies],
                                     "reduce_ms": [r[7]["reduce_ms"] for r in replies]}}
        return answers[0]

    def fail_next_step(self, rank):
        """Fault injection for tests: make one worker raise in its next step, while the others carry on."""
        self._jobs[rank].put(("fail_next",))

    def worker_block_tables(self):
        """Each worker's block tables, by rank (for tests: they must all equal the scheduler's)."""
        for jobs in self._jobs:
            jobs.put(("tables",))
        return [message[2] for message in self._collect("tables", self.world_size, 30.0)]

    def close(self):
        """Stop the worker processes and free the shared memory. Safe to call twice."""
        if self._results is None:
            return
        for jobs in self._jobs:
            try:
                jobs.put(None)
            except (ValueError, OSError):
                pass
        for process in self._processes:
            if process.pid is None:
                continue
            if not self._broken:
                process.join(5)                                # a healthy worker leaves on its own
            if process.is_alive():                             # stuck (for example waiting for a dead peer)
                process.terminate()
                process.join(5)
        for slot in self._slots:
            try:
                slot.close()
                slot.unlink()
            except (FileNotFoundError, BufferError):
                pass
        self._slots = []
        for channel in (self._results, *self._jobs):           # let the queues' feeder threads and semaphores go
            channel.close()
            channel.join_thread()
        self._jobs, self._results, self._barrier = [], None, None
