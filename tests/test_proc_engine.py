"""The transformer split across worker processes: same tokens, same blocks, and real failures handled."""
import asyncio
import multiprocessing as mp
import threading
from multiprocessing import shared_memory

import numpy as np
import pytest

from grid.engine import Engine
from grid.gateway import build_engine
from grid.kvcache import CacheError, PagedKVCache
from grid.procmodel import ProcessGroup, ProcessTensorParallelModel
from grid.scheduler import Request, Scheduler
from test_model import CONFIG, TENSORS, reference_generate


def make_engine(batch=3, blocks=64):
    model = ProcessTensorParallelModel(TENSORS, CONFIG, 2, 4, blocks)
    return Engine(Scheduler(model.cache, max_batch_size=batch), model), model


async def generate(engine, ids, count):
    result = await engine.submit(len(ids), count, prompt_ids=ids).result()
    assert result["status"] == "done", result
    return result["tokens"]


async def test_two_processes_give_the_reference_tokens():
    engine, model = make_engine()
    await engine.start()
    try:
        prompt = [3, 14, 15, 9, 26, 5]
        assert await generate(engine, prompt, 6) == reference_generate(prompt, 6)
        assert model.world_size == 2 and model.last_step["reduces"] == 4
        pids = {p.pid for p in model._processes}
        assert len(pids) == 2 and all(pid is not None for pid in pids)
    finally:
        await engine.stop()


async def test_batched_requests_across_processes_match_the_reference():
    engine, _ = make_engine(batch=3)
    await engine.start()
    try:
        prompts = [[1, 2, 3], [40, 41, 42, 43, 44, 45, 46], [7], [90, 5, 33, 12], [60, 61]]
        replies = await asyncio.gather(*(generate(engine, p, 5) for p in prompts))
        assert max(step["running"] for step in engine.scheduler.timeline) > 1
    finally:
        await engine.stop()
    for prompt, reply in zip(prompts, replies):
        assert reply == reference_generate(prompt, 5)


@pytest.fixture(scope="module")
def shared_model():
    model = ProcessTensorParallelModel(TENSORS, CONFIG, 2, 4, 32)
    yield model
    model.close()


def test_the_schedulers_block_tables_equal_every_workers(shared_model):
    model = shared_model
    assert model.cache.store is False and model.cache.kv_heads == 1
    scheduler = Scheduler(model.cache, max_batch_size=4)
    for name, ids in (("a", [1, 2, 3, 4, 5]), ("b", [9, 8])):
        request = scheduler.submit(Request(name, len(ids), 8))
        request.prompt_ids = ids
    for _ in range(4):                                        # prefill, then three decode steps: still running
        plan = scheduler.next_step()
        scheduler.complete_step(plan, model(plan))
        tables = model.worker_block_tables()
        mine = {s: model.cache.blocks_of(s) for s in model.cache.sequence_ids()}
        assert set(mine) == {"a", "b"} and tables[0] == tables[1] == mine
    for name in ("a", "b"):
        scheduler.abort(name, "test over")                    # blocks go back; the workers follow at the next step
    assert model.cache.sequence_ids() == []


def test_a_failed_step_leaves_nothing_behind_and_the_next_works(shared_model):
    model = shared_model
    scheduler = Scheduler(model.cache, max_batch_size=4)
    request = scheduler.submit(Request("ok", 3, 4))
    request.prompt_ids = [1, 2, 3]
    plan = scheduler.next_step()
    scheduler.complete_step(plan, model(plan))
    with pytest.raises(KeyError):                             # a decode that was never prefilled fails on both workers
        model(SimplePlan(decode=[SimpleReq("never-prefilled")]))
    plan = scheduler.next_step()
    scheduler.complete_step(plan, model(plan))                # the engine's next step is unaffected
    tables = model.worker_block_tables()
    assert tables[0] == tables[1] == {"ok": model.cache.blocks_of("ok")}
    scheduler.abort("ok", "test over")


class SimpleReq:
    def __init__(self, id):
        self.id, self.prompt_ids, self.prompt_len = id, None, 1


class SimplePlan:
    def __init__(self, prefill=(), decode=()):
        self.prefill, self.decode = list(prefill), list(decode)


async def test_one_worker_failing_mid_step_does_not_kill_the_engine():
    engine, model = make_engine()
    await engine.start()
    try:
        model.fail_next_step(1)           # worker 1 raises; worker 0 is already waiting for it in an all-reduce
        bad = await asyncio.wait_for(engine.submit(3, 3, prompt_ids=[4, 5, 6]).result(), 10)   # released, not left waiting
        good = await generate(engine, [7, 8, 9], 3)            # the barrier was mended; the next request works
        tables = model.worker_block_tables()
    finally:
        await engine.stop()
    assert bad["status"] == "error" and "worker 1 was told to fail" in bad["reason"]
    assert good == reference_generate([7, 8, 9], 3)
    assert tables[0] == tables[1]                              # still the same blocks on both workers


async def test_bad_requests_fail_before_any_worker_starts():
    engine, _ = make_engine()
    await engine.start()
    try:
        missing = await engine.submit(3, 2).result()
        out_of_range = await engine.submit(2, 2, prompt_ids=[1, CONFIG["vocab"]]).result()
        good = await generate(engine, [5, 6, 7], 2)
    finally:
        await engine.stop()
    assert missing["status"] == "error" and "token ids" in missing["reason"]
    assert out_of_range["status"] == "error" and "between 0 and" in out_of_range["reason"]
    assert good == reference_generate([5, 6, 7], 2)


async def test_a_dead_worker_fails_the_request_instead_of_hanging():
    engine, model = make_engine()
    await engine.start()
    try:
        assert await generate(engine, [1, 2, 3], 2) == reference_generate([1, 2, 3], 2)
        model._processes[1].kill()
        model._processes[1].join(5)
        result = await asyncio.wait_for(engine.submit(3, 2, prompt_ids=[4, 5, 6]).result(), 20)
        again = await asyncio.wait_for(engine.submit(3, 2, prompt_ids=[7, 8, 9]).result(), 20)
    finally:
        await engine.stop()
    assert result["status"] == "error" and "died" in result["reason"]
    assert again["status"] == "error" and "restart" in again["reason"]
    assert not any(p.is_alive() for p in model._processes)


async def test_stopping_the_engine_stops_the_processes_and_frees_the_memory():
    engine, model = make_engine()
    names = [slot.name for slot in model._slots]
    await engine.start()
    await generate(engine, [1, 2], 2)
    await engine.stop()
    assert not any(p.is_alive() for p in model._processes)
    assert not any(t.name.startswith("grid-worker") for t in threading.enumerate())
    for name in names:
        with pytest.raises(FileNotFoundError):
            shared_memory.SharedMemory(name=name)
    model.close()                                         # a second close is harmless


def test_impossible_splits_are_refused():
    with pytest.raises(ValueError, match="cannot be split"):
        ProcessTensorParallelModel(TENSORS, CONFIG, 3, 4, 8)
    with pytest.raises(ValueError, match="at least two"):
        ProcessTensorParallelModel(TENSORS, CONFIG, 1, 4, 8)
    with pytest.raises(ValueError, match="backend"):
        build_engine(model="tiny", workers=2, backend="carrier-pigeon")


def test_build_engine_can_start_process_workers():
    engine = build_engine(blocks=32, model="tiny", workers=2, backend="process")
    try:
        assert isinstance(engine.execute, ProcessTensorParallelModel) and engine.workers == 2
    finally:
        engine.execute.close()


# --------------------------------------------------------------- the group and the cache on their own


def _reduce_rank(rank, names, barrier, out, fail):
    group = ProcessGroup(rank, 2, names, 1024, barrier, timeout=10)
    try:
        if fail and rank == 1:
            raise RuntimeError("rank 1 broke before the all-reduce")
        out.put((rank, group.all_reduce(np.full((2, 3), rank + 1.0, dtype=np.float32)).tolist()))
    except BaseException as exc:  # noqa: BLE001
        group.abort()
        out.put((rank, type(exc).__name__))
    group.close()


@pytest.mark.parametrize("fail", [False, True])
def test_all_reduce_across_processes_sums_or_breaks_cleanly(fail):
    context = mp.get_context("spawn")
    slots = [shared_memory.SharedMemory(create=True, size=1024) for _ in range(2)]
    barrier, out = context.Barrier(2), context.Queue()
    processes = [context.Process(target=_reduce_rank, args=(r, [s.name for s in slots], barrier, out, fail))
                 for r in range(2)]
    try:
        for p in processes:
            p.start()
        replies = dict(out.get(timeout=30) for _ in range(2))
        for p in processes:
            p.join(10)
    finally:
        for s in slots:
            s.close()
            s.unlink()
    if fail:
        assert replies == {0: "BrokenBarrierError", 1: "RuntimeError"}      # rank 0 was released, not left hanging
    else:
        assert replies[0] == replies[1] == [[3.0] * 3] * 2


def test_a_block_table_cache_follows_a_data_cache_exactly():
    data, tables = PagedKVCache(2, 1, 4, 4, 16), PagedKVCache(2, 1, 4, 4, 16, store=False)
    assert tables._keys == []                                           # no key/value memory at all
    for seq in ("a", "b"):
        data.add_sequence(seq)
        tables.add_sequence(seq)
    for seq, count in (("a", 5), ("b", 3), ("a", 1), ("b", 6), ("a", 1)):
        block = np.zeros((1, 1, count, 4), dtype=np.float32)
        for layer in range(2):
            data.extend(seq, layer, block, block)
        tables.advance(seq, count)
        assert data.blocks_of(seq) == tables.blocks_of(seq) and data.length(seq) == tables.length(seq)
    data.free_sequence("a")
    tables.free_sequence("a")
    assert data.block_map() == tables.block_map() and data.free_blocks == tables.free_blocks
    with pytest.raises(CacheError, match="block tables only"):
        tables.extend("b", 0, np.zeros((1, 1, 1, 4), dtype=np.float32), np.zeros((1, 1, 1, 4), dtype=np.float32))


# ---------------------------------------------------- leaving: Ctrl+C and an engine that dies

import subprocess
import sys
import textwrap
import time
from pathlib import Path

posix_only = pytest.mark.skipif(sys.platform == "win32", reason="signals to a single process are POSIX-only")
SRC, TESTS = Path(__file__).resolve().parents[1] / "src", Path(__file__).resolve().parent


def run_script(body, timeout=60):
    code = textwrap.dedent(f"""
        import sys; sys.path[:0] = [{str(SRC)!r}, {str(TESTS)!r}]
        from grid.procmodel import ProcessTensorParallelModel
        from test_model import CONFIG, TENSORS
        if __name__ == "__main__":
            model = ProcessTensorParallelModel(TENSORS, CONFIG, 2, 4, 16)
            pids = [p.pid for p in model._processes]
    """) + textwrap.indent(textwrap.dedent(body), "    ")
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=timeout)


@posix_only
def test_ctrl_c_makes_workers_leave_quietly():
    done = run_script("""
        import os, signal, time
        for pid in pids:
            os.kill(pid, signal.SIGINT)
        time.sleep(2)
        print("alive after SIGINT:", sum(p.is_alive() for p in model._processes))
        model.close()
    """)
    assert "alive after SIGINT: 0" in done.stdout, done
    assert "Traceback" not in done.stderr and "KeyboardInterrupt" not in done.stderr, done.stderr


@posix_only
def test_workers_do_not_outlive_an_engine_that_died_without_cleaning_up():
    psutil = pytest.importorskip("psutil")
    done = run_script("""
        import os
        print(*pids, flush=True)
        os._exit(0)                                  # no close(), no atexit: as if the engine was killed
    """)
    pids = [int(p) for p in done.stdout.split()]
    assert len(pids) == 2, done
    deadline = time.time() + 15
    while time.time() < deadline and any(psutil.pid_exists(p) and psutil.Process(p).status() != psutil.STATUS_ZOMBIE
                                         for p in pids):
        time.sleep(0.3)
    left = [p for p in pids if psutil.pid_exists(p) and psutil.Process(p).status() != psutil.STATUS_ZOMBIE]
    for p in left:                                   # never leave strays behind, even when failing
        psutil.Process(p).kill()
    assert not left, f"workers still running: {left}"


def test_process_workers_report_the_time_of_every_layer_too(shared_model):
    from test_tp_engine import assert_layers_add_up

    model = shared_model
    scheduler = Scheduler(model.cache, max_batch_size=2)
    for name, ids in (("p", [1, 2, 3, 4]), ("q", [9, 8])):
        scheduler.submit(Request(name, len(ids), 6)).prompt_ids = ids
    for _ in range(3):
        plan = scheduler.next_step()
        scheduler.complete_step(plan, model(plan))
        assert_layers_add_up(model.last_step)
    for name in ("p", "q"):
        scheduler.abort(name, "test over")
