"""The transformer split across two real workers inside the engine."""
import asyncio
import threading

import pytest

from grid.engine import Engine
from grid.gateway import build_engine, hash_tokenizer
from grid.kvcache import PagedKVCache
from grid.model import TensorParallelModel, TransformerModel
from grid.scheduler import Request, Scheduler
from test_model import CONFIG, TENSORS, reference_generate


def make_engine(workers=2, batch=3, blocks=64):
    model = TensorParallelModel.from_tensors(TENSORS, CONFIG, workers, 4, blocks)
    return Engine(Scheduler(model.cache, max_batch_size=batch), model), model


async def generate(engine, ids, count):
    result = await engine.submit(len(ids), count, prompt_ids=ids).result()
    assert result["status"] == "done", result
    return result["tokens"]


async def test_two_workers_give_the_reference_tokens():
    engine, model = make_engine()
    await engine.start()
    try:
        prompt = [3, 14, 15, 9, 26, 5]
        assert await generate(engine, prompt, 6) == reference_generate(prompt, 6)
    finally:
        await engine.stop()
    assert model.world_size == 2 and model.last_step["reduces"] == 4        # 2 layers x (attention + MLP)


async def test_batched_requests_on_two_workers_match_the_reference():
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


def test_each_worker_holds_half_of_the_heads_and_the_same_blocks():
    model = TensorParallelModel.from_tensors(TENSORS, CONFIG, 2, 4, 32)
    one = TransformerModel.from_tensors(
        PagedKVCache(CONFIG["layers"], CONFIG["kv_heads"], CONFIG["head_dim"], 4, 32), TENSORS, CONFIG)
    assert [c.kv_heads for c in model.caches] == [1, 1]
    assert model.cache.bytes_per_token * 2 == one.cache.bytes_per_token       # half the memory per worker
    scheduler = Scheduler(model.cache, max_batch_size=4)
    for name, ids in (("a", [1, 2, 3, 4, 5]), ("b", [9, 8])):
        request = scheduler.submit(Request(name, len(ids), 4))
        request.prompt_ids = ids
    try:
        for _ in range(3):
            plan = scheduler.next_step()
            scheduler.complete_step(plan, model(plan))
            for name in ("a", "b"):
                tables = [c.blocks_of(name) for c in model.caches]
                assert tables[0] == tables[1] and tables[0]               # same blocks on both workers
        assert model.caches[0].block_map() == model.caches[1].block_map()
    finally:
        model.close()


async def test_blocks_come_back_on_every_worker():
    engine, model = make_engine()
    await engine.start()
    try:
        await generate(engine, [1, 2, 3], 3)
        model._sync_caches()
    finally:
        await engine.stop()
    assert [c.stats()["blocks_used"] for c in model.caches] == [0, 0]


async def test_a_worker_failing_mid_step_does_not_kill_the_engine():
    engine, model = make_engine()
    worker = model.workers[1]
    norm1, attention, norm2, mlp = worker.layers[0]

    class FailsOnce:
        broken = True

        def __call__(self, *args, **kwargs):
            if FailsOnce.broken:
                FailsOnce.broken = False
                raise RuntimeError("worker 1 broke")
            return attention(*args, **kwargs)

    worker.layers[0] = (norm1, FailsOnce(), norm2, mlp)
    await engine.start()
    try:
        bad = await engine.submit(3, 3, prompt_ids=[4, 5, 6]).result()
        good = await generate(engine, [7, 8, 9], 3)            # the barrier was mended; the next request works
    finally:
        await engine.stop()
    assert bad["status"] == "error" and "worker 1 broke" in bad["reason"]
    assert good == reference_generate([7, 8, 9], 3)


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


async def test_stopping_the_engine_stops_the_worker_threads():
    engine, model = make_engine()
    await engine.start()
    await engine.stop()
    assert not any(t.is_alive() for t in model._threads)
    assert not any(t.name.startswith("grid-worker") and t.is_alive() for t in threading.enumerate())


def test_impossible_splits_are_refused():
    with pytest.raises(ValueError, match="cannot be split"):
        TensorParallelModel.from_tensors(TENSORS, CONFIG, 3, 4, 8)         # 2 key/value heads, 3 workers
    with pytest.raises(ValueError, match="at least two"):
        TensorParallelModel.from_tensors(TENSORS, CONFIG, 1, 4, 8)
    with pytest.raises(ValueError, match="only the tiny model"):
        build_engine(workers=2)


def test_the_gateway_serves_two_workers_and_reports_them():
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from grid.gateway import create_app

    prompt = "explain paged attention please"
    expected = reference_generate(hash_tokenizer(CONFIG["vocab"])(prompt), 5)
    with TestClient(create_app(build_engine(blocks=64, model="tiny", workers=2))) as client:
        stats = client.get("/stats").json()
        assert (stats["model"], stats["workers"]) == ("tiny-llama", 2)
        with client.websocket_connect("/ws/events") as ws:
            snapshot = ws.receive_json()
            assert snapshot["workers"] == 2
            reply = client.post("/v1/generate", json={"prompt": prompt, "max_new_tokens": 5}).json()
            steps = []
            while len(steps) < 5:
                event = ws.receive_json()
                if event["type"] == "step":
                    steps.append(event)
    assert reply["tokens"] == expected
    for step in steps:
        info = step["workers"]
        assert len(info["compute_ms"]) == len(info["reduce_ms"]) == 2
        assert info["reduces"] == 4 * (len(step["prefill"]) + len(step["decode"]))
        assert all(ms >= 0 for ms in info["compute_ms"] + info["reduce_ms"])
        assert_layers_add_up(info)                              # the dashboard's per-layer bars come from this


def test_one_worker_and_the_simulated_model_report_their_worker_counts():
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from grid.gateway import create_app

    with TestClient(create_app(build_engine(model="tiny"))) as client:
        assert client.get("/stats").json()["workers"] == 1
    with TestClient(create_app(build_engine())) as client:
        assert client.get("/stats").json()["workers"] is None


def assert_layers_add_up(step):
    """The per-layer split must account for the per-worker totals: nothing invented, nothing lost."""
    layers = step["layers"]
    assert len(layers["compute_ms"]) == len(layers["reduce_ms"]) == 2
    for rank in range(2):
        assert len(layers["compute_ms"][rank]) == len(layers["reduce_ms"][rank]) == CONFIG["layers"]
        assert all(ms >= 0 for ms in layers["compute_ms"][rank] + layers["reduce_ms"][rank])
        assert sum(layers["compute_ms"][rank]) <= step["compute_ms"][rank] + 0.01      # embedding and head are not in a layer
        assert abs(sum(layers["reduce_ms"][rank]) - step["reduce_ms"][rank]) <= 0.01   # every all-reduce is inside a layer
        assert sum(layers["compute_ms"][rank]) > 0


def test_every_layer_reports_its_own_compute_and_all_reduce_time():
    model = TensorParallelModel.from_tensors(TENSORS, CONFIG, 2, 4, 32)
    try:
        scheduler = Scheduler(model.cache, max_batch_size=2)
        for name, ids in (("a", [1, 2, 3, 4]), ("b", [9, 8])):
            scheduler.submit(Request(name, len(ids), 6)).prompt_ids = ids
        for _ in range(3):                                   # a prefill step with two requests, then decode steps
            plan = scheduler.next_step()
            scheduler.complete_step(plan, model(plan))
            assert_layers_add_up(model.last_step)
        assert any(ms > 0 for ms in model.last_step["layers"]["reduce_ms"][0] + model.last_step["layers"]["reduce_ms"][1])
    finally:
        model.close()
