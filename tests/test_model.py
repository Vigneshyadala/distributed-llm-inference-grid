"""The real transformer behind the engine, checked against a plain numpy implementation."""
import numpy as np
import pytest

from grid.engine import Engine
from grid.gateway import build_engine, hash_tokenizer
from grid.kvcache import PagedKVCache
from grid.model import TransformerModel
from grid.scheduler import Request, Scheduler
from grid.tinymodel import tiny_config, tiny_tensors

CONFIG = tiny_config()
TENSORS = tiny_tensors(CONFIG, seed=0)


def rms(x, w, eps=1e-6):
    return x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps) * w


def reference_next(ids):
    """Next token for `ids`, from the whole sequence at once in float64: no cache, no blocks, no batching."""
    t = {name: array.astype(np.float64) for name, array in TENSORS.items()}
    n, hd, heads, kv = len(ids), CONFIG["head_dim"], CONFIG["heads"], CONFIG["kv_heads"]
    x = t["model.embed_tokens.weight"][ids]
    angles = np.outer(np.arange(n), 1.0 / 1_000_000.0 ** (np.arange(0, hd, 2) / hd))
    cos, sin = np.cos(np.concatenate([angles, angles], -1)), np.sin(np.concatenate([angles, angles], -1))

    def rope(y):
        half = hd // 2
        return y * cos + np.concatenate([-y[..., half:], y[..., :half]], -1) * sin

    for i in range(CONFIG["layers"]):
        p = f"model.layers.{i}."
        a = rms(x, t[p + "input_layernorm.weight"])
        proj = lambda name, count: (a @ t[p + f"self_attn.{name}_proj.weight"].T  # noqa: E731
                                    + t[p + f"self_attn.{name}_proj.bias"]).reshape(n, count, hd).transpose(1, 0, 2)
        q, k, v = rope(proj("q", heads)), rope(proj("k", kv)), proj("v", kv)
        k, v = np.repeat(k, heads // kv, axis=0), np.repeat(v, heads // kv, axis=0)
        scores = q @ k.transpose(0, 2, 1) / np.sqrt(hd) + np.triu(np.full((n, n), -np.inf), 1)
        weights = np.exp(scores - scores.max(-1, keepdims=True))
        weights /= weights.sum(-1, keepdims=True)
        x = x + (weights @ v).transpose(1, 0, 2).reshape(n, heads * hd) @ t[p + "self_attn.o_proj.weight"].T
        m = rms(x, t[p + "post_attention_layernorm.weight"])
        gate, up = m @ t[p + "mlp.gate_proj.weight"].T, m @ t[p + "mlp.up_proj.weight"].T
        x = x + (gate / (1 + np.exp(-gate)) * up) @ t[p + "mlp.down_proj.weight"].T
    return int(np.argmax(rms(x[-1], t["model.norm.weight"]) @ t["lm_head.weight"].T))


def reference_generate(ids, count):
    ids = list(ids)
    for _ in range(count):
        ids.append(reference_next(ids))
    return ids[-count:]


def make_engine(batch=4, blocks=64):
    cache = PagedKVCache(CONFIG["layers"], CONFIG["kv_heads"], CONFIG["head_dim"], 4, blocks)
    model = TransformerModel.from_tensors(cache, TENSORS, CONFIG)
    return Engine(Scheduler(cache, max_batch_size=batch), model), cache


async def generate(engine, ids, count):
    result = await engine.submit(len(ids), count, prompt_ids=ids).result()
    assert result["status"] == "done", result
    return result["tokens"]


async def test_one_request_matches_the_plain_reference():
    engine, cache = make_engine()
    await engine.start()
    try:
        prompt = [3, 14, 15, 9, 26, 5]
        assert await generate(engine, prompt, 6) == reference_generate(prompt, 6)
    finally:
        await engine.stop()
    assert cache.stats()["blocks_used"] == 0           # every block was given back


async def test_requests_sharing_a_batch_get_the_same_answers_as_alone():
    import asyncio

    engine, _ = make_engine(batch=3)
    await engine.start()
    try:
        prompts = [[1, 2, 3], [40, 41, 42, 43, 44, 45, 46], [7], [90, 5, 33, 12], [60, 61]]
        replies = await asyncio.gather(*(generate(engine, p, 5) for p in prompts))
        assert max(step["running"] for step in engine.scheduler.timeline) > 1       # they really shared steps
    finally:
        await engine.stop()
    for prompt, reply in zip(prompts, replies):
        assert reply == reference_generate(prompt, 5)


async def test_a_request_without_token_ids_fails_cleanly():
    engine, cache = make_engine()
    await engine.start()
    try:
        bad = await engine.submit(3, 2).result()               # no prompt_ids
        good = await generate(engine, [5, 6, 7], 2)            # the engine carries on
    finally:
        await engine.stop()
    assert bad["status"] == "error" and "token ids" in bad["reason"]
    assert good == reference_generate([5, 6, 7], 2)
    assert cache.stats()["blocks_used"] == 0


async def test_out_of_range_ids_fail_cleanly():
    engine, _ = make_engine()
    await engine.start()
    try:
        bad = await engine.submit(2, 2, prompt_ids=[1, CONFIG["vocab"]]).result()
    finally:
        await engine.stop()
    assert bad["status"] == "error" and "between 0 and" in bad["reason"]


async def test_prompt_ids_must_match_the_prompt_length():
    engine, _ = make_engine()
    await engine.start()
    try:
        with pytest.raises(ValueError, match="prompt_len"):
            engine.submit(3, 2, prompt_ids=[1, 2])
    finally:
        await engine.stop()


def test_the_cache_must_match_the_model():
    cache = PagedKVCache(CONFIG["layers"] + 1, CONFIG["kv_heads"], CONFIG["head_dim"], 4, 8)
    with pytest.raises(ValueError, match="cache shape"):
        TransformerModel.from_tensors(cache, TENSORS, CONFIG)


def test_hash_tokenizer_is_stable_and_in_range():
    encode = hash_tokenizer(96)
    assert encode("hello grid hello") == encode("hello grid hello")
    ids = encode("hello grid hello")
    assert ids[0] == ids[2] and all(0 <= i < 96 for i in ids) and encode("") == []


# ------------------------------------------------------------------------- through the gateway


def test_the_gateway_serves_the_real_model():
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from grid.gateway import create_app

    prompt = "explain paged attention please"
    expected = reference_generate(hash_tokenizer(CONFIG["vocab"])(prompt), 5)
    with TestClient(create_app(build_engine(blocks=64, model="tiny"))) as client:
        assert client.get("/stats").json()["model"] == "tiny-llama"
        first = client.post("/v1/generate", json={"prompt": prompt, "max_new_tokens": 5}).json()
        again = client.post("/v1/generate", json={"prompt": prompt, "max_new_tokens": 5}).json()
        with client.websocket_connect("/ws/events") as ws:
            assert ws.receive_json()["model"] == "tiny-llama"
    assert first["tokens"] == expected == again["tokens"]       # same prompt, same reply
    assert first["finish_reason"] == "length" and first["prompt_tokens"] == 4


def test_the_simulated_model_is_still_the_default():
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from grid.gateway import create_app

    with TestClient(create_app(build_engine())) as client:
        assert client.get("/stats").json()["model"] == "simulated"
        reply = client.post("/v1/generate", json={"prompt": "hello grid", "max_new_tokens": 3}).json()
    assert reply["tokens"] == [1000, 1001, 1002]
    with pytest.raises(ValueError):
        build_engine(model="gpt")


def test_a_single_worker_reports_the_time_of_every_layer():
    cache = PagedKVCache(CONFIG["layers"], CONFIG["kv_heads"], CONFIG["head_dim"], 4, 16)
    model = TransformerModel.from_tensors(cache, TENSORS, CONFIG)
    assert model.last_layers is None
    scheduler = Scheduler(cache, max_batch_size=2)
    request = scheduler.submit(Request("a", 3, 4))
    request.prompt_ids = [1, 2, 3]
    plan = scheduler.next_step()
    scheduler.complete_step(plan, model(plan))
    layers = model.last_layers
    assert len(layers["compute_ms"]) == len(layers["reduce_ms"]) == CONFIG["layers"]
    assert all(ms > 0 for ms in layers["compute_ms"])
    assert all(ms < 0.5 for ms in layers["reduce_ms"])             # one worker has nobody to wait for: only call overhead
