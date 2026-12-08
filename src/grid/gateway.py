"""The HTTP gateway: how clients reach the engine.

    GET  /health         is the server up
    GET  /stats          scheduler, cache and the last steps (what the dashboard will read)
    POST /v1/generate    {"prompt": "...", "max_new_tokens": 32} -> the generated tokens
    WS   /v1/stream      send the same JSON once; every token arrives as soon as it exists
    WS   /ws/events      a live feed of everything the engine does (the dashboard's source)
    GET  /               the live dashboard page (src/grid/web); /assets/* are its files

On the streaming socket the first message is {"type": "accepted", "id": ...} (so a client can find its
request in the live feed), then one message per token. The same problems arrive as a last message {"type": "error", "status": 422 | 503,
"detail": ...} (or {"type": "rejected", ...}) and the server closes the socket. Closing the socket
while a reply is running cancels the request and frees its blocks.

Errors are plain HTTP statuses: 422 for a bad request body, 413 for a request that can never fit
in the cache, 503 (with Retry-After) when too many requests are already waiting, 500 if the model
failed during the request.

The tokenizer is a stand-in: with the simulated model it only counts words; with model="tiny" every
word becomes a fixed token id (`hash_tokenizer`) so the real transformer has something to read. A
real model's own tokenizer replaces it when a real checkpoint is connected.
"""
import asyncio
import zlib
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, ValidationError

from grid.engine import Engine, QueueFull, SimulatedModel
from grid.kvcache import PagedKVCache
from grid.model import TensorParallelModel, TransformerModel
from grid.procmodel import ProcessTensorParallelModel
from grid.scheduler import Scheduler


def word_tokenizer(text):
    """Stand-in tokenizer: one token per word."""
    return text.split()


def hash_tokenizer(vocab):
    """Stand-in tokenizer with real token ids: each word becomes a fixed id below `vocab`."""
    def encode(text):
        return [zlib.crc32(word.encode("utf-8")) % vocab for word in text.split()]
    return encode


class GenerateBody(BaseModel):
    prompt: str = Field(min_length=1, max_length=20000)
    max_new_tokens: int = Field(default=32, ge=1, le=512)


MODELS = ("simulated", "tiny")
BACKENDS = ("thread", "process")      # how several workers run: threads of this process, or separate processes


def build_engine(blocks=256, block_size=16, layers=2, kv_heads=2, head_dim=8,
                 max_batch_size=8, max_prefill_tokens=None, max_waiting=64, step_seconds=0.0,
                 model="simulated", seed=0, workers=1, backend="thread"):
    """An engine with a real paged cache of the given size.

    model="simulated"  the stand-in: real cache traffic, dummy tokens (`step_seconds` makes steps take time)
    model="tiny"       a real Llama-style transformer with random weights (the tiny test checkpoint),
                       run through the same scheduler and cache; the cache shape then comes from the model.
                       `workers` splits it across that many tensor-parallel workers (1 or 2 for this model);
                       the cache the scheduler sees is then worker 0's, holding its share of the heads
    backend            with several workers: "thread" (threads of this process) or "process" (one OS process
                       each; the scheduler's cache then holds block tables only)
    """
    if workers != 1 and model != "tiny":
        raise ValueError("only the tiny model can run on several workers")
    if model not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, not {model!r}")
    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {BACKENDS}, not {backend!r}")
    tokenizer = None
    if model == "tiny":
        from grid.tinymodel import tiny_config, tiny_tensors

        config = tiny_config()
        layers, kv_heads, head_dim = config["layers"], config["kv_heads"], config["head_dim"]
    if model == "tiny" and workers > 1:
        if backend == "process":
            executor = ProcessTensorParallelModel(tiny_tensors(config, seed), config, workers, block_size, blocks)
        else:
            executor = TensorParallelModel.from_tensors(tiny_tensors(config, seed), config, workers, block_size, blocks)
        cache = executor.cache
    else:
        cache = PagedKVCache(layers, kv_heads, head_dim, block_size, blocks)
    scheduler = Scheduler(cache, max_batch_size=max_batch_size, max_prefill_tokens=max_prefill_tokens)
    if model == "tiny":
        if workers == 1:
            executor = TransformerModel.from_tensors(cache, tiny_tensors(config, seed), config)
        tokenizer = hash_tokenizer(config["vocab"])
    else:
        executor = SimulatedModel(cache, step_seconds)
    engine = Engine(scheduler, executor, max_waiting=max_waiting)
    engine.tokenizer = tokenizer
    return engine


async def _wait_for_disconnect(ws):
    """Returns when the client closes the socket (anything it sends is ignored)."""
    try:
        while True:
            message = await ws.receive()
            if message["type"] == "websocket.disconnect":
                return
    except (WebSocketDisconnect, RuntimeError):
        return


async def _send_until_done(ws, next_event):
    """Send events to the client until the stream ends (next_event gives None) or the client leaves.

    Returns True if the stream ended and False if the client left first.
    """
    watcher = asyncio.create_task(_wait_for_disconnect(ws))
    try:
        while True:
            getter = asyncio.ensure_future(next_event())
            done, _ = await asyncio.wait({getter, watcher}, return_when=asyncio.FIRST_COMPLETED)
            if watcher in done:
                getter.cancel()
                return False
            event = getter.result()
            if event is None:
                return True
            await ws.send_json(event)
    except (WebSocketDisconnect, RuntimeError):
        return False
    finally:
        watcher.cancel()


WEB_DIR = Path(__file__).resolve().parent / "web"


def create_app(engine, tokenizer=None, web_dir=WEB_DIR):
    tokenizer = tokenizer or getattr(engine, "tokenizer", None) or word_tokenizer

    def submit(prompt, max_new_tokens):
        """Tokenise and queue a request; the token ids go along when the tokenizer gives real ids."""
        tokens = tokenizer(prompt)
        ids = tokens if tokens and all(isinstance(t, int) for t in tokens) else None
        return engine.submit(max(1, len(tokens)), max_new_tokens, prompt_ids=ids), max(1, len(tokens))

    @asynccontextmanager
    async def lifespan(app):
        await engine.start()
        try:
            yield
        finally:
            await engine.stop()

    app = FastAPI(title="Distributed Memory Grid gateway", lifespan=lifespan)

    web_dir = Path(web_dir) if web_dir else None
    if web_dir is not None and (web_dir / "index.html").exists():
        @app.get("/", include_in_schema=False)
        async def page():
            return FileResponse(web_dir / "index.html")

        app.mount("/assets", StaticFiles(directory=web_dir), name="assets")

    @app.get("/health")
    async def health():
        return {"status": "ok"}

    @app.get("/stats")
    async def stats():
        scheduler = engine.scheduler
        return {"model": engine.model_name, "workers": engine.workers, "scheduler": scheduler.stats(), "cache": scheduler.cache.stats(),
                "recent_steps": scheduler.timeline[-20:], "block_map": engine.block_map()}

    @app.post("/v1/generate")
    async def generate(body: GenerateBody):
        try:
            job, prompt_tokens = submit(body.prompt, body.max_new_tokens)
        except QueueFull as exc:
            return JSONResponse({"detail": str(exc)}, status_code=503, headers={"Retry-After": "1"})
        try:
            result = await job.result()
        except asyncio.CancelledError:       # the client disconnected: free its place in the batch
            engine.cancel(job)
            raise
        request = job.request
        if result["status"] == "done":
            return {"id": request.id, "prompt_tokens": prompt_tokens, "tokens": result["tokens"],
                    "finish_reason": result["reason"],
                    "wait_steps": request.wait_steps, "latency_steps": request.latency_steps}
        status = {"rejected": 413, "error": 500}.get(result["status"], 503)
        return JSONResponse({"detail": result["reason"], "id": request.id}, status_code=status)

    @app.websocket("/v1/stream")
    async def stream(ws: WebSocket):
        await ws.accept()
        try:
            body = GenerateBody.model_validate(await ws.receive_json())
        except WebSocketDisconnect:
            return
        except (ValidationError, ValueError) as exc:
            detail = exc.errors(include_url=False, include_context=False, include_input=False) \
                if isinstance(exc, ValidationError) else "the first message must be a JSON object"
            await ws.send_json({"type": "error", "status": 422, "detail": detail})
            await ws.close(code=1008)
            return
        try:
            job, _ = submit(body.prompt, body.max_new_tokens)
        except QueueFull as exc:
            await ws.send_json({"type": "error", "status": 503, "detail": str(exc)})
            await ws.close(code=1013)
            return
        events = job.events()
        if job.request.state != "rejected":      # a refused request is never "accepted"
            await ws.send_json({"type": "accepted", "id": job.request.id, "prompt_tokens": job.request.prompt_len})

        async def next_event():
            return await anext(events, None)

        finished = await _send_until_done(ws, next_event)
        if not finished:
            engine.cancel(job)               # the client left: free its place in the batch
        else:
            try:
                await ws.close()
            except RuntimeError:             # the client closed at the same moment
                pass

    @app.websocket("/ws/events")
    async def live_events(ws: WebSocket):
        await ws.accept()
        queue = engine.subscribe()
        try:
            scheduler = engine.scheduler
            await ws.send_json({"type": "snapshot", "model": engine.model_name, "workers": engine.workers, "stats": scheduler.stats(), "cache": scheduler.cache.stats(),
                                "recent_steps": scheduler.timeline[-20:], "block_map": engine.block_map()})
            await _send_until_done(ws, queue.get)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            engine.unsubscribe(queue)

    return app
