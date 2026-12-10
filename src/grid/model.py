"""A real transformer behind the engine: `execute(plan)` runs actual Llama-style layers.

    plan.prefill  each request's whole prompt goes through the layers; its keys and values are stored
                  in the paged cache and the model answers the first new token
    plan.decode   the last token goes through the layers, attends over everything the cache holds
                  and the model answers the next one

The layers are the tensor-parallel `ParallelAttention` and `ParallelMLP` from `grid.blocks`, run on
one worker for now (`SoloGroup`: no communication). Attention reads and writes the paged cache, so
the memory the dashboard draws is the memory this model really uses. Tokens are chosen greedily
(the highest score wins), so the same prompt always gives the same reply.

Each request is run on its own inside the step: the scheduler batches requests (who runs, when,
and who owns which blocks); stacking them into one matrix multiplication comes later.
"""
import queue
import threading
import time

import numpy as np

from grid.blocks import ParallelAttention, ParallelMLP
from grid.tp import SoloGroup, thread_groups


def rms_norm(x, weight, eps=1e-6):
    """Scale each vector to unit root-mean-square, then by `weight` (Llama's normalisation)."""
    scale = 1.0 / np.sqrt(np.mean(np.square(x), axis=-1, keepdims=True) + eps)
    return (x * scale.astype(x.dtype)) * weight


class TransformerModel:
    """Embedding, N x (attention + MLP with residuals), final norm and output head.

    After each call `last_layers` holds, for every layer, the milliseconds spent computing and the
    milliseconds spent inside all-reduces (waiting for the other workers included), summed over the
    requests of the step.
    """

    name = "tiny-llama"

    def __init__(self, cache, layers, embed, final_norm, lm_head, eps=1e-6, group=None):
        if len(layers) != cache.layers:
            raise ValueError(f"the cache holds {cache.layers} layers but the model has {len(layers)}")
        self.cache, self.layers, self.eps = cache, layers, eps
        self.embed, self.final_norm, self.lm_head = embed, final_norm, lm_head
        self.vocab = embed.shape[0]
        self._last = {}                   # request id -> the token it answered most recently
        self.group = group if group is not None else SoloGroup()
        self.last_layers = None
        self._tally = None

    @classmethod
    def from_tensors(cls, cache, tensors, config, rope_theta=1_000_000.0, eps=1e-6, group=None):
        """Build the model from full tensors named as in a Hugging Face Llama/Qwen checkpoint.

        With a `group` of several workers this is one worker's share: whole attention heads and a
        slice of every MLP, summed with one all-reduce per block. `cache` is then this worker's
        cache, holding only its own key/value heads.
        """
        group = group if group is not None else SoloGroup()
        if config["kv_heads"] % group.world_size:
            raise ValueError(f"{config['kv_heads']} key/value heads cannot be split across {group.world_size} workers")
        mine = (config["layers"], config["kv_heads"] // group.world_size, config["head_dim"])
        if (cache.layers, cache.kv_heads, cache.head_dim) != mine:
            raise ValueError("the cache shape does not match the model config")
        layers = []
        for i in range(config["layers"]):
            p = f"model.layers.{i}."
            attention = ParallelAttention.from_full(
                tensors[p + "self_attn.q_proj.weight"], tensors[p + "self_attn.k_proj.weight"],
                tensors[p + "self_attn.v_proj.weight"], tensors[p + "self_attn.o_proj.weight"],
                head_dim=config["head_dim"], group=group, q_bias=tensors.get(p + "self_attn.q_proj.bias"),
                k_bias=tensors.get(p + "self_attn.k_proj.bias"), v_bias=tensors.get(p + "self_attn.v_proj.bias"),
                rope_theta=rope_theta)
            mlp = ParallelMLP.from_full(tensors[p + "mlp.gate_proj.weight"], tensors[p + "mlp.up_proj.weight"],
                                        tensors[p + "mlp.down_proj.weight"], group=group)
            layers.append((tensors[p + "input_layernorm.weight"], attention,
                           tensors[p + "post_attention_layernorm.weight"], mlp))
        return cls(cache, layers, tensors["model.embed_tokens.weight"], tensors["model.norm.weight"],
                   tensors["lm_head.weight"], eps, group=group)

    def _run(self, request, ids):
        """Push `ids` through every layer for one request and return its next token."""
        if min(ids) < 0 or max(ids) >= self.vocab:
            raise ValueError(f"token ids must be between 0 and {self.vocab - 1}")
        x = self.embed[np.asarray(ids)][None]                       # [1, tokens, hidden]
        for index, (input_norm, attention, post_norm, mlp) in enumerate(self.layers):
            started, reduced = time.perf_counter(), self.group.reduce_seconds
            out, _ = attention(rms_norm(x, input_norm, self.eps), cache=self.cache.view(request.id, index))
            x = x + out
            x = x + mlp(rms_norm(x, post_norm, self.eps))
            spent, waited = time.perf_counter() - started, self.group.reduce_seconds - reduced
            self._tally[0][index] += spent - waited
            self._tally[1][index] += waited
        last = rms_norm(x[:, -1], self.final_norm, self.eps)         # only the newest position predicts
        return int(np.argmax(last @ self.lm_head.T))

    def __call__(self, plan):
        for request_id in [r for r in self._last if not self.cache.has_sequence(r)]:
            del self._last[request_id]                               # finished requests leave no state behind
        tokens = {}
        self._tally = ([0.0] * len(self.layers), [0.0] * len(self.layers))
        for request in plan.prefill:
            ids = getattr(request, "prompt_ids", None)
            if ids is None:
                raise ValueError(f"{request.id} has no token ids; this model needs the prompt's token ids")
            tokens[request.id] = self._run(request, ids)
        for request in plan.decode:
            tokens[request.id] = self._run(request, [self._last[request.id]])
        self._last.update(tokens)
        self.last_layers = {"compute_ms": [round(1000 * s, 3) for s in self._tally[0]],
                            "reduce_ms": [round(1000 * s, 3) for s in self._tally[1]]}
        return tokens


class TensorParallelModel:
    """The same transformer split across `world_size` workers that run side by side.

    Every worker is a thread that owns a share of every layer (whole attention heads and a slice
    of each MLP) and its own paged cache for just those heads. A step is sent to all workers at
    once; inside each block they meet in one real all-reduce (`grid.tp.ThreadGroup`) to add up
    their partial results. All workers then hold the same activations and so choose the same token.

    The scheduler's cache is worker 0's cache. The other workers' caches are kept in step with it
    (a sequence is added or freed in every cache together), so every worker uses the same block
    numbers for the same request.

    After each step `last_step` holds, per worker, the time spent computing and the time spent in
    all-reduces, which includes waiting for the slower worker, and the same split for every layer.
    """

    name = "tiny-llama"

    def __init__(self, caches, tensors, config, timeout=30.0):
        self.world_size = len(caches)
        if self.world_size < 2:
            raise ValueError("a tensor-parallel model needs at least two workers; use TransformerModel for one")
        self.caches = caches
        self.groups = thread_groups(self.world_size, timeout)
        self.workers = [TransformerModel.from_tensors(cache, tensors, config, group=group)
                        for cache, group in zip(caches, self.groups)]
        self.vocab = self.workers[0].vocab
        self.last_step = None
        self._jobs = [queue.Queue() for _ in caches]
        self._results = queue.Queue()
        self._threads = [threading.Thread(target=self._serve, args=(rank,), daemon=True, name=f"grid-worker-{rank}")
                         for rank in range(self.world_size)]
        for thread in self._threads:
            thread.start()

    @property
    def cache(self):
        """The scheduler's cache: worker 0's."""
        return self.caches[0]

    @classmethod
    def from_tensors(cls, tensors, config, world_size, block_size, num_blocks, **kwargs):
        """Build the workers' caches (each for its share of the key/value heads) and the model."""
        from grid.kvcache import PagedKVCache

        if config["kv_heads"] % world_size:
            raise ValueError(f"{config['kv_heads']} key/value heads cannot be split across {world_size} workers")
        caches = [PagedKVCache(config["layers"], config["kv_heads"] // world_size, config["head_dim"],
                               block_size, num_blocks) for _ in range(world_size)]
        return cls(caches, tensors, config, **kwargs)

    def _serve(self, rank):
        """One worker's loop: take a plan, run it, report the tokens and the timings."""
        model, group = self.workers[rank], self.groups[rank]
        while True:
            plan = self._jobs[rank].get()
            if plan is None:
                return
            before = group.reduce_seconds
            started = time.perf_counter()
            try:
                tokens = model(plan)
                elapsed = time.perf_counter() - started
                waited = group.reduce_seconds - before
                self._results.put((rank, True, tokens, 1000 * (elapsed - waited), 1000 * waited, model.last_layers))
            except BaseException as exc:  # noqa: BLE001 - reported to the engine, never swallowed
                group._hub.barrier.abort()     # release workers that are waiting for this one
                self._results.put((rank, False, exc, 0.0, 0.0, None))

    def _sync_caches(self):
        """Make every worker's cache hold exactly the sequences the scheduler's cache holds."""
        master = self.caches[0]
        wanted = master.sequence_ids()
        for cache in self.caches[1:]:
            for sequence in cache.sequence_ids():
                if sequence not in wanted:
                    cache.free_sequence(sequence)
            for sequence in wanted:
                if not cache.has_sequence(sequence):
                    cache.add_sequence(sequence)

    def _check(self, plan):
        for request in plan.prefill:
            ids = getattr(request, "prompt_ids", None)
            if ids is None:
                raise ValueError(f"{request.id} has no token ids; this model needs the prompt's token ids")
            if min(ids) < 0 or max(ids) >= self.vocab:
                raise ValueError(f"token ids must be between 0 and {self.vocab - 1}")

    def __call__(self, plan):
        self._check(plan)                                  # a bad request fails before any worker starts
        self._sync_caches()
        for jobs in self._jobs:
            jobs.put(plan)
        replies = [self._results.get() for _ in range(self.world_size)]
        replies.sort(key=lambda reply: reply[0])
        if not all(ok for _, ok, *_ in replies):
            for group in self.groups:                      # a broken step leaves the barrier broken; mend it
                group._hub.barrier.reset()
            errors = [r[2] for r in replies if not r[1]]
            real = [e for e in errors if not isinstance(e, threading.BrokenBarrierError)]
            raise (real or errors)[0]
        answers = [reply[2] for reply in replies]
        if any(answer != answers[0] for answer in answers[1:]):
            raise RuntimeError(f"workers disagree on the next tokens: {answers}")
        self.last_step = {"compute_ms": [round(r[3], 3) for r in replies],
                          "reduce_ms": [round(r[4], 3) for r in replies],
                          "reduces": self.groups[0].reduce_calls,
                          "layers": {"compute_ms": [r[5]["compute_ms"] for r in replies],
                                     "reduce_ms": [r[5]["reduce_ms"] for r in replies]}}
        for group in self.groups:
            group.reset_stats()
        return answers[0]

    def close(self):
        """Stop the worker threads."""
        for jobs in self._jobs:
            jobs.put(None)
        for thread in self._threads:
            thread.join(5)
