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
import numpy as np

from grid.blocks import ParallelAttention, ParallelMLP


def rms_norm(x, weight, eps=1e-6):
    """Scale each vector to unit root-mean-square, then by `weight` (Llama's normalisation)."""
    scale = 1.0 / np.sqrt(np.mean(np.square(x), axis=-1, keepdims=True) + eps)
    return (x * scale.astype(x.dtype)) * weight


class TransformerModel:
    """Embedding, N x (attention + MLP with residuals), final norm and output head."""

    name = "tiny-llama"

    def __init__(self, cache, layers, embed, final_norm, lm_head, eps=1e-6):
        if len(layers) != cache.layers:
            raise ValueError(f"the cache holds {cache.layers} layers but the model has {len(layers)}")
        self.cache, self.layers, self.eps = cache, layers, eps
        self.embed, self.final_norm, self.lm_head = embed, final_norm, lm_head
        self.vocab = embed.shape[0]
        self._last = {}                   # request id -> the token it answered most recently

    @classmethod
    def from_tensors(cls, cache, tensors, config, rope_theta=1_000_000.0, eps=1e-6):
        """Build the model from full tensors named as in a Hugging Face Llama/Qwen checkpoint."""
        if (cache.layers, cache.kv_heads, cache.head_dim) != (config["layers"], config["kv_heads"], config["head_dim"]):
            raise ValueError("the cache shape does not match the model config")
        layers = []
        for i in range(config["layers"]):
            p = f"model.layers.{i}."
            attention = ParallelAttention.from_full(
                tensors[p + "self_attn.q_proj.weight"], tensors[p + "self_attn.k_proj.weight"],
                tensors[p + "self_attn.v_proj.weight"], tensors[p + "self_attn.o_proj.weight"],
                head_dim=config["head_dim"], q_bias=tensors.get(p + "self_attn.q_proj.bias"),
                k_bias=tensors.get(p + "self_attn.k_proj.bias"), v_bias=tensors.get(p + "self_attn.v_proj.bias"),
                rope_theta=rope_theta)
            mlp = ParallelMLP.from_full(tensors[p + "mlp.gate_proj.weight"], tensors[p + "mlp.up_proj.weight"],
                                        tensors[p + "mlp.down_proj.weight"])
            layers.append((tensors[p + "input_layernorm.weight"], attention,
                           tensors[p + "post_attention_layernorm.weight"], mlp))
        return cls(cache, layers, tensors["model.embed_tokens.weight"], tensors["model.norm.weight"],
                   tensors["lm_head.weight"], eps)

    def _run(self, request, ids):
        """Push `ids` through every layer for one request and return its next token."""
        if min(ids) < 0 or max(ids) >= self.vocab:
            raise ValueError(f"token ids must be between 0 and {self.vocab - 1}")
        x = self.embed[np.asarray(ids)][None]                       # [1, tokens, hidden]
        for index, (input_norm, attention, post_norm, mlp) in enumerate(self.layers):
            out, _ = attention(rms_norm(x, input_norm, self.eps), cache=self.cache.view(request.id, index))
            x = x + out
            x = x + mlp(rms_norm(x, post_norm, self.eps))
        last = rms_norm(x[:, -1], self.final_norm, self.eps)         # only the newest position predicts
        return int(np.argmax(last @ self.lm_head.T))

    def __call__(self, plan):
        for request_id in [r for r in self._last if not self.cache.has_sequence(r)]:
            del self._last[request_id]                               # finished requests leave no state behind
        tokens = {}
        for request in plan.prefill:
            ids = getattr(request, "prompt_ids", None)
            if ids is None:
                raise ValueError(f"{request.id} has no token ids; this model needs the prompt's token ids")
            tokens[request.id] = self._run(request, ids)
        for request in plan.decode:
            tokens[request.id] = self._run(request, [self._last[request.id]])
        self._last.update(tokens)
        return tokens
