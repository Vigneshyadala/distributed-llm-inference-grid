# The real model behind the engine

`src/grid/model.py` holds `TransformerModel`, a Llama-style transformer that the engine can run in place
of the simulated stand-in. It is the first time real attention runs inside the continuous-batching engine.

## What happens in a step

For every request in the step's plan:

1. **Prefill.** The prompt's token ids are looked up in the embedding table and go through every layer.
   Each layer does `x = x + attention(norm(x))`, then `x = x + mlp(norm(x))`. The attention stores the
   prompt's keys and values in the paged KV cache. The newest position is normalised, multiplied by the
   output head, and the highest-scoring token is the first reply token (greedy choice).
2. **Decode.** The token just produced goes through the same layers. Its key and value are appended
   to the cache, and attention reads every earlier key and value from the cache's blocks. Again the
   highest-scoring token is the next reply token.

The layers are the tensor-parallel `ParallelAttention` and `ParallelMLP` (`docs/tensor-parallel.md`),
running on one worker for now, so there is no communication yet. The cache is the real paged cache
(`docs/kv-cache.md`): the blocks the dashboard draws are the ones this model fills.

## Try it

```
python scripts/serve.py --model tiny --port 23456
```

Open the dashboard: the note under the graphic says a real model is running. Send a prompt: the same
prompt always gives the same tokens. They are numbers, not words, because the checkpoint is the tiny
random-weight test model (`grid.tinymodel`): hidden size 64, 4 query and 2 key/value heads, 2 layers,
a 96-token vocabulary. `hash_tokenizer` turns each word of the prompt into one fixed token id.

```
python scripts/load_test.py --url ws://127.0.0.1:23456 --clients 32 --max-new 24
```

## How it is checked

`tests/test_model.py` compares the engine's tokens with a separate, plain numpy implementation that
works in float64, on the whole sequence at once, with no cache, no blocks and no batching:

- one request gives exactly the reference tokens, and all its blocks are returned afterwards;
- five requests of different lengths sharing batches of three each give exactly their own reference tokens,
  so the paged cache keeps requests apart;
- a request without token ids, or with ids outside the vocabulary, fails by itself and the engine carries on.

## Honest limits

- The weights are random, so the replies are not language. This proves the machinery, not model quality.
- One worker by default. `--workers 2` splits it across two tensor-parallel workers; see [tp-engine.md](tp-engine.md).
- Each request in a step runs on its own, one after another. The scheduler batches who runs and when;
  stacking several requests into one matrix multiplication is a later speed-up.
- A real checkpoint (Qwen2.5-0.5B) and its real tokenizer are not connected yet. The model class already
  takes tensors named as in a Hugging Face checkpoint, so connecting one means loading it and
  swapping the tokenizer.
