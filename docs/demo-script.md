# Demo script (about 3 minutes)

A fixed order for a screen recording or a live demo of the engine. Everything runs on one laptop with no GPU. Each step says what to do,
what the audience should see, and what to say. Nothing here claims more than the code does; the honest limits are at the end.

## Before recording

Two terminals, both in the repository root with the virtual environment active, and a browser window about 1280 px wide.

Terminal 1, the server (two process workers, a little slower per step so the animation is easy to follow):
```
python scripts/serve.py --model tiny --workers 2 --backend process --port 23456 --step-seconds 0.12
```
Terminal 2 stays empty until step 3. Open `http://127.0.0.1:23456/` and wait for the **LIVE** badge. Start the screen recorder (Windows: Win+Alt+R).

## The script

| Time | Do | Say | They see |
|---|---|---|---|
| 0:00 | Stay on the top of the page. | "This is a distributed inference engine I built: continuous batching, a paged KV cache, and the model split across two worker processes." | The hero, the live badge, two worker boxes. |
| 0:15 | Click **Send 4 requests**. | "Four requests arrive at once. The scheduler batches them and every step runs the model on both workers." | Worker boxes show compute time; the all-reduce link flashes; the slower worker glows amber. |
| 0:35 | Point at the bars under the diagram. | "Each layer is split into compute and all-reduce time, for each worker. The all-reduce is where the workers add up their partial results." | Two bars per layer: rose compute, crimson all-reduce. |
| 0:55 | In terminal 2 run `python scripts/load_test.py --url ws://127.0.0.1:23456 --clients 8 --stagger 0.8 --max-new 24`. | "Now requests keep arriving, one every 0.8 s." | New requests join the running batch one by one. |
| 1:15 | Scroll to **Continuous batching**. | "One row per request. P is the prompt going in, d is one more token. A finished request leaves and the next takes its place on the very next step. Nobody waits for the slowest." | The swimlanes filling and emptying. |
| 1:45 | Scroll to **Paged KV cache**. | "The memory for each request's past is kept in fixed-size blocks, coloured by owner. When a request finishes its blocks go straight back." | The block map filling and freeing. |
| 2:05 | Scroll to **Try it**, press **Send**. | "And my own prompt. The tokens are numbers because the model has random weights; what is real is the machinery." | Tokens arriving, the request in the lanes above. |
| 2:25 | Back in terminal 2 (the load test has finished): show its report. | "Served, refused, tokens per second, and time to first token, measured at the client." | The report table. |
| 2:40 | Open `docs/benchmark-results.md` (or run `python scripts/benchmark.py`). | "One worker against two threads against two processes. Tokens are identical in all three. Two workers are slower here, because this model is tiny and the communication costs more than the maths it saves; I measured it and wrote it down." | The table, and the "tokens identical: yes" line. |
| 3:00 | Stop. | | |

## What to claim, and what not to

Say, because it is true and tested:
- Two workers produce exactly the same tokens as one, and both match an independent numpy implementation.
- The workers can be separate OS processes, a killed worker is detected at once, and the engine reports it instead of hanging.
- The system runs in a Docker image and as a Docker Swarm service (single node), with a smoke test.

Do not say:
- That it is faster with two workers. On this hardware it is slower, and the report says why.
- That it generates language. The weights are random; a real checkpoint is not connected.
- That it runs across several machines. The workers share one machine; a multi-node run is not built.

## If something goes wrong while recording

- **The badge does not say LIVE:** the server is not running; the page then replays a recorded run and says so. Start the server and refresh.
- **No layer bars:** the server must be started with `--workers 2` and a refresh (Ctrl+F5) after any code change.
- **Port busy:** use another port in the server command, the page address and the load-test URL.
