# Deployment: Docker and Docker Swarm

What is here, how to run it, what was tested, and what was not.

## Files

| File | What it is |
|---|---|
| `Dockerfile` | The gateway image: Python 3.12 slim, the engine, the dashboard, two process workers on the tiny model. Runs as a non-root user and has a health check. |
| `requirements-serve.txt` | The five run-time libraries (numpy, safetensors, fastapi, uvicorn, websockets). No torch and no gRPC, so the image stays small. |
| `.dockerignore` | Keeps the repository history, virtual environment, tests, docs and model weights out of the image. |
| `deploy/stack.yml` | The Swarm stack: one `gateway` service with a published port, health check, CPU and memory limits, restart policy and a stop-first rolling update. |
| `deploy/smoke.py` | Checks a running gateway: health, one generation, stats, worker count, cache returned. Standard library only. |

## Run it

Docker Desktop (or any Docker with Swarm mode) is needed. From the repository root:

```
docker build -t grid-gateway:latest .
docker run --rm -p 23456:23456 grid-gateway:latest
```

In another terminal, `python deploy/smoke.py http://127.0.0.1:23456` should print five `ok` lines and
`all checks passed`; the dashboard is at `http://127.0.0.1:23456`. Stop the container with Ctrl+C, then try Swarm:

```
docker swarm init
docker stack deploy -c deploy/stack.yml grid
docker service ls
python deploy/smoke.py http://127.0.0.1:23456
docker service logs grid_gateway
docker stack rm grid
docker swarm leave --force
```

`GRID_IMAGE` and `GRID_PORT` change the image and the published port: `GRID_PORT=23460 docker stack deploy -c deploy/stack.yml grid`.
If `docker swarm init` complains about several network addresses, add `--advertise-addr 127.0.0.1`.

## What was tested, and where

Checked in a Linux sandbox with a real Docker engine and a real single-node Swarm:

- `docker compose config` accepts the stack file, and `docker stack deploy` creates the service. Swarm's own record of the service
  (`docker service inspect`) holds exactly what the file says: 2 CPUs and 1 GiB as limits, 0.5 CPU and 256 MiB reserved, restart on failure
  (5 s delay, 5 attempts, 60 s window), the health check, stop-first updates with rollback, port 23456 published, 20 s stop grace.
- The server runs with only `requirements-serve.txt` installed (clean virtual environment): `/health`, `/v1/generate`, the WebSocket
  and two process workers all work, and `deploy/smoke.py` passes against it. It uses about 212 MiB in total (the engine and two workers
  and the helper process), which is why the limit has plenty of room.
- Stopping the server stops its workers; none are left behind.
- `tests/test_deploy.py` keeps the files in agreement: the container command parses with the real `serve.py` options, the port matches
  everywhere, the image is not root, everything the Dockerfile copies exists and is not ignored, and `requirements-serve.txt` covers every
  library the gateway imports and contains no torch.

Run on the developer's own machine (Windows 10, Docker Desktop, Git Bash, 9 Dec 2026):

- `docker build -t grid-gateway:latest .` finished in 50 s (the dependency install took 35 s of it) and produced the image.
- `docker run` from that image, then `python deploy/smoke.py http://127.0.0.1:23456`: all five checks passed (health, a 4-token
  generation, stats, two workers reported, every cache block returned).
- `docker swarm init`, `docker stack deploy -c deploy/stack.yml grid`: the service came up at 1/1 replicas with `*:23456->23456/tcp`,
  the same smoke test passed against it, and `docker stack rm grid` and `docker swarm leave --force` cleaned up.

The sandbox could not pull the base image from Docker Hub, so the build and the container run were not possible there; they were first
run on the developer's machine, and the results above are from that run.

## Limits

- **One replica.** Every replica has its own engine, queue and dashboard. Behind Swarm's routing mesh, several replicas would each show a
  different part of the picture, and a request cannot move between them. Scaling out needs a shared scheduler, which is not built.
- **One node.** The workers are processes inside one container. Running them on separate machines means the `torch.distributed` (gloo)
  group instead of shared memory; the group class exists and `scripts/tp_check.py` uses it, but the engine does not use it yet.
- **Shared memory size.** Swarm cannot raise `/dev/shm` (the `shm_size` option is not supported in stacks). The tiny model needs about 2 MiB
  of the default 64 MiB; a larger model's all-reduce slots must be checked against that limit.
- **Tiny model, random weights.** The image does not contain a real checkpoint or tokenizer yet.
- **No TLS, no authentication.** The port is open to anyone who can reach it. Put it behind a reverse proxy before exposing it.
