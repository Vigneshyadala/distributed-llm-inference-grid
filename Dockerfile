# The inference gateway: FastAPI + WebSocket dashboard, the engine, and (by default) two
# tensor-parallel worker processes running the tiny random-weight transformer.
#
#   docker build -t grid-gateway:latest .
#   docker run --rm -p 23456:23456 grid-gateway:latest
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /app

# dependencies first, so a code change does not reinstall them
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

COPY src ./src
COPY scripts/serve.py ./scripts/serve.py

# never run as root
RUN useradd --create-home --uid 10001 grid
USER grid

EXPOSE 23456

HEALTHCHECK --interval=10s --timeout=3s --start-period=20s --retries=3 \
  CMD ["python", "-c", "import sys, urllib.request; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:23456/health', timeout=2).status == 200 else 1)"]

CMD ["python", "scripts/serve.py", "--host", "0.0.0.0", "--port", "23456", "--model", "tiny", "--workers", "2", "--backend", "process"]
