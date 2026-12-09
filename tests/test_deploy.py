"""The deployment files agree with each other and with the code they run."""
import ast
import importlib.util
import json
import re
import socket
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
DOCKERFILE = (ROOT / "Dockerfile").read_text(encoding="utf-8")


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def dockerfile_lines(keyword):
    return [line.split(None, 1)[1].strip() for line in DOCKERFILE.splitlines() if line.startswith(keyword + " ")]


def stack():
    yaml = pytest.importorskip("yaml")
    return yaml.safe_load((ROOT / "deploy" / "stack.yml").read_text(encoding="utf-8"))["services"]["gateway"]


def cmd_of(instruction):
    return json.loads(re.search(r"(\[.*\])\s*$", instruction.strip(), re.S).group(1))


def test_the_container_command_is_a_valid_serve_command():
    args = cmd_of(dockerfile_lines("CMD")[0])
    assert args[:2] == ["python", "scripts/serve.py"]
    options = load_script("serve").build_parser().parse_args(args[2:])        # argparse rejects a typo here
    port = int(dockerfile_lines("EXPOSE")[0])
    assert (options.host, options.port, options.model, options.workers, options.backend) == (
        "0.0.0.0", port, "tiny", 2, "process")


def test_the_image_does_not_run_as_root_and_has_a_healthcheck():
    users = dockerfile_lines("USER")
    assert users and users[-1] not in ("root", "0")
    assert "HEALTHCHECK" in DOCKERFILE and "/health" in DOCKERFILE


def test_everything_the_dockerfile_copies_exists_and_is_not_ignored():
    ignored = {line.strip() for line in (ROOT / ".dockerignore").read_text().splitlines() if line.strip()}
    for line in dockerfile_lines("COPY"):
        source = line.split()[0]
        assert (ROOT / source).exists(), f"COPY of {source}: no such file"
        assert not any(source == i or source.startswith(i.rstrip("/") + "/") for i in ignored), f"{source} is in .dockerignore"
    assert {"tests", ".git", ".venv"} <= ignored


def imports(path):
    """(third-party top-level names, grid submodules) imported by a file; for grid modules, module level only."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    outside, local = set(), set()
    for node in tree.body if path.parent.name == "grid" else ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            modules = [node.module] + ([f"grid.{a.name}" for a in node.names] if node.module == "grid" else [])
        else:
            continue
        for module in modules:
            top = module.split(".")[0]
            if top == "grid":
                if "." in module:
                    local.add(module.split(".")[1])
            elif top not in sys.stdlib_module_names:
                outside.add(top)
    return outside, local


def test_the_serve_requirements_cover_what_the_gateway_imports_and_exclude_the_heavy_ones():
    listed = {re.split(r"[<>=!~\[ ]", line.strip(), maxsplit=1)[0].lower().replace("_", "-")
              for line in (ROOT / "requirements-serve.txt").read_text().splitlines()
              if line.strip() and not line.startswith("#")}
    assert not {"torch", "grpcio", "grpcio-tools", "psutil"} & listed
    allowed = {name.replace("-", "_") for name in listed} | {"pydantic", "starlette"}   # installed with fastapi
    seen, todo, third_party = set(), ["gateway"], set()
    while todo:                                            # follow `grid` imports from the gateway
        name = todo.pop()
        if name in seen or not (ROOT / "src" / "grid" / f"{name}.py").exists():
            continue
        seen.add(name)
        outside, local = imports(ROOT / "src" / "grid" / f"{name}.py")
        third_party |= outside
        todo.extend(local)
    third_party |= imports(ROOT / "scripts" / "serve.py")[0]
    assert {"gateway", "engine", "procmodel", "model"} <= seen
    assert third_party <= allowed, f"imports missing from requirements-serve.txt: {sorted(third_party - allowed)}"


def test_the_stack_matches_the_image():
    service = stack()
    port = dockerfile_lines("EXPOSE")[0]
    assert any(str(p).endswith(f":{port}") for p in service["ports"])
    assert service["deploy"]["replicas"] == 1
    assert service["deploy"]["restart_policy"]["condition"] == "on-failure"
    limits = service["deploy"]["resources"]["limits"]
    assert limits["cpus"] and limits["memory"]
    check = " ".join(service["healthcheck"]["test"])
    assert f"127.0.0.1:{port}/health" in check and f"127.0.0.1:{port}/health" in DOCKERFILE


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def test_the_smoke_script_passes_against_a_real_server_and_fails_against_none():
    port = free_port()
    server = subprocess.Popen([sys.executable, str(ROOT / "scripts" / "serve.py"), "--port", str(port),
                               "--step-seconds", "0"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    smoke = [sys.executable, str(ROOT / "deploy" / "smoke.py")]
    try:
        done = subprocess.run(smoke + [f"http://127.0.0.1:{port}", "--expect-workers", "0", "--wait", "30"],
                              capture_output=True, text=True, timeout=60)
        assert done.returncode == 0 and "all checks passed" in done.stdout, done.stdout
    finally:
        server.terminate()
        server.wait(10)
    gone = subprocess.run(smoke + [f"http://127.0.0.1:{free_port()}", "--wait", "1"], capture_output=True, text=True, timeout=30)
    assert gone.returncode == 1 and "FAIL" in gone.stdout
