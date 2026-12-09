"""Check a running gateway end to end: health, one generation, the stats, the workers.

    python deploy/smoke.py                          http://127.0.0.1:23456
    python deploy/smoke.py http://127.0.0.1:8765 --expect-workers 2

Exits 0 if everything is as expected, 1 otherwise, and prints one line per check.
Uses only the standard library, so it runs anywhere Python does.
"""
import argparse
import json
import sys
import time
import urllib.request


def get(url, timeout=5):
    with urllib.request.urlopen(url, timeout=timeout) as reply:
        return json.loads(reply.read())


def post(url, body, timeout=30):
    request = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=timeout) as reply:
        return json.loads(reply.read())


def wait_for_health(base, seconds):
    deadline, last = time.time() + seconds, None
    while time.time() < deadline:
        try:
            if get(base + "/health").get("status") == "ok":
                return True
        except OSError as exc:
            last = exc
        time.sleep(1)
    print(f"FAIL  /health did not answer within {seconds:g} s ({last})")
    return False


def check(base, expect_workers, wait):
    results = []

    def report(ok, text):
        results.append(ok)
        print(("ok    " if ok else "FAIL  ") + text)

    if not wait_for_health(base, wait):
        return False
    report(True, "/health answers ok")
    reply = post(base + "/v1/generate", {"prompt": "smoke test of the grid", "max_new_tokens": 4})
    report(len(reply.get("tokens", [])) == 4 and reply.get("finish_reason") == "length",
           f"/v1/generate returned {len(reply.get('tokens', []))} tokens ({reply.get('finish_reason')})")
    stats = get(base + "/stats")
    report(stats.get("scheduler", {}).get("finished", 0) >= 1, "/stats counts the finished request")
    if expect_workers is not None:
        report(stats.get("workers") == expect_workers, f"/stats reports {stats.get('workers')} workers (expected {expect_workers})")
    report(stats.get("cache", {}).get("blocks_used") == 0, "the cache gave every block back")
    return all(results)


def main():
    parser = argparse.ArgumentParser(description="Smoke-test a running gateway.")
    parser.add_argument("url", nargs="?", default="http://127.0.0.1:23456")
    parser.add_argument("--expect-workers", type=int, default=2, help="workers /stats must report (0 to skip the check)")
    parser.add_argument("--wait", type=float, default=30, help="seconds to wait for the gateway to come up")
    args = parser.parse_args()
    try:
        ok = check(args.url.rstrip("/"), args.expect_workers or None, args.wait)
    except (OSError, ValueError) as exc:
        print(f"FAIL  {type(exc).__name__}: {exc}")
        ok = False
    print("all checks passed" if ok else "some checks failed")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
