"""Step 0 probe for the local InferX server. See docs/engine_refactor_baseline.md."""

import http.client
import json
from pathlib import Path
import statistics
import sys
import subprocess
import time


def connect():
    return http.client.HTTPConnection("127.0.0.1", 18947, timeout=30)


def inflight():
    conn = connect()
    try:
        conn.request("GET", "/metrics")
        return json.loads(conn.getresponse().read())["server"]["inflight"]
    finally:
        conn.close()


def generate(disconnect=False):
    body = json.dumps({
        "prompt": "Explain how a compiler works in detail.",
        "temperature": 0,
        "max_tokens": 256 if disconnect else 64,
        "stream": True,
        "stream_options": {"include_usage": True},
    })
    conn = connect()
    start = time.perf_counter()
    first = tokens = None
    try:
        conn.request("POST", "/v1/completions", body, {"Content-Type": "application/json"})
        with conn.getresponse() as response:
            if response.status != 200:
                raise RuntimeError(response.read())
            for line in response:
                if not line.strip():
                    continue
                if line.strip() == b"data: [DONE]" and first and tokens:
                    return (first - start) * 1000, tokens, time.perf_counter() - start
                event = json.loads(line.removeprefix(b"data: "))
                if "error" in event:
                    raise RuntimeError(event)
                if "usage" in event:
                    tokens = event["usage"]["completion_tokens"]
                if first is None and event.get("choices") and event["choices"][0]["text"]:
                    first = time.perf_counter()
                    if disconnect:
                        return
            raise RuntimeError("Incomplete completion stream")
    finally:
        conn.close()


def active_requests(log):
    # Use a fresh, dedicated server log. Its wall clock may jump under WSL.
    lines = log.read_text().splitlines()
    admitted = {line.split()[-1] for line in lines if "engine admitted request " in line}
    finished = {line.split()[-1] for line in lines if "engine finished request " in line}
    if not admitted:
        raise RuntimeError("Expected INFERX_VLOG=1 engine admission logs")
    return len(admitted - finished)


def main():
    log = Path(sys.argv[1])
    if inflight():
        raise RuntimeError("Expected an idle test server")
    generate()  # Warm up before measuring.
    monitor = subprocess.Popen(
        ["nvidia-smi", "-i", "0", "--query-gpu=memory.used",
         "--format=csv,noheader,nounits", "-lms", "50"],
        stdout=subprocess.PIPE, text=True,
    )
    try:
        runs = [generate() for _ in range(5)]
    finally:
        monitor.terminate()
        samples, _ = monitor.communicate()
    ttft, tokens, elapsed = zip(*runs)
    generate(disconnect=True)
    closed = time.perf_counter()
    trace = []
    for offset in (0, 0.05, 0.25, 1, 3):
        time.sleep(max(0, closed + offset - time.perf_counter()))
        trace.append((round((time.perf_counter() - closed) * 1000), active_requests(log), inflight()))
    print(json.dumps({
        "runs_ms_tokens_seconds": runs,
        "median_ttft_ms": statistics.median(ttft),
        "output_tokens_per_second": sum(tokens) / sum(elapsed),
        "device_peak_mib": max(map(int, samples.splitlines())),
        "ms_after_disconnect_engine_active_http_inflight": trace,
    }, indent=2))


if __name__ == "__main__":
    main()
