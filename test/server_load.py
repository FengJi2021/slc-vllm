#!/usr/bin/env python3
"""Verify a running server through HTTP: stream, stop, cancel and queued load."""
import argparse
from contextlib import contextmanager
import concurrent.futures
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.verification import Unsupported, metadata, verification_lock, write_evidence


class Client:
    def __init__(self, base_url, timeout):
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        self.headers = {}
        if os.environ.get("SLC_API_KEY"):
            self.headers["Authorization"] = "Bearer " + os.environ["SLC_API_KEY"]
        self.model = self.get("/models")["data"][0]["id"]

    def get(self, path):
        with urllib.request.urlopen(urllib.request.Request(self.base_url + path, headers=self.headers), timeout=self.timeout) as response:
            return json.load(response)

    def open(self, body):
        request = urllib.request.Request(self.base_url + "/chat/completions",
                                         data=json.dumps(dict(body, model=self.model)).encode(),
                                         headers=dict(self.headers, **{"Content-Type": "application/json"}))
        return urllib.request.urlopen(request, timeout=self.timeout)

    def complete(self, prompt, max_tokens, stream=False, stop=None, cancel=False, started=None):
        body = {"messages": [{"role": "user", "content": prompt}], "temperature": 0,
                "max_tokens": max_tokens, "stream": stream,
                "chat_template_kwargs": {"enable_thinking": False}}
        if stop is not None:
            body["stop"] = stop
        if stream:
            body["stream_options"] = {"include_usage": True}
        begin = time.perf_counter()
        with self.open(body) as response:
            if not stream:
                payload = json.load(response)
                choice = payload["choices"][0]
                return {"content": choice["message"].get("content") or "",
                        "reasoning": choice["message"].get("reasoning_content") or "",
                        "usage": payload["usage"], "finish_reason": choice["finish_reason"],
                        "wall_seconds": time.perf_counter() - begin}
            content, reasoning, usage, finish, ttft = "", "", None, None, None
            done = False
            for raw in response:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    done = True
                    break
                event = json.loads(data)
                if event.get("usage"):
                    usage = event["usage"]
                for choice in event.get("choices", []):
                    delta = choice.get("delta", {})
                    text, thought = delta.get("content") or "", delta.get("reasoning_content") or ""
                    content += text
                    reasoning += thought
                    if (text or thought) and ttft is None:
                        ttft = time.perf_counter() - begin
                        if started:
                            started.set()
                        if cancel:
                            return {"cancelled": True, "ttft_seconds": ttft,
                                    "wall_seconds": time.perf_counter() - begin}
                    finish = choice.get("finish_reason") or finish
            elapsed = time.perf_counter() - begin
            if not done or not finish or not usage or ttft is None:
                raise AssertionError("stream missing DONE, finish reason, usage or generated text")
            tokens = usage["completion_tokens"]
            return {"content": content, "reasoning": reasoning, "usage": usage,
                    "finish_reason": finish, "ttft_seconds": ttft, "wall_seconds": elapsed,
                    "decode_tokens_per_second": (tokens - 1) / (elapsed - ttft) if tokens > 1 and elapsed > ttft else None}


def require_equal(nonstream, stream):
    if (nonstream["content"], nonstream["reasoning"]) != (stream["content"], stream["reasoning"]):
        raise AssertionError("greedy stream differs from nonstream")
    if nonstream["usage"]["completion_tokens"] != stream["usage"]["completion_tokens"]:
        raise AssertionError("stream and nonstream usage disagree")


def check_stop(baseline, stopped, needle):
    expected = baseline["content"].split(needle, 1)[0]
    if stopped["content"] != expected or stopped["finish_reason"] != "stop":
        raise AssertionError("observed stop string was not withheld at the expected boundary")


def public_result(result):
    # Timings and counts suffice; evidence need not retain model-generated text.
    return {key: value for key, value in result.items() if key not in ("content", "reasoning")}


def run_checks(client, concurrency, max_tokens, max_short_ttft, require_overlap):
    prompt = "Count from 1 to 30 separated by commas."
    baseline = client.complete(prompt, max_tokens)
    streamed = client.complete(prompt, max_tokens, stream=True)
    require_equal(baseline, streamed)
    if len(baseline["content"]) < 4:
        raise Unsupported("checkpoint did not emit enough visible text for an observed stop test")
    needle = baseline["content"][len(baseline["content"]) // 3:][:4]
    stopped = client.complete(prompt, max_tokens, stop=[needle])
    check_stop(baseline, stopped, needle)
    stopped_stream = client.complete(prompt, max_tokens, stream=True, stop=[needle])
    require_equal(stopped, stopped_stream)
    cancelled = client.complete("Write a long explanation of a KV cache.", max_tokens * 4,
                                stream=True, cancel=True)
    if not cancelled.get("cancelled"):
        raise AssertionError("cancellation did not interrupt a generated stream")
    recovered = client.complete("Say hello.", 8, stream=True)
    if recovered["ttft_seconds"] > max_short_ttft:
        raise AssertionError("request after cancellation missed the configured recovery deadline")
    first = threading.Event()
    with concurrent.futures.ThreadPoolExecutor(max_workers=concurrency) as executor:
        long = executor.submit(client.complete, "Write a long numbered list explaining KV caches.",
                               max_tokens * 4, True, None, False, first)
        if not first.wait(client.timeout):
            # Surface a failed HTTP request directly instead of hiding it as a wait timeout.
            if long.done():
                long.result()
            raise AssertionError("long request did not begin streaming")
        short_started = time.perf_counter()
        shorts = [executor.submit(client.complete, f"What is {i} plus one?", 8, True)
                  for i in range(concurrency - 1)]
        results = []
        short_finished_before_long = False
        for future in concurrent.futures.as_completed(shorts):
            results.append(future.result())
            short_finished_before_long |= not long.done()
        long_result = long.result()
    if any(r["ttft_seconds"] > max_short_ttft for r in results):
        raise AssertionError("a concurrent short request missed the configured TTFT deadline")
    if require_overlap and not short_finished_before_long:
        raise AssertionError("no short request completed while the long request was active")
    return {"nonstream": public_result(baseline), "stream": public_result(streamed),
            "stop": public_result(stopped), "cancellation": cancelled,
            "recovery": public_result(recovered), "long_request": public_result(long_result),
            "short_requests": [public_result(r) for r in results],
            "concurrent_wall_seconds": time.perf_counter() - short_started,
            "short_finished_before_long": short_finished_before_long}



@contextmanager
def server_session(args, fd):
    """Optionally own server startup and teardown inside the resource slot."""
    if not args.launch_model:
        yield
        return
    url = urlparse(args.base_url)
    if url.hostname not in ("localhost", "127.0.0.1") or url.scheme != "http":
        raise ValueError("--launch-model requires an http localhost base URL")
    engine_root = Path(os.environ.get("SLC_ENGINE_ROOT", Path(__file__).resolve().parents[1]))
    command = [sys.executable, "-m", "dvllm.server.cli", "--model", os.path.expanduser(args.launch_model),
               "--device", args.device, "--host", url.hostname, "--port", str(url.port or 80), *args.server_arg]
    log_path = Path(args.output).expanduser().with_suffix(".server.log")
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w") as log:
        process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT,
                                   cwd=engine_root, pass_fds=(fd,), start_new_session=True)
        try:
            deadline = time.monotonic() + args.timeout
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"server exited during startup; see {log_path}")
                try:
                    with urllib.request.urlopen(args.base_url.rsplit("/v1", 1)[0] + "/health", timeout=1):
                        break
                except OSError:
                    if time.monotonic() >= deadline:
                        raise TimeoutError("server startup exceeded timeout")
                    time.sleep(0.1)
            yield
        finally:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--launch-model", help="start and stop a local server while holding the same resource lock")
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda", "auto"])
    parser.add_argument("--server-arg", action="append", default=[], help="extra server argument; use --server-arg=--flag")
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--timeout", type=float, default=120)
    parser.add_argument("--max-short-ttft", type=float, default=60)
    parser.add_argument("--require-overlap", action="store_true", help="accept continuous serving only with observed short/long overlap")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.concurrency < 2 or args.max_tokens < 4 or min(args.timeout, args.max_short_ttft) <= 0:
        parser.error("require concurrency >= 2, max-tokens >= 4 and positive deadlines")
    payload = metadata(vars(args))
    try:
        # For a server launched under local_verify, put this client in the same
        # child process tree so it inherits the lock descriptor. An externally
        # launched server must be otherwise idle during this client-owned slot.
        with verification_lock() as fd, server_session(args, fd):
            client = Client(args.base_url, args.timeout)
            payload["model"] = client.model
            payload["checks"] = run_checks(client, args.concurrency, args.max_tokens,
                                           args.max_short_ttft, args.require_overlap)
            payload["status"] = "passed"
    except Unsupported as exc:
        payload.update(status="unsupported", error=str(exc))
    except Exception as exc:
        payload.update(status="failed", error=f"{type(exc).__name__}: {exc}")
    write_evidence(args.output, payload)
    print(json.dumps({"status": payload["status"], "error": payload.get("error")}))
    return 0 if payload["status"] == "passed" else 2 if payload["status"] == "unsupported" else 1


if __name__ == "__main__":
    sys.exit(main())
