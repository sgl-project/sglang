"""Compare an in-place MLA KV scale reload with a fresh model server."""

import argparse
import json
import math
import os
import signal
import socket
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, Request, build_opener

HTTP = build_opener(ProxyHandler({}))
PROMPTS = (
    "The next prime number after 19 is",
    "Finish in two sentences: The engineer checked the bridge and noticed",
    "Give three examples of how geography can influence local agriculture.",
)


def request(base, path, payload=None, *, timeout=10):
    data = None if payload is None else json.dumps(payload).encode()
    req = Request(base + path, data=data, headers={"Content-Type": "application/json"})
    with HTTP.open(req, timeout=timeout) as response:
        raw = response.read()
    return (
        json.loads(raw) if path in ("/generate", "/update_weights_from_disk") else None
    )


@contextmanager
def server(args, model, eager, log_path):
    graph_args = (
        ["--disable-decode-cuda-graph", "--disable-prefill-cuda-graph"]
        if eager
        else ["--cuda-graph-backend-decode", "full"]
    )
    command = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        model,
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--attention-backend",
        "aiter",
        "--kv-cache-dtype",
        "fp8_e4m3",
        *graph_args,
        *args.server_args,
    ]
    base = f"http://127.0.0.1:{args.port}"
    with socket.socket() as listener:
        listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listener.bind(("127.0.0.1", args.port))
    with log_path.open("w") as log:
        process = subprocess.Popen(
            command,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={**os.environ, "SGLANG_AITER_MLA_PERSIST": "0"},
        )
        try:
            deadline = time.monotonic() + args.timeout
            while process.poll() is None and time.monotonic() < deadline:
                try:
                    request(base, "/health")
                    break
                except (URLError, TimeoutError):
                    time.sleep(1)
            else:
                raise RuntimeError(f"Server failed to become healthy. See {log_path}")
            if "aiter mla gluon is enabled" not in log_path.read_text(errors="replace"):
                raise RuntimeError(
                    f"Gluon MLA capability was not reported. See {log_path}"
                )
            yield base
        finally:
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()


def generate(base):
    results = []
    for prompt in PROMPTS:
        result = request(
            base,
            "/generate",
            {
                "text": prompt,
                "sampling_params": {
                    "temperature": 0,
                    "max_new_tokens": 16,
                    "ignore_eos": True,
                },
                "return_logprob": True,
                "logprob_start_len": -1,
            },
            timeout=120,
        )
        ids = result["output_ids"]
        scores = result["meta_info"]["output_token_logprobs"]
        if len(ids) != 16 or len(scores) != len(ids):
            raise RuntimeError("Expected 16 output tokens with associated logprobs")
        results.append((ids, [score[0] for score in scores]))
    return results


def matches(actual, expected, atol):
    return all(
        ids == expected_ids
        and all(
            math.isclose(logprob, expected_logprob, rel_tol=0, abs_tol=atol)
            for logprob, expected_logprob in zip(scores, expected_scores)
        )
        for (ids, scores), (expected_ids, expected_scores) in zip(actual, expected)
    )


def validate(args, eager):
    mode = "eager" if eager else "recapture"
    with server(
        args, args.checkpoint_a, eager, args.output / f"{mode}-reload.log"
    ) as base:
        initial = generate(base)
        response = request(
            base,
            "/update_weights_from_disk",
            {
                "model_path": args.checkpoint_b,
                "recapture_cuda_graph": not eager,
                "flush_cache": True,
            },
            timeout=args.timeout,
        )
        if not response["success"]:
            raise RuntimeError(response["message"])
        request(base, "/flush_cache?timeout=30", {}, timeout=40)
        reloaded = generate(base)
    with server(
        args, args.checkpoint_b, eager, args.output / f"{mode}-fresh.log"
    ) as base:
        fresh = generate(base)
    results = {"initial": initial, "reloaded": reloaded, "fresh": fresh}
    (args.output / f"{mode}.json").write_text(json.dumps(results, indent=2) + "\n")
    if matches(initial, fresh, args.atol):
        raise AssertionError(f"{mode}: A/B control did not change the tested output")
    if not matches(reloaded, fresh, args.atol):
        raise AssertionError(f"{mode}: reloaded and fresh checkpoint B differ")
    print(f"{mode}: reloaded matches fresh checkpoint B")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint_a")
    parser.add_argument("checkpoint_b")
    parser.add_argument("output", type=Path)
    parser.add_argument("--port", type=int, default=18228)
    parser.add_argument("--timeout", type=float, default=600)
    parser.add_argument("--atol", type=float, default=1e-3)
    cli = sys.argv[1:]
    args, server_args = (cli, [])
    if "--" in cli:
        separator = cli.index("--")
        args, server_args = cli[:separator], cli[separator + 1 :]
    args = parser.parse_args(args)
    args.server_args = server_args
    args.output.mkdir(parents=True, exist_ok=True)
    validate(args, eager=True)
    validate(args, eager=False)


if __name__ == "__main__":
    main()
