# SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
# SPDX-License-Identifier: Apache-2.0
"""Exercise a single Router process from empty static pool to recovery."""

import argparse
import json
import socket
import subprocess
import tempfile
import threading
from contextlib import ExitStack, contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from time import monotonic, sleep
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

MODEL = "tiny"
CHAT = "/v1/chat/completions"
OVERLOADED = {
    "error": {"code": "fixture_overloaded", "message": "worker queue is full"}
}
PROMPT = {"model": MODEL, "messages": [{"role": "user", "content": "hello"}]}
CLIENT = build_opener(ProxyHandler({}))


class WorkerHandler(BaseHTTPRequestHandler):
    def log_message(self, *_args):
        pass

    def reply(self, status, value):
        body = json.dumps(value).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/server_info", "/model_info"):
            self.reply(200, {"served_model_name": MODEL, "model_path": MODEL})
        else:
            self.reply(404, {})

    def do_POST(self):
        self.rfile.read(int(self.headers["Content-Length"]))
        if self.path != CHAT:
            self.reply(404, {})
        elif self.server.overloaded:
            self.reply(503, OVERLOADED)
        else:
            self.reply(
                200,
                {
                    "model": MODEL,
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": self.server.worker_name,
                            },
                            "finish_reason": "stop",
                        }
                    ],
                },
            )


def reserve_worker(stack, worker_name, port=0):
    server = stack.enter_context(
        ThreadingHTTPServer(("127.0.0.1", port), WorkerHandler, bind_and_activate=False)
    )
    # Reserve the static address without listening so startup has no usable worker.
    server.server_bind()
    server.worker_name = worker_name
    server.overloaded = False
    return server


@contextmanager
def listen(server):
    server.server_activate()
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield server
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def request(base, path, data=None):
    kwargs = {}
    if data is not None:
        kwargs = {
            "data": json.dumps(data).encode(),
            "headers": {"Content-Type": "application/json"},
        }
    try:
        with CLIENT.open(Request(base + path, **kwargs), timeout=2) as response:
            status, body = response.status, response.read()
    except HTTPError as error:
        with error:
            status, body = error.code, error.read()
    except (URLError, TimeoutError):
        return None, None
    return status, json.loads(body) if body else None


def wait_for_status(call, code, seconds, phase):
    deadline = monotonic() + seconds
    last = (None, None)
    while monotonic() < deadline:
        last = call()
        if last[0] == code:
            return last
        sleep(0.05)
    raise AssertionError(f"{phase}: expected {code}, last response was {last}")


def wait_for_workers(chat, expected):
    # Allow for the Router's 30-second reconcile tick after cold startup.
    deadline = monotonic() + 45
    served = set()
    while monotonic() < deadline:
        result = chat()
        status, body = result
        if status == 200:
            worker = body["choices"][0]["message"]["content"]
            assert worker in expected, f"unexpected worker response: {worker!r}"
            served.add(worker)
            if served == expected:
                return result, sorted(served)
        sleep(0.05)
    raise AssertionError(
        f"registration: expected chat responses from {sorted(expected)}, "
        f"saw {sorted(served)}"
    )


def probe(base):
    return {
        path: request(base, path)[0] for path in ("/healthz", "/readyz", "/readiness")
    }


@contextmanager
def router_process(binary, addresses):
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    base = f"http://127.0.0.1:{port}"
    command = [
        binary,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--model-id",
        MODEL,
        "--no-tokenizer",
        "--policy",
        "round_robin",
        "--retry-max-attempts",
        "2",
        "--retry-initial-backoff-ms",
        "0",
        "--cb-threshold",
        "1",
        "--cb-cool-down-secs",
        "1",
        "--shutdown-drain-secs",
        "0",
        "--worker-urls",
        *(f"http://127.0.0.1:{p}" for p in addresses),
    ]
    with tempfile.TemporaryFile(mode="w+", encoding="utf-8") as logs:
        process = subprocess.Popen(command, stdout=logs, stderr=logs)
        try:
            yield base
            assert process.poll() is None, "router exited during the lifecycle"
        except Exception:
            logs.seek(0)
            print(logs.read()[-6000:])
            raise
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=4)


def verify(binary):
    receipts = {}

    def record(phase, base, chat_response):
        status, body = chat_response
        receipts[phase] = {
            **probe(base),
            "chat_status": status,
            "error_code": (body or {}).get("error", {}).get("code"),
        }
        assert receipts[phase]["/healthz"] == 200, receipts[phase]
        return receipts[phase]

    with ExitStack() as sockets:
        first = reserve_worker(sockets, "worker-1")
        second = reserve_worker(sockets, "worker-2")
        ports = [first.server_port, second.server_port]
        with router_process(binary, ports) as base:

            def chat():
                return request(base, CHAT, PROMPT)

            wait_for_status(lambda: request(base, "/healthz"), 200, 10, "startup")
            cold = record("startup_no_worker", base, chat())
            assert (
                cold["/readyz"] == cold["/readiness"] == cold["chat_status"] == 503
            ), cold
            assert cold["error_code"] == "no_healthy_workers", cold
            models = request(base, "/v1/models")
            assert models[0] == 200 and models[1]["data"][0]["id"] == MODEL, models

            with listen(first), listen(second):
                result, served = wait_for_workers(
                    chat, {first.worker_name, second.worker_name}
                )
                registered = record("registered", base, result)
                registered["workers_served"] = served
                assert registered["/readyz"] == registered["/readiness"] == 200, (
                    registered
                )

                first.overloaded = second.overloaded = True
                busy = record("overload", base, chat())
                assert busy["/readyz"] == busy["/readiness"] == 200, busy
                assert (
                    busy["chat_status"] == 503
                    and busy["error_code"] == "fixture_overloaded"
                ), busy

            for port in ports:
                with socket.socket() as check:
                    check.settimeout(1)
                    assert check.connect_ex(("127.0.0.1", port)) != 0, port
            lost = record("all_disconnected", base, chat())
            assert (
                lost["chat_status"] == 502
                and lost["error_code"] == "upstream_unreachable"
            ), lost

            with listen(reserve_worker(sockets, first.worker_name, ports[0])):
                recovered = wait_for_status(
                    chat, 200, 8, "recovery at the same static address"
                )
                assert (
                    recovered[1]["choices"][0]["message"]["content"]
                    == first.worker_name
                ), recovered
                recovered_probes = record("recovered", base, recovered)
                assert (
                    recovered_probes["/readyz"] == recovered_probes["/readiness"] == 200
                )
    print(json.dumps(receipts, sort_keys=True))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("router_binary")
    args = parser.parse_args()
    verify(args.router_binary)
