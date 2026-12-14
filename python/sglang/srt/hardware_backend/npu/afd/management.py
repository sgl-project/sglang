"""Optional loopback-only management for a standalone FFN rank."""

import json
import math
import os
import signal
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer


class _Handler(BaseHTTPRequestHandler):
    def _reply(self, status):
        body = json.dumps(self.server.worker.snapshot()).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path in ("/health", "/status"):
            self._reply(200)
        elif self.path == "/ready":
            self._reply(200 if self.server.worker.ready else 503)
        else:
            self.send_error(404)

    def do_POST(self):
        # Do not allow browser cross-origin requests to stop a local rank.
        if self.path != "/stop":
            self.send_error(404)
        elif "Origin" in self.headers or self.headers.get("Host") not in (
            f"127.0.0.1:{self.server.server_port}",
            f"localhost:{self.server.server_port}",
        ):
            self.send_error(403)
        else:
            self.server.worker.request_stop()
            self._reply(202)

    def log_message(self, *args):
        pass


class _Server(ThreadingHTTPServer):
    def service_actions(self):
        self.worker.check_timeout()


class WorkerStatus:
    def __init__(self, shard, timeout):
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("FFN shutdown timeout must be finite and positive")
        self.shard = shard
        self.timeout = timeout
        self.phase = "loading"
        self.completed = 0
        self.resources_released = False
        self.stop_at = None

    @property
    def ready(self):
        return self.phase == "serving" and self.stop_at is None

    def snapshot(self):
        return {
            "shard": self.shard,
            "phase": self.phase,
            "ready": self.ready,
            "stop_requested": self.stop_at is not None,
            "completed_transactions": self.completed,
            "resources_released": self.resources_released,
        }

    def request_stop(self, *_):
        if self.stop_at is None:
            self.stop_at = time.monotonic()

    def check_timeout(self):
        # A pending MC2 receive cannot be cancelled from Python. Never
        # destroy weights/graphs under a live device transaction.
        if (
            self.stop_at is not None
            and not self.resources_released
            and time.monotonic() - self.stop_at >= self.timeout
        ):
            self.abort("shutdown timed out")

    def abort(self, reason):
        self.phase = "failed"
        try:
            print(reason, self.snapshot(), file=sys.stderr, flush=True)
        finally:
            os._exit(1)

    def start(self, port, local_rank):
        if not 0 <= port <= 65535 or (port and port + local_rank > 65535):
            raise ValueError("Invalid local FFN status port")
        self.server = _Server(("127.0.0.1", port + local_rank if port else 0), _Handler)
        self.server.worker = self
        self.previous = {
            sig: signal.signal(sig, self.request_stop)
            for sig in (signal.SIGTERM, signal.SIGINT)
        }
        threading.Thread(
            target=self.server.serve_forever,
            args=(0.1,),
            name="afd-ffn-status",
            daemon=True,
        ).start()
        print(
            f"FFN management shard={self.shard} port={self.server.server_port}",
            flush=True,
        )

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        for sig, handler in self.previous.items():
            signal.signal(sig, handler)
