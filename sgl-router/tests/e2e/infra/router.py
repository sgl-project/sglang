"""Minimal sgl-router launcher class for e2e tests.

sgl-router is a Rust binary
(`sgl-router/target/release/sgl-router`) configured entirely
through CLI flags. This Router execs the binary with `--worker-urls <...>`
(static discovery) plus the model + policy flags.

Supported lifecycles:
  - Regular mode: one model, N worker URLs, single policy.
  - PD mode: one model; prefill + decode URLs all go into one
    `--worker-urls` static list. Each worker is seeded as
    `WorkerMode::Plain` and its actual prefill/decode role + bootstrap
    port are resolved from `/server_info` introspection, after which the
    router isolates the PD pools at request time.

Use as a context manager:

    with Router() as router:
        router.start_regular(model_id="...", tokenizer_path="...", worker_urls=[...])
        resp = httpx.post(f"{router.base_url}/v1/chat/completions", json=...)
"""

from __future__ import annotations

import logging
import os
import signal
import socket
import subprocess
import tempfile
import time
from pathlib import Path

import httpx

logger = logging.getLogger(__name__)

# The cargo workspace root: infra -> e2e -> tests -> sgl-router.
_SGL_ROUTER_ROOT = Path(__file__).resolve().parent.parent.parent.parent


def router_binary_path() -> Path:
    """``SGL_ROUTER_BINARY`` if set, else the release build under ``CARGO_TARGET_DIR``."""
    env_binary = os.environ.get("SGL_ROUTER_BINARY")
    if env_binary:
        return Path(env_binary)
    target_dir = os.environ.get("CARGO_TARGET_DIR", str(_SGL_ROUTER_ROOT / "target"))
    return Path(target_dir) / "release" / "sgl-router"


def _get_open_port() -> int:
    """Reserve an ephemeral TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _resolve_tokenizer_path(tokenizer_path: str) -> str:
    """Resolve a HuggingFace repo ID to a local ``tokenizer.json`` path.

    sgl-router's tokenizer loader treats the input as a filesystem path and
    inspects its extension; a bare HF id like ``Qwen/Qwen3-0.6B`` looks
    like a file with extension ``.6B`` and is rejected. When the HF Hub
    cache already has the tokenizer, point the loader at the on-disk
    ``tokenizer.json`` directly. Pass paths/URLs through unchanged.
    """
    p = Path(tokenizer_path)
    if p.exists():
        return str(p)
    try:
        from huggingface_hub import try_to_load_from_cache  # type: ignore[import]

        cached = try_to_load_from_cache(tokenizer_path, "tokenizer.json")
        if cached and Path(cached).is_file():
            return str(cached)
    except Exception as exc:  # noqa: BLE001
        # A cache miss is normal; log other failures (corrupt cache,
        # signature change) so a later tokenizer-load error is traceable
        # rather than mysterious.
        logger.debug("HF tokenizer cache lookup failed for %r: %s", tokenizer_path, exc)
    return tokenizer_path


class Router:
    """Lifecycle-managed sgl-router instance for e2e tests.

    Not thread-safe; assume one Router per test (or per fixture scope).
    """

    def __init__(
        self,
        host: str = "127.0.0.1",
        port: int | None = None,
        binary: Path | None = None,
        proxy_request_timeout_secs: int | None = None,
        stale_request_timeout_secs: int | None = None,
    ):
        self.host = host
        self.port = port or _get_open_port()
        self.base_url = f"http://{self.host}:{self.port}"
        self.binary = Path(binary) if binary is not None else router_binary_path()

        # Test-side overrides for the router's tunables. Both default to
        # `None`, in which case the router uses its production defaults
        # (60 s proxy timeout, 300 s stale-request timeout). Tests set
        # these short so per-request failures and stale-request expiry
        # surface within the test's wall-time budget.
        self.proxy_request_timeout_secs = proxy_request_timeout_secs
        self.stale_request_timeout_secs = stale_request_timeout_secs

        self.process: subprocess.Popen | None = None
        self.log_path: Path | None = None
        self._started: bool = False
        # Track child workers we spawned so __exit__ can tear them down.
        self._owned_workers: list[subprocess.Popen] = []

    # ----- context manager -------------------------------------------------

    def __enter__(self) -> Router:
        return self

    def __exit__(self, *exc) -> None:
        self.shutdown()

    # ----- start ----------------------------------------------------------

    def start_regular(
        self,
        *,
        model_id: str,
        tokenizer_path: str,
        worker_urls: list[str],
        policy: str | None = None,
        kv_indexer_endpoint: str | None = None,
        extra_args: list[str] | None = None,
        timeout: float = 60.0,
    ) -> None:
        """Start the router in regular (non-PD) mode.

        Args:
            model_id: The model identifier the router will dispatch under.
            tokenizer_path: Path or HF ID for the tokenizer the router uses
                            for cache-aware tokenization.
            worker_urls: URLs of already-running ``sglang.launch_server``
                         instances. The router uses ``static_urls`` discovery;
                         each worker's mode (plain) and any disaggregation
                         metadata are learned from ``/server_info``.
            policy: Policy kind, e.g. ``power_of_two``, ``cache_aware`` or
                    ``session_aware``. ``None`` leaves the router's default.
                    A legacy-only kind such as ``load_based`` also needs
                    ``extra_args=["--chat-routing", "legacy"]``.
            kv_indexer_endpoint: Optional external KV Indexer gRPC endpoint.
            extra_args: Further router flags, appended verbatim.
            timeout: How long to wait for ``/readyz`` before giving up.
        """
        self._launch(
            self._build_args(
                model_id=model_id,
                tokenizer_path=tokenizer_path,
                urls=list(worker_urls),
                policy=policy,
                kv_indexer_endpoint=kv_indexer_endpoint,
                extra_args=extra_args,
            ),
            timeout=timeout,
        )

    def start_pd(
        self,
        *,
        model_id: str,
        tokenizer_path: str,
        prefill_urls: list[str],
        decode_urls: list[str],
        policy: str | None = None,
        extra_args: list[str] | None = None,
        timeout: float = 60.0,
    ) -> None:
        """Start the router in PD-disaggregated mode.

        All prefill + decode URLs go into one ``static_urls`` list. The
        router seeds each worker as ``WorkerMode::Plain`` and the
        manager's ``/server_info`` introspect step overrides mode +
        ``bootstrap_port`` from the worker's self-disclosure. Workers
        must have been launched with ``--disaggregation-mode`` and
        ``--disaggregation-bootstrap-port`` for the PD role to be
        picked up (see ``model_pool.spawn_worker``); modern SGLang is
        assumed.
        """
        self._launch(
            self._build_args(
                model_id=model_id,
                tokenizer_path=tokenizer_path,
                urls=list(prefill_urls) + list(decode_urls),
                policy=policy,
                extra_args=extra_args,
            ),
            timeout=timeout,
        )

    # ----- shutdown --------------------------------------------------------

    def shutdown(self) -> None:
        """SIGTERM the router; SIGKILL after 30s. Idempotent."""
        if self.process is not None and self.process.poll() is None:
            try:
                self.process.send_signal(signal.SIGTERM)
                try:
                    self.process.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            except ProcessLookupError:
                pass
        self.process = None
        self._started = False
        # Tear down any owned upstream workers.
        for w in self._owned_workers:
            if w.poll() is None:
                try:
                    w.send_signal(signal.SIGTERM)
                    try:
                        w.wait(timeout=30)
                    except subprocess.TimeoutExpired:
                        w.kill()
                        w.wait()
                except ProcessLookupError:
                    pass
        self._owned_workers.clear()

    # ----- HTTP introspection helpers -------------------------------------

    def healthy(self, timeout: float = 5.0) -> bool:
        try:
            resp = httpx.get(f"{self.base_url}/healthz", timeout=timeout)
            return resp.status_code == 200
        except (httpx.RequestError, httpx.TimeoutException):
            return False

    def ready(self, timeout: float = 5.0) -> bool:
        try:
            resp = httpx.get(f"{self.base_url}/readyz", timeout=timeout)
            return resp.status_code == 200
        except (httpx.RequestError, httpx.TimeoutException):
            return False

    def metrics_text(self, timeout: float = 5.0) -> str | None:
        try:
            resp = httpx.get(f"{self.base_url}/metrics", timeout=timeout)
            if resp.status_code == 200:
                return resp.text
            return None
        except (httpx.RequestError, httpx.TimeoutException):
            return None

    # ----- internals ------------------------------------------------------

    def _build_args(
        self,
        *,
        model_id: str,
        tokenizer_path: str,
        urls: list[str],
        policy: str | None,
        kv_indexer_endpoint: str | None = None,
        extra_args: list[str] | None = None,
    ) -> list[str]:
        resolved_tokenizer = _resolve_tokenizer_path(tokenizer_path)

        args = [
            "--host",
            self.host,
            "--port",
            str(self.port),
            "--model-id",
            model_id,
            "--tokenizer-path",
            resolved_tokenizer,
        ]
        if policy is not None:
            args += ["--policy", policy]
        # Optional tunables — only pass them if a test overrode them, so
        # the router's production defaults apply otherwise.
        if self.proxy_request_timeout_secs is not None:
            args += ["--request-timeout-secs", str(self.proxy_request_timeout_secs)]
        if self.stale_request_timeout_secs is not None:
            args += [
                "--stale-request-timeout-secs",
                str(self.stale_request_timeout_secs),
            ]
        if kv_indexer_endpoint is not None:
            args += ["--kv-indexer-endpoint", kv_indexer_endpoint]
        if extra_args:
            args += list(extra_args)
        # `--worker-urls` is multi-valued; keep it last so clap doesn't
        # absorb a following flag as a URL.
        args += ["--worker-urls", *urls]
        return args

    def _launch(self, args: list[str], *, timeout: float) -> None:
        if not self.binary.exists():
            raise RuntimeError(
                f"sgl-router binary not found at {self.binary}. "
                "Build it first: `cd sgl-router && cargo build --release` "
                "or set SGL_ROUTER_BINARY to the binary path."
            )
        logger.info("sgl-router args: %s", args)

        # A file, not a pipe nothing drains: a full pipe blocks the router.
        self.log_path = Path(tempfile.gettempdir()) / f"sgl-router-{self.port}.log"
        with open(self.log_path, "w") as log_handle:
            self.process = subprocess.Popen(
                [str(self.binary), *args],
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )

        try:
            self._wait_ready(timeout=timeout)
        except Exception:
            self.shutdown()
            raise
        self._started = True

    def _wait_ready(self, *, timeout: float) -> None:
        deadline = time.time() + timeout
        last_exc: Exception | None = None
        while time.time() < deadline:
            if self.process is not None and self.process.poll() is not None:
                raise RuntimeError(
                    f"sgl-router exited during startup with code "
                    f"{self.process.returncode}. output:\n{self.log_tail()}",
                )
            try:
                resp = httpx.get(f"{self.base_url}/readyz", timeout=2.0)
                if resp.status_code == 200:
                    return
            except (httpx.RequestError, httpx.TimeoutException) as exc:
                last_exc = exc
            time.sleep(0.5)
        raise TimeoutError(
            f"sgl-router did not become ready at {self.base_url} within {timeout}s "
            f"(last error: {last_exc}); log tail:\n{self.log_tail()}"
        )

    def log_tail(self, lines: int = 200) -> str:
        """Last `lines` of the router's log, for failure diagnostics."""
        if self.log_path is None:
            return "(no log file)"
        try:
            return "\n".join(
                self.log_path.read_text(errors="replace").splitlines()[-lines:]
            )
        except OSError:
            return f"({self.log_path} unreadable)"
