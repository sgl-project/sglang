# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Lifecycle management for an optional local native gRPC sidecar.

The Python server runs the sidecar against its native gRPC server. In
Rust-server mode the launcher on every node that hosts a Rust listener runs
one sidecar against the node's first listener, which serves gRPC on
--grpc-port.
"""

import argparse
import contextlib
import importlib
import logging
import multiprocessing as mp
import os
import signal
import threading
from typing import Callable, Iterator

from sglang.srt.runtime_context import (
    get_serving,
)
from sglang.srt.utils.network import NetworkAddress
from sglang.srt.utils.process import kill_itself_when_parent_died, kill_process_tree
from sglang.srt.utils.watchdog import SubprocessWatchdog

logger = logging.getLogger(__name__)

SGLANG_GRPC_ENDPOINT_ENV = "SGLANG_GRPC_ENDPOINT"
_DEFAULT_SIDECAR_SHUTDOWN_TIMEOUT = 45.0


def _loopback_host(host: str) -> str:
    if not host or host == "0.0.0.0":
        return "127.0.0.1"
    if host in ("::", "[::]"):
        return "::1"
    return host


def build_sidecar_endpoint(host: str, grpc_port: int) -> str:
    """Both halves are passed in: this is a string helper, and the caller is
    the one that knows where the effective values live."""
    return NetworkAddress(_loopback_host(host), grpc_port).to_url()


def _parse_sidecar_args(args: list[str] | None) -> tuple[list[str], float, str]:
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument(
        "--sidecar-shutdown-timeout",
        type=float,
        default=_DEFAULT_SIDECAR_SHUTDOWN_TIMEOUT,
    )
    parser.add_argument(
        "--sidecar-failure-policy", choices=("terminate", "ignore"), default="terminate"
    )
    parsed, provider_args = parser.parse_known_args(args or [])
    if parsed.sidecar_shutdown_timeout <= 0:
        raise ValueError("--sidecar-shutdown-timeout must be greater than 0.")
    return provider_args, parsed.sidecar_shutdown_timeout, parsed.sidecar_failure_policy


def _run_sidecar(module_name: str, args: list[str], endpoint: str) -> None:
    kill_itself_when_parent_died()
    os.environ[SGLANG_GRPC_ENDPOINT_ENV] = endpoint
    try:
        main = getattr(importlib.import_module(module_name), "main")
    except (AttributeError, ImportError) as e:
        raise RuntimeError(
            f"--sidecar requires importable module {module_name!r} "
            "with a main(argv) function."
        ) from e

    if not callable(main):
        raise RuntimeError(
            f"--sidecar requires module {module_name!r} to expose "
            "a callable main(argv)."
        )

    main(args)


class Sidecar:
    def __init__(
        self,
        proc,
        module_name: str,
        shutdown_timeout: float,
        failure_policy: str = "terminate",
    ):
        self.proc = proc
        self.module_name = module_name
        self.shutdown_timeout = shutdown_timeout
        self._watchdog = (
            SubprocessWatchdog(processes=[proc], process_names=[module_name])
            if failure_policy == "terminate"
            else None
        )

    def start(self) -> None:
        self.proc.start()
        if self._watchdog is not None:
            self._watchdog.start()
        logger.info(
            "Sidecar module %s started pid=%s",
            self.module_name,
            self.proc.pid,
        )

    def stop(self) -> None:
        if self._watchdog is not None:
            self._watchdog.stop()
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(timeout=self.shutdown_timeout)
        else:
            self.proc.join(timeout=0)

        if self.proc.is_alive():
            logger.warning("Sidecar module did not terminate; killing process tree")
            kill_process_tree(self.proc.pid, wait_timeout=self.shutdown_timeout)


def start_sidecar() -> Sidecar:
    module_name = get_serving().sidecar
    assert module_name is not None
    sidecar_args, shutdown_timeout, failure_policy = _parse_sidecar_args(
        get_serving().sidecar_args
    )
    endpoint = build_sidecar_endpoint(get_serving().host, get_serving().grpc_port)
    proc = mp.get_context("spawn").Process(
        name=f"sglang_sidecar_{module_name}",
        target=_run_sidecar,
        args=(module_name, sidecar_args, endpoint),
    )
    sidecar = Sidecar(
        proc,
        module_name,
        shutdown_timeout=shutdown_timeout,
        failure_policy=failure_policy,
    )
    sidecar.start()
    return sidecar


@contextlib.contextmanager
def rust_server_sidecar(node_hosts_listener: bool) -> Iterator[None]:
    """Run the --sidecar module for the duration of the block, against this
    node's first Rust listener. A no-op without --sidecar or on a node that
    hosts no listener."""
    if get_serving().sidecar is None or not node_hosts_listener:
        yield
        return

    # The node's first listener binds the base ports, so start_sidecar's
    # --grpc-port endpoint is the one it serves.
    sidecar = start_sidecar()
    stopped = False

    def stop() -> None:
        nonlocal stopped
        # Marked first, so a SIGTERM arriving during this stop is forwarded at
        # once instead of stopping the same process again.
        if stopped:
            return
        stopped = True
        try:
            sidecar.stop()
        except Exception:
            logger.exception("Failed to stop sidecar")

    try:
        with _stop_on_sigterm(stop):
            yield
    finally:
        stop()


@contextlib.contextmanager
def _stop_on_sigterm(stop: Callable[[], None]) -> Iterator[None]:
    """For the duration of the block, SIGTERM runs ``stop`` and then reaches
    the handler it replaced, or the default action."""
    if threading.current_thread() is not threading.main_thread():
        logger.warning(
            "The sidecar will not drain on SIGTERM: signal handlers can only be "
            "installed from the main thread."
        )
        yield
        return

    previous = signal.getsignal(signal.SIGTERM)

    def stop_then_forward(signum, frame):
        stop()
        # Pass the signal on to the handler this replaced, or to the default action.
        if callable(previous):
            previous(signum, frame)
        elif previous == signal.SIG_DFL:
            signal.signal(signum, signal.SIG_DFL)
            os.kill(os.getpid(), signum)
            # Still running: the kernel drops a default-action signal sent to
            # PID 1 of a PID namespace (a container without an init).
            raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop_then_forward)
    try:
        yield
    finally:
        signal.signal(signal.SIGTERM, previous)
