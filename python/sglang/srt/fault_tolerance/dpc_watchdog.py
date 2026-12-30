from __future__ import annotations

import logging
import threading
from contextlib import contextmanager
from multiprocessing import Process
from multiprocessing.connection import wait
from typing import Iterator

import zmq

from sglang.srt.managers.io_struct import (
    FaultToleranceDPExitOutput,
    FaultToleranceWatchdogHeartbeatOutput,
    sock_send,
)
from sglang.srt.utils.network import (
    get_zmq_socket,
    is_zmq_endpoint_ipv6,
    zmq_connect,
)

logger = logging.getLogger(__name__)

FT_WATCHDOG_POLL_INTERVAL = 3.0


class DPCFaultToleranceWatchdog:
    """Report local scheduler exits and watchdog reachability."""

    def __init__(
        self,
        *,
        context: zmq.Context,
        tokenizer_endpoint: str,
        first_global_rank: int,
        processes: list[Process],
        process_dp_ranks: list[int],
    ) -> None:
        self._context = context
        self._tokenizer_endpoint = tokenizer_endpoint
        self._heartbeat = FaultToleranceWatchdogHeartbeatOutput(
            first_global_rank=first_global_rank,
            dp_ranks=sorted(set(process_dp_ranks)),
        )
        self._pending = {
            proc.sentinel: (proc, dp_rank)
            for proc, dp_rank in zip(processes, process_dp_ranks)
        }
        self._thread = threading.Thread(
            target=self._monitor_loop, daemon=True, name="ft-dpc-watchdog"
        )

    def start(self) -> None:
        self._thread.start()

    @contextmanager
    def _heartbeat_sender(self) -> Iterator[zmq.Socket]:
        # Heartbeats are best effort and must not queue behind exit reports.
        with self._context.socket(zmq.PUSH) as sender:
            sender.setsockopt(zmq.LINGER, 0)
            sender.setsockopt(zmq.SNDHWM, 1)
            sender.setsockopt(zmq.IMMEDIATE, 1)
            if is_zmq_endpoint_ipv6(self._tokenizer_endpoint):
                sender.setsockopt(zmq.IPV6, 1)
            zmq_connect(sender, self._tokenizer_endpoint)
            yield sender

    def _send_heartbeat(self, sender: zmq.Socket) -> None:
        try:
            sock_send(sender, self._heartbeat, flags=zmq.NOBLOCK)
        except zmq.Again:
            pass

    def _monitor_loop(self) -> None:
        with (
            get_zmq_socket(
                self._context, zmq.PUSH, self._tokenizer_endpoint, False
            ) as sender,
            self._heartbeat_sender() as heartbeat_sender,
        ):
            while self._pending:
                ready = wait(self._pending, timeout=FT_WATCHDOG_POLL_INTERVAL)
                if not ready:
                    self._send_heartbeat(heartbeat_sender)
                for sentinel in ready:
                    proc, dp_rank = self._pending.pop(sentinel)
                    logger.warning(
                        "Scheduler for DP rank %s exited (pid=%s, exitcode=%s)",
                        dp_rank,
                        proc.pid,
                        proc.exitcode,
                    )
                    sock_send(sender, FaultToleranceDPExitOutput(dp_rank=dp_rank))
