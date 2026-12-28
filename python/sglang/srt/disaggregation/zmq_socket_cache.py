"""Bounded, thread-safe cache for outbound disaggregation ZMQ PUSH sockets."""

from __future__ import annotations

import errno
import logging
import threading
import time
from collections import OrderedDict
from typing import Callable, Dict, List, Optional, Tuple

import zmq

logger = logging.getLogger(__name__)

_RetiredEntry = Tuple[str, zmq.Socket, Optional[zmq.Socket], threading.Lock]
_EMFILE_RETRY_ATTEMPTS = 5
_EMFILE_RETRY_BASE_SLEEP_S = 0.005


def _get_nofile_soft_limit() -> Optional[int]:
    try:
        import resource

        soft, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    except (ImportError, OSError, ValueError):
        return None
    if soft == resource.RLIM_INFINITY or soft <= 0:
        return None
    return soft


def compute_max_cached_endpoints(
    *,
    max_sockets: int,
    reserved_sockets: int = 0,
    monitor_disconnect: bool = False,
    nofile_limit: Optional[int] = None,
) -> int:
    """Compute a safe upper bound on cached PUSH endpoints for a ZMQ context."""
    # Each monitored PUSH endpoint occupies 3 libzmq slots: the PUSH socket,
    # libzmq's internal inproc monitor PAIR socket, and the reader PAIR socket.
    slots_per_entry = 3 if monitor_disconnect else 1
    effective_sockets = max_sockets
    if nofile_limit is not None and nofile_limit > 0:
        # Stay within half of RLIMIT_NOFILE so TCP, RDMA, HTTP, and file FDs keep headroom.
        effective_sockets = min(
            effective_sockets, max(slots_per_entry, nofile_limit // 2)
        )
    usable = max(0, effective_sockets - reserved_sockets)
    max_possible = usable // slots_per_entry
    if max_possible <= 1:
        return 1
    # Keep 25% headroom (at least 1 entry) for libzmq's async reaper thread.
    return max(1, min(max_possible - 1, (max_possible * 3) // 4))


def max_cached_endpoints_for_context(
    ctx: zmq.Context,
    *,
    reserved_sockets: int = 0,
    monitor_disconnect: bool = False,
) -> int:
    """Derive a safe outbound cache bound from a ZMQ context and OS FD limit."""
    max_sockets = ctx.get(zmq.MAX_SOCKETS)
    socket_limit = ctx.get(zmq.SOCKET_LIMIT)
    if socket_limit > 0:
        max_sockets = min(max_sockets, socket_limit)
    return compute_max_cached_endpoints(
        max_sockets=max_sockets,
        reserved_sockets=reserved_sockets,
        monitor_disconnect=monitor_disconnect,
        nofile_limit=_get_nofile_soft_limit(),
    )


def _is_monitor_disconnected(monitor: zmq.Socket) -> bool:
    try:
        monitor.recv_multipart(zmq.NOBLOCK)
        return True
    except zmq.Again:
        return False
    except zmq.ZMQError:
        return True


def _close_socket(
    sock: zmq.Socket, monitor: Optional[zmq.Socket], endpoint: str
) -> None:
    if monitor is not None:
        try:
            sock.disable_monitor()
        except zmq.ZMQError:
            pass
        try:
            monitor.close(linger=0)
        except zmq.ZMQError:
            pass
    try:
        sock.close(linger=0)
    except Exception:
        logger.exception("Failed to close ZMQ PUSH socket: %s", endpoint)


class ZmqPushSocketCache:
    """Thread-safe bounded LRU cache of outbound ZMQ PUSH sockets.

    Reaps disconnected monitored peers before allocating new endpoints and
    evicts least-recently-used entries at capacity so endpoint churn cannot
    exhaust libzmq's MAX_SOCKETS or OS file descriptors.
    """

    def __init__(
        self,
        *,
        ctx: zmq.Context,
        max_entries: int,
        send_timeout_ms_fn: Callable[[], int],
        monitor_disconnect: bool = False,
        reconnect_ivl: Optional[int] = None,
        tcp_keepalive: bool = False,
        reap_interval_s: float = 1.0,
    ) -> None:
        if max_entries < 1:
            raise ValueError(f"max_entries must be >= 1, got {max_entries}")
        self._ctx = ctx
        self._max_entries = max_entries
        self._send_timeout_ms_fn = send_timeout_ms_fn
        self._monitor_disconnect = monitor_disconnect
        self._reconnect_ivl = reconnect_ivl
        self._tcp_keepalive = tcp_keepalive
        self._reap_interval_s = reap_interval_s

        self._lock = threading.Lock()
        self._sockets: OrderedDict[str, zmq.Socket] = OrderedDict()
        self._monitors: Dict[str, zmq.Socket] = {}
        self._send_locks: Dict[str, threading.Lock] = {}
        self._last_reap_time: float = 0.0

    @property
    def max_entries(self) -> int:
        return self._max_entries

    def __len__(self) -> int:
        with self._lock:
            return len(self._sockets)

    def __contains__(self, endpoint: str) -> bool:
        with self._lock:
            return endpoint in self._sockets

    def get_or_connect(
        self, endpoint: str, *, is_ipv6: bool = False
    ) -> Tuple[zmq.Socket, threading.Lock]:
        emfile_retries = 0
        while True:
            to_close: List[_RetiredEntry] = []
            with self._lock:
                hit = self._get_healthy_locked(endpoint, to_close)
                if hit is not None:
                    return hit

                if self._monitor_disconnect and self._sockets:
                    now = time.monotonic()
                    if (
                        len(self._sockets) >= self._max_entries
                        or emfile_retries > 0
                        or now - self._last_reap_time >= self._reap_interval_s
                    ):
                        self._collect_disconnected_locked(to_close)
                        self._last_reap_time = now

                while len(self._sockets) >= self._max_entries:
                    self._pop_lru_locked(to_close)

                # If repeated EMFILE persists after reaper backoff, shed one LRU
                # entry to reclaim slots under external FD or socket pressure.
                if emfile_retries >= 2 and not to_close and self._sockets:
                    self._pop_lru_locked(to_close)

                if not to_close:
                    try:
                        sock, monitor = self._create_socket(endpoint, is_ipv6=is_ipv6)
                    except zmq.ZMQError as exc:
                        if (
                            exc.errno == errno.EMFILE
                            and emfile_retries < _EMFILE_RETRY_ATTEMPTS
                        ):
                            # Libzmq reclaims closed sockets asynchronously on its
                            # reaper thread; yield briefly after a burst of closes.
                            emfile_retries += 1
                        else:
                            raise
                    else:
                        send_lock = threading.Lock()
                        self._sockets[endpoint] = sock
                        if monitor is not None:
                            self._monitors[endpoint] = monitor
                        self._send_locks[endpoint] = send_lock
                        return sock, send_lock

            # Close outside self._lock so per-endpoint send locks never nest with it.
            if to_close:
                self._close_entries(to_close)
            else:
                time.sleep(_EMFILE_RETRY_BASE_SLEEP_S * emfile_retries)

    def send_multipart(
        self, endpoint: str, parts: List[bytes], *, is_ipv6: bool = False
    ) -> None:
        while True:
            sock, send_lock = self.get_or_connect(endpoint, is_ipv6=is_ipv6)
            with send_lock:
                if sock.closed:
                    continue
                sock.send_multipart(parts)
                return

    def disconnect(self, endpoint: str) -> bool:
        to_close: List[_RetiredEntry] = []
        with self._lock:
            self._pop_endpoint_locked(endpoint, to_close)
        if not to_close:
            return False
        self._close_entries(to_close)
        return True

    def close_all(self) -> int:
        to_close: List[_RetiredEntry] = []
        with self._lock:
            while self._sockets:
                self._pop_lru_locked(to_close)
        if to_close:
            self._close_entries(to_close)
        return len(to_close)

    def _get_healthy_locked(
        self, endpoint: str, to_close: List[_RetiredEntry]
    ) -> Optional[Tuple[zmq.Socket, threading.Lock]]:
        sock = self._sockets.get(endpoint)
        if sock is None:
            return None
        monitor = self._monitors.get(endpoint)
        if monitor is not None and _is_monitor_disconnected(monitor):
            self._pop_endpoint_locked(endpoint, to_close)
            return None
        self._sockets.move_to_end(endpoint)
        return sock, self._send_locks[endpoint]

    def _collect_disconnected_locked(self, to_close: List[_RetiredEntry]) -> None:
        stale = [
            ep
            for ep, monitor in self._monitors.items()
            if _is_monitor_disconnected(monitor)
        ]
        for ep in stale:
            self._pop_endpoint_locked(ep, to_close)

    def _pop_endpoint_locked(
        self, endpoint: str, to_close: List[_RetiredEntry]
    ) -> None:
        sock = self._sockets.pop(endpoint, None)
        monitor = self._monitors.pop(endpoint, None)
        send_lock = self._send_locks.pop(endpoint, None)
        if sock is not None:
            to_close.append((endpoint, sock, monitor, send_lock or threading.Lock()))

    def _pop_lru_locked(self, to_close: List[_RetiredEntry]) -> None:
        endpoint, sock = self._sockets.popitem(last=False)
        monitor = self._monitors.pop(endpoint, None)
        send_lock = self._send_locks.pop(endpoint, None)
        to_close.append((endpoint, sock, monitor, send_lock or threading.Lock()))

    def _create_socket(
        self, endpoint: str, *, is_ipv6: bool
    ) -> Tuple[zmq.Socket, Optional[zmq.Socket]]:
        sock = self._ctx.socket(zmq.PUSH)
        monitor: Optional[zmq.Socket] = None
        try:
            if is_ipv6:
                sock.setsockopt(zmq.IPV6, 1)
            if self._reconnect_ivl is not None:
                sock.setsockopt(zmq.RECONNECT_IVL, self._reconnect_ivl)
            sock.setsockopt(zmq.SNDTIMEO, self._send_timeout_ms_fn())
            sock.setsockopt(zmq.LINGER, 0)
            if self._tcp_keepalive:
                sock.setsockopt(zmq.TCP_KEEPALIVE, 1)
                sock.setsockopt(zmq.TCP_KEEPALIVE_IDLE, 30)
                sock.setsockopt(zmq.TCP_KEEPALIVE_INTVL, 5)
                sock.setsockopt(zmq.TCP_KEEPALIVE_CNT, 3)
            sock.connect(endpoint)
            if self._monitor_disconnect:
                monitor = sock.get_monitor_socket(zmq.EVENT_DISCONNECTED)
                monitor.setsockopt(zmq.LINGER, 0)
        except Exception:
            _close_socket(sock, monitor, endpoint)
            raise
        return sock, monitor

    @staticmethod
    def _close_entries(entries: List[_RetiredEntry]) -> None:
        for endpoint, sock, monitor, send_lock in entries:
            with send_lock:
                _close_socket(sock, monitor, endpoint)
