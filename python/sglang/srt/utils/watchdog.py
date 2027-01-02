from __future__ import annotations

import logging
import os
import signal
import sys
import threading
import time
from contextlib import contextmanager
from multiprocessing import Process
from typing import Callable, List, Optional

import psutil

from sglang.srt.environ import envs
from sglang.srt.utils.cudacore_pyspy_dump_utils import (
    allow_pyspy_attach,
    pyspy_dump_schedulers,
)

logger = logging.getLogger(__name__)


class Watchdog:
    @staticmethod
    def create(
        debug_name: str,
        watchdog_timeout: Optional[float],
        soft: bool = False,
        test_stuck_time: float = 0,
    ) -> Watchdog:
        if watchdog_timeout is None:
            assert test_stuck_time == 0, (
                "stuck tester can be enabled only if soft watchdog is enabled."
            )
            return _WatchdogNoop()
        return _WatchdogReal(
            debug_name=debug_name,
            watchdog_timeout=watchdog_timeout,
            soft=soft,
            test_stuck_time=test_stuck_time,
        )

    def feed(self):
        pass

    @contextmanager
    def disable(self):
        yield


class _WatchdogReal(Watchdog):
    def __init__(
        self,
        debug_name: str,
        watchdog_timeout: float,
        soft: bool = False,
        test_stuck_time: float = 0,
    ):
        self._counter = 0
        self._active = True
        self._test_stuck_time = test_stuck_time
        self._test_stuck_triggered = False
        self._raw = WatchdogRaw(
            debug_name=debug_name,
            get_counter=lambda: self._counter,
            is_active=lambda: self._active,
            watchdog_timeout=watchdog_timeout,
            soft=soft,
        )
        logger.info(f"Watchdog {self._raw.debug_name} initialized.")
        if self._test_stuck_time > 0:
            logger.info(
                f"Watchdog {self._raw.debug_name} is configured to use {test_stuck_time=}."
            )

    def feed(self):
        # Only trigger the test stuck behavior once to avoid blocking server
        # startup health checks while still testing watchdog timeout detection
        if self._test_stuck_time > 0 and not self._test_stuck_triggered:
            self._test_stuck_triggered = True
            logger.info(
                f"Watchdog {self._raw.debug_name} start deliberately stuck for {self._test_stuck_time}s"
            )
            time.sleep(self._test_stuck_time)
            logger.info(
                f"Watchdog {self._raw.debug_name} end deliberately stuck for {self._test_stuck_time}s"
            )

        self._counter += 1

    @contextmanager
    def disable(self):
        assert self._active
        self._active = False
        try:
            yield
        finally:
            assert not self._active
            self._active = True


class _WatchdogNoop(Watchdog):
    pass


class WatchdogRaw:
    def __init__(
        self,
        debug_name: str,
        get_counter: Callable[[], int],
        is_active: Callable[[], bool],
        watchdog_timeout: float,
        soft: bool = False,
        dump_info: Optional[Callable[[], str]] = None,
        before_crash: Optional[Callable[[], None]] = None,
        reset_on_activate: bool = False,
        poll_interval: Optional[float] = None,
    ):
        self.debug_name = debug_name
        self.get_counter = get_counter
        self.is_active = is_active
        self.watchdog_timeout = watchdog_timeout
        self.soft = soft
        self.dump_info = dump_info
        # Runs on a (non-soft) timeout before the parent is told to kill the
        # process tree; this thread runs even while the stuck main thread is
        # blocked in C with the GIL released.
        self.before_crash = before_crash
        # Restart the timer when the watchdog turns active, so a long inactive
        # stretch is not counted as time without progress.
        self.reset_on_activate = reset_on_activate
        self.poll_interval = (
            watchdog_timeout / 2 if poll_interval is None else poll_interval
        )

        self.parent_process = psutil.Process().parent()
        # CI containers lack CAP_SYS_PTRACE, so py-spy cannot attach without this.
        if envs.SGLANG_IS_IN_CI.get():
            allow_pyspy_attach()
        t = threading.Thread(target=self._watchdog_thread, daemon=True)
        t.start()

    def _watchdog_thread(self):
        try:
            while True:
                self._watchdog_once()
        except Exception as e:
            logger.error(
                f"{self.debug_name} watchdog thread crashed: {e}", exc_info=True
            )

    def _watchdog_once(self):
        watchdog_last_counter = 0
        watchdog_last_time = time.perf_counter()
        was_active = False

        while True:
            current = time.perf_counter()
            active = self.is_active()
            if active:
                current_counter = self.get_counter()
                if self.reset_on_activate and not was_active:
                    watchdog_last_counter = current_counter
                    watchdog_last_time = current
                elif watchdog_last_counter == current_counter:
                    if current > watchdog_last_time + self.watchdog_timeout:
                        break
                else:
                    watchdog_last_counter = current_counter
                    watchdog_last_time = current
            was_active = active
            time.sleep(self.poll_interval)

        if self.dump_info is not None and (info_msg := self.dump_info()):
            logger.error(f"{self.debug_name} debug info:\n{info_msg}")

        pyspy_dump_schedulers()
        logger.error(
            f"{self.debug_name} watchdog timeout "
            f"({self.watchdog_timeout=}, {self.soft=})"
        )
        print(file=sys.stderr, flush=True)
        print(file=sys.stdout, flush=True)

        if not self.soft:
            if self.before_crash is not None:
                try:
                    self.before_crash()
                except BaseException:  # e.g. a Rust panic; SIGQUIT must still go
                    logger.exception(f"{self.debug_name} watchdog: before_crash failed")
            # Wait for some time so that the parent process can print the error.
            time.sleep(5)
            self.parent_process.send_signal(signal.SIGQUIT)


def is_expected_drain_exit(exitcode: Optional[int]) -> bool:
    """Return True for exit codes consistent with a clean SIGTERM drain
    (0, positive codes, or -SIGTERM), False for fatal signals such as
    -SIGKILL/-SIGSEGV/-SIGABRT or an unknown (None) exit code."""
    if exitcode is None:
        return False
    return exitcode >= 0 or exitcode == -signal.SIGTERM


class SubprocessWatchdog:
    """Monitors subprocess liveness and triggers SIGQUIT when a crash is detected.

    When a subprocess crashes (e.g., NCCL timeout causing C++ std::terminate()),
    Python exception handlers never run, leaving the main process as a zombie
    service. This watchdog polls subprocess liveness in a daemon thread and
    sends SIGQUIT to trigger proper cleanup.

    See: https://github.com/sgl-project/sglang/issues/18421
    """

    def __init__(
        self,
        processes: List[Process],
        process_names: Optional[List[str]] = None,
        interval: float = 1.0,
        ignore_exits: Optional[Callable[[Optional[int]], bool]] = None,
    ):
        self._processes = processes
        self._names = process_names or [f"process_{i}" for i in range(len(processes))]
        self._interval = interval
        self._ignore_exits = ignore_exits
        self._stop_event = threading.Event()
        self._stop_lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread is not None or not self._processes:
            return
        self._thread = threading.Thread(
            target=self._monitor_loop, daemon=True, name="subprocess-watchdog"
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop monitoring; safe to call from several threads at once."""
        self._stop_event.set()
        with self._stop_lock:
            thread, self._thread = self._thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=self._interval * 2)

    def _monitor_loop(self) -> None:
        try:
            while not self._stop_event.wait(self._interval):
                if self._check_processes():
                    return
        except Exception as e:
            logger.error(f"SubprocessWatchdog thread crashed: {e}", exc_info=True)

    def _check_processes(self) -> bool:
        for proc, name in zip(self._processes, self._names):
            if proc.is_alive():
                continue
            code = proc.exitcode
            if code is None or code == 0:
                continue
            if self._ignore_exits is not None and self._ignore_exits(code):
                continue

            logger.error(
                f"Subprocess {name} (pid={proc.pid}) crashed "
                f"with exit code {code}. "
                f"Triggering SIGQUIT for cleanup..."
            )
            if self._ignore_exits is not None and self._ignore_exits(code):
                continue
            os.kill(os.getpid(), signal.SIGQUIT)
            return True
        return False
