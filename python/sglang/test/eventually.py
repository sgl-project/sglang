"""Poll a check until it passes instead of sleeping a fixed time in tests.

``time.sleep(N)`` followed by an assertion is too short on a slow CI host
and too long everywhere else. ``eventually`` reruns the check until it stops
raising, so a passing test returns as soon as the state settles and a failing
one waits the full timeout and reports the last error::

    @eventually(timeout=30)
    def _spans_exported():
        self.assertGreater(collector.count_spans(), 0)

    _spans_exported()

Async checks work the same way and are awaited. Only use this for a state
that should become true. It cannot show that something stays false
(``assertFalse(paused_request.done())``), and it is not a fit for sleeps that
pace load or are themselves the behavior under test (rate limits, grace
periods). The check is rerun, so it must be safe to repeat.
"""

import asyncio
import functools
import inspect
import time
from typing import Callable, Tuple, Type, TypeVar

F = TypeVar("F", bound=Callable)

DEFAULT_TIMEOUT_S = 30.0
DEFAULT_INTERVAL_S = 0.1


def eventually(
    timeout: float = DEFAULT_TIMEOUT_S,
    interval: float = DEFAULT_INTERVAL_S,
    exceptions: Tuple[Type[BaseException], ...] = (AssertionError,),
) -> Callable[[F], F]:
    """Retry the decorated check until it returns without raising.

    Args:
        timeout: Seconds to keep retrying, measured on the monotonic clock.
            The check always runs at least once.
        interval: Seconds to wait between attempts.
        exceptions: Exception types that mean "not yet". Anything else
            propagates immediately.

    On timeout the last caught exception is re-raised with the number of
    attempts and the elapsed time added to its message.
    """
    if timeout < 0 or interval < 0:
        raise ValueError("timeout and interval must be non-negative")

    def decorate(check: F) -> F:
        if inspect.iscoroutinefunction(check):

            @functools.wraps(check)
            async def run_async(*args, **kwargs):
                start = time.monotonic()
                attempts = 0
                while True:
                    attempts += 1
                    try:
                        return await check(*args, **kwargs)
                    except exceptions as error:
                        if time.monotonic() - start + interval > timeout:
                            _raise_timeout(check, error, attempts, start)
                    await asyncio.sleep(interval)

            return run_async  # type: ignore[return-value]

        @functools.wraps(check)
        def run(*args, **kwargs):
            start = time.monotonic()
            attempts = 0
            while True:
                attempts += 1
                try:
                    return check(*args, **kwargs)
                except exceptions as error:
                    if time.monotonic() - start + interval > timeout:
                        _raise_timeout(check, error, attempts, start)
                time.sleep(interval)

        return run  # type: ignore[return-value]

    return decorate


def _raise_timeout(check, error, attempts, start):
    elapsed = time.monotonic() - start
    note = (
        f"{getattr(check, '__qualname__', check)!s} did not pass after "
        f"{attempts} attempts over {elapsed:.1f}s"
    )
    raise AssertionError(f"{note}: {type(error).__name__}: {error}") from error
