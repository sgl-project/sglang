# SPDX-License-Identifier: Apache-2.0
"""Device failures that make a diffusion worker or client unsafe to reuse."""

import torch


class DiffusionRuntimeError(RuntimeError):
    """The inference runtime failed and the generator must be recreated."""


class FatalDistributedForward(SystemExit):
    """Escape request-level recovery when ranks can no longer run in lockstep."""


def exception_chain_has(
    error: BaseException,
    exc_type: type[BaseException] | tuple[type[BaseException], ...],
) -> bool:
    """Return True if ``exc_type`` appears anywhere in ``error``'s cause/context chain."""
    seen: set[int] = set()
    current: BaseException | None = error
    while current is not None and id(current) not in seen:
        if isinstance(current, exc_type):
            return True
        seen.add(id(current))
        current = current.__cause__ or current.__context__
    return False


class UnsynchronizedDistributedForwardError(RuntimeError):
    """A multi-rank forward failed after peers may have entered collectives."""

    @classmethod
    def caused(cls, error: BaseException) -> bool:
        return exception_chain_has(error, cls)


# Non-OOM device errors after which the device context or the caching allocator
# cannot be trusted, matched in the lowercased message: driver checks and
# allocator asserts surface as plain RuntimeErrors, and worker errors reach the
# client as strings.
_UNRECOVERABLE_DEVICE_ERROR_MARKERS = (
    "cuda error:",
    "cuda driver error:",
    "hip error:",
    "cudacachingallocator.cpp",
    "device-side assert triggered",
    "an illegal memory access was encountered",
    "misaligned address",
    "unspecified launch failure",
)


def is_out_of_memory_error(error: BaseException) -> bool:
    return isinstance(error, torch.OutOfMemoryError) or (
        isinstance(error, torch.AcceleratorError)
        and "out of memory" in str(error).lower()
    )


def is_unrecoverable_device_error(error: BaseException | str) -> bool:
    """Recognize context/allocator failures, including wrapped RPC errors.

    An out-of-memory error stays recoverable: the allocator releases what it
    mapped, and the cache is emptied after the request.
    """
    seen = set()
    while error is not None and id(error) not in seen:
        seen.add(id(error))
        if isinstance(error, torch.OutOfMemoryError):
            return False
        message = str(error).lower()
        if "out of memory" not in message and (
            isinstance(error, torch.AcceleratorError)
            or any(marker in message for marker in _UNRECOVERABLE_DEVICE_ERROR_MARKERS)
        ):
            return True
        if not isinstance(error, BaseException):
            break
        error = error.__cause__ or error.__context__
    return False
