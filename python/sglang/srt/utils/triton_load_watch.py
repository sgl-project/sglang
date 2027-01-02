"""Detect Triton kernel device-loads after the engine starts serving.

Triton loads each kernel specialization's cubin onto the GPU at its first
launch (``CompiledKernel._init_handles`` -> ``cuModuleLoadData``). That load
needs free device memory *outside* the torch caching allocator. Engines size
their pools to leave little post-init headroom, and the allocator's high-water
mark consumes the rest during early serving — so a specialization first used
mid-serving (e.g. a new adaptive speculative draft length, or a rare batch-size
bucket) can die in ``cuModuleLoadData`` with CUDA OOM, minutes or hours in.

Once ``mark_serving_started()`` has been called, this module warns when an
uncached Triton compilation takes at least one second or a device-load starts
with less than 1 GiB of free device memory. Set
``SGLANG_CRASH_ON_TRITON_LOAD_AFTER_READY=1`` to raise on every late load
instead — for CI recipes that assert full startup warmup coverage. The hooks
only run for compilation and first-use loads, so steady-state cost is zero.

Note: request-driven warmup (``--warmups``, the server warmup request) runs
*after* ``mark_serving_started()`` and is subject to the same diagnostics;
crash mode is only meant for deployments whose kernels are fully pre-loaded at
engine init.
"""

from __future__ import annotations

import logging

import torch

from sglang.srt.environ import envs
from sglang.srt.platforms import current_platform
from sglang.srt.utils.device import (
    get_available_gpu_memory,
    is_device_stream_capturing,
    is_gfx1250_supported,
)

logger = logging.getLogger(__name__)

_serving_started = False
_prev_compile_listener = None
_installed = False
_load_retry_installed = False


def install() -> None:
    """Install the diagnostics (idempotent; chains pre-existing hooks)."""
    global _installed, _prev_compile_listener
    if _installed:
        return
    try:
        from triton.compiler.compiler import CompiledKernel
    except ImportError:
        pass
    else:
        install_load_retry(CompiledKernel)
    try:
        import triton.knobs as knobs
    except ImportError:
        return

    # Triton 3.4 builds used by ROCm expose triton.knobs without these hooks.
    runtime = getattr(knobs, "runtime", None)
    compilation = getattr(knobs, "compilation", None)
    hook = getattr(runtime, "kernel_load_start_hook", None)
    if hook is None or compilation is None or not hasattr(compilation, "listener"):
        return

    _prev_compile_listener = compilation.listener
    hook.add(_on_kernel_load)
    compilation.listener = _on_compilation
    _installed = True


def mark_serving_started() -> None:
    """Arm diagnostics for subsequent Triton compilations and device-loads."""
    global _serving_started
    _serving_started = True


def _on_compilation(*, src, metadata, metadata_group, times, cache_hit) -> None:
    if _prev_compile_listener is not None:
        _prev_compile_listener(
            src=src,
            metadata=metadata,
            metadata_group=metadata_group,
            times=times,
            cache_hit=cache_hit,
        )
    if not _serving_started or cache_hit:
        return

    compile_time_secs = times.total / 1e6
    if compile_time_secs < envs.SGLANG_TRITON_SLOW_COMPILE_THRESHOLD_SECS.get():
        return

    logger.warning(
        "Triton kernel '%s' took %.2f s to compile after serving started. "
        "Serving-time compilation can stall the engine; pre-compile it during "
        "engine init.",
        src.name,
        compile_time_secs,
    )


def _on_kernel_load(module, function, name, metadata_group, hash) -> None:
    if not _serving_started:
        return

    if is_gfx1250_supported() and not torch.cuda.is_current_stream_capturing():
        # The ROCm runtime flushes the GPU's code cache when it loads a kernel. On
        # gfx1250 that flush can hang for good while other work is in flight.
        torch.cuda.synchronize()

    free_gb = None
    if torch.cuda.is_available():
        try:
            free_gb = get_available_gpu_memory(
                "cuda", torch.cuda.current_device(), empty_cache=False
            )
        except RuntimeError:
            logger.debug("Unable to query free device memory", exc_info=True)

    should_crash = envs.SGLANG_CRASH_ON_TRITON_LOAD_AFTER_READY.get()
    if not should_crash and (
        free_gb is None or free_gb >= envs.SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB.get()
    ):
        return

    free_memory = f"{free_gb:.2f} GiB" if free_gb is not None else "unknown"
    msg = (
        f"Triton kernel '{name}' device-loaded after serving started "
        f"(free device mem: {free_memory}). Pre-load it during engine init "
        f"to avoid CUDA OOM."
    )
    if should_crash:
        raise RuntimeError(msg)
    logger.warning(msg)


def install_load_retry(compiled_kernel_cls: type) -> None:
    """Retry a kernel's device load once after emptying the allocator's unused
    cache when the first load runs out of memory.

    Only an out-of-memory error retries, never during a graph capture (freeing
    is not allowed there). Any other failure re-raises.
    """
    global _load_retry_installed
    if _load_retry_installed:
        return
    original = getattr(compiled_kernel_cls, "_init_handles", None)
    if original is None:
        logger.warning(
            "Triton load retry not installed: CompiledKernel._init_handles not found"
        )
        return

    def _init_handles(self, *args, **kwargs):
        try:
            return original(self, *args, **kwargs)
        except RuntimeError as e:
            from sglang.srt.multimodal.serving_preprocessing import (
                is_cuda_out_of_memory,
            )

            if not is_cuda_out_of_memory(e) or is_device_stream_capturing(
                torch.device(current_platform.device_type)
            ):
                raise
            logger.warning(
                "Triton kernel '%s' ran out of device memory on its device load "
                "after serving started; releasing the allocator's unused cache "
                "and retrying once",
                self.name,
            )
            # Keep the error, drop the traceback that pins the failed attempt.
            e.__traceback__ = None
            failure = e
        # Outside the except: the failed attempt's frames can be released.
        try:
            current_platform.empty_cache()
        except RuntimeError as cache_error:
            raise failure from cache_error
        return original(self, *args, **kwargs)

    compiled_kernel_cls._init_handles = _init_handles
    _load_retry_installed = True
