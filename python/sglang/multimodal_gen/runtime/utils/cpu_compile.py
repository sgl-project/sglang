"""CPU torch.compile runner for repeated diffusion transformer forwards."""

from __future__ import annotations

import logging
import os
import time
from contextlib import contextmanager
from typing import Any, Callable

import torch
import torch.nn as nn

from sglang.multimodal_gen.runtime.utils.torch_compile import (
    build_torch_compile_kwargs,
    resolve_torch_compile_mode,
)

logger = logging.getLogger(__name__)
_CPU_DIFFUSION_OPS_REGISTERED = False
_DYNAMIC_DIM_MAX = 1 << 20


@contextmanager
def _without_request_context():
    """Hide the Python request object while tracing/executing compiled DiT."""
    try:
        from sglang.multimodal_gen.runtime.managers.forward_context import (
            get_forward_context,
            set_forward_context,
        )

        context = get_forward_context()
    except (AssertionError, ImportError):
        yield
        return

    with set_forward_context(
        current_timestep=context.current_timestep,
        attn_metadata=context.attn_metadata,
        forward_batch=None,
    ):
        yield


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() not in {"0", "false", "no", "off"}


def _mark_dynamic_dim(tensor: torch.Tensor, dim: int) -> None:
    if tensor.ndim == 0 or dim >= tensor.ndim:
        return
    torch._dynamo.maybe_mark_dynamic(tensor, dim)


def _dynamic_dims(name: str, tensor: torch.Tensor) -> tuple[int, ...]:
    if tensor.ndim == 0:
        return ()
    if name == "hidden_states":
        if tensor.ndim >= 4:
            return (0, *range(2, tensor.ndim))
        return tuple(range(max(1, tensor.ndim - 1)))
    if name in {"encoder_hidden_states", "encoder_hidden_states_image"}:
        return tuple(range(max(1, tensor.ndim - 1)))
    if name == "attention_mask":
        return tuple(range(tensor.ndim))
    if name in {"timestep", "guidance"}:
        return tuple(range(tensor.ndim))
    return (0,)


def _mark_dynamic_value(name: str, value: Any) -> None:
    if torch.is_tensor(value):
        for dim in _dynamic_dims(name, value):
            _mark_dynamic_dim(value, dim)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _mark_dynamic_value(name, item)
    elif isinstance(value, dict):
        for item in value.values():
            _mark_dynamic_value(name, item)


def _mark_dynamic_inputs(kwargs: dict[str, Any]) -> None:
    for name, value in kwargs.items():
        _mark_dynamic_value(name, value)


class DiffusionCPUCompileRunner:
    """Compile and reuse one diffusion transformer on CPU.

    The runner deliberately owns only the repeated transformer forward. The
    denoising loop, scheduler update, and request-specific Python state stay
    outside the compiled callable. Dynamic shapes are enabled by default so a
    Wan2.2 expert can serve different latent shapes without creating a graph
    per request; set ``SGLANG_DIFFUSION_CPU_COMPILE_DYNAMIC=0`` to benchmark
    the static-shape alternative.
    """

    def __init__(
        self, transformer: nn.Module, *, mode: str | None = None, tp_size: int = 1
    ) -> None:
        self.transformer = transformer
        self._enable_compile_safe_context()
        self._register_cpu_compile_ops(tp_size)
        self.compiled_transformer: Callable[..., Any] | None = None
        self.compile_failed = False
        self.dynamic = _env_bool("SGLANG_DIFFUSION_CPU_COMPILE_DYNAMIC", True)
        self.mode = mode or resolve_torch_compile_mode(
            "SGLANG_DIFFUSION_CPU_COMPILE_MODE",
            "SGLANG_TORCH_COMPILE_MODE",
            default="max-autotune-no-cudagraphs",
        )

    def _enable_compile_safe_context(self) -> None:
        # Wan2.2 reads request-only flags from the global forward context. Those
        # flags are invariant for this CPU path (no sequence parallelism,
        # TeaCache, or Spectrum), but the Req object itself is not traceable.
        setattr(self.transformer, "_cpu_compile_safe_context", True)
        for module in self.transformer.modules():
            setattr(module, "_cpu_compile_safe_context", True)
            for generator in getattr(module, "rope_generators", ()):
                setattr(generator, "_cpu_compile_safe_context", True)

    @staticmethod
    def _register_cpu_compile_ops(tp_size: int) -> None:
        global _CPU_DIFFUSION_OPS_REGISTERED
        if _CPU_DIFFUSION_OPS_REGISTERED:
            return

        try:
            from sglang.srt.model_executor.cpu_graph_runner import register_fake_ops

            register_fake_ops(tp_size)
        except Exception as e:
            logger.warning("Failed to register fake ops from cpu_graph_runner: %s", e)

        try:

            @torch.library.register_fake("sgl_kernel::fused_norm_scale_shift_cpu")
            def _fused_norm_scale_shift_cpu_fake(
                input, weight, bias, scale, shift, norm_type, eps
            ):
                return torch.empty_like(input)

            @torch.library.register_fake(
                "sgl_kernel::fused_scale_residual_norm_scale_shift_cpu"
            )
            def _fused_scale_residual_norm_scale_shift_cpu_fake(
                residual, input, gate, weight, bias, scale, shift, norm_type, eps
            ):
                return torch.empty_like(residual), torch.empty_like(input)

            @torch.library.register_fake("sgl_kernel::flash_attn_varlen_func")
            def _flash_attn_varlen_func_fake(
                q,
                k,
                v,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                is_causal,
                softmax_scale,
            ):
                return torch.empty(
                    (q.shape[0], q.shape[1], v.shape[-1]),
                    dtype=q.dtype,
                    device=q.device,
                )
        except Exception:
            pass

        try:
            from torch._inductor.lowering import lowerings, make_fallback

            for op_name in (
                "fused_norm_scale_shift_cpu",
                "fused_scale_residual_norm_scale_shift_cpu",
                "flash_attn_varlen_func",
            ):
                op = getattr(
                    getattr(torch.ops.sgl_kernel, op_name, None), "default", None
                )
                if op is not None and op not in lowerings:
                    make_fallback(op, warn=False)
        except (AttributeError, ImportError):
            pass

        _CPU_DIFFUSION_OPS_REGISTERED = True

    def _compile(self) -> Callable[..., Any] | None:
        if self.compiled_transformer is not None or self.compile_failed:
            return self.compiled_transformer

        compile_kwargs = build_torch_compile_kwargs(mode=self.mode)
        compile_kwargs["dynamic"] = self.dynamic
        compile_start = time.perf_counter()
        try:
            self.compiled_transformer = torch.compile(
                self.transformer,
                **compile_kwargs,
            )
            logger.info(
                "CPU diffusion torch.compile configured for %s in %.2fs "
                "(dynamic=%s, mode=%s); first call may still compile kernels",
                type(self.transformer).__name__,
                time.perf_counter() - compile_start,
                self.dynamic,
                self.mode,
            )
        except Exception:
            self.compile_failed = True
            logger.exception(
                "CPU diffusion torch.compile failed for %s; using eager execution",
                type(self.transformer).__name__,
            )
        return self.compiled_transformer

    def __call__(self, **kwargs: Any) -> Any:
        compiled_transformer = self._compile()
        if compiled_transformer is None:
            return self.transformer(**kwargs)
        try:
            if self.dynamic:
                _mark_dynamic_inputs(kwargs)
            with _without_request_context():
                return compiled_transformer(**kwargs)
        except Exception:
            self.compile_failed = True
            self.compiled_transformer = None
            logger.exception(
                "CPU diffusion compiled forward failed for %s; using eager execution",
                type(self.transformer).__name__,
            )
            return self.transformer(**kwargs)
