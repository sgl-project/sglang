"""CPU torch.compile runner for repeated diffusion transformer forwards."""

from __future__ import annotations

import inspect
import itertools
import logging
import os
import threading
import time
import types
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, fields, is_dataclass, replace
from typing import Any, Callable

import torch
import torch.nn as nn

from sglang.multimodal_gen.runtime.utils.torch_compile import (
    build_torch_compile_kwargs,
    resolve_torch_compile_mode,
)

logger = logging.getLogger(__name__)
_CPU_DIFFUSION_OPS_REGISTERED = False
_IN_CPU_COMPILE_CONTEXT: ContextVar[bool] = ContextVar(
    "_IN_CPU_COMPILE_CONTEXT", default=False
)
_COMPILE_WRAPPER_COUNTER = itertools.count()
_REGIONAL_HOOK_LOCK = threading.Lock()
_REGIONAL_CLASS_ORIG_FORWARDS: dict[type[nn.Module], Callable[..., Any]] = {}
_REGIONAL_ORIG_FORWARD_ATTR = "_sglang_cpu_regional_orig_forward"
_REGIONAL_PARAM_NAMES_ATTR = "_sglang_cpu_regional_param_names"

_CONDITIONING_SEQ_KEYS = frozenset(
    {
        "encoder_hidden_states",
        "encoder_hidden_states_2",
        "encoder_hidden_states_image",
        "prompt_embeds",
        "negative_prompt_embeds",
        "audio_encoder_hidden_states",
        "img_ids",
        "txt_ids",
        "text_ids",
        "text_pos_ids",
    }
)
_MASK_ALL_DIMS_KEYS = frozenset(
    {
        "attention_mask",
        "encoder_attention_mask",
        "encoder_hidden_states_mask",
        "text_mask",
        "prompt_attention_mask",
        "negative_attention_mask",
        "prompt_embeds_mask",
        "negative_prompt_embeds_mask",
        "audio_encoder_attention_mask",
    }
)


def in_cpu_compile_context() -> bool:
    """Whether execution is currently inside the CPU compiled DiT runner."""
    return _IN_CPU_COMPILE_CONTEXT.get()


@contextmanager
def _cpu_compile_context():
    token = _IN_CPU_COMPILE_CONTEXT.set(True)
    try:
        yield
    finally:
        _IN_CPU_COMPILE_CONTEXT.reset(token)


@contextmanager
def _disable_duck_shape():
    """Keep distinct symbolic dimensions even when two input axes happen to match."""
    try:
        import torch.fx.experimental._config as fx_config
    except ImportError:
        yield
        return

    previous = fx_config.use_duck_shape
    fx_config.use_duck_shape = False
    try:
        yield
    finally:
        fx_config.use_duck_shape = previous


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
        quality=context.quality,
    ):
        yield


@dataclass(frozen=True)
class _RegionalDispatchState:
    runner: DiffusionCPUCompileRunner
    top_key: tuple[Any, ...]


_ACTIVE_REGIONAL_STATE: ContextVar[_RegionalDispatchState | None] = ContextVar(
    "_ACTIVE_REGIONAL_STATE", default=None
)


@contextmanager
def _regional_dispatch_context(
    runner: DiffusionCPUCompileRunner, top_key: tuple[Any, ...]
):
    token = _ACTIVE_REGIONAL_STATE.set(
        _RegionalDispatchState(runner=runner, top_key=top_key)
    )
    try:
        yield
    finally:
        _ACTIVE_REGIONAL_STATE.reset(token)


@contextmanager
def _pause_regional_dispatch():
    token = _ACTIVE_REGIONAL_STATE.set(None)
    try:
        yield
    finally:
        _ACTIVE_REGIONAL_STATE.reset(token)


def _in_warmup_or_prewarm() -> bool:
    try:
        from sglang.multimodal_gen.runtime.managers.forward_context import (
            get_forward_context_or_none,
        )

        context = get_forward_context_or_none()
        batch = None if context is None else context.forward_batch
    except Exception:
        return False
    if batch is None:
        return False
    if getattr(batch, "is_warmup", False):
        return True
    extra = getattr(batch, "extra", None)
    return isinstance(extra, dict) and bool(extra.get("server_internal_prewarm"))


def _env_bool(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.lower() not in {"0", "false", "no", "off"}


def _compile_wrapper_forward(self, *args, **kwargs):
    with torch.no_grad():
        return self.model(*args, **kwargs)


def _make_compile_wrapper(model: nn.Module) -> nn.Module:
    """Create a dedicated nn.Module code object so Dynamo isolates guards per entry."""
    wrapper_id = next(_COMPILE_WRAPPER_COUNTER)
    forward_code = _compile_wrapper_forward.__code__.replace(
        co_firstlineno=wrapper_id + 1
    )
    forward = types.FunctionType(
        forward_code,
        globals(),
        f"diffusion_cpu_compile_forward_{wrapper_id}",
    )
    wrapper_type = type(
        f"DiffusionCPUCompileWrapper{wrapper_id}",
        (nn.Module,),
        {"forward": forward},
    )
    wrapper = wrapper_type()
    wrapper.model = model
    return wrapper


def _make_regional_compile_wrapper(
    block: nn.Module, orig_forward: Callable[..., Any]
) -> nn.Module:
    """Create a wrapper with a distinct code object for each compiled block."""
    wrapper_id = next(_COMPILE_WRAPPER_COUNTER)

    def _regional_wrapper_forward(self, *args, **kwargs):
        with torch.no_grad():
            return self._orig_forward(*args, **kwargs)

    forward_code = _regional_wrapper_forward.__code__.replace(
        co_firstlineno=wrapper_id + 1
    )
    forward = types.FunctionType(
        forward_code,
        globals(),
        f"diffusion_cpu_regional_compile_forward_{wrapper_id}",
    )
    wrapper_type = type(
        f"DiffusionCPURegionalCompileWrapper{wrapper_id}",
        (nn.Module,),
        {"forward": forward},
    )
    wrapper = wrapper_type()
    wrapper.model = block
    wrapper._orig_forward = orig_forward
    return wrapper


def _find_regional_targets(transformer: nn.Module) -> list[nn.Module]:
    conditions = getattr(transformer, "_compile_conditions", None)
    if not conditions:
        return []

    matches: list[nn.Module] = []
    matched_names: list[str] = []
    for name, submodule in transformer.named_modules():
        if not name or any(
            name.startswith(f"{matched_name}.") for matched_name in matched_names
        ):
            continue
        if any(condition(name, submodule) for condition in conditions):
            matches.append(submodule)
            matched_names.append(name)
    return matches


def _ensure_regional_hook(
    block: nn.Module,
) -> tuple[Callable[..., Any], tuple[str, ...]]:
    orig_forward = getattr(block, _REGIONAL_ORIG_FORWARD_ATTR, None)
    param_names = getattr(block, _REGIONAL_PARAM_NAMES_ATTR, None)
    if orig_forward is not None and param_names is not None:
        return orig_forward, param_names

    block_type = type(block)
    owner_cls = next(cls for cls in block_type.__mro__ if "forward" in cls.__dict__)
    with _REGIONAL_HOOK_LOCK:
        orig_forward_fn = _REGIONAL_CLASS_ORIG_FORWARDS.get(owner_cls)
        if orig_forward_fn is None:
            orig_forward_fn = owner_cls.__dict__["forward"]

            def _make_class_dispatcher(
                orig_cls_forward: Callable[..., Any],
            ) -> Callable[..., Any]:
                def _regional_forward(
                    self: nn.Module, *args: Any, **kwargs: Any
                ) -> Any:
                    state = _ACTIVE_REGIONAL_STATE.get()
                    if (
                        state is None
                        or id(self) not in state.runner._regional_target_ids
                    ):
                        return orig_cls_forward(self, *args, **kwargs)

                    original = getattr(self, _REGIONAL_ORIG_FORWARD_ATTR, None)
                    if original is None:
                        return orig_cls_forward(self, *args, **kwargs)
                    return state.runner._run_regional_block(
                        self,
                        original,
                        getattr(self, _REGIONAL_PARAM_NAMES_ATTR, ()),
                        state.top_key,
                        args,
                        kwargs,
                    )

                return _regional_forward

            owner_cls.forward = _make_class_dispatcher(orig_forward_fn)
            _REGIONAL_CLASS_ORIG_FORWARDS[owner_cls] = orig_forward_fn

        orig_forward = orig_forward_fn.__get__(block, block_type)
        try:
            param_names = tuple(inspect.signature(orig_forward).parameters.keys())
        except (TypeError, ValueError):
            param_names = ()

        setattr(block, _REGIONAL_ORIG_FORWARD_ATTR, orig_forward)
        setattr(block, _REGIONAL_PARAM_NAMES_ATTR, param_names)
    return orig_forward, param_names


def _mark_dynamic_dim(tensor: torch.Tensor, dim: int) -> None:
    if tensor.ndim == 0 or dim >= tensor.ndim:
        return
    torch._dynamo.maybe_mark_dynamic(tensor, dim)


def _dynamic_dims(name: str, tensor: torch.Tensor) -> tuple[int, ...]:
    if tensor.ndim == 0:
        return ()
    if name in {"text_kv", "context_kv"}:
        return (0, 1) if tensor.ndim >= 2 else (0,)
    if name in {"timestep_proj", "temb"}:
        return (0, 1) if tensor.ndim >= 4 else (0,)
    if name in {"freqs_cis", "rope_cos_sin_cache", "complex_freqs"}:
        return tuple(range(max(1, tensor.ndim - 1)))
    if name == "hidden_states":
        if tensor.ndim >= 4:
            return (0, *range(2, tensor.ndim))
        return tuple(range(max(1, tensor.ndim - 1)))
    if name in _CONDITIONING_SEQ_KEYS:
        return tuple(range(max(1, tensor.ndim - 1)))
    if name in _MASK_ALL_DIMS_KEYS:
        return tuple(range(tensor.ndim))
    if name in {"timestep", "guidance"}:
        return tuple(range(tensor.ndim))
    if tensor.ndim >= 4:
        return (0, *range(2, tensor.ndim))
    if tensor.ndim >= 2:
        return tuple(range(tensor.ndim - 1))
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
    elif is_dataclass(value) and not isinstance(value, type):
        for field in fields(value):
            _mark_dynamic_value(name, getattr(value, field.name))


def _mark_dynamic_inputs(kwargs: dict[str, Any]) -> None:
    for name, value in kwargs.items():
        _mark_dynamic_value(name, value)


def _normalize_tensor(
    tensor: torch.Tensor, *, detach_sliced_views: bool
) -> torch.Tensor:
    if not tensor.is_contiguous():
        return tensor.contiguous()
    if (
        detach_sliced_views
        and tensor._base is not None
        and tensor._base.numel() != tensor.numel()
    ):
        return tensor.clone()
    return tensor


def _normalize_value(value: Any, *, detach_sliced_views: bool) -> Any:
    if torch.is_tensor(value):
        return _normalize_tensor(value, detach_sliced_views=detach_sliced_views)
    if isinstance(value, tuple):
        return tuple(
            _normalize_value(item, detach_sliced_views=detach_sliced_views)
            for item in value
        )
    if isinstance(value, list):
        return [
            _normalize_value(item, detach_sliced_views=detach_sliced_views)
            for item in value
        ]
    if isinstance(value, dict):
        return {
            key: _normalize_value(item, detach_sliced_views=detach_sliced_views)
            for key, item in value.items()
        }
    if is_dataclass(value) and not isinstance(value, type):
        return replace(
            value,
            **{
                f.name: _normalize_value(
                    getattr(value, f.name), detach_sliced_views=detach_sliced_views
                )
                for f in fields(value)
            },
        )
    return value


def _normalize_compile_inputs(
    kwargs: dict[str, Any], *, detach_sliced_views: bool
) -> dict[str, Any]:
    return {
        name: _normalize_value(value, detach_sliced_views=detach_sliced_views)
        for name, value in kwargs.items()
    }


def _signature_leaf(name: str, obj: Any, *, dynamic: bool) -> Any:
    if torch.is_tensor(obj):
        if not dynamic:
            return ("tensor", tuple(obj.shape), obj.dtype, obj.device.type)
        dyn_set = set(_dynamic_dims(name, obj))
        dim_key = tuple(
            (
                ("dyn", 0 if size == 0 else (1 if size == 1 else 2))
                if idx in dyn_set
                else ("stat", size)
            )
            for idx, size in enumerate(obj.shape)
        )
        return ("tensor_dyn", dim_key, obj.dtype, obj.device.type)
    if isinstance(obj, tuple):
        return (
            "tuple",
            tuple(_signature_leaf(name, item, dynamic=dynamic) for item in obj),
        )
    if isinstance(obj, list):
        return (
            "list",
            tuple(_signature_leaf(name, item, dynamic=dynamic) for item in obj),
        )
    if isinstance(obj, dict):
        return (
            "dict",
            tuple(
                (key, _signature_leaf(name, obj[key], dynamic=dynamic))
                for key in sorted(obj)
            ),
        )
    if is_dataclass(obj) and not isinstance(obj, type):
        return (
            "dataclass",
            type(obj).__qualname__,
            tuple(
                (
                    f.name,
                    _signature_leaf(name, getattr(obj, f.name), dynamic=dynamic),
                )
                for f in fields(obj)
            ),
        )
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return ("const", obj)
    return ("object", type(obj).__qualname__, id(obj))


def _signature_kwargs(kwargs: dict[str, Any], *, dynamic: bool) -> tuple[Any, ...]:
    return tuple(
        (name, _signature_leaf(name, kwargs[name], dynamic=dynamic))
        for name in sorted(kwargs)
    )


def can_run_cpu_compile(
    transformer: nn.Module,
    batch: Any | None = None,
    server_args: Any | None = None,
    *,
    cache_dit_enabled: bool = False,
) -> tuple[bool, str | None]:
    """Return ``(eligible, skip_reason)`` for running ``transformer`` compiled on CPU."""
    if cache_dit_enabled:
        return False, "Cache-DiT hooks are active"

    if batch is not None:
        if getattr(batch, "enable_teacache", False):
            return False, "TeaCache is enabled for this request"
        if getattr(batch, "enable_spectrum", False):
            return False, "Spectrum is enabled for this request"

    try:
        from sglang.multimodal_gen.runtime.distributed import (
            get_sp_world_size,
            model_parallel_is_initialized,
            parallel_state,
        )

        if model_parallel_is_initialized() and get_sp_world_size() > 1:
            return False, "sequence parallelism (sp_size > 1) is enabled"
        if parallel_state._PP is not None and parallel_state._PP.world_size > 1:
            return False, "pipeline parallelism (pp_size > 1) is enabled"
    except Exception:
        pass

    if server_args is not None:
        if (
            (getattr(server_args, "sp_degree", 1) or 1) > 1
            or (getattr(server_args, "ulysses_degree", 1) or 1) > 1
            or (getattr(server_args, "ring_degree", 1) or 1) > 1
        ):
            return False, "sequence parallelism is configured"

    try:
        from sglang.multimodal_gen.runtime.managers.memory_managers.component_residency_strategies import (
            is_fsdp_managed_module,
        )
        from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise_offload import (
            is_layerwise_offloaded_module,
        )

        if is_layerwise_offloaded_module(transformer) or is_fsdp_managed_module(
            transformer
        ):
            return False, "DiT weights are offloaded or FSDP-sharded"
    except Exception:
        pass

    try:
        from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA

        for module in transformer.modules():
            if (
                isinstance(module, BaseLayerWithLoRA)
                and not getattr(module, "disable_lora", False)
                and not getattr(module, "merged", False)
            ):
                return False, "unmerged dynamic LoRA adapter is active"
    except Exception:
        pass

    return True, None


class DiffusionCPUCompileRunner:
    """Compile and reuse one diffusion transformer on CPU.

    The runner deliberately owns only the repeated transformer forward. The
    denoising loop, scheduler update, and request-specific Python state stay
    outside the compiled callable.

    * Dynamic mode (``SGLANG_DIFFUSION_CPU_COMPILE_DYNAMIC=1``, default):
      partitions compiled callables by structural specialization regime
      (rank/dtype/0-1 boundary) and marks batch/spatiotemporal/sequence axes
      dynamic so one warmup graph serves arbitrary video frames, resolutions,
      and prompt lengths without recompiling.
    * Static mode (``SGLANG_DIFFUSION_CPU_COMPILE_DYNAMIC=0``):
      compiles exact signatures during warmup (or the initial shape when
      warmup is off) and falls back to eager on unseen serving shapes to avoid
      expensive static recompilations, matching CUDA BCG's serving contract.
    """

    def __init__(
        self, transformer: nn.Module, *, mode: str | None = None, tp_size: int = 1
    ) -> None:
        self.transformer = transformer
        self._register_cpu_compile_ops(tp_size)
        self._compiled_graphs: dict[tuple[Any, ...], Callable[..., Any]] = {}
        self._captured_top_keys: set[tuple[Any, ...]] = set()
        self._compiled_blocks: dict[
            tuple[int, tuple[Any, ...], tuple[Any, ...]], Callable[..., Any]
        ] = {}
        self._regional_targets = _find_regional_targets(transformer)
        self._regional_target_ids: frozenset[int] = frozenset(
            id(module) for module in self._regional_targets
        )
        self.is_regional = len(self._regional_targets) > 0
        if self.is_regional:
            for block in self._regional_targets:
                _ensure_regional_hook(block)
        self.compile_failed = False
        self._disabled_reason: str | None = None
        self._static_miss_logged = False
        self.dynamic = _env_bool("SGLANG_DIFFUSION_CPU_COMPILE_DYNAMIC", True)
        self.mode = mode or resolve_torch_compile_mode(
            "SGLANG_TORCH_COMPILE_MODE",
            default="default",
        )

    @staticmethod
    def _register_cpu_compile_ops(tp_size: int) -> None:
        global _CPU_DIFFUSION_OPS_REGISTERED
        try:
            from sglang.srt.model_executor.cpu_graph_runner import (
                register_fake_ops,
                register_inductor_fallback_ops,
            )

            # Always call register_fake_ops(tp_size) first so _CPU_COMPILE_FAKE_TP_SIZE
            # stays synchronized with the active TP world size.
            register_fake_ops(tp_size)
            register_inductor_fallback_ops()
        except Exception as e:
            logger.warning("Failed to register fake ops from cpu_graph_runner: %s", e)

        if _CPU_DIFFUSION_OPS_REGISTERED:
            return

        try:
            import torch._dynamo.config as dynamo_config
            import torch._inductor.config as inductor_config

            from sglang.srt.utils.patch_torch import monkey_patch_torch_compile

            inductor_config.fx_graph_cache = True
            inductor_config.freezing = True
            dynamo_config.accumulated_cache_size_limit = max(
                dynamo_config.accumulated_cache_size_limit, 1024
            )
            if hasattr(dynamo_config, "cache_size_limit"):
                dynamo_config.cache_size_limit = max(
                    dynamo_config.cache_size_limit, 256
                )
            monkey_patch_torch_compile()
        except Exception as e:
            logger.debug("Optional Inductor/Dynamo config setup skipped: %s", e)

        try:

            @torch.library.register_fake("sgl_kernel::fused_norm_scale_shift_cpu")
            def _fused_norm_scale_shift_cpu_fake(
                input, weight, bias, scale, shift, norm_type, eps
            ):
                del weight, bias, scale, shift, norm_type, eps
                return input.new_empty(input.shape)
        except Exception:
            pass

        try:

            @torch.library.register_fake(
                "sgl_kernel::fused_scale_residual_norm_scale_shift_cpu"
            )
            def _fused_scale_residual_norm_scale_shift_cpu_fake(
                residual, input, gate, weight, bias, scale, shift, norm_type, eps
            ):
                del gate, weight, bias, scale, shift, norm_type, eps
                return residual.new_empty(residual.shape), input.new_empty(input.shape)
        except Exception:
            pass

        try:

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
                softmax_scale=None,
            ):
                del (
                    k,
                    cu_seqlens_q,
                    cu_seqlens_k,
                    max_seqlen_q,
                    max_seqlen_k,
                    is_causal,
                    softmax_scale,
                )
                return q.new_empty((q.shape[0], q.shape[1], v.shape[-1]))
        except Exception:
            pass

        try:
            # Ensure sglang_diffusion::amx_flash_attn is imported before registering fallback
            from torch._inductor.lowering import lowerings, make_fallback

            import sglang.multimodal_gen.runtime.layers.attention.backends.amx_attn  # noqa: F401

            for op_ns, op_name in (
                (torch.ops.sgl_kernel, "fused_norm_scale_shift_cpu"),
                (torch.ops.sgl_kernel, "fused_scale_residual_norm_scale_shift_cpu"),
                (torch.ops.sgl_kernel, "flash_attn_varlen_func"),
                (
                    getattr(torch.ops, "sglang_diffusion", None),
                    "amx_flash_attn",
                ),
            ):
                op = getattr(getattr(op_ns, op_name, None), "default", None)
                if op is not None and op not in lowerings:
                    make_fallback(op, warn=False)
        except (AttributeError, ImportError):
            pass

        _CPU_DIFFUSION_OPS_REGISTERED = True

    def reset(self, *, disabled_reason: str | None = None) -> None:
        """Drop compiled callables (e.g. after LoRA weight mutation)."""
        self._compiled_graphs.clear()
        self._compiled_blocks.clear()
        self._captured_top_keys.clear()
        if disabled_reason is not None:
            self._disabled_reason = disabled_reason

    def _should_compile_static_miss(self) -> bool:
        if not self._captured_top_keys:
            return True
        return _in_warmup_or_prewarm()

    def _compile_for_key(self, key: tuple[Any, ...]) -> Callable[..., Any] | None:
        existing = self._compiled_graphs.get(key)
        if existing is not None:
            return existing
        if self.compile_failed or self._disabled_reason is not None:
            return None

        if not self.dynamic and not self._should_compile_static_miss():
            if not self._static_miss_logged:
                self._static_miss_logged = True
                logger.warning(
                    "[Diffusion CPU Compile] static shape signature missed %d "
                    "captured graph(s); running eager to avoid runtime static "
                    "recompilation. Use SGLANG_DIFFUSION_CPU_COMPILE_DYNAMIC=1 "
                    "(default) or pass matching --warmup-resolutions / "
                    "--warmup-num-frames.",
                    len(self._captured_top_keys),
                )
            return None

        compile_kwargs = build_torch_compile_kwargs(mode=self.mode)
        compile_kwargs["dynamic"] = self.dynamic
        compile_start = time.perf_counter()
        try:
            wrapper = _make_compile_wrapper(self.transformer)
            compiled = torch.compile(
                wrapper,
                **compile_kwargs,
            )
            self._compiled_graphs[key] = compiled
            logger.info(
                "CPU diffusion torch.compile configured for %s in %.2fs "
                "(dynamic=%s, mode=%s, graphs=%d); first call compiles kernels",
                type(self.transformer).__name__,
                time.perf_counter() - compile_start,
                self.dynamic,
                self.mode,
                len(self._compiled_graphs),
            )
            return compiled
        except Exception:
            self.compile_failed = True
            self._compiled_graphs.clear()
            self._compiled_blocks.clear()
            self._captured_top_keys.clear()
            logger.exception(
                "CPU diffusion torch.compile failed for %s; using eager execution",
                type(self.transformer).__name__,
            )
            return None

    def _prepare_and_sign(
        self, kwargs: dict[str, Any]
    ) -> tuple[dict[str, Any], tuple[Any, ...]]:
        call_kwargs = kwargs
        call_kwargs = _normalize_compile_inputs(
            call_kwargs, detach_sliced_views=self.dynamic
        )
        key = _signature_kwargs(call_kwargs, dynamic=self.dynamic)
        return call_kwargs, key

    def has_compiled_signature(self, kwargs: dict[str, Any]) -> bool:
        """Return True if kwargs has completed a compiled warmup/signature."""
        _, key = self._prepare_and_sign(kwargs)
        return key in self._captured_top_keys

    def _run_regional_block(
        self,
        block: nn.Module,
        orig_forward: Callable[..., Any],
        param_names: tuple[str, ...],
        top_key: tuple[Any, ...],
        args: tuple[Any, ...],
        kwargs: dict[str, Any],
    ) -> Any:
        norm_args = tuple(
            _normalize_value(arg, detach_sliced_views=self.dynamic) for arg in args
        )
        norm_kwargs = {
            name: _normalize_value(value, detach_sliced_views=self.dynamic)
            for name, value in kwargs.items()
        }
        named_inputs = {
            (param_names[index] if index < len(param_names) else f"arg_{index}"): arg
            for index, arg in enumerate(norm_args)
        }
        named_inputs.update(norm_kwargs)
        block_sig = _signature_kwargs(named_inputs, dynamic=self.dynamic)
        block_key = (id(block), top_key, block_sig)
        compiled_block = self._compiled_blocks.get(block_key)
        if compiled_block is None:
            compile_kwargs = build_torch_compile_kwargs(mode=self.mode)
            compile_kwargs["dynamic"] = self.dynamic
            wrapper = _make_regional_compile_wrapper(block, orig_forward)
            compiled_block = torch.compile(wrapper, **compile_kwargs)
            self._compiled_blocks[block_key] = compiled_block

        if self.dynamic:
            _mark_dynamic_inputs(named_inputs)
        with (
            _pause_regional_dispatch(),
            _cpu_compile_context(),
            _disable_duck_shape(),
            _without_request_context(),
        ):
            return compiled_block(*norm_args, **norm_kwargs)

    def run_verified(self, **kwargs: Any) -> Any:
        if self.compile_failed or self._disabled_reason is not None:
            return self.transformer(**kwargs)

        call_kwargs, key = self._prepare_and_sign(kwargs)
        if self.is_regional:
            if (
                not self.dynamic
                and key not in self._captured_top_keys
                and not self._should_compile_static_miss()
            ):
                if not self._static_miss_logged:
                    self._static_miss_logged = True
                    logger.warning(
                        "[Diffusion CPU Compile] static shape signature missed %d "
                        "captured graph(s); running eager to avoid runtime static "
                        "recompilation. Use SGLANG_DIFFUSION_CPU_COMPILE_DYNAMIC=1 "
                        "(default) or pass matching --warmup-resolutions / "
                        "--warmup-num-frames.",
                        len(self._captured_top_keys),
                    )
                return self.transformer(**kwargs)

            try:
                with _regional_dispatch_context(self, key):
                    output = self.transformer(**kwargs)
                self._captured_top_keys.add(key)
                return output
            except Exception:
                self.compile_failed = True
                self._compiled_graphs.clear()
                self._compiled_blocks.clear()
                self._captured_top_keys.clear()
                logger.exception(
                    "CPU diffusion regional compiled forward failed for %s; "
                    "using eager execution",
                    type(self.transformer).__name__,
                )
                return self.transformer(**kwargs)

        compiled_callable = self._compile_for_key(key)
        if compiled_callable is None:
            return self.transformer(**kwargs)

        try:
            if self.dynamic:
                _mark_dynamic_inputs(call_kwargs)
            with (
                _cpu_compile_context(),
                _disable_duck_shape(),
                _without_request_context(),
            ):
                output = compiled_callable(**call_kwargs)
            self._captured_top_keys.add(key)
            return output
        except Exception:
            self.compile_failed = True
            self._compiled_graphs.clear()
            self._compiled_blocks.clear()
            self._captured_top_keys.clear()
            logger.exception(
                "CPU diffusion compiled forward failed for %s; using eager execution",
                type(self.transformer).__name__,
            )
            return self.transformer(**kwargs)

    def __call__(self, **kwargs: Any) -> Any:
        if self.compile_failed or self._disabled_reason is not None:
            return self.transformer(**kwargs)

        try:
            from sglang.multimodal_gen.runtime.managers.forward_context import (
                get_forward_context_or_none,
            )

            ctx = get_forward_context_or_none()
            req = None if ctx is None else ctx.forward_batch
        except Exception:
            req = None

        eligible, _ = can_run_cpu_compile(self.transformer, batch=req)
        if not eligible:
            return self.transformer(**kwargs)

        return self.run_verified(**kwargs)
