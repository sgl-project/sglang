# SPDX-License-Identifier: Apache-2.0
"""FlashInfer CuTe-DSL FMHA backend for Blackwell (SM100 / SM103) diffusion attention."""

from __future__ import annotations

import functools
import inspect
import sys
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any

import torch

from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
    AttentionMetadataBuilder,
    trailing_padding_used_len,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)

# FlashInfer Blackwell CuTe-DSL FMHA supports standard power-of-two / 192 head dims.
_SUPPORTED_HEAD_SIZES = [64, 128, 192, 256]

# Measured B200 (sm_100) zero-regression guardrails vs cuDNN SDPA:
#   - H < 4 regresses (H=2: 0.905x, H=3: 0.977x); H >= 4 wins (+5.5% to +8.4%).
#   - Short KV cross-attention regresses (Skv=512: 0.607x); Sq, Skv >= 1024 wins.
_SM100_FLASHINFER_CUTE_DSL_MIN_HEADS = 4
_SM100_FLASHINFER_CUTE_DSL_MIN_SEQ_LEN = 1024
_SM100_FLASHINFER_CUTE_DSL_HEAD_DIM = 128

# Active sequential head counts while dispatching Ulysses head-group slices so
# every group selects the same kernel as the sequential call even when a group
# split reduces per-group heads below _SM100_FLASHINFER_CUTE_DSL_MIN_HEADS.
_PIPELINE_ROUTING_HEADS: ContextVar[tuple[int, int] | None] = ContextVar(
    "flashinfer_cute_dsl_pipeline_routing_heads", default=None
)

# Tracks whether a transient allocation fallback fired during an active
# first-sight Ulysses verification call so callers can retry verification
# instead of permanently disabling a healthy pipeline.
_TRANSIENT_FALLBACK_STATE: ContextVar[list[bool] | None] = ContextVar(
    "flashinfer_cute_dsl_transient_fallback_state", default=None
)


@contextmanager
def pipeline_head_group_routing(num_heads: int, num_kv_heads: int) -> Iterator[None]:
    """Keep head-group splits on the sequential call's kernel choice."""
    token = _PIPELINE_ROUTING_HEADS.set((num_heads, num_kv_heads))
    try:
        yield
    finally:
        _PIPELINE_ROUTING_HEADS.reset(token)


def effective_routing_heads(num_heads: int, num_kv_heads: int) -> tuple[int, int]:
    override = _PIPELINE_ROUTING_HEADS.get()
    return (num_heads, num_kv_heads) if override is None else override


@contextmanager
def track_transient_fallback() -> Iterator[list[bool]]:
    """Record whether any transient backend fallback occurred within this scope."""
    flag = [False]
    token = _TRANSIENT_FALLBACK_STATE.set(flag)
    try:
        yield flag
    finally:
        _TRANSIENT_FALLBACK_STATE.reset(token)


def mark_transient_fallback() -> None:
    """Flag the enclosing verification scope when a transient fallback fires."""
    flag = _TRANSIENT_FALLBACK_STATE.get()
    if flag is not None:
        flag[0] = True


def _is_current_stream_capturing() -> bool:
    """Whether the active CUDA stream is currently recording a CUDA graph."""
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except RuntimeError:
        return False


def is_cuda_graph_capture_active() -> bool:
    """Whether breakable CUDA graph warmup/capture or CUDA stream capture is active.

    ``_WrapperPool`` uses non-graph ragged wrappers recycled by LRU eviction and
    LRU-cached indptr buffers, so wrapper-backed paths stay off captured graph
    segments and their warmup. Direct prebuilt-cubin SM100 calls use persistent
    non-evicting device indptr buffers and explicit Python ``max_*_len`` bounds,
    making them safe to warm up and capture directly inside CUDA graphs.
    """
    if is_in_breakable_cuda_graph():
        return True
    return _is_current_stream_capturing()


def prefers_flashinfer_cute_dsl_on_sm100(
    *,
    sq: int,
    skv: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    value_head_dim: int,
    dtype: torch.dtype,
    device_type: str,
    causal: bool = False,
) -> bool:
    """Whether an SM100 (B200) attention call beats cuDNN SDPA under FlashInfer
    cute-dsl FMHA (H >= 4, Sq >= 1024, Skv >= 1024, head_dim == 128, fp16/bf16)."""
    return (
        not causal
        and device_type == "cuda"
        and dtype in (torch.float16, torch.bfloat16)
        and head_dim == _SM100_FLASHINFER_CUTE_DSL_HEAD_DIM
        and value_head_dim == _SM100_FLASHINFER_CUTE_DSL_HEAD_DIM
        and num_heads >= _SM100_FLASHINFER_CUTE_DSL_MIN_HEADS
        and num_kv_heads > 0
        and num_heads % num_kv_heads == 0
        and sq >= _SM100_FLASHINFER_CUTE_DSL_MIN_SEQ_LEN
        and skv >= _SM100_FLASHINFER_CUTE_DSL_MIN_SEQ_LEN
    )


# 128 MiB per-device scratch workspace shared across planned wrappers on that device.
_DEFAULT_WORKSPACE_BYTES = 128 * 1024 * 1024

# Bounded per-device cache of planned ragged wrappers. A DiT typically has 2-4
# distinct attention shapes (self-attn, cross-attn, plus 1-2 head-group widths
# under Ulysses pipelining); caching prevents re-planning every block.
_MAX_CACHED_PLANS = 16

# Maximum number of eager-pinned static indptr tensors cached outside BCG
# warmup. Bounds memory under arbitrary eager sequence lengths while allowing
# plain torch.cuda.CUDAGraph captures after eager warmup; BCG warmup always pins
# into _CAPTURED_INDPTR_CACHE so captured buckets are never evicted.
_MAX_EAGER_PINNED_INDPTRS = 4096

# Persistent non-evicting device int32 indptr buffers referenced by direct
# prebuilt-cubin calls (including captured CUDA graphs). Cleared only on
# explicit cache teardown / sleep via clear_flashinfer_cute_dsl_cache().
_CAPTURED_INDPTR_CACHE: dict[tuple[tuple[str, int], tuple[int, ...]], torch.Tensor] = {}

# Preloaded prebuilt TVM-FFI cubin handles keyed by (gpu_arch, dtype, head_dim):
# maps to (prefill_fn, kernel_fn, enable_pdl) or None when unavailable.
_DIRECT_KERNEL_CACHE: dict[
    tuple[str, torch.dtype, int], tuple[Any, Any, bool] | None
] = {}
_GPU_ARCH_CACHE: dict[tuple[str, int], str | None] = {}


@functools.lru_cache(maxsize=64)
def _indptr_tensor(bounds: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return torch.tensor(bounds, dtype=torch.int32, device=device)


def _device_key(device: Any) -> tuple[str, int]:
    idx = getattr(device, "index", None)
    return (device.type, 0 if idx is None else int(idx))


def _bounds_are_nonempty(bounds: tuple[int, ...]) -> bool:
    return (
        len(bounds) >= 2
        and bounds[0] == 0
        and all(stop > start for start, stop in zip(bounds[:-1], bounds[1:]))
    )


def _resolve_sm100_gpu_arch(device: Any) -> str | None:
    if getattr(device, "type", None) != "cuda" or torch.version.hip is not None:
        return None
    if not torch.cuda.is_available():
        return None
    dev_key = _device_key(device)
    cached = _GPU_ARCH_CACHE.get(dev_key, ...)
    if cached is not ...:
        return cached
    dev_arg = device if isinstance(device, torch.device) else None
    try:
        cap = torch.cuda.get_device_capability(dev_arg)
    except (AssertionError, RuntimeError):
        return None
    if cap != (10, 0):
        _GPU_ARCH_CACHE[dev_key] = None
        return None
    try:
        fmha_mod = _import_direct_fmha_module()
        if fmha_mod is None:
            return None
        arch = fmha_mod._get_gpu_arch(
            device if isinstance(device, torch.device) else torch.device("cuda")
        )
    except (AttributeError, ImportError, RuntimeError):
        return None
    _GPU_ARCH_CACHE[dev_key] = arch
    return arch


def _import_direct_fmha_module() -> Any:
    """Return ``flashinfer.attention.cute_dsl.fmha`` if available, respecting
    test ``sys.modules`` patches on ``flashinfer``."""
    fi_pkg = sys.modules.get("flashinfer")
    if fi_pkg is not None and not hasattr(fi_pkg, "__path__"):
        # Unit test replaced ``flashinfer`` with a stub ModuleType without
        # subpackage paths; only resolve if the stub explicitly exposes it.
        attn_mod = getattr(fi_pkg, "attention", None)
        cute_mod = getattr(attn_mod, "cute_dsl", None) if attn_mod is not None else None
        return getattr(cute_mod, "fmha", None) if cute_mod is not None else None
    try:
        from flashinfer.attention.cute_dsl import fmha as fmha_mod
    except ImportError:
        return None
    return fmha_mod


def _resolve_direct_kernel(
    device: Any,
    dtype: torch.dtype,
    head_dim: int,
    *,
    allow_load: bool,
) -> tuple[Any, Any, bool] | None:
    """Return ``(cute_dsl_fmha_ragged_prefill, kernel_fn, enable_pdl)`` for the
    SM100 prebuilt TVM-FFI varlen cubin, or ``None`` if unavailable.

    When ``allow_load`` is ``False`` (during active CUDA stream capture), only
    already-cached handles are returned so capture never triggers disk I/O,
    artifact downloads, or JIT compilation.
    """
    if (
        dtype not in (torch.bfloat16, torch.float16)
        or head_dim != _SM100_FLASHINFER_CUTE_DSL_HEAD_DIM
    ):
        return None
    gpu_arch = _resolve_sm100_gpu_arch(device)
    if gpu_arch is None:
        return None
    cache_key = (gpu_arch, dtype, head_dim)
    cached = _DIRECT_KERNEL_CACHE.get(cache_key, ...)
    if cached is not ...:
        return cached
    if not allow_load:
        return None
    fmha_mod = _import_direct_fmha_module()
    if fmha_mod is None:
        return None
    prefill_fn = getattr(fmha_mod, "cute_dsl_fmha_ragged_prefill", None)
    get_kernel = getattr(fmha_mod, "get_cute_dsl_fmha_kernel", None)
    if prefill_fn is None or get_kernel is None:
        return None
    for use_pdl in (True, False):
        try:
            kernel_fn = get_kernel(
                gpu_arch,
                dtype,
                dtype,
                dtype,
                head_dim,
                False,
                is_persistent=False,
                enable_tvm_ffi=True,
                varlen=True,
                with_lse=False,
                use_pdl=use_pdl,
            )
            entry = (prefill_fn, kernel_fn, use_pdl)
            _DIRECT_KERNEL_CACHE[cache_key] = entry
            return entry
        except (FileNotFoundError, RuntimeError):
            continue
    _DIRECT_KERNEL_CACHE[cache_key] = None
    return None


def _get_direct_indptr(
    bounds: tuple[int, ...],
    device: torch.device,
    *,
    capturing: bool,
    pin_for_graph: bool,
) -> torch.Tensor | None:
    """Return a device-resident int32 indptr tensor for direct cubin launches.

    During active CUDA stream capture, only already-pinned tensors in
    ``_CAPTURED_INDPTR_CACHE`` are returned (never allocates inside capture).
    """
    key = (_device_key(device), bounds)
    pinned = _CAPTURED_INDPTR_CACHE.get(key)
    if pinned is not None:
        return pinned
    if capturing:
        return None
    if pin_for_graph or len(_CAPTURED_INDPTR_CACHE) < _MAX_EAGER_PINNED_INDPTRS:
        tensor = torch.tensor(bounds, dtype=torch.int32, device=device)
        _CAPTURED_INDPTR_CACHE[key] = tensor
        return tensor
    return _indptr_tensor(bounds, device)


def _ensure_dense_nhd(
    tensor: torch.Tensor,
    *,
    use_triton_strided_copy: bool = True,
) -> torch.Tensor:
    """Return a contiguous ``[T, H, D]`` tensor, avoiding slow ``.contiguous()``
    on token-strided QKV views (such as ``V`` from ``qkv.split``).

    When ``tensor`` is already contiguous, returns it with zero copy. For CUDA
    token-strided views where ``[H, D]`` is contiguous within each token row
    (``stride(2) == 1`` and ``H == 1 or stride(1) == D``), copies rows with the
    in-tree Triton ``copy_head_groups`` kernel instead of PyTorch's generic
    strided copy (~3.5x faster on B200 for MiniMax-H3 ``[37760, 56, 128]``).
    """
    if tensor.ndim != 3:
        raise ValueError(
            f"Expected 3D [T, H, D] tensor, got shape {tuple(tensor.shape)}"
        )
    if tensor.is_contiguous():
        return tensor
    tokens, heads, head_dim = tensor.shape
    if (
        use_triton_strided_copy
        and tensor.is_cuda
        and tensor.numel() > 0
        and tensor.stride(0) >= 0
        and tensor.stride(2) == 1
        and (heads == 1 or tensor.stride(1) == head_dim)
    ):
        from sglang.kernels.ops.diffusion.layout.head_group_copy_triton import (
            copy_head_groups,
        )

        width = heads * head_dim
        src_4d = tensor.as_strided(
            (1, 1, tokens, width),
            (0, 0, tensor.stride(0), 1),
            storage_offset=tensor.storage_offset(),
        )
        dst = torch.empty(
            (tokens, heads, head_dim), dtype=tensor.dtype, device=tensor.device
        )
        copy_head_groups(src_4d, dst.view(1, 1, tokens, width))
        return dst
    return tensor.contiguous()


def _flatten_bshd_dense(
    tensor: torch.Tensor,
    *,
    use_triton_strided_copy: bool = True,
) -> torch.Tensor:
    """Flatten ``[B, S, H, D]`` into contiguous ``[B * S, H, D]``."""
    if tensor.ndim != 4:
        raise ValueError(
            f"Expected 4D [B, S, H, D] tensor, got shape {tuple(tensor.shape)}"
        )
    batch, seq_len, heads, head_dim = tensor.shape
    if batch == 1:
        return _ensure_dense_nhd(
            tensor[0], use_triton_strided_copy=use_triton_strided_copy
        )
    if tensor.is_contiguous():
        return tensor.reshape(batch * seq_len, heads, head_dim)
    if (
        use_triton_strided_copy
        and tensor.is_cuda
        and tensor.numel() > 0
        and tensor.stride(0) >= 0
        and tensor.stride(1) >= 0
        and tensor.stride(3) == 1
        and (heads == 1 or tensor.stride(2) == head_dim)
    ):
        from sglang.kernels.ops.diffusion.layout.head_group_copy_triton import (
            copy_head_groups,
        )

        width = heads * head_dim
        src_4d = tensor.as_strided(
            (1, batch, seq_len, width),
            (0, tensor.stride(0), tensor.stride(1), 1),
            storage_offset=tensor.storage_offset(),
        )
        dst = torch.empty(
            (batch, seq_len, heads, head_dim),
            dtype=tensor.dtype,
            device=tensor.device,
        )
        copy_head_groups(src_4d, dst.view(1, batch, seq_len, width))
        return dst.reshape(batch * seq_len, heads, head_dim)
    return tensor.contiguous().reshape(batch * seq_len, heads, head_dim)


def _filter_kwargs(fn: Any, candidates: dict[str, Any]) -> dict[str, Any]:
    """Keep only keyword arguments accepted by ``fn`` (handles FlashInfer 0.7.x variants)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {k: v for k, v in candidates.items() if v is not None}
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return {k: v for k, v in candidates.items() if v is not None}
    return {k: v for k, v in candidates.items() if v is not None and k in params}


class _WrapperPool:
    """Per-device FlashInfer workspace and planned ragged-wrapper cache."""

    def __init__(self, workspace_bytes: int = _DEFAULT_WORKSPACE_BYTES) -> None:
        self._workspace_bytes = workspace_bytes
        self._workspaces: dict[tuple[tuple[str, int], str], torch.Tensor] = {}
        self._planned: dict[
            tuple[tuple[str, int], str], OrderedDict[tuple[Any, ...], Any]
        ] = {}
        self._dynamic: dict[tuple[tuple[str, int], str], Any] = {}
        self._indptr_on_device: dict[str, bool] = {}

    def clear(self) -> None:
        self._workspaces.clear()
        self._planned.clear()
        self._dynamic.clear()
        self._indptr_on_device.clear()

    def _workspace(
        self, device: torch.device, backend: str = "cute-dsl"
    ) -> torch.Tensor:
        # FlashInfer CuTe-DSL FMHA needs no external scratch buffer on SM100.
        needed_bytes = 0 if backend == "cute-dsl" else self._workspace_bytes
        key = (_device_key(device), backend)
        buf = self._workspaces.get(key)
        if buf is None or buf.numel() < needed_bytes:
            buf = torch.empty(needed_bytes, dtype=torch.uint8, device=device)
            self._workspaces[key] = buf
        return buf

    def _new_wrapper(self, device: torch.device, backend: str) -> Any:
        from flashinfer.prefill import BatchPrefillWithRaggedKVCacheWrapper

        return BatchPrefillWithRaggedKVCacheWrapper(
            self._workspace(device, backend),
            kv_layout="NHD",
            backend=backend,
        )

    def _plan_wrapper(
        self,
        wrapper: Any,
        *,
        backend: str,
        qo_indptr: torch.Tensor | None,
        kv_indptr: torch.Tensor | None,
        qo_bounds: tuple[int, ...] | None,
        kv_bounds: tuple[int, ...] | None,
        device: torch.device,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim_qk: int,
        head_dim_vo: int,
        causal: bool,
        softmax_scale: float | None,
        q_dtype: torch.dtype,
        kv_dtype: torch.dtype,
    ) -> None:
        plan_fn = getattr(wrapper, "plan", None) or wrapper.begin_forward
        plan_kwargs = _filter_kwargs(
            plan_fn,
            {
                "head_dim_vo": head_dim_vo,
                "causal": causal,
                "sm_scale": softmax_scale,
                "q_data_type": q_dtype,
                "kv_data_type": kv_dtype,
                "o_data_type": q_dtype,
                "window_left": -1,
            },
        )
        if head_dim_vo != head_dim_qk and "head_dim_vo" not in plan_kwargs:
            raise ValueError(
                f"FlashInfer wrapper.plan does not support head_dim_vo={head_dim_vo} "
                f"!= head_dim_qk={head_dim_qk}"
            )

        if qo_bounds is not None and kv_bounds is not None:
            indptr_dev = (
                device
                if self._indptr_on_device.get(backend, False)
                else torch.device("cpu")
            )
            try:
                plan_fn(
                    _indptr_tensor(qo_bounds, indptr_dev),
                    _indptr_tensor(kv_bounds, indptr_dev),
                    num_qo_heads,
                    num_kv_heads,
                    head_dim_qk,
                    **plan_kwargs,
                )
                return
            except (AssertionError, RuntimeError, ValueError):
                if indptr_dev == device:
                    raise
                # Some FlashInfer SM10x paths require device-resident indptr buffers.
                self._indptr_on_device[backend] = True
                plan_fn(
                    _indptr_tensor(qo_bounds, device),
                    _indptr_tensor(kv_bounds, device),
                    num_qo_heads,
                    num_kv_heads,
                    head_dim_qk,
                    **plan_kwargs,
                )
                return

        plan_fn(
            qo_indptr,
            kv_indptr,
            num_qo_heads,
            num_kv_heads,
            head_dim_qk,
            **plan_kwargs,
        )

    def get_planned(
        self,
        *,
        device: torch.device,
        backend: str,
        qo_bounds: tuple[int, ...],
        kv_bounds: tuple[int, ...],
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim_qk: int,
        head_dim_vo: int,
        causal: bool,
        softmax_scale: float | None,
        q_dtype: torch.dtype,
        kv_dtype: torch.dtype,
    ) -> Any:
        pool_key = (_device_key(device), backend)
        cache = self._planned.setdefault(pool_key, OrderedDict())
        plan_key = (
            qo_bounds,
            kv_bounds,
            num_qo_heads,
            num_kv_heads,
            head_dim_qk,
            head_dim_vo,
            causal,
            softmax_scale,
            q_dtype,
            kv_dtype,
        )
        wrapper = cache.get(plan_key)
        if wrapper is not None:
            cache.move_to_end(plan_key)
            return wrapper

        if len(cache) >= _MAX_CACHED_PLANS:
            _, wrapper = cache.popitem(last=False)
        else:
            wrapper = self._new_wrapper(device, backend)

        self._plan_wrapper(
            wrapper,
            backend=backend,
            qo_indptr=None,
            kv_indptr=None,
            qo_bounds=qo_bounds,
            kv_bounds=kv_bounds,
            device=device,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim_qk=head_dim_qk,
            head_dim_vo=head_dim_vo,
            causal=causal,
            softmax_scale=softmax_scale,
            q_dtype=q_dtype,
            kv_dtype=kv_dtype,
        )
        cache[plan_key] = wrapper
        return wrapper

    def plan_dynamic(
        self,
        *,
        device: torch.device,
        backend: str,
        qo_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        num_qo_heads: int,
        num_kv_heads: int,
        head_dim_qk: int,
        head_dim_vo: int,
        causal: bool,
        softmax_scale: float | None,
        q_dtype: torch.dtype,
        kv_dtype: torch.dtype,
    ) -> Any:
        pool_key = (_device_key(device), backend)
        wrapper = self._dynamic.get(pool_key)
        if wrapper is None:
            wrapper = self._new_wrapper(device, backend)
            self._dynamic[pool_key] = wrapper
        self._plan_wrapper(
            wrapper,
            backend=backend,
            qo_indptr=qo_indptr,
            kv_indptr=kv_indptr,
            qo_bounds=None,
            kv_bounds=None,
            device=device,
            num_qo_heads=num_qo_heads,
            num_kv_heads=num_kv_heads,
            head_dim_qk=head_dim_qk,
            head_dim_vo=head_dim_vo,
            causal=causal,
            softmax_scale=softmax_scale,
            q_dtype=q_dtype,
            kv_dtype=kv_dtype,
        )
        return wrapper


_WRAPPER_POOL = _WrapperPool()


def clear_flashinfer_cute_dsl_cache() -> None:
    """Clear cached FlashInfer workspaces, planned wrappers, and direct cubin state."""
    _WRAPPER_POOL.clear()
    _indptr_tensor.cache_clear()
    _CAPTURED_INDPTR_CACHE.clear()
    _DIRECT_KERNEL_CACHE.clear()
    _GPU_ARCH_CACHE.clear()


class FlashInferCuteDSLBackend(AttentionBackend):
    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return list(_SUPPORTED_HEAD_SIZES)

    @staticmethod
    def get_enum() -> AttentionBackendEnum:
        return AttentionBackendEnum.FLASHINFER_CUTE_DSL

    @staticmethod
    def get_impl_cls() -> type[FlashInferCuteDSLImpl]:
        return FlashInferCuteDSLImpl

    @staticmethod
    def get_metadata_cls() -> type[AttentionMetadata]:
        raise NotImplementedError

    @staticmethod
    def get_builder_cls() -> type[AttentionMetadataBuilder]:
        raise NotImplementedError


class FlashInferCuteDSLImpl(AttentionImpl):
    """Dense & packed-varlen attention backed by FlashInfer CuTe-DSL FMHA."""

    # Every head is computed independently, so Ulysses head-group pipelining
    # produces the same per-head result as attending all local heads at once.
    head_group_invariant = True

    def __init__(
        self,
        num_heads: int,
        head_size: int,
        causal: bool,
        softmax_scale: float,
        num_kv_heads: int | None = None,
        prefix: str = "",
        **extra_impl_args,
    ) -> None:
        self.num_heads = num_heads
        self.head_size = head_size
        self.causal = causal
        self.softmax_scale = softmax_scale
        self.num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        self.prefix = prefix
        self.packed_trailing_padding = bool(
            extra_impl_args.get("packed_trailing_padding", False)
        )
        self.flashinfer_backend: str = str(
            extra_impl_args.get("flashinfer_backend", "cute-dsl")
        )
        self.use_triton_strided_copy: bool = bool(
            extra_impl_args.get("use_triton_strided_copy", True)
        )
        # Guard against measured SM100 regressions (H < 4, short KV cross-attn):
        # route out-of-envelope CUDA calls to cuDNN SDPA instead of slowing down.
        self.enforce_sm100_guards: bool = bool(
            extra_impl_args.get("enforce_sm100_guards", True)
        )
        # Hybrid DynamicCudnnSDPAImpl checks CUDA graph capture once at its own
        # dispatch boundary and passes check_cuda_graph_capture=False here to
        # avoid repeating the check on every eager forward. Direct callers keep
        # the guard enabled by default.
        self.check_cuda_graph_capture: bool = bool(
            extra_impl_args.get("check_cuda_graph_capture", True)
        )
        self._cudnn_fallback: AttentionImpl | None = None

    def _get_cudnn_fallback(self) -> AttentionImpl:
        if self._cudnn_fallback is None:
            from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import (
                CudnnSDPAImpl,
            )

            self._cudnn_fallback = CudnnSDPAImpl(
                num_heads=self.num_heads,
                head_size=self.head_size,
                causal=self.causal,
                softmax_scale=self.softmax_scale,
                num_kv_heads=self.num_kv_heads,
                prefix=f"{self.prefix}.cudnn_fallback",
                packed_trailing_padding=self.packed_trailing_padding,
            )
        return self._cudnn_fallback

    def can_capture_direct_for_shape(
        self,
        *,
        batch: int,
        sq: int,
        skv: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        value_head_dim: int,
        q_dtype: torch.dtype,
        kv_dtype: torch.dtype,
        device: Any,
        qo_bounds: tuple[int, ...] | None = None,
        kv_bounds: tuple[int, ...] | None = None,
    ) -> bool:
        """Whether this call can execute via the CUDA-graph-safe SM100 prebuilt
        cubin fast path (both during BCG warmup and active stream capture).

        During active stream capture, requires both the prebuilt cubin handle
        and persistent static device indptr buffers to already be cached (cold
        captures fail closed cleanly to cuDNN SDPA).
        """
        if (
            self.flashinfer_backend != "cute-dsl"
            or self.causal
            or batch <= 0
            or sq <= 0
            or skv <= 0
            or q_dtype != kv_dtype
            or q_dtype not in (torch.bfloat16, torch.float16)
            or head_dim != _SM100_FLASHINFER_CUTE_DSL_HEAD_DIM
            or value_head_dim != _SM100_FLASHINFER_CUTE_DSL_HEAD_DIM
            or num_heads <= 0
            or num_kv_heads <= 0
            or num_heads % num_kv_heads != 0
            or getattr(device, "type", None) != "cuda"
        ):
            return False
        qo_b = (
            qo_bounds
            if qo_bounds is not None
            else tuple(range(0, (batch + 1) * sq, sq))
        )
        kv_b = (
            kv_bounds
            if kv_bounds is not None
            else tuple(range(0, (batch + 1) * skv, skv))
        )
        if not (_bounds_are_nonempty(qo_b) and _bounds_are_nonempty(kv_b)):
            return False
        capturing = _is_current_stream_capturing()
        if (
            _resolve_direct_kernel(device, q_dtype, head_dim, allow_load=not capturing)
            is None
        ):
            return False
        if capturing:
            dev_key = _device_key(device)
            if (dev_key, qo_b) not in _CAPTURED_INDPTR_CACHE or (
                dev_key,
                kv_b,
            ) not in _CAPTURED_INDPTR_CACHE:
                return False
        return True

    def can_capture_direct(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> bool:
        """Whether 4D ``[B, S, H, D]`` inputs can capture via the direct cubin."""
        return self.can_capture_direct_for_shape(
            batch=query.shape[0],
            sq=query.shape[1],
            skv=key.shape[1],
            num_heads=query.shape[2],
            num_kv_heads=key.shape[2],
            head_dim=query.shape[3],
            value_head_dim=value.shape[3],
            q_dtype=query.dtype,
            kv_dtype=key.dtype,
            device=query.device,
        )

    def _should_fallback_to_cudnn_for_shape(
        self,
        *,
        sq: int,
        skv: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        value_head_dim: int,
        dtype: torch.dtype,
        device_type: str,
        batch: int = 1,
        device: Any = None,
        qo_bounds: tuple[int, ...] | None = None,
        kv_bounds: tuple[int, ...] | None = None,
        use_routing_override: bool = True,
    ) -> bool:
        if device_type != "cuda":
            return False
        if self.check_cuda_graph_capture and is_cuda_graph_capture_active():
            dev_obj = device if device is not None else torch.device(device_type)
            if not self.can_capture_direct_for_shape(
                batch=batch,
                sq=sq,
                skv=skv,
                num_heads=num_heads,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                value_head_dim=value_head_dim,
                q_dtype=dtype,
                kv_dtype=dtype,
                device=dev_obj,
                qo_bounds=qo_bounds,
                kv_bounds=kv_bounds,
            ):
                return True
        if not self.enforce_sm100_guards:
            return False
        eff_heads, eff_kv_heads = (
            effective_routing_heads(num_heads, num_kv_heads)
            if use_routing_override
            else (num_heads, num_kv_heads)
        )
        return not prefers_flashinfer_cute_dsl_on_sm100(
            sq=sq,
            skv=skv,
            num_heads=eff_heads,
            num_kv_heads=eff_kv_heads,
            head_dim=head_dim,
            value_head_dim=value_head_dim,
            dtype=dtype,
            device_type=device_type,
            causal=self.causal,
        )

    def _should_fallback_to_cudnn(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        sq: int,
        skv: int,
        num_heads: int,
        num_kv_heads: int,
        batch: int | None = None,
        qo_bounds: tuple[int, ...] | None = None,
        kv_bounds: tuple[int, ...] | None = None,
    ) -> bool:
        eff_batch = (
            batch if batch is not None else (query.shape[0] if query.ndim == 4 else 1)
        )
        return self._should_fallback_to_cudnn_for_shape(
            sq=sq,
            skv=skv,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=query.shape[-1],
            value_head_dim=value.shape[-1],
            dtype=query.dtype,
            device_type=query.device.type,
            batch=eff_batch,
            device=query.device,
            qo_bounds=qo_bounds,
            kv_bounds=kv_bounds,
        )

    def pipeline_routing_decision(
        self,
        *,
        batch: int,
        sq: int,
        skv: int,
        num_heads: int,
        num_kv_heads: int,
        head_dim: int,
        value_head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> str:
        """Return rank-consistent effective kernel route for Ulysses pipelining."""
        if self._should_fallback_to_cudnn_for_shape(
            sq=sq,
            skv=skv,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            value_head_dim=value_head_dim,
            dtype=dtype,
            device_type=device.type,
            batch=batch,
            device=device,
            use_routing_override=False,
        ):
            return "cudnn"
        return "flashinfer_cute_dsl"

    def _try_run_direct(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        qo_bounds: tuple[int, ...] | None,
        kv_bounds: tuple[int, ...] | None,
        out: torch.Tensor | None,
        return_softmax_lse: bool,
    ) -> torch.Tensor | None:
        """Invoke the SM100 prebuilt TVM-FFI CuTe-DSL FMHA cubin directly,
        bypassing ``_WrapperPool`` and enabling CUDA graph capture + PDL."""
        if (
            self.flashinfer_backend != "cute-dsl"
            or self.causal
            or return_softmax_lse
            or qo_bounds is None
            or kv_bounds is None
            or len(qo_bounds) != len(kv_bounds)
            or not (_bounds_are_nonempty(qo_bounds) and _bounds_are_nonempty(kv_bounds))
            or not (isinstance(q, torch.Tensor) and q.is_cuda)
            or q.dtype != k.dtype
            or q.dtype != v.dtype
            or q.shape[2] != _SM100_FLASHINFER_CUTE_DSL_HEAD_DIM
            or v.shape[2] != _SM100_FLASHINFER_CUTE_DSL_HEAD_DIM
            or q.shape[1] <= 0
            or k.shape[1] <= 0
            or q.shape[1] % k.shape[1] != 0
        ):
            return None
        capturing = _is_current_stream_capturing()
        resolved = _resolve_direct_kernel(
            q.device, q.dtype, q.shape[2], allow_load=not capturing
        )
        if resolved is None:
            return None
        prefill_fn, kernel_fn, enable_pdl = resolved
        pin_for_graph = is_in_breakable_cuda_graph()
        qo_indptr = _get_direct_indptr(
            qo_bounds, q.device, capturing=capturing, pin_for_graph=pin_for_graph
        )
        if qo_indptr is None:
            return None
        kv_indptr = (
            qo_indptr
            if kv_bounds == qo_bounds
            else _get_direct_indptr(
                kv_bounds, q.device, capturing=capturing, pin_for_graph=pin_for_graph
            )
        )
        if kv_indptr is None:
            return None
        max_qo_len = max(b - a for a, b in zip(qo_bounds[:-1], qo_bounds[1:]))
        max_kv_len = max(b - a for a, b in zip(kv_bounds[:-1], kv_bounds[1:]))
        use_direct_out = (
            out is not None
            and out.is_contiguous()
            and out.dtype == q.dtype
            and out.device == q.device
            and out.data_ptr() % 32 == 0
        )
        o = (
            out
            if use_direct_out
            else torch.empty(
                (q.shape[0], q.shape[1], v.shape[2]),
                dtype=q.dtype,
                device=q.device,
            )
        )
        if o.data_ptr() % 32 != 0:
            return None
        prefill_fn(
            q,
            k,
            v,
            o,
            qo_indptr,
            kv_indptr,
            is_causal=False,
            sm_scale=self.softmax_scale,
            enable_tvm_ffi=True,
            max_qo_len=max_qo_len,
            max_kv_len=max_kv_len,
            kernel_fn=kernel_fn,
            enable_pdl=enable_pdl,
        )
        if out is not None and not use_direct_out:
            out.copy_(o)
            return out
        return o

    def _run_ragged(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        *,
        qo_bounds: tuple[int, ...] | None = None,
        kv_bounds: tuple[int, ...] | None = None,
        qo_indptr: torch.Tensor | None = None,
        kv_indptr: torch.Tensor | None = None,
        out: torch.Tensor | None = None,
        return_softmax_lse: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        direct_out = self._try_run_direct(
            q,
            k,
            v,
            qo_bounds=qo_bounds,
            kv_bounds=kv_bounds,
            out=out,
            return_softmax_lse=return_softmax_lse,
        )
        if direct_out is not None:
            return direct_out
        num_qo_heads = q.shape[1]
        num_kv_heads = k.shape[1]
        head_dim_qk = q.shape[2]
        head_dim_vo = v.shape[2]
        if qo_bounds is not None and kv_bounds is not None:
            wrapper = _WRAPPER_POOL.get_planned(
                device=q.device,
                backend=self.flashinfer_backend,
                qo_bounds=qo_bounds,
                kv_bounds=kv_bounds,
                num_qo_heads=num_qo_heads,
                num_kv_heads=num_kv_heads,
                head_dim_qk=head_dim_qk,
                head_dim_vo=head_dim_vo,
                causal=self.causal,
                softmax_scale=self.softmax_scale,
                q_dtype=q.dtype,
                kv_dtype=k.dtype,
            )
        else:
            assert qo_indptr is not None and kv_indptr is not None
            wrapper = _WRAPPER_POOL.plan_dynamic(
                device=q.device,
                backend=self.flashinfer_backend,
                qo_indptr=qo_indptr,
                kv_indptr=kv_indptr,
                num_qo_heads=num_qo_heads,
                num_kv_heads=num_kv_heads,
                head_dim_qk=head_dim_qk,
                head_dim_vo=head_dim_vo,
                causal=self.causal,
                softmax_scale=self.softmax_scale,
                q_dtype=q.dtype,
                kv_dtype=k.dtype,
            )

        run_fn = getattr(wrapper, "run", None) or wrapper.forward
        run_kwargs = _filter_kwargs(
            run_fn,
            {
                "sm_scale": self.softmax_scale,
                "causal": self.causal,
                "out": out,
                "return_lse": True if return_softmax_lse else None,
            },
        )
        result = run_fn(q, k, v, **run_kwargs)
        if return_softmax_lse:
            if not isinstance(result, tuple) or len(result) < 2:
                raise RuntimeError(
                    "FlashInfer wrapper did not return (out, lse) when return_lse=True"
                )
            return result[0], result[1]
        if isinstance(result, tuple):
            result = result[0]
        if out is not None and result.data_ptr() != out.data_ptr():
            out.copy_(result)
            return out
        return result

    def prefers_dense_qkv(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> bool:
        """Whether 3D ``[T, H, D]`` Q/K/V will execute on FlashInfer CuTe-DSL
        (which requires dense contiguous NHD buffers)."""
        return not self._should_fallback_to_cudnn(
            query,
            key,
            value,
            sq=query.shape[0],
            skv=key.shape[0],
            num_heads=query.shape[1],
            num_kv_heads=key.shape[1],
        )

    def forward_into(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        out: torch.Tensor | None,
        attn_metadata: AttentionMetadata | None = None,
    ) -> bool:
        if out is None:
            return False
        batch, seq_q, num_qo_heads, _ = query.shape
        seq_kv = key.shape[1]
        head_dim_vo = value.shape[-1]
        if (
            out.shape != (batch, seq_q, num_qo_heads, head_dim_vo)
            or out.dtype != query.dtype
            or out.device != query.device
            or not out.is_contiguous()
        ):
            return False
        if self._should_fallback_to_cudnn(
            query,
            key,
            value,
            sq=seq_q,
            skv=seq_kv,
            num_heads=num_qo_heads,
            num_kv_heads=key.shape[2],
        ):
            return False
        q_3d = _flatten_bshd_dense(
            query, use_triton_strided_copy=self.use_triton_strided_copy
        )
        k_3d = _flatten_bshd_dense(
            key, use_triton_strided_copy=self.use_triton_strided_copy
        )
        v_3d = _flatten_bshd_dense(
            value, use_triton_strided_copy=self.use_triton_strided_copy
        )
        qo_bounds = tuple(range(0, (batch + 1) * seq_q, seq_q))
        kv_bounds = tuple(range(0, (batch + 1) * seq_kv, seq_kv))
        out_3d = out.view(batch * seq_q, num_qo_heads, head_dim_vo)
        self._run_ragged(
            q_3d,
            k_3d,
            v_3d,
            qo_bounds=qo_bounds,
            kv_bounds=kv_bounds,
            out=out_3d,
            return_softmax_lse=False,
        )
        return True

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
        **kwargs,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return_lse = bool(kwargs.get("return_softmax_lse", False))
        batch, seq_q, num_qo_heads, _ = query.shape
        seq_kv = key.shape[1]
        head_dim_vo = value.shape[-1]
        if not return_lse and self._should_fallback_to_cudnn(
            query,
            key,
            value,
            sq=seq_q,
            skv=seq_kv,
            num_heads=num_qo_heads,
            num_kv_heads=key.shape[2],
        ):
            return self._get_cudnn_fallback().forward(query, key, value, attn_metadata)

        q_3d = _flatten_bshd_dense(
            query, use_triton_strided_copy=self.use_triton_strided_copy
        )
        k_3d = _flatten_bshd_dense(
            key, use_triton_strided_copy=self.use_triton_strided_copy
        )
        v_3d = _flatten_bshd_dense(
            value, use_triton_strided_copy=self.use_triton_strided_copy
        )
        qo_bounds = tuple(range(0, (batch + 1) * seq_q, seq_q))
        kv_bounds = tuple(range(0, (batch + 1) * seq_kv, seq_kv))

        result = self._run_ragged(
            q_3d,
            k_3d,
            v_3d,
            qo_bounds=qo_bounds,
            kv_bounds=kv_bounds,
            return_softmax_lse=return_lse,
        )
        if return_lse:
            out_3d, lse = result
            out_4d = out_3d.view(batch, seq_q, num_qo_heads, head_dim_vo)
            if lse.ndim == 2:
                # FlashInfer NHD returns [B * S, H]; convert to [B, H, S] to match FA.
                lse = lse.view(batch, seq_q, num_qo_heads).transpose(1, 2).contiguous()
            return out_4d, lse
        return result.view(batch, seq_q, num_qo_heads, head_dim_vo)

    def forward_varlen(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cu_seqlens_host: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
            raise ValueError(
                "forward_varlen expects 3D [T, H, D] inputs, got "
                f"q={tuple(query.shape)}, k={tuple(key.shape)}, v={tuple(value.shape)}"
            )
        if query.shape[0] == 0:
            return query.new_empty(0, query.shape[1], value.shape[2])
        bounds = tuple(cu_seqlens_host) if cu_seqlens_host is not None else None
        used = (
            trailing_padding_used_len(
                total_tokens=query.shape[0],
                max_seqlen=max_seqlen,
                bounds=bounds,
            )
            if self.packed_trailing_padding and bounds is not None
            else None
        )
        eff_len = used if used is not None else max_seqlen
        varlen_bounds = (
            (0, used) if used is not None else (bounds if bounds is not None else ())
        )
        if self._should_fallback_to_cudnn(
            query,
            key,
            value,
            sq=eff_len,
            skv=eff_len,
            num_heads=query.shape[1],
            num_kv_heads=key.shape[1],
            batch=max(len(varlen_bounds) - 1, 0),
            qo_bounds=varlen_bounds,
            kv_bounds=varlen_bounds,
        ):
            return self._get_cudnn_fallback().forward_varlen(
                query,
                key,
                value,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                cu_seqlens_host=cu_seqlens_host,
            )
        if used is not None:
            q_live = _ensure_dense_nhd(
                query[:used], use_triton_strided_copy=self.use_triton_strided_copy
            )
            k_live = _ensure_dense_nhd(
                key[:used], use_triton_strided_copy=self.use_triton_strided_copy
            )
            v_live = _ensure_dense_nhd(
                value[:used], use_triton_strided_copy=self.use_triton_strided_copy
            )
            output = query.new_empty(query.shape[0], query.shape[1], value.shape[2])
            output[used:].zero_()
            self._run_ragged(
                q_live,
                k_live,
                v_live,
                qo_bounds=(0, used),
                kv_bounds=(0, used),
                out=output[:used],
            )
            return output

        q_3d = _ensure_dense_nhd(
            query, use_triton_strided_copy=self.use_triton_strided_copy
        )
        k_3d = _ensure_dense_nhd(
            key, use_triton_strided_copy=self.use_triton_strided_copy
        )
        v_3d = _ensure_dense_nhd(
            value, use_triton_strided_copy=self.use_triton_strided_copy
        )
        if bounds is not None:
            return self._run_ragged(
                q_3d,
                k_3d,
                v_3d,
                qo_bounds=bounds,
                kv_bounds=bounds,
            )
        indptr = cu_seqlens.to(dtype=torch.int32)
        return self._run_ragged(
            q_3d,
            k_3d,
            v_3d,
            qo_indptr=indptr,
            kv_indptr=indptr,
        )
