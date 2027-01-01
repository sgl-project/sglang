# SPDX-License-Identifier: Apache-2.0
"""FlashInfer CuTe-DSL FMHA backend for Blackwell (SM100 / SM103) diffusion attention."""

from __future__ import annotations

import functools
import inspect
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


def is_cuda_graph_capture_active() -> bool:
    """Whether breakable CUDA graph warmup/capture or CUDA stream capture is active.

    ``_WrapperPool`` uses non-graph ragged wrappers recycled by LRU eviction and
    LRU-cached indptr buffers. Keeping captured attention segments and their
    warmup on cuDNN SDPA prevents later eager resolutions from evicting or
    replanning buffers referenced by a captured graph. Eager BCG replay breaks
    run outside ``enable_breakable_cuda_graph()`` and stream capture, so they
    continue to use FlashInfer cute-dsl.
    """
    if is_in_breakable_cuda_graph():
        return True
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except RuntimeError:
        return False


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


@functools.lru_cache(maxsize=64)
def _indptr_tensor(bounds: tuple[int, ...], device: torch.device) -> torch.Tensor:
    return torch.tensor(bounds, dtype=torch.int32, device=device)


def _device_key(device: torch.device) -> tuple[str, int]:
    return (device.type, 0 if device.index is None else int(device.index))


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
    """Clear cached FlashInfer workspaces and planned wrappers (for tests / teardown)."""
    _WRAPPER_POOL.clear()
    _indptr_tensor.cache_clear()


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
    supports_asymmetric_varlen = True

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
        use_routing_override: bool = True,
    ) -> bool:
        if device_type != "cuda":
            return False
        if self.check_cuda_graph_capture and is_cuda_graph_capture_active():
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
    ) -> bool:
        return self._should_fallback_to_cudnn_for_shape(
            sq=sq,
            skv=skv,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=query.shape[-1],
            value_head_dim=value.shape[-1],
            dtype=query.dtype,
            device_type=query.device.type,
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
        del batch
        if self._should_fallback_to_cudnn_for_shape(
            sq=sq,
            skv=skv,
            num_heads=num_heads,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            value_head_dim=value_head_dim,
            dtype=dtype,
            device_type=device.type,
            use_routing_override=False,
        ):
            return "cudnn"
        return "flashinfer_cute_dsl"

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
        cu_seqlens_k: torch.Tensor | None = None,
        max_seqlen_k: int | None = None,
        cu_seqlens_k_host: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        if query.ndim != 3 or key.ndim != 3 or value.ndim != 3:
            raise ValueError(
                "forward_varlen expects 3D [T, H, D] inputs, got "
                f"q={tuple(query.shape)}, k={tuple(key.shape)}, v={tuple(value.shape)}"
            )
        if key.shape[0] != value.shape[0]:
            raise ValueError(
                "forward_varlen requires matching key/value token counts, got "
                f"k={tuple(key.shape)}, v={tuple(value.shape)}"
            )
        if query.shape[0] == 0:
            return query.new_empty(0, query.shape[1], value.shape[2])
        bounds = tuple(cu_seqlens_host) if cu_seqlens_host is not None else None
        if cu_seqlens_k is not None:
            k_bounds = (
                tuple(cu_seqlens_k_host) if cu_seqlens_k_host is not None else None
            )
            if (
                bounds is not None
                and k_bounds is not None
                and len(bounds) >= 2
                and len(k_bounds) == len(bounds)
            ):
                eff_sq = min(
                    stop - start for start, stop in zip(bounds[:-1], bounds[1:])
                )
                eff_skv = min(
                    stop - start for start, stop in zip(k_bounds[:-1], k_bounds[1:])
                )
            else:
                eff_sq = max_seqlen
                eff_skv = max_seqlen_k if max_seqlen_k is not None else max_seqlen
            if self._should_fallback_to_cudnn(
                query,
                key,
                value,
                sq=eff_sq,
                skv=eff_skv,
                num_heads=query.shape[1],
                num_kv_heads=key.shape[1],
            ):
                fb = self._get_cudnn_fallback()
                qb = (
                    bounds
                    if bounds is not None
                    else tuple(int(item) for item in cu_seqlens.tolist())
                )
                kb = (
                    k_bounds
                    if k_bounds is not None
                    else tuple(int(item) for item in cu_seqlens_k.tolist())
                )
                out = query.new_empty(query.shape[0], query.shape[1], value.shape[2])
                for (qs, qe), (ks, ke) in zip(
                    zip(qb[:-1], qb[1:]), zip(kb[:-1], kb[1:])
                ):
                    if qe <= qs:
                        continue
                    out[qs:qe] = fb.forward(
                        query[qs:qe].unsqueeze(0),
                        key[ks:ke].unsqueeze(0),
                        value[ks:ke].unsqueeze(0),
                        None,
                    ).squeeze(0)
                return out
            q_3d = _ensure_dense_nhd(
                query, use_triton_strided_copy=self.use_triton_strided_copy
            )
            k_3d = _ensure_dense_nhd(
                key, use_triton_strided_copy=self.use_triton_strided_copy
            )
            v_3d = _ensure_dense_nhd(
                value, use_triton_strided_copy=self.use_triton_strided_copy
            )
            if bounds is not None and k_bounds is not None:
                return self._run_ragged(
                    q_3d,
                    k_3d,
                    v_3d,
                    qo_bounds=bounds,
                    kv_bounds=k_bounds,
                )
            qo_indptr = (
                _indptr_tensor(bounds, q_3d.device)
                if bounds is not None
                else cu_seqlens.to(dtype=torch.int32)
            )
            kv_indptr = (
                _indptr_tensor(k_bounds, q_3d.device)
                if k_bounds is not None
                else cu_seqlens_k.to(dtype=torch.int32)
            )
            return self._run_ragged(
                q_3d,
                k_3d,
                v_3d,
                qo_indptr=qo_indptr,
                kv_indptr=kv_indptr,
            )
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
        if self._should_fallback_to_cudnn(
            query,
            key,
            value,
            sq=eff_len,
            skv=eff_len,
            num_heads=query.shape[1],
            num_kv_heads=key.shape[1],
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
