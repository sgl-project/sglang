# SPDX-License-Identifier: Apache-2.0
"""SM120 cuDNN Frontend DSL dense attention fast path (``SdpaFwdDslSm120``).

PyTorch's bundled ``SDPBackend.CUDNN_ATTENTION`` dispatches an older cuDNN SDPA
engine on SM120 (RTX PRO 6000 / RTX 50-series) and rejects ``head_dim > 128``
(falling back to SM80 FlashAttention-2). Calling ``nvidia-cudnn-frontend``
(``cudnn.pygraph``) directly dispatches cuDNN's native SM120 DSL kernel
(``SdpaFwdDslSm120``) for dense non-causal BF16/FP16 attention (MHA and
evenly-divisible GQA, ``D in {64, 128, 256}``, ``Sq, Sk >= 1024`` for
``D in {64, 128}`` and ``Sq, Sk >= 256`` for ``D == 256``), delivering lower
attention latency with zero workspace overhead on BSHD/packed-QKV views,
in-place ``forward_into`` writes, and deterministic CUDA graph capture/replay.
"""

from __future__ import annotations

import functools
import gc
import math
from collections import OrderedDict
from typing import Any

import torch

from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

# Empirically measured SM120 crossover vs fallback:
# - D in {64, 128}: PyTorch SDPBackend.CUDNN_ATTENTION is equal/faster below
#   Sk=1024 (e.g. short text cross-attention Sk=256/512); at Sq, Sk >= 1024
#   SdpaFwdDslSm120 wins consistently (1.03-1.17x).
# - D == 256: PyTorch cuDNN rejects D>128 and falls back to SM80 FA2;
#   SdpaFwdDslSm120 beats FA2 across all Sq, Sk >= 256 (1.05-2.10x).
_MIN_SEQ_LEN = 1024
_MIN_SEQ_LEN_D256 = 256
_SUPPORTED_HEAD_DIMS = (64, 128, 256)
_MAX_CACHED_GRAPHS = 128
_MAX_FAILED_PLANS = 128


def sm120_cudnn_dsl_min_seq_len(head_dim: int) -> int:
    return _MIN_SEQ_LEN_D256 if head_dim == 256 else _MIN_SEQ_LEN


_HANDLES: dict[int, Any] = {}
_WORKSPACES: dict[int, torch.Tensor] = {}
# key -> (pygraph, (q_uid, k_uid, v_uid, o_uid), workspace_bytes)
_GRAPH_CACHE: OrderedDict[
    tuple[Any, ...], tuple[Any, tuple[int, int, int, int], int]
] = OrderedDict()
_FAILED_PLANS: OrderedDict[tuple[Any, ...], None] = OrderedDict()


@functools.cache
def _is_sm120(device_index: int) -> bool:
    if not torch.cuda.is_available() or torch.version.hip is not None:
        return False
    return torch.cuda.get_device_capability(device_index)[0] == 12


@functools.cache
def _import_cudnn() -> Any | None:
    try:
        import cudnn
    except ImportError:
        return None
    for attr in ("pygraph", "create_handle", "set_stream", "data_type", "heur_mode"):
        if not hasattr(cudnn, attr):
            return None
    return cudnn


def sm120_cudnn_dsl_frontend_available() -> bool:
    return _import_cudnn() is not None


def sm120_cudnn_dsl_available(device: torch.device) -> bool:
    if device.type != "cuda" or torch.version.hip is not None:
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    return _is_sm120(idx) and _import_cudnn() is not None


def _is_transient_oom(exc: BaseException) -> bool:
    oom_types = tuple(
        t
        for t in (
            MemoryError,
            getattr(torch, "OutOfMemoryError", None),
            getattr(torch.cuda, "OutOfMemoryError", None),
        )
        if isinstance(t, type)
    )
    if oom_types and isinstance(exc, oom_types):
        return True
    msg = str(exc).lower()
    return "out of memory" in msg or "memory allocation failed" in msg


def _record_failed(key: tuple[Any, ...]) -> None:
    _FAILED_PLANS[key] = None
    _FAILED_PLANS.move_to_end(key)
    while len(_FAILED_PLANS) > _MAX_FAILED_PLANS:
        _FAILED_PLANS.popitem(last=False)


def _get_handle(cudnn: Any, device: torch.device) -> Any:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    handle = _HANDLES.get(idx)
    if handle is None:
        with torch.cuda.device(device):
            handle = cudnn.create_handle()
        _HANDLES[idx] = handle
    return handle


def _get_workspace(device: torch.device, min_bytes: int) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    need = max(min_bytes, 1)
    ws = _WORKSPACES.get(idx)
    if ws is None or ws.numel() < need:
        ws = torch.empty(need, device=device, dtype=torch.uint8)
        _WORKSPACES[idx] = ws
    return ws


def _operands_eligible(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    out: torch.Tensor | None,
) -> tuple[int, int] | None:
    """Validate shapes, dtypes, alignment, and SM120 availability.

    Returns ``(device_index, head_dim)`` if eligible, else ``None``.
    """
    if not (
        query.is_cuda
        and torch.version.hip is None
        and not torch.compiler.is_compiling()
        and not (
            torch.is_grad_enabled()
            and (query.requires_grad or key.requires_grad or value.requires_grad)
        )
        and query.ndim == 4
        and key.ndim == 4
        and value.ndim == 4
        and query.dtype in (torch.bfloat16, torch.float16)
        and key.dtype == query.dtype
        and value.dtype == query.dtype
        and key.device == query.device
        and value.device == query.device
    ):
        return None

    batch, sq, hq, head_dim = query.shape
    bk, sk, hkv, dk = key.shape
    bv, sv, hv, dv = value.shape
    min_seq = sm120_cudnn_dsl_min_seq_len(head_dim)
    if (
        batch < 1
        or bk != batch
        or bv != batch
        or sk != sv
        or hkv != hv
        or hkv < 1
        or hq < hkv
        or hq % hkv != 0
        or head_dim not in _SUPPORTED_HEAD_DIMS
        or dk != head_dim
        or dv != head_dim
        or sq < min_seq
        or sk < min_seq
    ):
        return None

    if out is not None and (
        out.device != query.device
        or out.dtype != query.dtype
        or out.shape != query.shape
        or out.stride(-1) != 1
        or out.data_ptr() % 16 != 0
    ):
        return None

    if (
        query.stride(-1) != 1
        or key.stride(-1) != 1
        or value.stride(-1) != 1
        or query.data_ptr() % 16 != 0
        or key.data_ptr() % 16 != 0
        or value.data_ptr() % 16 != 0
    ):
        return None

    dev_idx = (
        query.device.index
        if query.device.index is not None
        else torch.cuda.current_device()
    )
    if not _is_sm120(dev_idx) or _import_cudnn() is None:
        return None
    return dev_idx, head_dim


def _run_sm120_cudnn_dsl(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    out: torch.Tensor | None,
    *,
    dev_idx: int,
    scale: float,
) -> torch.Tensor | None:
    cudnn = _import_cudnn()
    if cudnn is None:
        return None

    qh = query.transpose(1, 2)
    kh = key.transpose(1, 2)
    vh = value.transpose(1, 2)
    if out is not None:
        oh_shape = out.transpose(1, 2).shape
        oh_stride = out.transpose(1, 2).stride()
    else:
        batch, sq, hq, head_dim = query.shape
        oh_shape = (batch, hq, sq, head_dim)
        oh_stride = (sq * hq * head_dim, head_dim, hq * head_dim, 1)

    plan_key = (
        dev_idx,
        qh.shape,
        qh.stride(),
        kh.shape,
        kh.stride(),
        vh.shape,
        vh.stride(),
        oh_shape,
        oh_stride,
        query.dtype,
        scale,
    )
    if plan_key in _FAILED_PLANS:
        return None

    cached = _GRAPH_CACHE.get(plan_key)
    capturing = torch.cuda.is_current_stream_capturing()

    if cached is None:
        if capturing:
            return None
        dst = (
            out
            if out is not None
            else torch.empty(query.shape, device=query.device, dtype=query.dtype)
        )
        oh = dst.transpose(1, 2)
        try:
            with torch.cuda.device(query.device):
                handle = _get_handle(cudnn, query.device)
                cur_stream = torch.cuda.current_stream(query.device)
                cudnn.set_stream(handle, cur_stream.cuda_stream)
                io_dt = (
                    cudnn.data_type.BFLOAT16
                    if query.dtype == torch.bfloat16
                    else cudnn.data_type.HALF
                )
                graph = cudnn.pygraph(
                    io_data_type=io_dt,
                    intermediate_data_type=cudnn.data_type.FLOAT,
                    compute_data_type=cudnn.data_type.FLOAT,
                    handle=handle,
                )
                qt = graph.tensor_like(qh)
                kt = graph.tensor_like(kh)
                vt = graph.tensor_like(vh)
                ot, _ = graph.sdpa(
                    q=qt,
                    k=kt,
                    v=vt,
                    attn_scale=scale,
                    is_inference=True,
                    use_causal_mask=False,
                )
                ot.set_output(True).set_dim(oh.shape).set_stride(oh.stride())
                graph.validate()
                graph.build_operation_graph()
                graph.create_execution_plans(
                    [cudnn.heur_mode.A, cudnn.heur_mode.FALLBACK]
                )
                graph.check_support()
                graph.build_plans()
                ws_bytes = int(graph.get_workspace_size())
                ws = _get_workspace(query.device, ws_bytes)
                tensor_uids = (
                    qt.get_uid(),
                    kt.get_uid(),
                    vt.get_uid(),
                    ot.get_uid(),
                )
                # Execute once before caching so cudnn's lazy JIT plan compilation
                # completes outside any subsequent CUDA graph capture.
                graph.execute(
                    (qh, kh, vh, oh),
                    ws,
                    handle=handle,
                    tensor_uids=tensor_uids,
                )
                # Break any Python reference cycle left by the one-time JIT plan
                # builder so the build-call operands are released immediately even
                # if cyclic GC is paused during CUDA graph warmup.
                gc.collect()
            _GRAPH_CACHE[plan_key] = (graph, tensor_uids, ws_bytes)
            _GRAPH_CACHE.move_to_end(plan_key)
            while len(_GRAPH_CACHE) > _MAX_CACHED_GRAPHS:
                _GRAPH_CACHE.popitem(last=False)
            return dst
        except Exception as exc:
            if not _is_transient_oom(exc):
                _record_failed(plan_key)
                logger.debug(
                    "SM120 cuDNN DSL graph build failed for %s: %s",
                    plan_key,
                    exc,
                )
            return None

    _GRAPH_CACHE.move_to_end(plan_key)
    graph, tensor_uids, ws_bytes = cached
    handle = _HANDLES.get(dev_idx)
    ws = _WORKSPACES.get(dev_idx)
    if handle is None or ws is None or ws.numel() < max(ws_bytes, 1):
        if capturing:
            return None
        handle = _get_handle(cudnn, query.device)
        ws = _get_workspace(query.device, ws_bytes)
    dst = (
        out
        if out is not None
        else torch.empty(query.shape, device=query.device, dtype=query.dtype)
    )
    oh = dst.transpose(1, 2)
    try:
        with torch.cuda.device(query.device):
            cur_stream = torch.cuda.current_stream(query.device)
            cudnn.set_stream(handle, cur_stream.cuda_stream)
            graph.execute(
                (qh, kh, vh, oh),
                ws,
                handle=handle,
                tensor_uids=tensor_uids,
            )
        return dst
    except Exception as exc:
        if not _is_transient_oom(exc):
            _GRAPH_CACHE.pop(plan_key, None)
            _record_failed(plan_key)
            logger.debug(
                "SM120 cuDNN DSL graph execute failed for %s: %s",
                plan_key,
                exc,
            )
        return None


def try_sm120_cudnn_dsl_attention_into(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    out: torch.Tensor,
    *,
    softmax_scale: float | None = None,
) -> bool:
    """Execute SM120 cuDNN DSL attention directly into ``out`` (``[B, Sq, Hq, D]``)."""
    checked = _operands_eligible(query, key, value, out)
    if checked is None:
        return False
    dev_idx, head_dim = checked
    scale = (
        float(softmax_scale) if softmax_scale is not None else 1.0 / math.sqrt(head_dim)
    )
    return (
        _run_sm120_cudnn_dsl(query, key, value, out, dev_idx=dev_idx, scale=scale)
        is not None
    )


def try_sm120_cudnn_dsl_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    *,
    softmax_scale: float | None = None,
) -> torch.Tensor | None:
    """Execute SM120 cuDNN DSL attention and return ``[B, Sq, Hq, D]``, or ``None``."""
    checked = _operands_eligible(query, key, value, None)
    if checked is None:
        return None
    dev_idx, head_dim = checked
    scale = (
        float(softmax_scale) if softmax_scale is not None else 1.0 / math.sqrt(head_dim)
    )
    return _run_sm120_cudnn_dsl(query, key, value, None, dev_idx=dev_idx, scale=scale)
