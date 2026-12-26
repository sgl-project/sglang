# SPDX-License-Identifier: Apache-2.0
"""FlashInfer cuDNN-DSL FMHA backend for Blackwell SM120 diffusion attention."""

from __future__ import annotations

import functools
import inspect
from collections import OrderedDict

import torch

from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionImpl,
    AttentionMetadata,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)

# Measured RTX PRO 6000 (sm_120) zero-regression guardrails vs PyTorch cuDNN SDPA:
#   - FlashInfer's cuDNN backend invokes NVIDIA's SM120FusedMultiHeadAttentionForward
#     (128x128 tile) kernel and natively executes ragged packed varlen (THD) batches
#     with strided Q/K/V and CUDA Graph capture.
#   - For dense self-attention (Sq == Skv, D == 128, H >= 4):
#       * Sq >= 2048 and Sq % 64 == 0: -2.7% to -10.7% (PyTorch's cuDNN heuristic
#         selects a slower 64x64 fort_native kernel on multiples of 64).
#       * Sq >= 16384 (all alignments): -0.7% to -6.1%.
#       * Cross-attention (Sq != Skv) regresses (+13% to +29%) and is excluded.
#       * Non-multiple-of-64 short/medium sequences (e.g. 4120..8736) regress
#         (+1.8% to +5.1%) and stay on PyTorch cuDNN SDPA.
#   - For unequal-length packed varlen (len(set(seg_lens)) > 1, min_seg >= 512):
#       * Single fused kernel beats looped B=1 cuDNN + cat by -3.6% to -19.7%.
_SM120_CUDNN_HEAD_DIM = 128
_SM120_CUDNN_MIN_HEADS = 4
_SM120_CUDNN_MIN_ALIGNED_SEQ_LEN = 2048
_SM120_CUDNN_SEQ_ALIGNMENT = 64
_SM120_CUDNN_MIN_UNALIGNED_SEQ_LEN = 16384
_SM120_CUDNN_MIN_VARLEN_SEG = 512

# sdpa_fwd_prefill_sm120 requires a 128-byte workspace; 1 MiB leaves ample
# headroom across cuDNN minor updates at negligible VRAM cost.
_WORKSPACE_BYTES = 1 * 1024 * 1024
_MAX_CACHED_METADATA = 512
_MAX_PINNED_METADATA = 1024

_WORKSPACES: dict[int, torch.Tensor] = {}
_METADATA_CACHE: OrderedDict[
    tuple[int, tuple[int, ...]], tuple[torch.Tensor, torch.Tensor]
] = OrderedDict()
_PINNED_METADATA: dict[
    tuple[int, tuple[int, ...]], tuple[torch.Tensor, torch.Tensor]
] = {}


@functools.lru_cache(maxsize=1)
def _get_cudnn_prefill_fn():
    """Return flashinfer.prefill.cudnn_batch_prefill_with_kv_cache if compatible."""
    try:
        from flashinfer.prefill import cudnn_batch_prefill_with_kv_cache
    except ImportError:
        return None
    try:
        params = inspect.signature(cudnn_batch_prefill_with_kv_cache).parameters
    except (TypeError, ValueError):
        return None
    if "batch_offsets_units" not in params or "is_cuda_graph_compatible" not in params:
        return None
    return cudnn_batch_prefill_with_kv_cache


def is_flashinfer_cudnn_sm120_available() -> bool:
    return _get_cudnn_prefill_fn() is not None


def _common_sm120_cudnn_eligible(
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    value_head_dim: int,
    dtype: torch.dtype,
    device_type: str,
    causal: bool,
) -> bool:
    if causal or device_type != "cuda":
        return False
    if dtype not in (torch.bfloat16, torch.float16):
        return False
    if head_dim != _SM120_CUDNN_HEAD_DIM or value_head_dim != _SM120_CUDNN_HEAD_DIM:
        return False
    if (
        num_heads < _SM120_CUDNN_MIN_HEADS
        or num_kv_heads <= 0
        or num_heads < num_kv_heads
        or num_heads % num_kv_heads != 0
    ):
        return False
    return True


def prefers_flashinfer_cudnn_sm120(
    *,
    sq: int,
    skv: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    value_head_dim: int,
    dtype: torch.dtype,
    device_type: str,
    causal: bool,
) -> bool:
    """Return True when FlashInfer cuDNN-DSL beats PyTorch cuDNN SDPA on SM120."""
    if sq != skv:
        return False
    if not _common_sm120_cudnn_eligible(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        value_head_dim=value_head_dim,
        dtype=dtype,
        device_type=device_type,
        causal=causal,
    ):
        return False
    return (
        sq >= _SM120_CUDNN_MIN_ALIGNED_SEQ_LEN and sq % _SM120_CUDNN_SEQ_ALIGNMENT == 0
    ) or sq >= _SM120_CUDNN_MIN_UNALIGNED_SEQ_LEN


def prefers_flashinfer_cudnn_sm120_varlen(
    *,
    seg_lens: tuple[int, ...],
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    value_head_dim: int,
    dtype: torch.dtype,
    device_type: str,
    causal: bool,
) -> bool:
    """Return True when FlashInfer cuDNN-DSL ragged varlen wins on SM120.

    Equal-length packed segments return False so SDPAImpl.forward_varlen
    reshapes them to a dense [B, S, H, D] batch and routes through
    prefers_flashinfer_cudnn_sm120 (optimal for both aligned and unaligned S).
    """
    if len(seg_lens) < 2 or len(set(seg_lens)) <= 1:
        return False
    if min(seg_lens) < _SM120_CUDNN_MIN_VARLEN_SEG:
        return False
    return _common_sm120_cudnn_eligible(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        value_head_dim=value_head_dim,
        dtype=dtype,
        device_type=device_type,
        causal=causal,
    )


def _is_stream_capturing() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_current_stream_capturing())
    except RuntimeError:
        return False


def _get_workspace(device: torch.device) -> torch.Tensor:
    device_index = (
        device.index if device.index is not None else torch.cuda.current_device()
    )
    ws = _WORKSPACES.get(device_index)
    if ws is None:
        if _is_stream_capturing():
            raise RuntimeError(
                "FlashInfer SM120 cuDNN workspace must be warmed up before CUDA graph capture."
            )
        ws = torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=device)
        _WORKSPACES[device_index] = ws
    return ws


def _get_varlen_metadata(
    device: torch.device, seg_lens: tuple[int, ...]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return cached (cu_seqlens, seq_lens_4d) on device safe for CUDA graphs."""
    device_index = (
        device.index if device.index is not None else torch.cuda.current_device()
    )
    key = (device_index, seg_lens)
    entry = _PINNED_METADATA.get(key)
    if entry is not None:
        return entry
    entry = _METADATA_CACHE.get(key)
    if entry is not None:
        _METADATA_CACHE.move_to_end(key)
        if (_is_stream_capturing() or is_in_breakable_cuda_graph()) and len(
            _PINNED_METADATA
        ) < _MAX_PINNED_METADATA:
            _PINNED_METADATA[key] = entry
        return entry
    if _is_stream_capturing():
        raise RuntimeError(
            f"Uncached FlashInfer SM120 cuDNN varlen metadata for {seg_lens} during CUDA graph capture."
        )
    offsets = [0]
    running = 0
    for length in seg_lens:
        running += length
        offsets.append(running)
    cu_seqlens = torch.tensor(offsets, dtype=torch.int32, device=device)
    seq_lens_4d = torch.tensor(seg_lens, dtype=torch.int32, device=device).view(
        len(seg_lens), 1, 1, 1
    )
    entry = (cu_seqlens, seq_lens_4d)
    _METADATA_CACHE[key] = entry
    while len(_METADATA_CACHE) > _MAX_CACHED_METADATA:
        _METADATA_CACHE.popitem(last=False)
    if is_in_breakable_cuda_graph() and len(_PINNED_METADATA) < _MAX_PINNED_METADATA:
        _PINNED_METADATA[key] = entry
    return entry


def _flatten_bshd_to_thd(tensor: torch.Tensor) -> torch.Tensor:
    """Flatten [B, S, H, D] to [B*S, H, D] without copying strided B=1 or packed tensors."""
    if tensor.stride(-1) != 1:
        tensor = tensor.contiguous()
    if tensor.shape[0] == 1:
        return tensor[0]
    if tensor.stride(0) == tensor.shape[1] * tensor.stride(1):
        return tensor.flatten(0, 1)
    return tensor.contiguous().flatten(0, 1)


class FlashInferCudnnSM120Impl(AttentionImpl):
    """SM120 attention impl backed by FlashInfer's cuDNN-DSL ragged prefill kernel."""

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
        del prefix, extra_impl_args
        prefill_fn = _get_cudnn_prefill_fn()
        if prefill_fn is None:
            raise ImportError(
                "flashinfer.prefill.cudnn_batch_prefill_with_kv_cache with "
                "batch_offsets_units and is_cuda_graph_compatible is required."
            )
        self._prefill_fn = prefill_fn
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.head_size = head_size
        self.causal = causal
        self.softmax_scale = softmax_scale

    def _run_packed(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        seg_lens: tuple[int, ...],
        max_seqlen: int,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if query.stride(-1) != 1:
            query = query.contiguous()
        if key.stride(-1) != 1:
            key = key.contiguous()
        if value.stride(-1) != 1:
            value = value.contiguous()
        workspace = _get_workspace(query.device)
        cu_seqlens, seq_lens_4d = _get_varlen_metadata(query.device, seg_lens)
        output, _ = self._prefill_fn(
            query,
            key,
            value,
            self.softmax_scale,
            workspace,
            max_token_per_sequence=max_seqlen,
            max_sequence_kv=max_seqlen,
            actual_seq_lens_q=seq_lens_4d,
            actual_seq_lens_kv=seq_lens_4d,
            causal=self.causal,
            return_lse=False,
            batch_offsets_q=cu_seqlens,
            batch_offsets_o=cu_seqlens,
            batch_offsets_k=cu_seqlens,
            batch_offsets_v=cu_seqlens,
            batch_offsets_units="tokens",
            out=out,
            is_cuda_graph_compatible=True,
        )
        return output

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        del attn_metadata
        batch, seq_len = query.shape[0], query.shape[1]
        out_3d = self._run_packed(
            _flatten_bshd_to_thd(query),
            _flatten_bshd_to_thd(key),
            _flatten_bshd_to_thd(value),
            seg_lens=(seq_len,) * batch,
            max_seqlen=seq_len,
        )
        return out_3d.unflatten(0, (batch, seq_len))

    def forward_into(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        out: torch.Tensor | None,
        attn_metadata: AttentionMetadata | None = None,
    ) -> bool:
        del attn_metadata
        if out is None or out.stride(-1) != 1:
            return False
        batch, seq_len = query.shape[0], query.shape[1]
        if batch == 1:
            out_3d = out[0]
        elif out.stride(0) == seq_len * out.stride(1):
            out_3d = out.flatten(0, 1)
        else:
            return False
        self._run_packed(
            _flatten_bshd_to_thd(query),
            _flatten_bshd_to_thd(key),
            _flatten_bshd_to_thd(value),
            seg_lens=(seq_len,) * batch,
            max_seqlen=seq_len,
            out=out_3d,
        )
        return True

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
        del max_seqlen_k, cu_seqlens_k_host
        if cu_seqlens_k is not None:
            raise RuntimeError(
                "FlashInferCudnnSM120Impl.forward_varlen only supports symmetric Q/KV varlen."
            )
        bounds = (
            tuple(cu_seqlens_host)
            if cu_seqlens_host is not None
            else tuple(int(item) for item in cu_seqlens.tolist())
        )
        seg_lens = tuple(stop - start for start, stop in zip(bounds[:-1], bounds[1:]))
        return self._run_packed(
            query,
            key,
            value,
            seg_lens=seg_lens,
            max_seqlen=max_seqlen,
        )
