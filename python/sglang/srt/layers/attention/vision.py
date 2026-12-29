from __future__ import annotations

import dataclasses
import functools
import math
from functools import lru_cache, partial
from typing import Any, Callable, List, Optional, Tuple, Type

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.nn.attention import SDPBackend

from sglang._lazy_import import LazyImport
from sglang.kernels.ops.layernorm.norm import (
    can_use_fused_inplace_qknorm as can_use_jit_qk_norm,
)
from sglang.srt.environ import envs
from sglang.srt.layers.qk_norm import apply_qk_norm
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_mm,
    get_parallel,
    get_platform,
)
from sglang.srt.utils import (
    cpu_has_amx_support,
    get_device_capability,
    is_cpu,
    is_cuda,
    is_hip,
    is_musa,
    is_npu,
    is_xpu,
    print_info_once,
)
from sglang.srt.utils.aiter import use_aiter
from sglang.srt.utils.multi_stream_utils import (
    maybe_execute_in_parallel,
    with_multi_stream,
)

_is_cpu = is_cpu()
_is_cuda = is_cuda()
_is_musa = is_musa()
_is_npu = is_npu()
_is_hip = is_hip()
_is_cpu_amx_available = cpu_has_amx_support()
_is_xpu = is_xpu()

if _is_npu:
    from sgl_kernel_npu.operators.attention import fused_infer_attention_score

if _is_cuda:
    from sglang.kernels.ops.attention.flash_attention import flash_attn_varlen_func
    from sglang.kernels.ops.attention.flash_attention_v3 import _is_fa3_supported
    from sglang.kernels.ops.attention.vision_rope import (
        apply_fused_qk_neox_rope,
        can_use_fused_qk_neox_rope,
    )

    # Resolved on first call: CUDA builds without FlashInfer must still import
    # this module.
    cudnn_batch_prefill_with_kv_cache = LazyImport(
        "flashinfer.prefill", "cudnn_batch_prefill_with_kv_cache"
    )

    def flash_attn_func(*args, ver: int = 3, **kwargs):
        if ver == 4:
            from sglang.kernels.ops.attention.flash_attention_v4 import (
                flash_attn_varlen_func as flash_attn_varlen_func_fa4,
            )

            return flash_attn_varlen_func_fa4(*args, **kwargs)
        return flash_attn_varlen_func(*args, **kwargs)


if _is_cpu and _is_cpu_amx_available:
    flash_attn_varlen_func = torch.ops.sgl_kernel.flash_attn_varlen_func

if _is_musa:
    from flash_attn_interface import flash_attn_varlen_func

    def flash_attn_func(*args, ver: int = 3, **kwargs):
        # flash_attn_interface ships only the fa3-style varlen entry; the
        # ver=4 caller (VisionFlash4Attention) is gated to CUDA.
        return flash_attn_varlen_func(*args, **kwargs)


if _is_xpu:
    from sgl_kernel.flash_attn import flash_attn_varlen_func

from sglang.kernels.ops.attention.prefill_attention import context_attention_fwd
from sglang.srt.distributed import (
    split_tensor_along_last_dim,
    tensor_model_parallel_all_gather,
)
from sglang.srt.distributed import utils as dist_utils
from sglang.srt.layers.activation import QuickGELU
from sglang.srt.layers.attention.vision_utils import (
    sdpa_packed_segments,
)
from sglang.srt.layers.dp_attention import reject_attn_tp_shard_with_tp_reduce
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import (
    ColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from sglang.srt.layers.quantization import QuantizationConfig
from sglang.srt.layers.rotary_embedding import apply_rotary_pos_emb
from sglang.srt.layers.rotary_embedding.utils import apply_rotary_pos_emb_native_eager
from sglang.srt.layers.utils.common import add_prefix

_use_aiter = use_aiter()

# === Vision Encoder === #
FLASHINFER_WORKSPACE_SIZE_BYTES = 128 * 1024 * 1024

# Batch buckets for cuDNN graph caching - graphs are cached per bucket size
# This avoids creating a new graph for each unique batch size at runtime
BATCH_BUCKETS = [8, 16, 32, 64]

# Bucketized max seqlens to reduce cuDNN recompilation frequency while
# preserving a tighter upper bound than a single fixed max seqlen.
FLASHINFER_MAX_SEQLEN_BUCKETS = [
    4 * 1024,
    8 * 1024,
    16 * 1024,
    32 * 1024,
    64 * 1024,
    128 * 1024,
]


@functools.lru_cache(maxsize=1024)
def _flash_keeps_segment_unsplit(
    num_heads: int, head_dim: int, length: int, device_index: int
) -> bool:
    """Whether PyTorch's flash forward runs one ``length``-token segment without split-KV.

    Mirrors num_splits_heuristic in aten/src/ATen/native/transformers/cuda/
    flash_attn/flash_api.cpp: one split when the keys fit in one block, or when
    batch * heads * ceil(seqlen_q / 64) reaches 0.8f * 2 * SMs. A batch of such
    segments only has more blocks, so it runs unsplit as well.
    """
    key_block = 256 if head_dim <= 64 else 128 if head_dim <= 128 else 64
    if length <= key_block:
        return True
    num_sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    # +1 keeps clear of the float rounding of torch's 0.8f threshold.
    return num_heads * -(-length // 64) >= 1.6 * num_sms + 1


def _segment_batch(
    *tensors: torch.Tensor, count: int, length: int
) -> List[torch.Tensor]:
    # [count * length, h, d] --> [count, h, length, d]
    return [x.unflatten(0, (count, length)).transpose(1, 2) for x in tensors]


# Asking SDPA for its choice costs 15-20 us where cuDNN is preferred (H200, B200), so
# the blocks of one vision forward (same cu_seqlens) reuse the answer for one layout.
_segment_batching: tuple[Optional[torch.Tensor], tuple, bool] = (None, (), False)


@dataclasses.dataclass
class SingletonCache:
    data: Any = None
    _max_seqlen: Optional[int] = None

    def set_data(self, value: Any) -> None:
        self.data = value
        self._max_seqlen = None

    def get_data(self) -> Optional[Any]:
        return self.data

    def empty(self) -> bool:
        return self.get_data() is None


@dataclasses.dataclass
class VisionAttentionMetadata:
    cu_seqlens: torch.Tensor
    seq_lens: torch.Tensor
    max_seqlen: int

    # Cumulative sequence ends for Ascend FIA; excludes the leading zero.
    # Read-only by convention; prepared once per vision forward on the CPU
    # so per-block NPU->CPU copies of the same metadata can be skipped.
    actual_seq_lengths_cpu: Optional[list[int]] = None

    # flashinfer_cudnn specific (optional)
    packed_indptrs: Optional[torch.Tensor] = None
    sequence_lengths: Optional[torch.Tensor] = None
    flashinfer_max_seqlen: Optional[int] = None

    @classmethod
    def for_layout(
        cls,
        cu_seqlens: torch.Tensor,
        *,
        max_seqlen: int,
        host_ends: Optional[list[int]],
    ) -> VisionAttentionMetadata:
        """Metadata of this kind for another layout, which `auto` times kernels on;
        a subclass a caller-owned backend reads builds its own."""
        return prepare_vision_attention_metadata(
            cu_seqlens,
            cu_seqlens.device,
            max_seqlen=max_seqlen,
            actual_seq_lengths_cpu=host_ends,
        )


def _max_seqlen_from_cpu_cu_seqlens(cu_seqlens: torch.Tensor) -> int:
    if cu_seqlens.numel() <= 1:
        return 0
    return int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())


def prepare_vision_attention_metadata(
    cu_seqlens: torch.Tensor,
    device: torch.device,
    *,
    max_seqlen: Optional[int] = None,
    actual_seq_lengths_cpu: Optional[list[int]] = None,
    packed_indptrs: Optional[torch.Tensor] = None,
    sequence_lengths: Optional[torch.Tensor] = None,
    flashinfer_max_seqlen: Optional[int] = None,
) -> VisionAttentionMetadata:
    # Compute all attention metadata once before the encoder layer loop.

    # derive max_seqlen before host->device transfer to avoid a GPU-CPU sync
    if max_seqlen is None and cu_seqlens.device.type == "cpu":
        max_seqlen = _max_seqlen_from_cpu_cu_seqlens(cu_seqlens)
    cu_seqlens = cu_seqlens.to(device=device, dtype=torch.int32, non_blocking=True)
    seq_lens = cu_seqlens[1:] - cu_seqlens[:-1]
    if max_seqlen is None:
        max_seqlen = int(seq_lens.max().item())
    return VisionAttentionMetadata(
        cu_seqlens=cu_seqlens,
        seq_lens=seq_lens,
        max_seqlen=max_seqlen,
        actual_seq_lengths_cpu=actual_seq_lengths_cpu,
        packed_indptrs=packed_indptrs,
        sequence_lengths=sequence_lengths,
        flashinfer_max_seqlen=flashinfer_max_seqlen,
    )


def prepare_flashinfer_cudnn_vision_attention_metadata(
    cu_seqlens: torch.Tensor,
    device: torch.device,
    *,
    elem_per_token: int,
    max_seqlen: Optional[int] = None,
) -> VisionAttentionMetadata:
    if max_seqlen is None and cu_seqlens.device.type == "cpu":
        max_seqlen = _max_seqlen_from_cpu_cu_seqlens(cu_seqlens)
    cu_seqlens = cu_seqlens.to(device=device, dtype=torch.int32, non_blocking=True)
    seq_lens = cu_seqlens[1:] - cu_seqlens[:-1]
    batch_size = int(seq_lens.numel())
    padded_batch_size = next(
        (size for size in BATCH_BUCKETS if size >= batch_size),
        math.ceil(batch_size / BATCH_BUCKETS[0]) * BATCH_BUCKETS[0],
    )
    if padded_batch_size != batch_size:
        pad_size = padded_batch_size - batch_size
        padded_indptrs = torch.cat([cu_seqlens, cu_seqlens[-1].expand(pad_size)])
        padded_seq_lens = torch.cat([seq_lens, seq_lens.new_zeros(pad_size)])
    else:
        padded_indptrs = cu_seqlens
        padded_seq_lens = seq_lens

    elem_indptrs = padded_indptrs * elem_per_token
    real_max_seqlen = (
        max_seqlen if max_seqlen is not None else int(seq_lens.max().item())
    )
    max_seqlen = next(
        (size for size in FLASHINFER_MAX_SEQLEN_BUCKETS if size >= real_max_seqlen),
        math.ceil(real_max_seqlen / FLASHINFER_MAX_SEQLEN_BUCKETS[-1])
        * FLASHINFER_MAX_SEQLEN_BUCKETS[-1],
    )
    return prepare_vision_attention_metadata(
        cu_seqlens,
        device=device,
        max_seqlen=real_max_seqlen,
        packed_indptrs=torch.cat([elem_indptrs] * 3),
        sequence_lengths=padded_seq_lens.view(-1, 1, 1, 1),
        flashinfer_max_seqlen=max_seqlen,
    )


# TODO: requires real seqlens from images
@functools.lru_cache(maxsize=128)
def _get_cu_seqlens_for_shape(batch_size: int, seqlen: int, device) -> torch.Tensor:
    """
    Generates cumulative sequence lengths (cu_seqlens) for a given batch_size, seqlen, and device.
    Caches the result based on these parameters.
    """
    cu_seqlens = torch.arange(
        0,
        (batch_size + 1) * seqlen,
        step=seqlen,
        dtype=torch.int32,
        device=device,
    )
    return cu_seqlens


def _padded_batch_layout(
    cu_seqlens: torch.Tensor,
    bsz: int,
    seq_len: int,
    device: torch.device,
    seq_lens: Optional[torch.Tensor] = None,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Describe a padded batch to a varlen kernel.

    Contract: q/k/v are a ``[bsz, seq_len]`` batch flattened to
    ``bsz * seq_len`` rows; image ``b`` occupies the first ``n_b <= seq_len``
    rows of its ``seq_len`` block, and ``cu_seqlens`` is the packed cumsum of
    the ``n_b``. Idefics2 (MiniCPM-V/o) sends batches this way. Read as packed
    rows, every image after a padded one attends over the wrong rows and the
    last real rows are never written.

    Returns ``(padded_cu_seqlens, seq_lens)``: each image's offset in the padded
    rows and its real length, both int32 on the device and without a host sync.
    Returns None for packed batches (``bsz == 1``) and for the uniform offsets
    from ``_get_cu_seqlens_for_shape`` (e.g. InternVL's equal-length tiles),
    which already match the padded layout.
    """
    if bsz <= 1 or cu_seqlens.numel() != bsz + 1:
        return None
    padded_cu_seqlens = _get_cu_seqlens_for_shape(bsz, seq_len, device=device)
    # Identity check against the cached tensor, without a host sync. Callers
    # pass `device=` by keyword, so they share this lru_cache entry; a miss only
    # costs the zeroed output below, the result is the same.
    if cu_seqlens is padded_cu_seqlens:
        return None
    if seq_lens is None:
        seq_lens = (cu_seqlens[1:] - cu_seqlens[:-1]).to(
            device=device, dtype=torch.int32
        )
    return padded_cu_seqlens, seq_lens


def resolve_seqlens(
    cu_seqlens: torch.Tensor | SingletonCache | None,
    bsz: int,
    seq_len: int,
    *,
    device: torch.device,
) -> torch.Tensor:
    if cu_seqlens is None:
        resolved_seqlens = _get_cu_seqlens_for_shape(bsz, seq_len, device=device)
    elif isinstance(cu_seqlens, SingletonCache):
        if cu_seqlens.empty():
            cu_seqlens.set_data(_get_cu_seqlens_for_shape(bsz, seq_len, device=device))
        resolved_seqlens = cu_seqlens.get_data()
    else:
        resolved_seqlens = cu_seqlens
    assert isinstance(resolved_seqlens, torch.Tensor), (
        "cu_seqlens must be a torch.Tensor"
    )
    return resolved_seqlens


def resolve_max_seqlen(
    source: torch.Tensor | SingletonCache | None, cu_seqlens: torch.Tensor
) -> int:
    """Return the maximum segment length, caching only on ``SingletonCache``.

    Raw tensors have no mutable instance dictionary, so caching on them would
    raise ``AttributeError``. They use the same calculation without a cache.
    """
    if isinstance(source, SingletonCache):
        cached = getattr(source, "_max_seqlen", None)
        if cached is None:
            seq_lens = cu_seqlens[1:] - cu_seqlens[:-1]
            cached = int(seq_lens.max().item())
            source._max_seqlen = cached
        return cached
    seq_lens = cu_seqlens[1:] - cu_seqlens[:-1]
    return int(seq_lens.max().item())


def resolve_precomputed_max_seqlen(
    cu_seqlens: torch.Tensor, max_seqlen: int | torch.Tensor | None
) -> int:
    """Use an encoder-provided max sequence length when one is available.

    Packed vision encoders execute many attention blocks for one image batch.
    Deriving the max from GPU ``cu_seqlens`` in every block synchronizes the
    launch stream, whereas the encoder can materialize this host scalar once.
    """
    if max_seqlen is None:
        seq_lens = cu_seqlens[1:] - cu_seqlens[:-1]
        return int(seq_lens.max().item())
    if isinstance(max_seqlen, torch.Tensor):
        return int(max_seqlen.item())
    return int(max_seqlen)


def _window_size(window: tuple[int | None, int | None] | None) -> tuple[int, int]:
    if window is None:
        return (-1, -1)
    left, right = window
    return (-1 if left is None else left, -1 if right is None else right)


def _has_window_or_sinks(kwargs: dict) -> bool:
    window_size = _window_size(kwargs.get("window_size"))
    return window_size != (-1, -1) or kwargs.get("s_aux") is not None


def _reject_window_or_sinks(backend: str, kwargs: dict) -> None:
    if _has_window_or_sinks(kwargs):
        raise NotImplementedError(f"{backend} does not support window_size or s_aux")


class VisionSdpaAttention(nn.Module):
    r"""
    Scaled Dot Product Attention inner product

    """

    def __init__(
        self,
        head_dim: int,
        num_heads: int,
        num_kv_heads: int,
        dropout: float = 0.0,
        flatten_batch: bool = False,
        softmax_in_single_precision: bool = False,
        softmax_scale: Optional[float] = None,
        **kwargs,
    ):
        super().__init__()
        self.head_size = head_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.flatten_batch = flatten_batch
        self.softmax_in_single_precision = softmax_in_single_precision
        self.dropout = dropout
        self.scale = (
            softmax_scale
            if softmax_scale is not None
            else 1.0 / math.sqrt(self.head_size)
        )

    @staticmethod
    @lru_cache(maxsize=128)
    def _generate_mask_cache(
        s: int, flatten_batch: bool, cu_seqlens: tuple
    ) -> torch.BoolTensor:
        """
        Generate a boolean attention mask with caching mechanism.
        Args:
            s: sequence length
            flatten_batch: whether to flatten batch dimension
            cu_seqlens: tuple of cumulative sequence lengths
        Returns:
            attention mask tensor of shape [b, 1, s, s] or [1, s, s]
        """
        if flatten_batch:
            mask = torch.zeros([1, s, s], dtype=torch.bool)
            for i in range(1, len(cu_seqlens)):
                start = cu_seqlens[i - 1]
                end = cu_seqlens[i]
                mask[..., start:end, start:end] = True
        else:
            # [1, 1, 1, s]
            row_indices = torch.arange(s).view(1, 1, 1, s)
            # [1, 1, s, 1]
            col_indices = torch.arange(s).view(1, 1, s, 1)
            # [b, 1, 1, 1]
            seq_lens = torch.tensor(
                [end - start for start, end in zip(cu_seqlens[:-1], cu_seqlens[1:])],
            ).view(-1, 1, 1, 1)

            mask = (row_indices < seq_lens) & (col_indices < seq_lens)

        return mask

    def generate_patch_attention_mask(
        self,
        s: int,
        cu_seqlens: Optional[torch.Tensor],
        flatten_batch: bool = False,
        cache: bool = True,
    ) -> Optional[torch.Tensor]:
        r"""
        Creates a non-causal 4D mask of shape `(b, 1, s, s)` or `(1, 1, s, s)`.
        Args:
            s: sequence length
            cu_seqlens: cumulative sequence lengths tensor. If not, returns an empty mask
            flatten_batch: whether to flatten batch dimension
        Returns:
            attention mask tensor or None
        """
        if cu_seqlens is None:
            return None

        cu_seqlens_tuple = tuple(cu_seqlens.cpu().tolist())
        generate = (
            self._generate_mask_cache
            if cache
            else self._generate_mask_cache.__wrapped__
        )
        return generate(s, flatten_batch, cu_seqlens_tuple)

    def _maskless_seq_lens(
        self,
        s: int,
        bsz: int,
        cu_seqlens: Optional[torch.Tensor],
        host_seq_ends: Optional[List[int]] = None,
    ) -> Optional[List[int]]:
        """Per-sequence lengths when the patch mask would be all-True or block-diagonal,
        so one unmasked SDPA per sequence is equivalent; None when the mask is needed.
        ``host_seq_ends`` is ``cu_seqlens[1:]`` already on the host, if the caller has it.
        """
        if (
            cu_seqlens is None
            or bsz != 1
            or self.softmax_in_single_precision
            or self.num_kv_heads != self.num_heads
        ):
            return None
        cu = cu_seqlens.tolist() if host_seq_ends is None else [0, *host_seq_ends]
        if cu[0] != 0 or cu[-1] != s or (len(cu) > 2 and not self.flatten_batch):
            return None
        seq_lens = [end - start for start, end in zip(cu[:-1], cu[1:]) if end > start]
        return seq_lens or None

    def _sdpa_per_sequence(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, seq_lens: List[int]
    ) -> torch.Tensor:
        q, k, v = (x.reshape(-1, self.num_heads, self.head_size) for x in (q, k, v))
        return sdpa_packed_segments(
            q, k, v, seq_lens, scale=self.scale, dropout_p=self.dropout
        )

    def _sdpa_equal_segments(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        seq_lens: List[int],
        cu_seqlens: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """One flash SDPA call over equal segments, bit-identical to ``_sdpa_per_sequence``
        since flash keeps each segment's arithmetic while it does not split keys; else None.
        """
        count = len(seq_lens)
        if count < 2:
            return None
        length = seq_lens[0]
        if (
            min(seq_lens) != max(seq_lens)
            or self.dropout
            or not q.is_cuda
            or torch.version.hip is not None
            or q.dtype not in (torch.float16, torch.bfloat16)
            or torch.compiler.is_compiling()
            or not _flash_keeps_segment_unsplit(
                num_heads=self.num_heads,
                head_dim=self.head_size,
                length=length,
                device_index=q.get_device(),
            )
        ):
            return None
        global _segment_batching
        layout = (
            q.device,
            q.dtype,
            self.num_heads,
            self.head_size,
            self.scale,
            count,
            length,
            q.stride(),
            k.stride(),
            v.stride(),
            torch.backends.cuda.flash_sdp_enabled(),
            torch.backends.cuda.cudnn_sdp_enabled(),
        )
        cached_cu_seqlens, cached_layout, batches = _segment_batching
        if cached_cu_seqlens is not cu_seqlens or cached_layout != layout:
            flash = int(SDPBackend.FLASH_ATTENTION)
            batch = _segment_batch(q, k, v, count=count, length=length)
            # The first segment alone is what each call of _sdpa_per_sequence sees.
            batches = all(
                torch._fused_sdp_choice(*xs, None, 0.0, False, scale=self.scale)
                == flash
                for xs in ([x[:1] for x in batch], batch)
            )
            _segment_batching = (cu_seqlens, layout, batches)
        if not batches:
            return None
        output = F.scaled_dot_product_attention(
            *_segment_batch(q, k, v, count=count, length=length),
            is_causal=False,
            scale=self.scale,
        )
        # [count, h, length, d] --> [s, h, d], a view of flash's [count, length, h, d]
        return output.transpose(1, 2).reshape(-1, self.num_heads, self.head_size)

    def _window_or_sink_attention(
        self, q, k, v, *, bsz, cu_seqlens, attention_mask, window_size, s_aux, scale
    ) -> torch.Tensor:
        s = q.shape[0] // bsz
        if cu_seqlens is None:
            cu = [b * s for b in range(bsz + 1)]
        else:
            cu = resolve_seqlens(cu_seqlens, bsz, s, device=q.device).tolist()
        left, right = window_size
        if window_size != (-1, -1):
            positions = torch.arange(len(q), device=q.device)
        if s_aux is not None:
            sink = s_aux.float()[:, None, None]
        if attention_mask is not None:
            attention_mask = attention_mask.to(q.device).expand(
                bsz, self.num_heads, s, s
            )
        if self.num_heads != self.num_kv_heads:
            groups = self.num_heads // self.num_kv_heads
            k, v = (x.repeat_interleave(groups, dim=1) for x in (k, v))
        out = torch.zeros_like(q)
        q, k, v = (x.transpose(0, 1).float() for x in (q, k, v))
        # Limit score storage to one query chunk and the union of its key windows.
        chunk = 128
        for b, (lo, hi) in enumerate(zip(cu, cu[1:])):
            # Packed offsets encode lengths only in a padded physical batch.
            batch = b if bsz > 1 else 0
            offset = batch * s
            start = offset if bsz > 1 else lo
            end = start + (hi - lo)
            for q0 in range(start, end, chunk):
                q1 = min(q0 + chunk, end)
                k0 = start if left < 0 else max(start, q0 - left)
                k1 = end if right < 0 else min(end, q1 + right)
                logits = (q[:, q0:q1] @ k[:, k0:k1].transpose(1, 2)) * scale
                if attention_mask is not None:
                    mask = attention_mask[
                        batch, :, q0 - offset : q1 - offset, k0 - offset : k1 - offset
                    ]
                    if mask.dtype == torch.bool:
                        logits.masked_fill_(~mask, -torch.inf)
                    else:
                        logits += mask
                if window_size != (-1, -1):
                    delta = positions[k0:k1] - positions[q0:q1, None]
                    if left >= 0:
                        logits.masked_fill_(delta < -left, -torch.inf)
                    if right >= 0:
                        logits.masked_fill_(delta > right, -torch.inf)
                if s_aux is not None:
                    logits = torch.cat((logits, sink.expand(-1, q1 - q0, 1)), dim=-1)
                empty = logits.amax(dim=-1, keepdim=True).isneginf()
                probs = logits.masked_fill_(empty, 0).softmax(-1)
                probs = F.dropout(probs[..., : k1 - k0], p=self.dropout)
                values = (probs @ v[:, k0:k1]).masked_fill_(empty, 0)
                out[q0:q1] = values.transpose(0, 1)
        return out

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        bsz: int,
        cu_seqlens: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        forward_metadata: Optional[VisionAttentionMetadata] = None,
        **kwargs,
    ) -> torch.Tensor:
        r"""
        Args:
            cu_seqlens: [b]
        Returns:
             [b * s, h, head_size]
        """
        if self.flatten_batch:
            assert bsz == 1, "flatten_batch is True, bsz must be 1"

        assert q.dim() == 3, q.shape

        s = q.shape[0] // bsz

        window_size = _window_size(kwargs.get("window_size"))
        s_aux = kwargs.get("s_aux")
        if window_size != (-1, -1) or s_aux is not None:
            if cu_seqlens is None and forward_metadata is not None:
                cu_seqlens = forward_metadata.cu_seqlens
            scale = kwargs.get("softmax_scale")
            return self._window_or_sink_attention(
                q,
                k,
                v,
                bsz=bsz,
                cu_seqlens=cu_seqlens,
                attention_mask=attention_mask,
                window_size=window_size,
                s_aux=s_aux,
                scale=self.scale if scale is None else scale,
            )

        # A mask, even an all-True one, keeps SDPA off its flash kernels.
        if attention_mask is None:
            host_seq_ends = None
            # Host offsets the caller prepared for these very cu_seqlens skip the readback.
            if (
                forward_metadata is not None
                and forward_metadata.cu_seqlens is cu_seqlens
            ):
                host_seq_ends = forward_metadata.actual_seq_lengths_cpu
            seq_lens = self._maskless_seq_lens(
                s=s, bsz=bsz, cu_seqlens=cu_seqlens, host_seq_ends=host_seq_ends
            )
            if seq_lens is not None:
                # Only where the readback was skipped, which more than pays for the check.
                if host_seq_ends is not None:
                    output = self._sdpa_equal_segments(
                        q=q, k=k, v=v, seq_lens=seq_lens, cu_seqlens=cu_seqlens
                    )
                    if output is not None:
                        return output
                return self._sdpa_per_sequence(q=q, k=k, v=v, seq_lens=seq_lens)

        # [b, 1, s, s]
        if attention_mask is None:
            attention_mask = self.generate_patch_attention_mask(
                s,
                cu_seqlens,
                flatten_batch=self.flatten_batch,
                # vision `auto` probes: their masks would stay on the host
                cache=kwargs.get("cache_mask", True),
            )

        if attention_mask is None:
            if self.softmax_in_single_precision:
                raise RuntimeError("Empty attention mask")
        else:
            attention_mask = attention_mask.to(device=q.device)

        q = q.reshape(bsz, s, self.num_heads, self.head_size).transpose(1, 2)
        k = k.reshape(bsz, s, self.num_kv_heads, self.head_size).transpose(1, 2)
        v = v.reshape(bsz, s, self.num_kv_heads, self.head_size).transpose(1, 2)

        if self.softmax_in_single_precision:
            k = rearrange(k, "b h s d -> b h d s")
            attn_weights = torch.matmul(q, k) * self.scale
            del k
            # masking
            attention_mask = (~attention_mask) * torch.finfo(q.dtype).min
            attn_weights = attn_weights + attention_mask
            del attention_mask
            # full-precision
            attn_weights = nn.functional.softmax(
                attn_weights, dim=-1, dtype=torch.float32
            ).to(q.dtype)
            attn_weights = nn.functional.dropout(
                attn_weights, p=self.dropout, training=False
            )
            output = torch.matmul(attn_weights, v)
            del attn_weights, v
        else:
            # SDPA
            # [b, h, s, head_size]
            output = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=attention_mask,
                dropout_p=self.dropout,
                is_causal=False,
                scale=self.scale,
            )

        # [b, h, s, head_size] --> [b * s, h, head_size]
        output = output.transpose(1, 2).reshape(bsz * s, self.num_heads, self.head_size)

        return output


class VisionTritonAttention(nn.Module):
    """
    Triton-implemented attention without a causal mask
    """

    def __init__(
        self,
        **kwargs,
    ):
        super().__init__()

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor | SingletonCache | list | None,
        bsz: int,
        seq_len: int,
        softmax_scale: Optional[float] = None,
        forward_metadata: Optional[VisionAttentionMetadata] = None,
        **kwargs,
    ) -> torch.Tensor:
        r"""
        Args:
            cu_seqlens: [b]
        Returns:
             [b * s, h, head_size]
        """
        padded = None
        if forward_metadata is not None:
            cu_seqlens_gpu = forward_metadata.cu_seqlens
            seq_lens = forward_metadata.seq_lens
            max_seqlen = forward_metadata.max_seqlen
            padded = _padded_batch_layout(
                cu_seqlens_gpu, bsz, seq_len, q.device, forward_metadata.seq_lens
            )
            output = None
        elif isinstance(cu_seqlens, list):
            # ViT CUDA graph runners pass [cu_seqlens, seq_lens, max_seqlen]; models
            # without a runner keep passing tensors even when the graph env var is set.
            output = kwargs.get("output_ws")
            if output is None:
                raise RuntimeError("output_ws should be prepared for cuda-graph mode")

            cu_seqlens_gpu = cu_seqlens[0]
            seq_lens = cu_seqlens[1]
            max_seqlen = cu_seqlens[2]
        else:
            cu_seqlens_gpu = resolve_seqlens(cu_seqlens, bsz, seq_len, device=q.device)
            if cu_seqlens is not None:
                padded = _padded_batch_layout(cu_seqlens_gpu, bsz, seq_len, q.device)
            if padded is None:
                seq_lens = kwargs.get("sequence_lengths")
                if seq_lens is None:
                    seq_lens = cu_seqlens_gpu[1:] - cu_seqlens_gpu[:-1]
                seq_lens = seq_lens.to(device=q.device, dtype=torch.int32)
                max_seqlen = resolve_precomputed_max_seqlen(
                    cu_seqlens_gpu, kwargs.get("max_seqlen")
                )
            output = None

        if padded is not None:
            # Each image starts at its padded offset and runs for its real
            # length; the kernel skips the padding rows, so they stay zero.
            cu_seqlens_gpu, seq_lens = padded
            max_seqlen = seq_len
            output = torch.zeros_like(q)
        elif output is None:
            # [b * s, head, head_size]
            output = torch.empty_like(q)

        context_attention_fwd(
            q,
            k,
            v,
            output,
            cu_seqlens_gpu,
            seq_lens,
            max_seqlen,
            is_causal=False,
            sm_scale=softmax_scale,
            window_size=_window_size(kwargs.get("window_size")),
            s_aux=kwargs.get("s_aux"),
        )

        return output


class VisionFlash3Attention(nn.Module):
    def __init__(
        self,
        **kwargs,
    ):
        if not (_is_cuda or _is_musa):
            raise Exception("VisionFlash3Attention is only available for cuda or musa")
        super().__init__()

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor | SingletonCache | list | None,
        bsz: int,
        seq_len: int,
        softmax_scale: Optional[float] = None,
        forward_metadata: Optional[VisionAttentionMetadata] = None,
        **kwargs,
    ) -> torch.Tensor:
        r"""
        Args:
            cu_seqlens: [b]
        Returns:
             [b * s, h, head_size]
        """
        window_size = _window_size(kwargs.get("window_size"))
        s_aux = kwargs.get("s_aux", None)
        if s_aux is not None and _is_cuda and not _is_fa3_supported():
            raise NotImplementedError("fa3 fallback to FA2 does not support s_aux")

        padded = None
        if forward_metadata is not None:
            cu_seqlens_gpu = forward_metadata.cu_seqlens
            max_seqlen = forward_metadata.max_seqlen
            padded = _padded_batch_layout(
                cu_seqlens_gpu, bsz, seq_len, q.device, forward_metadata.seq_lens
            )
        elif isinstance(cu_seqlens, list):
            # ViT CUDA graph runners pass [cu_seqlens, max_seqlen]; models without
            # a runner keep passing tensors even when the graph env var is set.
            cu_seqlens_gpu = cu_seqlens[0]
            max_seqlen = cu_seqlens[1]
        else:
            cu_seqlens_gpu = resolve_seqlens(cu_seqlens, bsz, seq_len, device=q.device)
            cu_seqlens_gpu = cu_seqlens_gpu.to(dtype=torch.int32).to(q.device)
            if cu_seqlens is not None:
                padded = _padded_batch_layout(cu_seqlens_gpu, bsz, seq_len, q.device)
            if padded is None:
                max_seqlen = resolve_precomputed_max_seqlen(
                    cu_seqlens_gpu, kwargs.get("max_seqlen")
                )

        fa_kwargs = dict(
            softmax_scale=softmax_scale,
            window_size=window_size,
        )
        if padded is not None:
            # Padded offsets plus the real lengths in seqused_q/k: the kernel
            # skips the padding rows and leaves `out` untouched there.
            cu_seqlens_gpu, seq_lens = padded
            max_seqlen = seq_len
            if _is_cuda and not _is_fa3_supported():
                # The FA2 fallback ignores seqused_q/k and out; the Triton
                # kernel reads the padded layout directly.
                if window_size != (-1, -1):
                    raise NotImplementedError(
                        "fa3 fallback for padded vision batches does not support window_size"
                    )
                output = torch.zeros_like(q)
                context_attention_fwd(
                    q,
                    k,
                    v,
                    output,
                    cu_seqlens_gpu,
                    seq_lens,
                    seq_len,
                    is_causal=False,
                    sm_scale=softmax_scale,
                )
                return output
            fa_kwargs.update(
                seqused_q=seq_lens, seqused_k=seq_lens, out=torch.zeros_like(q)
            )
        fa_kwargs.update(
            cu_seqlens_q=cu_seqlens_gpu,
            cu_seqlens_k=cu_seqlens_gpu,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
        )
        if s_aux is not None:
            fa_kwargs["sinks"] = s_aux
        output = flash_attn_func(q, k, v, **fa_kwargs)

        if padded is not None and output.data_ptr() != fa_kwargs["out"].data_ptr():
            # A kernel without `out` allocated its own output, whose padding
            # rows were never written.
            pad = torch.arange(seq_len, device=q.device) >= seq_lens.unsqueeze(1)
            output.unflatten(0, (bsz, seq_len)).masked_fill_(pad[:, :, None, None], 0)

        return output


class VisionFlash4Attention(nn.Module):
    def __init__(
        self,
        **kwargs,
    ):
        if not _is_cuda:
            raise Exception("VisionFlash4Attention is only available for cuda")
        super().__init__()

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor | SingletonCache | None,
        bsz: int,
        seq_len: int,
        softmax_scale: Optional[float] = None,
        forward_metadata: Optional[VisionAttentionMetadata] = None,
        **kwargs,
    ) -> torch.Tensor:
        r"""
        Args:
            cu_seqlens: [b]
        Returns:
             [b * s, h, head_size]
        """
        if forward_metadata is not None:
            cu_seqlens_gpu = forward_metadata.cu_seqlens
            max_seqlen = forward_metadata.max_seqlen
        elif isinstance(cu_seqlens, list):
            # ViT CUDA graph runners pass [cu_seqlens, max_seqlen]; models without
            # a runner keep passing tensors even when the graph env var is set.
            cu_seqlens_gpu = cu_seqlens[0]
            max_seqlen = cu_seqlens[1]
        else:
            cu_seqlens_gpu = resolve_seqlens(cu_seqlens, bsz, seq_len, device=q.device)
            cu_seqlens_gpu = cu_seqlens_gpu.to(dtype=torch.int32).to(q.device)
            max_seqlen = resolve_precomputed_max_seqlen(
                cu_seqlens_gpu, kwargs.get("max_seqlen")
            )

        output = flash_attn_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_gpu,
            cu_seqlens_k=cu_seqlens_gpu,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            softmax_scale=softmax_scale,
            ver=4,
        )

        return output


class VisionTorchFlash2Attention(nn.Module):
    """FlashAttention-2 as bundled with PyTorch, in one varlen call over all
    sequences; runs on any NVIDIA GPU from SM80 and reads q/k/v through strides."""

    def __init__(
        self,
        **kwargs,
    ):
        if not _is_cuda:
            raise Exception("VisionTorchFlash2Attention is only available for cuda")
        super().__init__()

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor | SingletonCache | list | None,
        bsz: int,
        seq_len: int,
        softmax_scale: Optional[float] = None,
        forward_metadata: Optional[VisionAttentionMetadata] = None,
        **kwargs,
    ) -> torch.Tensor:
        _reject_window_or_sinks("fa2", kwargs)
        if kwargs.get("attention_mask") is not None:
            raise NotImplementedError("Vision FA2 does not support masks")
        if isinstance(cu_seqlens, list):
            cu_seqlens_gpu, max_seqlen = cu_seqlens
        else:
            if forward_metadata is not None:
                cu_seqlens_gpu = forward_metadata.cu_seqlens
                max_seqlen = forward_metadata.max_seqlen
            else:
                cu_seqlens_gpu = resolve_seqlens(
                    cu_seqlens, bsz, seq_len, device=q.device
                )
                cu_seqlens_gpu = cu_seqlens_gpu.to(device=q.device, dtype=torch.int32)
            padded = None
            if forward_metadata is not None or cu_seqlens is not None:
                padded = _padded_batch_layout(
                    cu_seqlens_gpu,
                    bsz,
                    seq_len,
                    q.device,
                    forward_metadata.seq_lens if forward_metadata is not None else None,
                )
            if padded is not None:
                # aten FA2 has no seqused_q/k. Match the FA3 fallback for padded rows.
                offsets, lengths = padded
                output = torch.zeros_like(q)
                context_attention_fwd(
                    q,
                    k,
                    v,
                    output,
                    offsets,
                    lengths,
                    seq_len,
                    is_causal=False,
                    sm_scale=softmax_scale,
                )
                return output
            if forward_metadata is None:
                max_seqlen = resolve_precomputed_max_seqlen(
                    cu_seqlens_gpu, kwargs.get("max_seqlen")
                )
        # returns (output, logsumexp, rng_state, unused, debug_attn_mask)
        return torch.ops.aten._flash_attention_forward(
            q,
            k,
            v,
            cu_seqlens_gpu,
            cu_seqlens_gpu,
            max_seqlen,
            max_seqlen,
            0.0,
            False,
            False,
            scale=softmax_scale,
        )[0]


class VisionFlashInferAttention(nn.Module):
    def __init__(
        self,
        **kwargs,
    ):
        if not _is_cuda:
            raise Exception("VisionFlashInferAttention is only available for cuda")
        super().__init__()
        self.workspace_buffer = (
            kwargs["workspace_buffer"] if "workspace_buffer" in kwargs else None
        )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor | SingletonCache | None,
        bsz: int,
        seq_len: int,
        softmax_scale: Optional[float] = None,
        forward_metadata: Optional[VisionAttentionMetadata] = None,
        **kwargs,
    ) -> torch.Tensor:
        r"""
        Args:
            cu_seqlens: [b]
        Returns:
             [b * s, h, head_size]
        """
        _reject_window_or_sinks("flashinfer_cudnn", kwargs)
        # ---- resolve sequence_lengths, packed indptrs, max_seqlen ----
        if forward_metadata is not None and forward_metadata.packed_indptrs is not None:
            sequence_lengths = forward_metadata.sequence_lengths
            packed_cu_seqlens = forward_metadata.packed_indptrs
            max_seqlen = forward_metadata.flashinfer_max_seqlen
        else:
            sequence_lengths = kwargs.get("sequence_lengths")
            if sequence_lengths is None:
                raise RuntimeError(
                    "sequence_lengths should be prepared for vision flashinfer_cudnn attention backend"
                )
            max_seqlen = kwargs.get("max_seqlen")
            if max_seqlen is None:
                raise RuntimeError(
                    "max_seqlen should be prepared for vision flashinfer_cudnn attention backend"
                )
            packed_cu_seqlens = cu_seqlens

        # max_seqlen must be python int
        if isinstance(max_seqlen, torch.Tensor):
            if max_seqlen.is_cuda:
                max_seqlen = int(max_seqlen.detach().cpu().item())
            else:
                max_seqlen = int(max_seqlen.item())
        else:
            max_seqlen = int(max_seqlen)

        # flatten if caller gives (b, s, h, d)
        is_reshaped = q.dim() == 4
        if is_reshaped:
            reshape_batch_size = q.shape[0]
            q, k, v = (rearrange(x, "b s ... -> (b s) ...") for x in [q, k, v])

        if not isinstance(packed_cu_seqlens, torch.Tensor):
            raise RuntimeError(
                "flashinfer_cudnn expects packed indptrs as a torch.Tensor"
            )

        # sequence_lengths -> (B,)
        if not isinstance(sequence_lengths, torch.Tensor):
            raise RuntimeError("sequence_lengths must be a torch.Tensor")
        seq_lens_1d = sequence_lengths.view(-1).to(device=q.device, dtype=torch.int32)
        B = int(seq_lens_1d.numel())

        # cu_seqlens contains packed *element indptrs*:
        # [qk_indptr(B+1), v_indptr(B+1), o_indptr(B+1)] => total 3*(B+1)
        cu_seqlens_1d = packed_cu_seqlens.view(-1).to(
            device=q.device, dtype=torch.int32
        )
        expected = 3 * (B + 1)
        if int(cu_seqlens_1d.numel()) != expected:
            raise RuntimeError(
                f"packed indptr numel mismatch: got {cu_seqlens_1d.numel()}, expected {expected} (= 3*(B+1))"
            )

        split = B + 1
        indptr_qk = cu_seqlens_1d[:split].view(split, 1, 1, 1)
        indptr_v = cu_seqlens_1d[split : 2 * split].view(split, 1, 1, 1)
        indptr_o = cu_seqlens_1d[2 * split :].view(split, 1, 1, 1)

        # cuDNN style: (B,1,1,1)
        seq_lens_4d = seq_lens_1d.view(B, 1, 1, 1)

        # indptr are in ELEMENT offsets (not token offsets)
        token_width_q = int(q.shape[1] * q.shape[2])  # heads * head_dim on this rank
        total_elems_q = int(q.numel())

        # check each real sequence fits
        # (skip padded tail where seq_len==0)
        start_elems = indptr_qk.view(-1)[:-1]  # (B,)
        end_elems = start_elems + seq_lens_1d * token_width_q
        if (end_elems > total_elems_q).any():
            raise RuntimeError("offset + len out of bounds; packed indptr is wrong")

        _, _, head_size = q.shape
        scale = softmax_scale if softmax_scale is not None else head_size**-0.5

        output, _ = cudnn_batch_prefill_with_kv_cache(
            q,
            k,
            v,
            scale,
            self.workspace_buffer,
            max_token_per_sequence=max_seqlen,
            max_sequence_kv=max_seqlen,
            actual_seq_lens_q=seq_lens_4d,
            actual_seq_lens_kv=seq_lens_4d,
            causal=False,
            return_lse=True,
            batch_offsets_q=indptr_qk,
            batch_offsets_k=indptr_qk,
            batch_offsets_v=indptr_v,
            batch_offsets_o=indptr_o,
            is_cuda_graph_compatible=True,
        )

        if is_reshaped:
            output = rearrange(output, "(b s) h d -> b s h d", b=reshape_batch_size)

        return output


class VisionAiterAttention(nn.Module):
    def __init__(
        self,
        **kwargs,
    ):
        if not _is_hip:
            raise Exception("aiter_attn is only available for AMD")
        try:
            from aiter import flash_attn_varlen_func as aiter_flash_attn_varlen_func
        except ImportError as e:
            raise ImportError(
                "aiter is AMD specific kernel library. Please make sure aiter is installed on your AMD device."
            ) from e

        self.flash_attn_varlen_func = aiter_flash_attn_varlen_func
        super().__init__()

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor | SingletonCache | None,
        bsz: int,
        seq_len: int,
        softmax_scale: Optional[float] = None,
        forward_metadata: Optional[VisionAttentionMetadata] = None,
        **kwargs,
    ) -> torch.Tensor:
        _reject_window_or_sinks("aiter_attn", kwargs)
        if forward_metadata is not None:
            cu_seqlens_gpu = forward_metadata.cu_seqlens
            max_seqlen = forward_metadata.max_seqlen
        else:
            cu_seqlens_gpu = resolve_seqlens(cu_seqlens, bsz, seq_len, device=q.device)
            cu_seqlens_gpu = cu_seqlens_gpu.to(dtype=torch.int32).to(q.device)
            seq_lens = cu_seqlens_gpu[1:] - cu_seqlens_gpu[:-1]
            max_seqlen = seq_lens.max().item()

        return self.flash_attn_varlen_func(
            q=q,
            k=k,
            v=v,
            cu_seqlens_q=cu_seqlens_gpu,
            cu_seqlens_k=cu_seqlens_gpu,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            softmax_scale=softmax_scale,
        )


class VisionAscendAttention(nn.Module):
    def __init__(
        self,
        **kwargs,
    ):
        if not _is_npu:
            raise Exception("VisionAscendAttention is only available for ascend npu")
        super().__init__()
        # Ascend fused attention does not support SGLang's additive masks, so
        # masked inputs must stay on SDPA.
        self.sdpa_fallback = VisionSdpaAttention(**kwargs)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor | SingletonCache | None,
        bsz: int,
        seq_len: int,
        softmax_scale: Optional[float] = None,
        forward_metadata: Optional[VisionAttentionMetadata] = None,
        attention_mask: Optional[torch.Tensor] = None,
        **kwargs,
    ) -> torch.Tensor:
        r"""
        Args:
            cu_seqlens: [b]
        Returns:
             [b * s, h, head_size]
        """
        window_or_sinks = _has_window_or_sinks(kwargs)
        if attention_mask is not None or window_or_sinks:
            if (
                window_or_sinks
                and forward_metadata is None
                and kwargs.get("output_ws") is not None
            ):
                # ViTNpuGraphRunner supplies CPU segment ends without the leading zero.
                cu_seqlens = F.pad(cu_seqlens, (1, 0))
            return self.sdpa_fallback(
                q=q,
                k=k,
                v=v,
                cu_seqlens=cu_seqlens,
                bsz=bsz,
                seq_len=seq_len,
                attention_mask=attention_mask,
                forward_metadata=forward_metadata,
                softmax_scale=softmax_scale,
                **kwargs,
            )

        if forward_metadata is not None:
            # TND fused attention expects cumulative seqlens (cu_seqlens[1:]),
            # not per-sequence lengths in forward_metadata.seq_lens.
            output = torch.empty_like(q)
            if forward_metadata.actual_seq_lengths_cpu is not None:
                # Prepared once per vision forward on the CPU; reuse it in
                # every block instead of copying cu_seqlens back per block.
                seq_len_arg = forward_metadata.actual_seq_lengths_cpu
            else:
                cu = forward_metadata.cu_seqlens.to("cpu")
                seq_len_arg = cu[1:].to(torch.int32)
        elif envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.get():
            if "output_ws" not in kwargs:
                raise RuntimeError("output_ws should be prepared for npu-graph mode")
            output = kwargs["output_ws"]
            seq_len_arg = cu_seqlens
        else:
            cu_seqlens = resolve_seqlens(cu_seqlens, bsz, seq_len, device="cpu")
            seq_len_arg = cu_seqlens[1:].to(torch.int32)
            output = torch.empty_like(q)

        _, num_heads, head_size = q.shape
        num_kv_heads = k.shape[1]

        scale_value = softmax_scale if softmax_scale is not None else head_size**-0.5

        if isinstance(seq_len_arg, torch.Tensor):
            seq_len_arg = seq_len_arg.tolist()

        total_tokens = int(seq_len_arg[-1])

        # Vision encoders may pad each image's token sequence up to a common
        # length (e.g. MiniCPM-V2.6 pads every image to the batch's max patch
        # count). FIA requires queryT == last(actual_seq_lengths), so drop the
        # padding before the kernel and put the result back into the padded
        # layout afterwards.
        valid_indices = None
        if q.shape[0] != total_tokens:
            # Recover each image's real token count from the cumulative seqlens.
            per_seq_lens = [seq_len_arg[0] - 0] + [
                seq_len_arg[i] - seq_len_arg[i - 1] for i in range(1, len(seq_len_arg))
            ]
            if len(per_seq_lens) == 1:
                q = q[:total_tokens]
                k = k[:total_tokens]
                v = v[:total_tokens]
            else:
                padded_seq_len = q.shape[0] // len(per_seq_lens)
                valid_indices = torch.cat(
                    [
                        torch.arange(
                            b * padded_seq_len,
                            b * padded_seq_len + per_seq_lens[b],
                            dtype=torch.long,
                            device=q.device,
                        )
                        for b in range(len(per_seq_lens))
                    ]
                )
                q = q[valid_indices]
                k = k[valid_indices]
                v = v[valid_indices]

        attn_output = fused_infer_attention_score(
            query=q,
            key=k,
            value=v,
            actual_seq_lengths=seq_len_arg,
            actual_seq_lengths_kv=seq_len_arg,
            scale=scale_value,
            num_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            sparse_mode=0,
            input_layout="TND",
        )[0]

        if valid_indices is not None:
            output.index_copy_(0, valid_indices, attn_output)
        elif output.shape[0] != total_tokens:
            # Single image: write the compact result into the front of the
            # pre-allocated padded output, leaving the padding rows as-is.
            output[:total_tokens].copy_(attn_output)
        else:
            output = attn_output
        return output


class VisionAMXAttention(nn.Module):
    def __init__(
        self,
        **kwargs,
    ):
        if not _is_cpu or not _is_cpu_amx_available:
            raise Exception(
                "VisionAMXAttention is only available for cpu with amx support"
            )
        super().__init__()

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor | SingletonCache | None,
        bsz: int,
        seq_len: int,
        softmax_scale: Optional[float] = None,
        **kwargs,
    ) -> torch.Tensor:
        r"""
        Args:
            cu_seqlens: [b]
        Returns:
             [b * s, h, head_size]
        """
        _reject_window_or_sinks("amx_attn", kwargs)
        if cu_seqlens is None:
            cu_seqlens = _get_cu_seqlens_for_shape(bsz, seq_len, device=q.device)
        elif isinstance(cu_seqlens, SingletonCache):
            if cu_seqlens.empty():
                cu_seqlens.set_data(
                    _get_cu_seqlens_for_shape(bsz, seq_len, device=q.device)
                )
            cu_seqlens = cu_seqlens.get_data()

        cu_seqlens = cu_seqlens.to(dtype=torch.int32).to(q.device)
        seq_lens = cu_seqlens[1:] - cu_seqlens[:-1]
        max_seqlen = seq_lens.max().item()

        output = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            softmax_scale=softmax_scale,
            causal=False,
        )

        return output


class VisionIntelXPUAttention(nn.Module):
    def __init__(
        self,
        **kwargs,
    ):
        if not (_is_xpu):
            raise Exception("VisionIntelXPUAttention is only available for Intel XPU")
        super().__init__()

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        cu_seqlens: torch.Tensor | SingletonCache | None,
        bsz: int,
        seq_len: int,
        softmax_scale: Optional[float] = None,
        forward_metadata: Optional[VisionAttentionMetadata] = None,
        **kwargs,
    ) -> torch.Tensor:
        r"""
        Args:
            cu_seqlens: [b]
        Returns:
             [b * s, h, head_size]
        """
        window_size = _window_size(kwargs.get("window_size"))
        s_aux = kwargs.get("s_aux", None)

        if forward_metadata is not None:
            cu_seqlens = forward_metadata.cu_seqlens
            max_seqlen = forward_metadata.max_seqlen
        else:
            cu_seqlens = resolve_seqlens(cu_seqlens, bsz, seq_len, device=q.device)
            cu_seqlens = cu_seqlens.to(dtype=torch.int32).to(q.device)
            max_seqlen = resolve_precomputed_max_seqlen(
                cu_seqlens, kwargs.get("max_seqlen")
            )

        fa_kwargs = dict(
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            softmax_scale=softmax_scale,
            window_size=window_size,
        )
        if s_aux is not None:
            fa_kwargs["sinks"] = s_aux
        output = flash_attn_varlen_func(q, k, v, **fa_kwargs)

        return output


# sgl-kernel-xpu non-paged prefill head dims, per arch (flash_attentionXe20/Xe35.cpp).
_XPU_VISION_ATTN_HEAD_DIMS_XE2 = frozenset({64, 72, 80, 96, 128, 192, 256, 512})
_XPU_VISION_ATTN_HEAD_DIMS_XE3P = frozenset({64, 72, 96, 128})


@lru_cache(maxsize=1)
def _xpu_vision_attn_head_dims() -> frozenset:
    try:
        from sgl_kernel.utils import is_xe2_arch, is_xe3_arch

        if is_xe2_arch():
            return _XPU_VISION_ATTN_HEAD_DIMS_XE2
        if is_xe3_arch():
            return _XPU_VISION_ATTN_HEAD_DIMS_XE3P
    except Exception:
        pass
    # Unknown arch: only head dims every XPU backend supports.
    return _XPU_VISION_ATTN_HEAD_DIMS_XE2 & _XPU_VISION_ATTN_HEAD_DIMS_XE3P


QKV_BACKEND_IMPL = {
    "triton_attn": VisionTritonAttention,
    "sdpa": VisionSdpaAttention,
    "fa3": VisionFlash3Attention,
    "fa4": VisionFlash4Attention,
    "fa2": VisionTorchFlash2Attention,
    "flashinfer_cudnn": VisionFlashInferAttention,
    "ascend_attn": VisionAscendAttention,
    "aiter_attn": VisionAiterAttention,
    "amx_attn": VisionAMXAttention,
    "xpu_attn": VisionIntelXPUAttention,
}

# backends that read q/k/v through explicit per-dim strides, and so accept the
# strided views of the packed qkv projection output instead of dense copies;
# `auto` passes them on, and its timings include any copy a backend makes
STRIDED_QKV_BACKENDS = frozenset(
    {"fa2", "fa3", "fa4", "triton_attn", "amx_attn", "auto"}
)


def _apply_rotary_pos_emb_eager(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """`apply_rotary_pos_emb_native_eager`'s arithmetic, bit for bit, for the eager
    rotary of this layer. A local copy, because the compiled rotary that text models
    use traces the shared one."""
    cos = cos.unsqueeze(1).float()
    sin = sin.unsqueeze(1).float()
    # q's float copy is freed before k's is made, so only one is alive at a time
    return _rotate_in_float(q, cos, sin), _rotate_in_float(k, cos, sin)


def _rotate_in_float(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    x_float = x.float()
    # rotate_half's halves as one view op instead of two slices (head sizes are even)
    first, second = x_float.chunk(2, dim=-1)
    return ((x_float * cos) + (torch.cat((-second, first), dim=-1) * sin)).to(x.dtype)


def apply_rotary_pos_emb_vision(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    *,
    use_eager: bool = False,
    allow_fused: bool = True,
    eager_fn: Callable[
        [torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        Tuple[torch.Tensor, torch.Tensor],
    ] = _apply_rotary_pos_emb_eager,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """apply NeoX vision RoPE via fused Triton on CUDA, else preserve fallback path"""
    if allow_fused and _is_cuda and can_use_fused_qk_neox_rope(q, k, cos, sin):
        return apply_fused_qk_neox_rope(q, k, cos, sin)
    if cos.size(-1) * 2 == q.size(-1):
        cos = torch.cat([cos, cos], dim=-1)
        sin = torch.cat([sin, sin], dim=-1)
    if use_eager:
        return eager_fn(q, k, cos, sin)
    return apply_rotary_pos_emb(q, k, cos, sin)


def _default_backend(
    passed_backend: Optional[str], head_size: Optional[int] = None
) -> str:
    """The constructor's backend, else the platform default:

    - CUDA (Hopper SM90): "fa3"
    - CUDA (Blackwell SM100/SM103/SM120/SM121): "fa4"
    - CUDA (other): "triton_attn"
    - Ascend NPU: "ascend_attn"
    - Other platforms: device-specific optimized backend or "sdpa"
    """
    if passed_backend is not None and passed_backend != "auto":
        return passed_backend
    if is_cuda():
        major, _ = get_device_capability()
        if major == 9:
            return "fa3"
        if major in (10, 12):
            # SM120/SM121 use SGLang's architecture-owned fa4_sm120 kernels.
            return "fa4"
        return "triton_attn"
    if _is_npu:
        return "ascend_attn"
    if _is_musa:
        return "fa3" if get_device_capability() >= (3, 1) else "triton_attn"
    if _is_hip:
        if get_device_capability() >= (9, 4) and _use_aiter:
            return "aiter_attn"
        return "triton_attn"
    if _is_cpu and _is_cpu_amx_available:
        return "amx_attn"
    if _is_xpu:
        if head_size is not None and head_size not in _xpu_vision_attn_head_dims():
            return "sdpa"
        return "xpu_attn"
    return "sdpa"


def can_measure_vision_backends(
    *,
    dp_warms_all_ranks: bool = False,
    always_dp_sharded: bool = False,
    use_sink: bool = False,
    window_size: Tuple[int, int] = (-1, -1),
    same_q_kv_heads: bool = True,
) -> bool:
    """Whether `auto` may time other kernels for a vision layer, rather than
    resolve to the platform default."""
    exec_published = get_context().is_config_namespace_published("exec")
    deterministic = (
        exec_published and get_exec().deterministic.enable_deterministic_inference
    )
    rl_on_policy = (
        exec_published and get_exec().deterministic.rl_on_policy_target is not None
    )
    parallel = get_parallel()
    dp_sharded = always_dp_sharded or (
        get_context().is_config_namespace_published("mm")
        and get_mm().mm_enable_dp_encoder
    )
    return (
        is_cuda()
        # ViT CUDA graph runners prepare metadata for one named backend
        and not envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.get()
        # A warmup image may reach only one DP rank (or, for towers without
        # per-rank startup warmup, only one DP scheduler). Never start a timing
        # sweep on another rank during the first live request.
        and not (
            not dp_warms_all_ranks
            and (
                (dp_sharded and parallel.attn_tp_size > 1)
                or (always_dp_sharded and parallel.num_dp_ranks > 1)
            )
        )
        and not deterministic
        and not rl_on_policy
        and not use_sink
        and _window_size(window_size) == (-1, -1)
        and same_q_kv_heads
    )


class VisionAttentionBackend(nn.Module):
    """A caller-owned kernel passed to `VisionAttention` as `qkv_backend`.

    VisionAttention calls `forward(q, k, v, cu_seqlens=, attention_mask=,
    forward_metadata=)` with q/k/v as [tokens, head, head_size] and the caller's
    `forward_metadata` as given; server args never replace it.
    """

    # True when forward reads q/k/v through strides, like STRIDED_QKV_BACKENDS.
    accepts_strided_qkv: bool = False


class VisionAttention(nn.Module):
    r"""
        Multi-headed attention without any cache, mostly used for multimodal transformers.


    Args:
        use_qkv_parallel (bool, optional): If True, use QKV-parallel attention.
        softmax_in_single_precision (bool, default to False):
            if ``True``, the softmax will be performed in single-precision
            Otherwise, it will be performed in half-precision
        packed_input (bool, default to False): if ``True``, ``x`` is
            ``[tokens, embed_dim]``; the projections run on it as given and
            forward returns ``[tokens, embed_dim]``.

    """

    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        projection_size: int,
        use_qkv_parallel: bool,
        num_kv_heads: Optional[int] = None,
        head_dim: Optional[int] = None,
        qkv_backend: Optional[str | VisionAttentionBackend] = None,
        quant_config: Optional[QuantizationConfig] = None,
        dropout: float = 0.0,
        softmax_in_single_precision: bool = False,
        softmax_scale: Optional[float] = None,
        flatten_batch: bool = False,
        prefix: str = "",
        proj_bias: bool = True,
        num_dummy_heads: int = 0,
        qkv_bias: bool = True,
        qk_normalization: bool = False,
        qk_normalization_by_head_size: bool = False,
        layer_norm_eps: float = 1e-06,
        customized_position_embedding_applier: Callable[
            [torch.Tensor, torch.Tensor, Any, Any], Tuple[torch.Tensor, torch.Tensor]
        ] = None,
        use_data_parallel: bool = False,
        use_dp_attention_reduce: bool = False,
        allow_tp_reduce_mismatch: bool = False,
        aux_stream: Optional[torch.cuda.Stream] = None,
        workspace_buffer: Optional[torch.Tensor] = None,
        use_sink: bool = False,
        window_size: Tuple[int, int] = (-1, -1),
        eager_rotary: bool = False,
        packed_input: bool = False,
        measure_backends: bool = False,
        dp_warms_all_ranks: bool = False,
        one_image_per_call: bool = False,
        **kwargs,
    ):
        """``measure_backends`` lets a caller-owned ``qkv_backend`` be replaced,
        per shape bucket, by a faster backend as `--mm-attention-backend auto` does."""
        super().__init__()
        self._dp_warms_all_ranks = dp_warms_all_ranks
        self.eager_rotary = eager_rotary
        # read once, as the models that build ViT CUDA graphs read it at init
        self._rotary_eager = eager_rotary or envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.get()
        self.packed_input = packed_input
        self.tp_size = 1 if use_data_parallel else get_parallel().attn_tp_size
        self.tp_rank = 0 if use_data_parallel else get_parallel().attn_tp_rank
        self.dropout = dropout
        num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.head_size = head_dim if head_dim is not None else embed_dim // num_heads
        self.softmax_scale = softmax_scale
        self.hidden_size_per_attention_head = dist_utils.divide(
            projection_size, num_heads
        )
        self.num_attention_heads_per_partition = dist_utils.divide(
            num_dummy_heads + num_heads, self.tp_size
        )
        self.num_attention_kv_heads_per_partition = dist_utils.divide(
            num_dummy_heads + num_kv_heads, self.tp_size
        )

        self.q_size = self.num_attention_heads_per_partition * self.head_size
        self.kv_size = self.num_attention_kv_heads_per_partition * self.head_size

        self.qk_normalization = qk_normalization
        self.qk_normalization_by_head_size = qk_normalization_by_head_size

        # Additional dummy heads are used to enable TP for common GPU counts.
        self.dummy_dim = (num_dummy_heads + num_heads) * self.head_size

        if self.qk_normalization:
            self.q_norm, self.k_norm = self._init_qk_norm(
                self.dummy_dim, layer_norm_eps, embed_dim
            )

        elif self.qk_normalization_by_head_size:
            self.q_norm, self.k_norm = self._init_qk_norm(
                self.head_size, layer_norm_eps
            )

        self.customized_position_embedding_applier = (
            customized_position_embedding_applier
        )
        self._caller_owned_backend = isinstance(qkv_backend, VisionAttentionBackend)
        self._measures_backends = False
        backend_kwargs = dict(
            head_dim=self.head_size,
            num_heads=self.num_attention_heads_per_partition,
            num_kv_heads=self.num_attention_kv_heads_per_partition,
            dropout=dropout,
            flatten_batch=flatten_batch,
            softmax_in_single_precision=softmax_in_single_precision,
            softmax_scale=softmax_scale,
            use_data_parallel=use_data_parallel,
            workspace_buffer=workspace_buffer,
        )
        if self._caller_owned_backend:
            self.qkv_backend_name: str = type(qkv_backend).__name__
            self.qkv_backend = qkv_backend
            backend_accepts_strided_qkv = qkv_backend.accepts_strided_qkv
            if measure_backends and self._can_measure_backends(
                use_sink=use_sink, window_size=window_size
            ):
                from sglang.srt.layers.attention.vision_auto import (
                    VisionAutoAttention,
                )

                self._caller_owned_backend = False
                self._measures_backends = True
                # candidates are handed the strided views; `auto` times their copies
                backend_accepts_strided_qkv = True
                self.qkv_backend = VisionAutoAttention(
                    incumbent=self.qkv_backend_name,
                    incumbent_backend=qkv_backend,
                    one_image_per_call=one_image_per_call,
                    **backend_kwargs,
                )
        else:
            _passed_backend = qkv_backend
            qkv_backend = self._determine_attention_backend(
                _passed_backend, head_size=self.head_size
            )
            if _passed_backend is None and get_mm().mm_attention_backend is None:
                print_info_once(
                    f"Multimodal attention backend not set. Use {qkv_backend}."
                )
            if qkv_backend == "auto" or (
                measure_backends
                and _passed_backend is not None
                and (
                    not get_context().is_config_namespace_published("mm")
                    or get_mm().mm_attention_backend is None
                )
            ):
                incumbent = _default_backend(_passed_backend, self.head_size)
                qkv_backend = (
                    "auto"
                    if self._can_measure_backends(
                        use_sink=use_sink, window_size=window_size
                    )
                    else incumbent
                )
            print_info_once(f"Using {qkv_backend} as multimodal attention backend.")

            self.qkv_backend_name = qkv_backend
            self._measures_backends = qkv_backend == "auto"
            backend_accepts_strided_qkv = qkv_backend in STRIDED_QKV_BACKENDS
            if qkv_backend == "auto":
                from sglang.srt.layers.attention.vision_auto import (
                    VisionAutoAttention,
                )

                self.qkv_backend = VisionAutoAttention(
                    incumbent=incumbent,
                    one_image_per_call=one_image_per_call,
                    **backend_kwargs,
                )
            else:
                self.qkv_backend = QKV_BACKEND_IMPL[qkv_backend](**backend_kwargs)

        self.use_qkv_parallel = use_qkv_parallel
        # `qkv_proj` writes q, k and v interleaved into a single buffer, so slicing
        # it back apart yields views whose only non-unit stride is over tokens.
        # Backends in `STRIDED_QKV_BACKENDS` consume those views directly, which
        # saves copying the whole projection output once per layer. Two consumers
        # sitting between the projection and the backend need a dense layout and
        # so opt out: the internvl qk-norm, which normalizes q/k in place, and the
        # model-supplied position embedding appliers, which reshape q/k freely.
        self.pass_strided_qkv = (
            use_qkv_parallel
            and backend_accepts_strided_qkv
            and not qk_normalization
            and customized_position_embedding_applier is None
        )
        self._qkv_split_sizes = [self.q_size, self.kv_size, self.kv_size]
        # q, k and v are equal thirds of the projection, so one view separates them
        self._qkv_unbind = self.q_size == self.kv_size
        if use_qkv_parallel:
            self.qkv_proj = QKVParallelLinear(
                hidden_size=embed_dim,
                head_size=self.head_size,
                total_num_heads=num_dummy_heads + num_heads,
                total_num_kv_heads=num_dummy_heads + num_kv_heads,
                bias=qkv_bias,
                quant_config=quant_config,
                parallel_group="replicated" if use_data_parallel else "attn_tp",
                prefix=add_prefix("qkv_proj", prefix),
            )
        else:
            self.qkv_proj = ColumnParallelLinear(
                input_size=embed_dim,
                output_size=3 * self.dummy_dim,
                bias=qkv_bias,
                quant_config=quant_config,
                parallel_group="replicated" if use_data_parallel else "attn_tp",
                prefix=add_prefix("qkv_proj", prefix),
            )
        # TODO: this layer shards over attention TP but reduces over the full TP
        # group; reduce over the attention-TP group so attention DP and attention
        # CP narrower than TP can run it.
        if not allow_tp_reduce_mismatch:
            reject_attn_tp_shard_with_tp_reduce(
                type(self).__name__,
                shard_tp_size=self.tp_size,
                reduces_over_attn_tp=use_dp_attention_reduce,
                multimodal_encoder=True,
                hint=", or --mm-enable-dp-encoder where the model supports it",
            )
        self.proj = RowParallelLinear(
            input_size=self.dummy_dim,
            output_size=embed_dim,
            bias=proj_bias,
            quant_config=quant_config,
            parallel_group="replicated" if use_data_parallel else "attn_tp",
            prefix=add_prefix("proj", prefix),
            use_dp_attention_reduce=use_dp_attention_reduce,
        )

        self.workspace_buffer = workspace_buffer
        self.aux_stream = aux_stream
        self.ln_events = [torch.cuda.Event(), torch.cuda.Event()] if aux_stream else []
        # read once: forward runs per layer, and this setting is fixed for the server
        self._rl_on_policy_target = self._uses_rl_on_policy_target()

        self.window_size = window_size
        if use_sink:
            # Allocate the full (unsharded) sink tensor for weight loading;
            # only the local TP slice is used in forward.
            self.sinks = nn.Parameter(
                torch.empty(
                    self.num_attention_heads_per_partition * self.tp_size,
                    dtype=torch.bfloat16,
                ),
                requires_grad=False,
            )
        else:
            self.sinks = None

        # Layers with nothing between the QKV-parallel projection and the backend
        # but per-head qk-norm and rotary take `_forward_fast`: the same kernels,
        # without `forward`'s per-call layout handling. Backends that read back to
        # the host on every call keep main's code: sdpa (`cu_seqlens.tolist()`)
        # and FlashInfer cuDNN (its bounds check).
        self._fast_qkv_parallel = (
            use_qkv_parallel
            and not qk_normalization
            and customized_position_embedding_applier is None
            and self.sinks is None
            and not self._rl_on_policy_target
            and not isinstance(
                self.qkv_backend, (VisionSdpaAttention, VisionFlashInferAttention)
            )
        )
        assert self._fast_qkv_parallel or not (
            packed_input or eager_rotary or self._caller_owned_backend
        ), (
            "packed_input, eager_rotary and a caller-owned backend need a QKV-parallel "
            "layer without qk_normalization, a position embedding applier, sinks or "
            "an RL on-policy target, and a backend other than sdpa or FlashInfer cuDNN"
        )

    @staticmethod
    def _uses_rl_on_policy_target() -> bool:
        # Diffusion also uses this layer, without publishing SRT execution settings.
        return (
            get_context().is_config_namespace_published("exec")
            and get_exec().deterministic.rl_on_policy_target is not None
        )

    def _init_qk_norm(
        self, norm_dim: int, eps: float, var_hidden_size: Optional[int] = None
    ):
        norm_kwargs = (
            dict(
                weight_dtype=torch.float32,
                cast_x_before_out_mul=True,
            )
            if self._uses_rl_on_policy_target()
            else {}
        )
        q_norm = RMSNorm(
            norm_dim,
            eps=eps,
            var_hidden_size=var_hidden_size,
            **norm_kwargs,
        )
        k_norm = RMSNorm(
            norm_dim,
            eps=eps,
            var_hidden_size=var_hidden_size,
            **norm_kwargs,
        )
        return q_norm, k_norm

    def _can_measure_backends(
        self, *, use_sink: bool, window_size: Tuple[int, int]
    ) -> bool:
        return can_measure_vision_backends(
            dp_warms_all_ranks=self._dp_warms_all_ranks,
            use_sink=use_sink,
            window_size=window_size,
            same_q_kv_heads=(
                self.num_attention_kv_heads_per_partition
                == self.num_attention_heads_per_partition
            ),
        )

    def _determine_attention_backend(
        self, passed_backend: Optional[str], head_size: Optional[int] = None
    ) -> str:
        """Decide the multimodal attention backend string.

        Priority: server args override > constructor arg > platform default
        (see `_default_backend`).
        """
        try:
            override_backend = get_mm().mm_attention_backend
        except ValueError:
            if passed_backend is None or get_context().is_config_namespace_published(
                "mm"
            ):
                raise
            override_backend = None
        if override_backend is not None:
            backend = override_backend
        else:
            backend = _default_backend(passed_backend, head_size)
        if backend == "fa3" and get_platform().is_blackwell:
            raise ValueError("The 'fa3' backend is not supported on Blackwell GPUs")

        return backend

    def _apply_qk_norm_head_size(self, q: torch.Tensor, k: torch.Tensor):
        """apply qk norm for GLM-OCR vit attn"""
        q_by_head = q.reshape(-1, self.head_size)
        q_by_head = self.q_norm(q_by_head)
        k_by_head = k.reshape(-1, self.head_size)
        k_by_head = self.k_norm(k_by_head)
        q = q_by_head.view(q.shape)
        k = k_by_head.view(k.shape)
        return q, k

    def _apply_qk_norm(self, q: torch.Tensor, k: torch.Tensor):
        """apply qk norm for internvl vit attn"""

        def q_l2norm():
            q_ = q.flatten(1, 2)
            if self.tp_size > 1:
                q_ = tensor_model_parallel_all_gather(q_.contiguous())
            q_ = self.q_norm(q_)
            if self.tp_size > 1:
                splitter = partial(
                    split_tensor_along_last_dim, num_partitions=self.tp_size
                )
                q_ = splitter(q_)[self.tp_rank]
            q_ = q_.unflatten(-1, (-1, self.head_size))
            return q_

        def k_l2norm():
            k_ = k.flatten(1, 2)
            if self.tp_size > 1:
                k_ = tensor_model_parallel_all_gather(k_.contiguous())
            k_ = self.k_norm(k_)
            if self.tp_size > 1:
                splitter = partial(
                    split_tensor_along_last_dim, num_partitions=self.tp_size
                )
                k_ = splitter(k_)[self.tp_rank]
            k_ = k_.unflatten(-1, (-1, self.head_size))
            return k_

        with with_multi_stream(True):
            q, k = maybe_execute_in_parallel(
                q_l2norm,
                k_l2norm,
                self.ln_events,
                self.aux_stream,
            )
        return q, k

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        rotary_pos_emb_cos: Optional[torch.Tensor] = None,
        rotary_pos_emb_sin: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        forward_metadata: Optional[VisionAttentionMetadata] = None,
        full_attn: bool = True,
        **kwargs,
    ) -> torch.Tensor:
        r"""
        Args:
            x: [b, s, embed_dim]
            cu_seqlens: [b]
        Returns:
             [s, b, head * head_size]
        """
        if self._fast_qkv_parallel:
            return self._forward_fast(
                x,
                cu_seqlens,
                position_embeddings,
                rotary_pos_emb_cos,
                rotary_pos_emb_sin,
                attention_mask,
                forward_metadata,
                kwargs,
            )
        if x.dim() == 2:
            x = x.unsqueeze(0)
        assert x.dim() == 3, x.shape
        if (
            get_exec().deterministic.rl_on_policy_target is not None
            and position_embeddings is not None
        ):
            assert isinstance(position_embeddings, tuple), (
                "expected position_embeddings to be a tuple of two tensors,\n"
                f"but got {type(position_embeddings)}, change if needed"
            )
            position_embeddings = tuple(p.to(x.dtype) for p in position_embeddings)
        x_shape = x.shape
        bsz, s, _ = x_shape
        head = self.num_attention_heads_per_partition
        kv_head = self.num_attention_kv_heads_per_partition

        attn_output_ws = kwargs["output_ws"] if "output_ws" in kwargs else None
        max_seqlen = kwargs["max_seqlen"] if "max_seqlen" in kwargs else None
        sequence_lengths = (
            kwargs["sequence_lengths"] if "sequence_lengths" in kwargs else None
        )
        if self.use_qkv_parallel:
            # [b, s, embed_dim] --> [b, s, embed_dim]
            qkv, _ = self.qkv_proj(x)
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

            # [b, s, embed_dim] --> [b * s, head, head_size]
            q = q.reshape(bsz * s, head, -1)
            k = k.reshape(bsz * s, kv_head, -1)
            v = v.reshape(bsz * s, kv_head, -1)
        else:
            # [b, s, embed_dim] --> [s, b, embed_dim]
            x = rearrange(x, "b s ... -> s b ...")
            # [s, b, embed_dim] --> [s, b, head * 3 * head_size]
            qkv, _ = self.qkv_proj(x)

            # [s, b, head, head_dim_sum]
            new_x_shape = qkv.size()[:-1] + (
                head,
                self.q_size + 2 * self.kv_size,
            )
            qkv = qkv.view(*new_x_shape)

            # [s, b, head, 3 * head_size] --> 3 [s, b, head, head_size]
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)

            # [s, b, head, head_size] --> [b, s, head, head_size]
            q, k, v = [rearrange(x, "s b ... -> b s ...") for x in (q, k, v)]

        if not self.pass_strided_qkv:
            q = q.contiguous()
            k = k.contiguous()
            v = v.contiguous()
        if self.qk_normalization_by_head_size:
            q, k = self._apply_qk_norm_head_size(q, k)

        cos = None
        sin = None

        if position_embeddings is not None:
            if self.customized_position_embedding_applier is not None:
                q, k = self.customized_position_embedding_applier(
                    q, k, position_embeddings, x_shape
                )
            else:
                cos, sin = position_embeddings
        elif rotary_pos_emb_cos is not None and rotary_pos_emb_sin is not None:
            cos = rotary_pos_emb_cos
            sin = rotary_pos_emb_sin

        if cos is not None and sin is not None:
            original_q_shape = q.shape
            original_k_shape = k.shape

            # [total_tokens, head, head_size] for q / [total_tokens, kv_head, head_size] for k
            q = q.view(-1, head, self.head_size)
            k = k.view(-1, kv_head, self.head_size)

            # fused Triton handles CUDA graph capture without Inductor CPU->CUDA
            # copies; non-CUDA/unsupported inputs keep the eager or compiled fallback
            q, k = apply_rotary_pos_emb_vision(
                q,
                k,
                cos,
                sin,
                use_eager=self.eager_rotary or envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.get(),
                allow_fused=not self._rl_on_policy_target and not self.eager_rotary,
                eager_fn=apply_rotary_pos_emb_native_eager,
            )
            q = q.view(original_q_shape)
            k = k.view(original_k_shape)

        if q.dim() == 4:
            # [b, s, head, head_size] --> [b * s, head, head_size]
            q = rearrange(q, "b s ... -> (b s) ...")
        if k.dim() == 4:
            # [b, s, head, head_size] --> [b * s, head, head_size]
            k = rearrange(k, "b s ... -> (b s) ...")
        if v.dim() == 4:
            # [b, s, head, head_size] --> [b * s, head, head_size]
            v = rearrange(v, "b s ... -> (b s) ...")

        assert q.dim() == 3, q.dim()
        assert k.dim() == 3, k.dim()
        assert v.dim() == 3, v.dim()

        # internvl
        if self.qk_normalization and not self.qk_normalization_by_head_size:
            # The norm spans every head, so under TP it needs _apply_qk_norm's all-gather.
            if self.tp_size == 1 and can_use_jit_qk_norm(self.head_size, q.dtype):
                # q: [tokens, head, head_size]  ->  [tokens, embed_dim]
                head_dim_for_norm = head * self.head_size

                q, k = apply_qk_norm(
                    q=q,
                    k=k,
                    q_norm=self.q_norm,
                    k_norm=self.k_norm,
                    head_dim=head_dim_for_norm,
                    alt_stream=self.aux_stream,
                )

            else:
                q, k = self._apply_qk_norm(q, k)

        if full_attn or self.sinks is None:
            effective_window_size = (-1, -1)
            s_aux = None
        else:
            effective_window_size = self.window_size
            q_head_start = self.tp_rank * self.num_attention_heads_per_partition
            q_head_end = (self.tp_rank + 1) * self.num_attention_heads_per_partition
            s_aux = self.sinks[q_head_start:q_head_end]

        output = self.qkv_backend.forward(
            q=q,
            k=k,
            v=v,
            bsz=bsz,
            seq_len=s,
            cu_seqlens=cu_seqlens,
            attention_mask=attention_mask,
            forward_metadata=forward_metadata,
            sequence_lengths=sequence_lengths,
            max_seqlen=max_seqlen,
            output_ws=attn_output_ws,
            softmax_scale=self.softmax_scale,
            window_size=effective_window_size,
            s_aux=s_aux,
        )

        assert output.dim() == 3, output.shape

        if self.use_qkv_parallel:
            # [b * s, h, head_size] --> [b, s, h * head_size]
            output = output.reshape(bsz, s, -1)

            # [b, s, h * head_size] --> [b, s, h * head_size]
            output, _ = self.proj(output)
        else:
            # [b * s, h, head_size] --> [s, b, h * head_size]
            context_layer = rearrange(
                output, "(b s) h d -> s b (h d)", b=bsz, s=s
            ).contiguous()

            # [s, b, h * head_size] --> [s, b, h * head_size]
            output, _ = self.proj(context_layer)

            # [s, b, h * head_size] --> [b, s, h * head_size]
            output = output.view(bsz, s, -1)

        return output

    def _forward_fast(
        self,
        x: torch.Tensor,
        cu_seqlens: Optional[torch.Tensor],
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]],
        rotary_pos_emb_cos: Optional[torch.Tensor],
        rotary_pos_emb_sin: Optional[torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        forward_metadata: Optional[VisionAttentionMetadata],
        kwargs: dict,
    ) -> torch.Tensor:
        """`forward` for the layers `_fast_qkv_parallel` selects: the kernels
        `forward` launches for them, without its per-call layout handling."""
        if self.packed_input:
            bsz, s = 1, x.shape[0]
        else:
            if x.dim() == 2:
                x = x.unsqueeze(0)
            bsz, s, _ = x.shape
        tokens = bsz * s
        head = self.num_attention_heads_per_partition
        qkv, _ = self.qkv_proj(x)
        if self._qkv_unbind:
            # the views split_with_sizes + reshape would give, from one view op
            q, k, v = qkv.view(tokens, 3, head, self.head_size).unbind(1)
        else:
            kv_head = self.num_attention_kv_heads_per_partition
            q, k, v = qkv.split_with_sizes(self._qkv_split_sizes, dim=-1)
            q = q.reshape(tokens, head, -1)
            k = k.reshape(tokens, kv_head, -1)
            v = v.reshape(tokens, kv_head, -1)
        if not self.pass_strided_qkv:
            q = q.contiguous()
            k = k.contiguous()
            v = v.contiguous()
        if self.qk_normalization_by_head_size:
            q, k = self._apply_qk_norm_head_size(q, k)

        if position_embeddings is not None:
            cos, sin = position_embeddings
        else:
            cos, sin = rotary_pos_emb_cos, rotary_pos_emb_sin
        if cos is not None and sin is not None:
            q, k = apply_rotary_pos_emb_vision(
                q,
                k,
                cos,
                sin,
                use_eager=self._rotary_eager,
                allow_fused=not self.eager_rotary,
            )

        if self._caller_owned_backend:
            output = self.qkv_backend.forward(
                q,
                k,
                v,
                cu_seqlens=cu_seqlens,
                attention_mask=attention_mask,
                forward_metadata=forward_metadata,
            )
        else:
            backend = self.qkv_backend
            if self._measures_backends:
                if cu_seqlens is None and forward_metadata is not None:
                    cu_seqlens = forward_metadata.cu_seqlens
                # skips a wrapper call per layer, which host-bound calls would feel
                backend = (
                    backend.decided_for(forward_metadata, cu_seqlens, attention_mask)
                    or backend
                )
            output = backend.forward(
                q=q,
                k=k,
                v=v,
                bsz=bsz,
                seq_len=s,
                cu_seqlens=cu_seqlens,
                attention_mask=attention_mask,
                forward_metadata=forward_metadata,
                sequence_lengths=kwargs.get("sequence_lengths"),
                max_seqlen=kwargs.get("max_seqlen"),
                output_ws=kwargs.get("output_ws"),
                softmax_scale=self.softmax_scale,
                window_size=(-1, -1),
                s_aux=None,
            )
        if self.packed_input:
            output, _ = self.proj(output.reshape(s, -1))
        else:
            output, _ = self.proj(output.reshape(bsz, s, -1))
        return output


class VisionEncoderMLP(nn.Module):
    def __init__(
        self,
        in_features: int,
        hidden_features: int = None,
        act_layer: Type[nn.Module] = QuickGELU,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ):
        super().__init__()
        self.fc1 = ColumnParallelLinear(
            in_features,
            hidden_features,
            quant_config=quant_config,
            prefix=add_prefix("fc1", prefix),
        )
        self.act = act_layer()
        self.fc2 = RowParallelLinear(
            hidden_features,
            in_features,
            quant_config=quant_config,
            prefix=add_prefix("fc2", prefix),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_parallel, _ = self.fc1(x)
        x_parallel = self.act(x_parallel)
        x, _ = self.fc2(x_parallel)
        return x


class VisionEncoderBlockBase(nn.Module):
    """Pre-norm vision block with a model-specific rotary attention forward."""

    mlp_cls = VisionEncoderMLP

    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float,
        act_layer: Type[nn.Module] = QuickGELU,
        norm_layer: Type[nn.Module] = None,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if norm_layer is None:
            norm_layer = partial(nn.LayerNorm, eps=1e-6)
        self.norm1 = norm_layer(dim)
        self.norm2 = norm_layer(dim)
        mlp_hidden_dim = int(dim * mlp_ratio)

        self.attn = VisionAttention(
            embed_dim=dim,
            num_heads=num_heads,
            projection_size=dim,
            use_qkv_parallel=True,
            flatten_batch=True,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )
        self.mlp = self.mlp_cls(
            dim,
            mlp_hidden_dim,
            act_layer=act_layer,
            quant_config=quant_config,
            prefix=add_prefix("mlp", prefix),
        )
