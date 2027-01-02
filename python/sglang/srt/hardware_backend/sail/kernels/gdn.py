"""Adapt PLA FlashQLA packed prefill to SGLang's indexed state pool."""

from functools import cached_property
from numbers import Integral

import torch
import triton
import triton.language as tl

from sglang.srt.layers.attention.linear.kernels.state_pool_io import gather_pool_states


@triton.jit
def _scatter_state_pool_rows(
    dst,
    src,
    indices,
    index_stride,
    dst_slot_stride,
    dst_head_stride,
    dst_v_stride,
    dst_k_stride,
    slots,
    ROW_SIZE: tl.constexpr,
    V: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row = tl.program_id(0)
    slot = tl.load(indices + row * index_stride).to(tl.int64)
    # Current state pools reserve slot zero as the padding sink.
    if slot <= 0:
        return
    if slot >= slots:
        return
    offset = (tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)).to(tl.int64)
    head = offset // (V * K)
    v = (offset // K) % V
    k = offset % K
    value = tl.load(src + row * ROW_SIZE + offset, offset < ROW_SIZE, other=0.0)
    target = (
        slot * dst_slot_stride
        + head * dst_head_stride
        + v * dst_v_stride
        + k * dst_k_stride
    )
    tl.store(dst + target, value, offset < ROW_SIZE)


def scatter_state_pool_rows_(
    dst: torch.Tensor, src: torch.Tensor, indices: torch.Tensor
):
    """Write each dense scratch row to its positive pool index on device.

    Live destination indices belong to the caller's pool and are unique. Zero
    and negative padding rows are skipped; no compaction or host read occurs.
    The pool's logical [slot,H,V,K] entries may have arbitrary positive strides.
    """
    if dst.ndim != 4 or src.ndim != 4 or dst.shape[1:] != src.shape[1:]:
        raise ValueError("state rows must have matching [H,V,K] dimensions")
    if indices.ndim != 1 or indices.numel() != src.shape[0]:
        raise ValueError("one destination index is required for every source row")
    if indices.dtype not in (torch.int32, torch.int64):
        raise ValueError("state indices must be int32 or int64")
    if not dst.is_cuda or dst.device != src.device or dst.device != indices.device:
        raise ValueError("state rows and indices must share a CUDA/SAIL device")
    if dst.dtype != src.dtype or not src.is_contiguous():
        raise ValueError("scratch rows must be contiguous and match pool dtype")
    rows = src.shape[0]
    size = src.shape[1] * src.shape[2] * src.shape[3]
    if rows == 0 or size == 0:
        return
    _scatter_state_pool_rows[(rows, triton.cdiv(size, 1024))](
        dst,
        src,
        indices,
        indices.stride(0),
        *dst.stride(),
        dst.shape[0],
        ROW_SIZE=size,
        V=src.shape[2],
        K=src.shape[3],
        BLOCK=1024,
        num_warps=4,
    )


def scatter_pool_states(states, indices, live, updates):
    if states.device.type == "cpu":
        # CPU contract/reference path; no device synchronization is involved.
        valid = live.reshape(-1)
        states[indices[valid]] = updates[valid].to(states.dtype)
    else:
        scatter_state_pool_rows_(states, updates, indices)


def pla_gdn_prefill_supported(
    packed_qkv, a, b, A_log, dt_bias, ssm_states, num_qk_heads, num_v_heads
):
    """Admit the packed Q|K|V and raw-gating ABI without materializing inputs."""
    if (
        packed_qkv.ndim != 2
        or packed_qkv.shape[0] == 0
        or num_qk_heads <= 0
        or num_v_heads <= 0
        or packed_qkv.shape[1] != (2 * num_qk_heads + num_v_heads) * 128
        or packed_qkv.dtype not in (torch.float16, torch.bfloat16)
        or packed_qkv.stride(1) != 1
        or packed_qkv.stride(0) < packed_qkv.shape[1]
        or a is None
        or b is None
        or A_log is None
        or dt_bias is None
        or any(
            t.ndim != 2
            or tuple(t.shape) != (packed_qkv.shape[0], num_v_heads)
            or t.dtype != packed_qkv.dtype
            or t.stride(1) != 1
            or t.stride(0) < num_v_heads
            for t in (a, b)
        )
        or any(
            t.ndim != 1
            or t.numel() != num_v_heads
            or t.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            or not t.is_contiguous()
            for t in (A_log, dt_bias)
        )
        or ssm_states.ndim != 4
        or tuple(ssm_states.shape[1:]) != (num_v_heads, 128, 128)
        or ssm_states.dtype not in (torch.float32, torch.bfloat16)
        or any(
            t.device != packed_qkv.device for t in (a, b, A_log, dt_bias, ssm_states)
        )
    ):
        return False

    from pla.prefill.flashqla.ops import SUPPORTED_HEAD_CONFIGS

    return (num_v_heads, num_qk_heads) in SUPPORTED_HEAD_CONFIGS


def pla_host_offsets(seq_lens_cpu, query_start_loc, num_tokens):
    """Reject stale/padded batch metadata without reading device offsets."""
    if isinstance(seq_lens_cpu, torch.Tensor) and seq_lens_cpu.device.type == "cpu":
        seq_lens_cpu = seq_lens_cpu.tolist()
    if not isinstance(seq_lens_cpu, (list, tuple)) or not seq_lens_cpu:
        return None
    if len(seq_lens_cpu) + 1 != query_start_loc.numel():
        return None
    offsets = [0]
    for length in seq_lens_cpu:
        if not isinstance(length, Integral) or isinstance(length, bool) or length < 0:
            return None
        offsets.append(offsets[-1] + int(length))
    return tuple(offsets) if offsets[-1] == num_tokens else None


class PLAGDNPrefillMetadata:
    """Prepare host offsets and device indices lazily for one forward."""

    def __init__(self, seq_lens_cpu, query_start_loc, num_tokens):
        self.seq_lens_cpu = seq_lens_cpu
        self.query_start_loc = query_start_loc
        self.num_tokens = num_tokens

    @cached_property
    def offsets(self):
        return pla_host_offsets(
            self.seq_lens_cpu, self.query_start_loc, self.num_tokens
        )

    @cached_property
    def cu_seqlens(self):
        return self.query_start_loc.to(dtype=torch.int32).contiguous()

    @cached_property
    def state_indices(self):
        return torch.arange(
            self.query_start_loc.numel() - 1,
            dtype=torch.int32,
            device=self.query_start_loc.device,
        )


def pla_gdn_prefill(
    packed_qkv,
    a,
    b,
    A_log,
    dt_bias,
    num_qk_heads,
    num_v_heads,
    ssm_states,
    cache_indices,
    metadata: PLAGDNPrefillMetadata,
):
    # This entry consumes post-convolution Q|K|V and UNACTIVATED a/b. PLA
    # applies -exp(A_log)*softplus(a+dt_bias), sigmoid(b), and Q/K L2 norm.
    # Do not feed activated g/beta here or normalize Q/K in the caller.
    from pla.prefill.flashqla import gdn_prefill_packed_qkv_fwd

    # Current pools reserve slot zero as the padding sink. Give each request
    # independent contiguous [slot,H,V,K] scratch, including padded requests,
    # and never commit padding to the original (possibly strided) pool.
    pool_rows, live_rows, state = gather_pool_states(ssm_states, cache_indices)
    state = state.contiguous()
    _, _, output, _, _ = gdn_prefill_packed_qkv_fwd(
        packed_qkv=packed_qkv,
        raw_gate_a=a,
        raw_beta_b=b,
        # Widening FP16/BF16 parameters is exact and does not change weights.
        # The packed ABI requires both parameter vectors in FP32.
        A_log=A_log.float(),
        dt_bias=dt_bias.float(),
        num_qk_heads=num_qk_heads,
        num_v_heads=num_v_heads,
        initial_state=state,
        initial_state_indices=metadata.state_indices,
        cu_seqlens=metadata.cu_seqlens,
        raw_cu_seqlens=metadata.offsets,
        output_final_state=False,
        final_state_dtype=ssm_states.dtype,
    )
    scatter_pool_states(ssm_states, pool_rows, live_rows, state)
    return output, None, None
