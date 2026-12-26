# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/4868b542c9dfd166662eecc4bb8be3a36a3feaa2/vllm/model_executor/layers/mamba/ops/gdn_chunk_cutedsl/__init__.py

from functools import cache

import cutlass
import torch
import triton
from cuda.bindings.driver import CUstream
from cutlass import Int32, cute
from quack.compile_utils import make_fake_tensor

from sglang.kernels.arch import current_arch

from ._cache import get_gdn_blackwell_jit_cache
from .kernel_h import Sm100ChunkHKernel, h_cutedsl
from .kernel_kkt_inv_uw import Sm100ChunkUWKernel, kkt_inv_uw_cutedsl
from .kernel_o import Sm100ChunkOKernel, o_cutedsl


class PrepMetaKernel:
    def __init__(self, BT: int) -> None:
        self.BT = BT
        self.num_warps = 8

    @cute.jit
    def __call__(
        self,
        cu_seqlens: cute.Tensor,
        chunk_indices: cute.Tensor,
        chunk_offsets: cute.Tensor,
        stream: CUstream,
    ):
        block = (self.num_warps * 32, 1, 1)
        self.kernel(
            cu_seqlens,
            chunk_indices,
            chunk_offsets,
        ).launch(grid=(1, 1, 1), block=block, stream=stream)

    @cute.kernel
    def kernel(
        self,
        cu_seqlens: cute.Tensor,
        chunk_indices: cute.Tensor,
        chunk_offsets: cute.Tensor,
    ):
        tid, _, _ = cute.arch.thread_idx()
        warp_id = cute.arch.make_warp_uniform(tid // 32)
        lane_id = tid % 32

        num_seqs = cu_seqlens.shape[0] - 1
        num_warps = self.num_warps
        tb_size = num_warps * 32

        if tid == 0:
            chunk_offsets[0] = 0

        coarsen = cute.ceil_div(num_seqs, tb_size)
        seq_start = tid * coarsen
        num_iters = cutlass.min(seq_start + coarsen, num_seqs) - seq_start

        # First pass: compute this thread's total chunk count.
        thread_sum = Int32(0)
        for i in range(num_iters):
            seq_id = seq_start + i
            seqlen = cu_seqlens[seq_id + 1] - cu_seqlens[seq_id]
            thread_sum += cute.ceil_div(seqlen, self.BT)

        # warp parallel scan
        cu_num_chunks = thread_sum
        for i in cutlass.range_constexpr(5):
            offset = cutlass.const_expr(1 << i)
            lower = cute.arch.shuffle_sync_up(
                cu_num_chunks, offset=offset, mask_and_clamp=0
            )
            if lane_id >= offset:
                cu_num_chunks += lower

        # cross-warp cumsum (CTA-wide)
        smem = cutlass.utils.SmemAllocator()
        warp_num_chunks = smem.allocate_array(Int32, num_warps)
        if lane_id == 31:
            warp_num_chunks[warp_id] = cu_num_chunks
        cute.arch.sync_threads()

        for i in cutlass.range_constexpr(1, num_warps):
            if warp_id >= i:
                cu_num_chunks += warp_num_chunks[i - 1]

        chunk_start = cu_num_chunks - thread_sum

        # Second pass: recompute per-sequence chunk counts and write results.
        for i in range(num_iters):
            seq_id = seq_start + i
            seqlen = cu_seqlens[seq_id + 1] - cu_seqlens[seq_id]
            num_chunks = cute.ceil_div(seqlen, self.BT)
            chunk_end = chunk_start + num_chunks
            chunk_offsets[seq_id + 1] = chunk_end

            for chunk_id in range(num_chunks):
                chunk_indices[chunk_start + chunk_id, 0] = seq_id
                chunk_indices[chunk_start + chunk_id, 1] = chunk_id

            chunk_start = chunk_end

    @cache
    @staticmethod
    def compile(BT: int):
        jit_cache = get_gdn_blackwell_jit_cache("prep_meta")
        key = (BT,)
        if key not in jit_cache:
            cu_entries = cute.sym_int()
            upper_bound_chunks = cute.sym_int()

            cu_seqlens = make_fake_tensor(Int32, (cu_entries,), divisibility=1)
            chunk_indices = make_fake_tensor(
                Int32, (upper_bound_chunks, 2), divisibility=2
            )
            chunk_offsets = make_fake_tensor(Int32, (cu_entries,), divisibility=1)

            kernel = PrepMetaKernel(BT)
            stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            jit_cache[key] = cute.compile(
                kernel,
                cu_seqlens,
                chunk_indices,
                chunk_offsets,
                stream,
                options="--enable-tvm-ffi",
            )
        return jit_cache[key]


def _upper_bound_chunks(num_seqs: int, total_tokens: int, chunk_size: int) -> int:
    return (num_seqs - 1) + triton.cdiv(total_tokens - (num_seqs - 1), chunk_size)


def prepare_metadata_cutedsl(
    cu_seqlens: torch.Tensor,
    total_tokens: int,
    chunk_size: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_seqs = cu_seqlens.numel() - 1
    upper_bound_chunks = _upper_bound_chunks(num_seqs, total_tokens, chunk_size)
    chunk_offsets = cu_seqlens.new_empty(num_seqs + 1, dtype=torch.int32)
    chunk_indices = cu_seqlens.new_empty((upper_bound_chunks, 2), dtype=torch.int32)

    PrepMetaKernel.compile(chunk_size)(cu_seqlens, chunk_indices, chunk_offsets)
    return chunk_indices, chunk_offsets


def chunk_gated_delta_rule_cutedsl(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_indices: torch.Tensor,
    chunk_offsets: torch.Tensor,
    core_attn_out: torch.Tensor | None = None,
    initial_state_indices: torch.Tensor | None = None,
    return_intermediate_states: bool = False,
) -> (
    tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, torch.Tensor]
):
    """Run the GDN chunk CuteDSL prefill kernels.

    Args:
        q: Query tensor with shape ``[1, T, H, K]``.
        k: Key tensor with shape ``[1, T, H, K]``.
        v: Value tensor with shape ``[1, T, Hv, V]``.
        g: Log-space decay tensor with shape ``[1, T, Hv]``.
        beta: Delta-rule beta tensor with shape ``[1, T, Hv]``.
        initial_state: Recurrent state with shape ``[N, Hv, V, K]``, or the
            state POOL ``[num_slots, Hv, V, K]`` when ``initial_state_indices``
            is given.
        cu_seqlens: Cumulative sequence lengths with shape ``[N + 1]``.
        chunk_indices: Chunk index metadata with shape ``[NT, 2]``.
        chunk_offsets: Cumulative chunk offsets with shape ``[N + 1]``.
        core_attn_out: Optional output buffer with shape ``[T, Hv, V]``.
        initial_state_indices: Optional ``[N]`` int32 pool slots. When given,
            the h kernel reads AND writes the pool rows in place (fused state
            gather/scatter — no ``[N, Hv, V, K]`` intermediates) and the
            returned ``final_state`` is the pool tensor itself.
        return_intermediate_states: When True, also return the per-chunk
            entering states ``h`` with shape ``[1, NT, Hv, V, K]`` (indexed by
            ``chunk_offsets[seq] + chunk``) for Mamba radix-cache tracking.

    Returns:
        ``(output, final_state)`` by default, or
        ``(output, final_state, h)`` when ``return_intermediate_states`` is
        True. ``output`` has shape ``[1, T, Hv, V]``, ``final_state`` has shape
        ``[N, Hv, V, K]`` (or the pool tensor in pool mode), and ``h`` has shape
        ``[1, NT, Hv, V, K]``. When ``core_attn_out`` is provided, ``output`` is
        an unsqueezed view of that buffer.
    """
    q_3d = q.squeeze(0)
    k_3d = k.squeeze(0)
    v_3d = v.squeeze(0)
    g_2d = g.squeeze(0)
    beta_2d = beta.squeeze(0)

    _, _, head_k_dim = k_3d.shape
    _, num_v_heads, head_v_dim = v_3d.shape
    chunk_size = 64
    upper_bound_chunks = chunk_indices.shape[0]
    pad_t = upper_bound_chunks * chunk_size
    total_chunks_ptr = chunk_offsets[-1:]

    g_cu = torch.empty_like(g_2d, dtype=torch.float32)
    u = q_3d.new_empty(pad_t, num_v_heads, head_v_dim)
    w = q_3d.new_empty(pad_t, num_v_heads, head_k_dim)

    num_sms = current_arch().num_sms
    kkt_inv_uw_cutedsl(
        k_3d,
        v_3d,
        u,
        w,
        g_2d,
        beta_2d,
        g_cu,
        cu_seqlens,
        chunk_indices,
        total_chunks_ptr,
        num_sms=num_sms,
    )

    h = k_3d.new_empty(
        upper_bound_chunks,
        num_v_heads,
        head_v_dim,
        head_k_dim,
    )
    v_new = q_3d.new_empty(pad_t, num_v_heads, head_v_dim)
    if initial_state_indices is None:
        # Dense mode: preserve the return-fresh-final_state contract.
        final_state = torch.empty_like(initial_state)
        state_indices = torch.arange(
            cu_seqlens.numel() - 1, device=q_3d.device, dtype=torch.int32
        )
    else:
        # Pool mode: read and write the pool rows in place.
        final_state = initial_state
        state_indices = initial_state_indices
    h_cutedsl(
        k_3d,
        u,
        w,
        v_new,
        g_cu,
        h,
        initial_state,
        final_state,
        cu_seqlens,
        chunk_offsets,
        state_indices,
    )

    output = core_attn_out if core_attn_out is not None else torch.empty_like(v_3d)
    scale = head_k_dim**-0.5
    o_cutedsl(
        q_3d,
        k_3d,
        v_new.view(upper_bound_chunks, chunk_size, num_v_heads, head_v_dim),
        h,
        g_cu,
        output,
        cu_seqlens,
        chunk_indices,
        total_chunks_ptr,
        scale,
        num_sms=num_sms,
    )
    if return_intermediate_states:
        return output.unsqueeze(0), final_state, h.unsqueeze(0)
    return output.unsqueeze(0), final_state


def prewarm_cutedsl_gdn(
    *,
    num_qk_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    state_dtype: torch.dtype,
    chunk_size: int = 64,
) -> int:
    """Compile or load from persistent CuTe AOT cache all Blackwell GDN kernels."""
    h_dtype = {
        torch.bfloat16: cutlass.BFloat16,
        torch.float32: cutlass.Float32,
    }[state_dtype]
    PrepMetaKernel.compile(chunk_size)
    Sm100ChunkUWKernel.compile(num_qk_heads, num_v_heads, head_k_dim, head_v_dim)
    Sm100ChunkHKernel.compile(
        num_qk_heads, num_v_heads, head_k_dim, head_v_dim, h_dtype, chunk_size
    )
    Sm100ChunkOKernel.compile(
        num_qk_heads, num_v_heads, head_k_dim, head_v_dim, chunk_size
    )
    return 4


__all__ = [
    "chunk_gated_delta_rule_cutedsl",
    "prepare_metadata_cutedsl",
    "prewarm_cutedsl_gdn",
]
