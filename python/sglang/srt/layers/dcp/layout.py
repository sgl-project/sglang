# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Decode context parallel (DCP) layout: per-rank lengths, the owner-rule
local-index filter, and the LSE base of each MLA backend's partials."""

from typing import Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec, get_parallel

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _remap_dcp_fp32_kernel(
        in_ptr,
        out_ptr,
        n_elements,
        dcp_size: tl.constexpr,
        dcp_rank: tl.constexpr,
        interleave_size: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        val = tl.load(in_ptr + offs, mask=mask, other=-1)
        blk = val // interleave_size
        rem_off = val - blk * interleave_size
        owner = blk - (blk // dcp_size) * dcp_size
        valid = (val >= 0) & (owner == dcp_rank)
        local_idx = (blk // dcp_size) * interleave_size + rem_off
        out_i32 = tl.where(valid, local_idx, -1)
        tl.store(out_ptr + offs, out_i32.to(tl.float32), mask=mask)

except Exception:
    _remap_dcp_fp32_kernel = None


def _fast_triton_remap_dcp_sparse_indices(
    topk_indices: torch.Tensor,
    dcp_size: int,
    dcp_rank: int,
    interleave_size: int,
) -> torch.Tensor:
    flat = topk_indices.contiguous()
    n = flat.numel()
    if n == 0:
        return flat.clone()
    out_fp32 = torch.empty(flat.shape, dtype=torch.float32, device=flat.device)
    block = 2048
    grid = ((n + block - 1) // block,)
    _remap_dcp_fp32_kernel[grid](
        flat,
        out_fp32,
        n,
        dcp_size=dcp_size,
        dcp_rank=dcp_rank,
        interleave_size=interleave_size,
        BLOCK=block,
    )
    return torch.sort(out_fp32, dim=-1, descending=True).values.to(topk_indices.dtype)


# NOTE(yhyang201): under DCP, Kimi-K3.1 shards the DSA index-K cache by token like
# the MLA KV instead of replicating it; the indexer merges per-rank top-k exactly.
_dsa_shards_index_k = False


def set_dsa_shards_index_k() -> None:
    """Mark index-K as token-sharded; must run before pools and backends are built."""
    global _dsa_shards_index_k
    _dsa_shards_index_k = True


def dsa_shards_index_k() -> bool:
    return _dsa_shards_index_k and get_parallel().attn_dcp_size > 1


def is_mla_dcp_lse_base_on_e(attention_backend: Optional[str]) -> bool:
    if attention_backend == "dsa":
        # trtllm-gen partials carry a base-2 LSE.
        return dsa_shards_index_k() and get_exec().kernel.dsa_decode_backend != "trtllm"
    return attention_backend in {"flashmla", "cutedsl_mla", "aiter", "fa3"}


def dcp_projects_before_merge(
    *, w_vc_replicated: bool, o_proj_unquantized: bool, kv_b_lora_active: bool
) -> bool:
    """Whether the owned MLA DCP route V-projects every group head before its
    a2a, so the wire carries v_head_dim per head instead of kv_lora_rank."""
    return (
        get_parallel().dcp_comm_backend == "a2a"
        and w_vc_replicated
        and o_proj_unquantized
        and not kv_b_lora_active
    )


def dsa_index_k_page_tokens(page_size: int) -> int:
    if dsa_shards_index_k():
        return page_size * get_parallel().attn_dcp_size
    return page_size


def get_dcp_lens(
    lens: torch.Tensor,
    dcp_size: int,
    dcp_rank: int,
    start: torch.Tensor | None = None,
    interleave_size: int = 1,
) -> torch.Tensor:
    """Return the KV length owned by one DCP rank.

    Consecutive runs of ``interleave_size`` positions rotate across ranks.  The
    default value preserves the token-interleaved layout used by the generic
    CUDA/ROCm DCP paths; NPU DSA passes its physical KV page size.
    """
    if dcp_size == 1:
        return lens
    if interleave_size < 1:
        raise ValueError(f"interleave_size must be positive, got {interleave_size}")

    cycle_size = dcp_size * interleave_size

    def _count_before(end: torch.Tensor) -> torch.Tensor:
        full_cycles = end // cycle_size
        remainder = end % cycle_size
        rank_remainder = torch.clamp(
            remainder - dcp_rank * interleave_size,
            min=0,
            max=interleave_size,
        )
        return full_cycles * interleave_size + rank_remainder

    if start is None:
        return _count_before(lens)
    return _count_before(start + lens) - _count_before(start)


def localize_dcp_indices(
    indices: torch.Tensor,
    dcp_size: int,
    dcp_rank: int,
    interleave_size: int = 1,
) -> torch.Tensor:
    """Map global DCP indices to one rank, using ``-1`` for non-local rows."""
    if dcp_size == 1:
        return indices
    if interleave_size < 1:
        raise ValueError(f"interleave_size must be positive, got {interleave_size}")

    interleave_block = torch.div(indices, interleave_size, rounding_mode="floor")
    is_local = (indices >= 0) & (interleave_block % dcp_size == dcp_rank)
    local_indices = dcp_local_row(indices, dcp_size, interleave_size)
    return torch.where(is_local, local_indices, torch.full_like(indices, -1))


def dcp_local_row(
    indices: torch.Tensor, dcp_size: int, interleave_size: int = 1
) -> torch.Tensor:
    """The row each index occupies in its owner's pool, whichever rank that is."""
    interleave_block = torch.div(indices, interleave_size, rounding_mode="floor")
    local_block = torch.div(interleave_block, dcp_size, rounding_mode="floor")
    return local_block * interleave_size + indices % interleave_size


def maybe_dcp_kernel_indices(
    indices: torch.Tensor, dcp_size: int, dcp_rank: int
) -> torch.Tensor:
    """Widened logical slots -> this rank's physical rows.

    Owner rule: slot % dcp_size == dcp_rank, row = slot // dcp_size. The run
    starts page-aligned, so a strided view selects the owned slots without a mask.
    """
    if dcp_size == 1:
        return indices
    return indices[dcp_rank::dcp_size] // dcp_size


def filter_dcp_local_kv_indices(kv_indices: torch.Tensor):
    """Keep this rank's share of a read-index tensor, still WIDENED.

    Selection only; the caller collapses via translate_dcp_read_ids.
    """
    parallel = get_parallel()
    if parallel.dcp_enabled:
        kv_indices = kv_indices[kv_indices % parallel.dcp_size == parallel.dcp_rank]
    return kv_indices


def filter_dcp_local_chunk_kv_indices(
    kv_indices: torch.Tensor,
    chunk_starts_cpu: torch.Tensor,
    chunk_seq_lens_cpu: torch.Tensor,
    interleave_size: int = 1,
) -> torch.Tensor:
    parallel = get_parallel()
    if not parallel.dcp_enabled:
        return kv_indices

    dcp_size = parallel.dcp_size
    if interleave_size != 1:
        offsets = _dcp_local_chunk_offsets(
            chunk_starts_cpu.tolist(),
            chunk_seq_lens_cpu.tolist(),
            dcp_size,
            parallel.dcp_rank,
            interleave_size,
        )
        return kv_indices[offsets.to(kv_indices.device)]
    parts = []
    offset = 0
    for start, length in zip(chunk_starts_cpu.tolist(), chunk_seq_lens_cpu.tolist()):
        first = (parallel.dcp_rank - start) % dcp_size
        parts.append(kv_indices[offset + first : offset + length : dcp_size])
        offset += length
    return torch.cat(parts)


def _dcp_local_chunk_offsets(
    chunk_starts, chunk_seq_lens, dcp_size: int, dcp_rank: int, interleave_size: int
) -> torch.Tensor:
    """Host offsets into the concatenated chunks of the positions this rank owns.

    Per chunk, in position order. Walks owned runs, not positions, so a 1M-token
    prefix costs ~1M / dcp_size host ints and no device sync.
    """
    cycle = dcp_size * interleave_size
    run = torch.arange(interleave_size, dtype=torch.int64)
    parts = [torch.empty(0, dtype=torch.int64)]
    offset = 0
    for start, length in zip(chunk_starts, chunk_seq_lens):
        end = start + length
        # Start of this rank's run at or before `start` (may be negative).
        first = start - (start - dcp_rank * interleave_size) % cycle
        run_starts = torch.arange(first, end, cycle, dtype=torch.int64)
        positions = (run_starts[:, None] + run).reshape(-1)
        positions = positions[(positions >= start) & (positions < end)]
        parts.append(positions - start + offset)
        offset += length
    return torch.cat(parts)


def remap_dcp_sparse_indices(
    topk_indices: torch.Tensor,
    dcp_size: int,
    dcp_rank: int,
    interleave_size: int = 1,
) -> torch.Tensor:
    """Map global sparse token indices to one rank's compact DCP KV layout.

    Keep indices owned by this rank, convert them to local KV positions, and
    stably move them before ``-1`` padding while preserving their score order.
    """
    if dcp_size == 1:
        return topk_indices
    if interleave_size < 1:
        raise ValueError(f"interleave_size must be positive, got {interleave_size}")

    if (
        envs.SGLANG_NPU_FAST_DCP_REMAP.get()
        and _remap_dcp_fp32_kernel is not None
        and topk_indices.device.type == "npu"
        and topk_indices.dtype == torch.int32
    ):
        return _fast_triton_remap_dcp_sparse_indices(
            topk_indices, dcp_size, dcp_rank, interleave_size
        )

    # Float32 is faster than integer division/remainder on Ascend for this hot
    # path.  Keep the math equivalent to localize_dcp_indices above.
    topk_indices_fp32 = topk_indices.to(torch.float32)
    interleave_blocks = torch.floor(topk_indices_fp32 / interleave_size)
    local_owner_mask = (topk_indices_fp32 >= 0) & (
        torch.remainder(interleave_blocks, dcp_size) == dcp_rank
    )
    local_offsets = torch.remainder(topk_indices_fp32, interleave_size)
    local_indices = (
        torch.floor(interleave_blocks / dcp_size) * interleave_size + local_offsets
    )
    remapped_indices = torch.where(
        local_owner_mask,
        local_indices,
        torch.full_like(topk_indices_fp32, -1.0),
    ).to(topk_indices.dtype)

    # Move valid entries before padding without changing their top-k order.
    topk_count = topk_indices.shape[-1]
    original_order = torch.arange(
        topk_count, dtype=torch.float32, device=topk_indices.device
    ).expand_as(topk_indices_fp32)
    pack_keys = original_order + (~local_owner_mask).to(torch.float32) * topk_count
    pack_order = torch.argsort(pack_keys, dim=-1).to(torch.int64)
    return torch.gather(remapped_indices, dim=-1, index=pack_order)


def get_dcp_chain_spec_lens(
    total_kv_lens: torch.Tensor,
    tokens_per_req: int,
    dcp_size: int,
    dcp_rank: int,
    interleave_size: int = 1,
) -> torch.Tensor:
    """Return request-major local KV frontiers for a speculative chain."""
    if tokens_per_req < 1:
        raise ValueError(f"tokens_per_req must be >= 1, got {tokens_per_req}")
    total_kv_lens = total_kv_lens.int()
    steps = torch.arange(
        1, tokens_per_req + 1, dtype=total_kv_lens.dtype, device=total_kv_lens.device
    )
    global_query_lens = total_kv_lens.unsqueeze(1) - tokens_per_req + steps
    global_query_lens = torch.where(
        total_kv_lens.unsqueeze(1) >= tokens_per_req,
        global_query_lens,
        torch.zeros_like(global_query_lens),
    )
    return get_dcp_lens(
        global_query_lens.reshape(-1),
        dcp_size,
        dcp_rank,
        interleave_size=interleave_size,
    ).int()


def update_local_kv_lens_for_dcp(kv_len_arr):
    """In-place per-rank KV length: the start=0 case of get_dcp_lens.

    floor((len - rank - 1) / N) + 1  ==  len // N + (rank < len % N)  for len >= 0
    (bit-identical; see test/registered/cp/test_dcp_layout_unit.py). Kept as an
    in-place mutation because callers (plan_dcp_decode_metadata, the FlashInfer-MLA
    cuda-graph replay path) rely on it.
    """
    parallel = get_parallel()
    if not parallel.dcp_enabled:
        return
    kv_len_arr.copy_(get_dcp_lens(kv_len_arr, parallel.dcp_size, parallel.dcp_rank))
