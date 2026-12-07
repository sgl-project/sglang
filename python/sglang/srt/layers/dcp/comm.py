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

"""Group accessors, LSE-merge and all-gather collectives for decode CP (DCP).

The two LSE-merge variants kept separate (bodies are backend-forced, see
PR #25090 vs #14194):
  - cp_lse_ag_out_rs_mha: torch / natural-log logsumexp / all-reduce + head slice
  - cp_lse_ag_out_rs_mla: Triton (log2/exp2) correction / reduce-scatter
"""

import logging
import os
from typing import Optional

import torch

from sglang.kernels.ops.attention.dcp_kernels import (
    CPTritonContext,
    DcpDirectAllToAll,
    _lse_pack_dim,
    correct_attn_out,
    dcp_lse_combine_triton,
    dcp_pack_a2a_send,
)
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.runtime_context import get_parallel, get_platform
from sglang.srt.utils import is_hip
from sglang.srt.utils.common import is_fi_a2a_supported

logger = logging.getLogger(__name__)

_is_hip = is_hip()


def _ag_lse(cp_attn_lse: torch.Tensor, cp_group: GroupCoordinator) -> torch.Tensor:
    """All-gather each rank's LSE into a ``[world_size, *lse.shape]`` stack.

    Shared prologue of both ``cp_lse_ag_out_rs_{mha,mla}``. Callers do their own
    pre-processing (``contiguous()`` for MHA, fp32 cast for MLA) before calling.
    """
    return cp_group.all_gather(cp_attn_lse, dim=0).view(
        (cp_group.world_size,) + cp_attn_lse.shape
    )


def cp_lse_ag_out_rs_mha(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    cp_group: GroupCoordinator,
    return_lse: bool = False,
):
    if cp_group.world_size == 1:
        return (cp_attn_out, cp_attn_lse) if return_lse else cp_attn_out

    cp_attn_lse = cp_attn_lse.contiguous()
    lses = _ag_lse(cp_attn_lse, cp_group)
    global_lse = torch.logsumexp(lses, dim=0)
    scale = torch.exp(cp_attn_lse - global_lse).unsqueeze(-1)
    scale = torch.nan_to_num(scale, nan=0.0, posinf=0.0, neginf=0.0)

    out = cp_attn_out.nan_to_num_(nan=0.0, posinf=0.0, neginf=0.0)
    out.mul_(scale)
    out = cp_group.all_reduce(out)

    cp_num_heads = global_lse.shape[1] // cp_group.world_size
    cp_rank = cp_group.rank_in_group
    head_start = cp_num_heads * cp_rank
    head_end = cp_num_heads * (cp_rank + 1)
    out = out[:, head_start:head_end, :].contiguous()
    if return_lse:
        return out, global_lse[:, head_start:head_end].contiguous()
    return out


def cp_lse_ag_out_rs_mla(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    cp_group: GroupCoordinator,
    ctx: Optional[CPTritonContext] = None,
    is_lse_base_on_e: bool = False,
):
    """Merge DCP partial attention outputs with the LSE's actual log base.

    cp_attn_out: [ B, H, D ]
    cp_attn_lse: [ B, H ]

    FlashInfer MLA returns base-2 LSE, while FlashMLA returns natural-log LSE.
    The correction kernel must use the matching exp/log pair or it computes
    incorrect cross-rank softmax weights.
    """
    if cp_group.world_size == 1:
        return cp_attn_out

    if ctx is None:
        ctx = CPTritonContext()

    with use_symmetric_memory(cp_group):
        # cp_attn_out is [B,H,D], we want to transpose it to [H,B,D] for the kernel, and then transpose back after correction.
        new_output = cp_attn_out.new_empty(
            cp_attn_out.transpose(0, 1).shape, dtype=torch.float32
        )
        cp_attn_lse = cp_attn_lse.to(torch.float32)
    lses = _ag_lse(cp_attn_lse, cp_group)
    out, _ = correct_attn_out(
        cp_attn_out,
        lses,
        cp_group.rank_in_group,
        ctx,
        new_output,
        is_lse_base_on_e=is_lse_base_on_e,
    )
    out = cp_group.reduce_scatter_along_dim(out, dim=0)
    return out.to(cp_attn_out.dtype)


def cp_lse_ag_out_rs_mla_npu(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    cp_group: GroupCoordinator,
) -> torch.Tensor:
    """Merge NPU DCP partial outputs and return the local head slice."""
    if cp_group.world_size == 1:
        return cp_attn_out

    import torch_npu

    batch_size, total_heads, head_dim = cp_attn_out.shape
    world_size = cp_group.world_size
    local_heads = total_heads // world_size
    packed = torch.cat([cp_attn_out.float(), cp_attn_lse.float().unsqueeze(-1)], dim=-1)
    packed = packed.permute(1, 2, 0).contiguous()
    gathered = torch.empty_like(packed)
    cp_group.all_to_all_single(gathered, packed)
    # all_to_all_single splits the leading head dimension. After the exchange,
    # the heads are grouped by source rank inside every token. Move that source
    # rank in front before flattening tokens and local heads for the update op.
    gathered = gathered.permute(2, 0, 1).contiguous()
    gathered = (
        gathered.view(batch_size, world_size, local_heads, head_dim + 1)
        .permute(1, 0, 2, 3)
        .contiguous()
        .view(world_size, batch_size * local_heads, head_dim + 1)
    )
    out_flat, lse_flat = torch.split(gathered, [head_dim, 1], dim=-1)
    merged, _ = torch_npu.npu_attention_update(
        lse_flat.squeeze(-1).unbind(0), out_flat.unbind(0), 0
    )
    return merged.view(batch_size, local_heads, head_dim).to(cp_attn_out.dtype)


class DirectDCPKVGatherWorkspace:
    def __init__(self, group: GroupCoordinator, max_gathered_tokens: int, token_dim: int):
        import torch.distributed._symmetric_memory as symm_mem

        torch.ops.load_library(os.environ["SGLANG_DCP_DIRECT_KV_GATHER_LIB"])
        self.group = group
        self.world_size = group.world_size
        self.rank = group.rank_in_group
        self.max_gathered_tokens = max_gathered_tokens
        self.epoch = torch.zeros(1, dtype=torch.int64, device=group.device)
        self._allocations = []
        self.received_kv, self.kv_multicast_ptr = self._allocate(
            (2, max_gathered_tokens, token_dim), torch.float8_e4m3fn, symm_mem
        )
        self.received_signal, self.signal_multicast_ptr = self._allocate(
            (2, self.world_size), torch.int32, symm_mem
        )
        self.completion = self.received_signal.new_zeros(2)
        if not self.kv_multicast_ptr or not self.signal_multicast_ptr:
            raise RuntimeError("Direct DCP KV gather requires NVLS multicast")
        torch.cuda.synchronize(group.device)

    def _allocate(self, shape, dtype, symm_mem):
        storage = symm_mem.empty(shape, dtype=dtype, device=self.group.device)
        storage.zero_()
        torch.cuda.synchronize(self.group.device)
        handle = symm_mem.rendezvous(storage, self.group.device_group.group_name)
        handle.barrier()
        views = [
            handle.get_buffer(peer, list(shape), dtype, 0)
            for peer in range(self.world_size)
        ]
        self._allocations.append((storage, handle, views))
        return storage, handle.multicast_ptr

    def gather(self, gathered_kv: torch.Tensor, local_kv: torch.Tensor) -> None:
        torch.ops._C.direct_dcp_kv_gather(
            local_kv,
            self.received_kv,
            self.received_signal,
            self.completion,
            self.epoch,
            gathered_kv,
            self.world_size,
            self.rank,
            self.max_gathered_tokens,
            self.kv_multicast_ptr,
            self.signal_multicast_ptr,
        )


_DIRECT_KV_GATHER = None


def init_direct_dcp_kv_gather(max_gathered_tokens: int, token_dim: int) -> None:
    global _DIRECT_KV_GATHER
    if os.environ.get("SGLANG_DCP_DIRECT_KV_GATHER") != "1":
        return
    assert _DIRECT_KV_GATHER is None
    _DIRECT_KV_GATHER = DirectDCPKVGatherWorkspace(
        get_parallel().dcp_group, max_gathered_tokens, token_dim
    )


class DirectDCPQGatherWorkspace:
    def __init__(self, group: GroupCoordinator, max_num_tokens: int, heads_per_rank: int, head_dim: int):
        import torch.distributed._symmetric_memory as symm_mem

        torch.ops.load_library(os.environ["SGLANG_DCP_DIRECT_Q_GATHER_LIB"])
        self.group = group
        self.world_size = group.world_size
        self.rank = group.rank_in_group
        self.max_num_tokens = max_num_tokens
        self.heads_per_rank = heads_per_rank
        self.gathered_num_heads = self.world_size * heads_per_rank
        self.head_dim = head_dim
        self.epoch = torch.zeros(1, dtype=torch.int64, device=group.device)
        self._allocations = []
        self.final_query, self.query_multicast_ptr = self._allocate(
            (max_num_tokens, self.gathered_num_heads, head_dim),
            torch.float8_e4m3fn,
            symm_mem,
        )
        self.received_signal, self.signal_multicast_ptr = self._allocate(
            (2, self.world_size), torch.int32, symm_mem
        )
        self.completion = self.received_signal.new_zeros(1)
        if not self.query_multicast_ptr or not self.signal_multicast_ptr:
            raise RuntimeError("Direct DCP Q gather requires NVLS multicast")
        torch.cuda.synchronize(group.device)

    def _allocate(self, shape, dtype, symm_mem):
        storage = symm_mem.empty(shape, dtype=dtype, device=self.group.device)
        storage.zero_()
        torch.cuda.synchronize(self.group.device)
        handle = symm_mem.rendezvous(storage, self.group.device_group.group_name)
        handle.barrier()
        views = [
            handle.get_buffer(peer, list(shape), dtype, 0)
            for peer in range(self.world_size)
        ]
        self._allocations.append((storage, handle, views))
        return storage, handle.multicast_ptr

    def gather(self, local_query: torch.Tensor) -> torch.Tensor:
        num_tokens = local_query.shape[0]
        if local_query.shape[1] == self.gathered_num_heads:
            return local_query.contiguous()
        if local_query.shape[1] != self.heads_per_rank:
            raise ValueError(
                f"Direct DCP Q gather expected {self.heads_per_rank} local heads, "
                f"got shape {tuple(local_query.shape)}"
            )
        output = torch.as_strided(
            self.final_query,
            size=(num_tokens, self.gathered_num_heads, self.head_dim),
            stride=(self.gathered_num_heads * self.head_dim, self.head_dim, 1),
        )
        torch.ops._C.direct_dcp_q_gather(
            local_query.contiguous(),
            output,
            self.received_signal,
            self.completion,
            self.epoch,
            self.world_size,
            self.rank,
            self.max_num_tokens,
            self.gathered_num_heads,
            self.query_multicast_ptr,
            self.signal_multicast_ptr,
        )
        return output


_DIRECT_Q_GATHER = None


def init_direct_dcp_q_gather(max_num_tokens: int, heads_per_rank: int, head_dim: int) -> None:
    global _DIRECT_Q_GATHER
    if os.environ.get("SGLANG_DCP_DIRECT_Q_GATHER") != "1":
        return
    assert _DIRECT_Q_GATHER is None
    _DIRECT_Q_GATHER = DirectDCPQGatherWorkspace(
        get_parallel().dcp_group, max_num_tokens, heads_per_rank, head_dim
    )


def direct_dcp_q_gather(local_query: torch.Tensor) -> torch.Tensor:
    if _DIRECT_Q_GATHER is None or local_query.shape[0] > _DIRECT_Q_GATHER.max_num_tokens:
        return get_parallel().dcp_group.all_gather(local_query, dim=1)
    return _DIRECT_Q_GATHER.gather(local_query)


def _all_gather_dcp_kv_cache(kv_a: torch.Tensor):
    parallel = get_parallel()
    dcp_world_size = parallel.dcp_size
    # not use symmetric_memory unless torch mem_pool updated, see https://github.com/pytorch/pytorch/issues/178138
    gathered_kv_a = kv_a.new_empty(
        (kv_a.shape[0] * dcp_world_size, *kv_a.shape[1:]),
    )
    if (
        _DIRECT_KV_GATHER is not None
        and kv_a.dtype == torch.uint8
        and gathered_kv_a.shape[0] <= _DIRECT_KV_GATHER.max_gathered_tokens
        and kv_a.shape[-1] % 16 == 0
    ):
        _DIRECT_KV_GATHER.gather(
            gathered_kv_a.view(torch.float8_e4m3fn),
            kv_a.contiguous().view(torch.float8_e4m3fn),
        )
        return (
            gathered_kv_a.reshape((dcp_world_size,) + kv_a.shape)
            .transpose(0, 1)
            .reshape(-1, *kv_a.shape[1:])
        )
    # pynccl has no fp8 dtype; all-gather is a byte copy, so transport an fp8 KV
    # cache as raw bytes via a uint8 view (works with --kv-cache-dtype fp8_*).
    if kv_a.dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
        parallel.dcp_group.all_gather_into_tensor(
            gathered_kv_a.view(torch.uint8), kv_a.contiguous().view(torch.uint8)
        )
    else:
        parallel.dcp_group.all_gather_into_tensor(gathered_kv_a, kv_a)
    # Reorder large byte-packed rows with word loads after the collective,
    # keeping every rank's wire dtype/count unchanged.
    reorder_dtype = None
    if (
        get_platform().is_sm100
        and kv_a.dtype == torch.uint8
        and gathered_kv_a.numel() >= 64 * 1024 * 1024
        and kv_a.shape[-1] % 4 == 0
    ):
        reorder_dtype = torch.int64 if kv_a.shape[-1] % 8 == 0 else torch.int32
    row_shape = kv_a.shape
    if reorder_dtype is not None:
        # The destination is freshly allocated, contiguous and aligned, even
        # when a rank's input rows are empty or have an unusual storage offset.
        # Reinterpret only after the collective so all ranks keep its original
        # dtype/count, including heterogeneous devices that take the byte path.
        gathered_kv_a = gathered_kv_a.view(reorder_dtype)
        row_shape = (kv_a.shape[0], *gathered_kv_a.shape[1:])
    gathered_kv_a = (
        gathered_kv_a.reshape((dcp_world_size,) + row_shape)
        .transpose(0, 1)
        .reshape(-1, *row_shape[1:])
    )
    return (
        gathered_kv_a.view(kv_a.dtype) if reorder_dtype is not None else gathered_kv_a
    )


def all_gather_kv_cache_for_mha_chunk_extend(
    kv_a: torch.Tensor,
    k_pe: torch.Tensor,
    prefix_kv_lens_cpu: torch.Tensor,
    prefix_starts_cpu: torch.Tensor = None,
):
    if get_parallel().dcp_enabled:
        kv_a = kv_a.unsqueeze(1)
        gathered_kv = all_gather_kv_cache_for_dcp(
            kv_a,
            k_pe,
            prefix_kv_lens_cpu,
            prefix_starts_cpu,
        )
        kv_a, k_pe = gathered_kv.split([kv_a.shape[-1], k_pe.shape[-1]], dim=-1)
        kv_a = kv_a.squeeze(1)
    return kv_a.contiguous(), k_pe.contiguous()


def all_gather_kv_cache_for_mha_extend(
    token_to_kv_pool,
    attn_mqa,
    dcp_local_prefix_kv_indices,
    seq_lens,
    extend_prefix_lens,
    extend_prefix_lens_cpu: list[int],
    extend_seq_lens,
    kv_a: torch.Tensor,
    k_pe: torch.Tensor,
):
    prefix_kv_a, prefix_k_pe = token_to_kv_pool.get_mla_kv_buffer(
        attn_mqa, dcp_local_prefix_kv_indices, dst_dtype=kv_a.dtype
    )
    extend_prefix_lens_cpu = torch.tensor(extend_prefix_lens_cpu)
    gathered_kv_cache = all_gather_kv_cache_for_dcp(
        prefix_kv_a,
        prefix_k_pe,
        extend_prefix_lens_cpu,
    )
    prefix_kv_a, prefix_k_pe = gathered_kv_cache.split(
        [kv_a.shape[-1], k_pe.shape[-1]], dim=-1
    )
    prefix_kv_a = prefix_kv_a.squeeze(1)
    # torch.cat can't promote fp8 (gathered prefix) + bf16 (current extend), so
    # align dtypes first (dequant the fp8 prefix; exact for the scale=1.0 default).
    if prefix_kv_a.dtype != kv_a.dtype:
        prefix_kv_a = prefix_kv_a.to(kv_a.dtype)
    if prefix_k_pe.dtype != k_pe.dtype:
        prefix_k_pe = prefix_k_pe.to(k_pe.dtype)
    # re-organize kv with query orders
    prefix_lens_cu = torch.zeros(
        len(seq_lens) + 1,
        dtype=torch.int32,
        device=kv_a.device,
    )
    extend_lens_cu = torch.zeros_like(prefix_lens_cu)
    prefix_lens_cu[1:] = torch.cumsum(extend_prefix_lens, dim=0)
    extend_lens_cu[1:] = torch.cumsum(extend_seq_lens, dim=0)
    kv_a_tuple = ()
    k_pe_tuple = ()
    for i in range(len(seq_lens)):
        kv_a_tuple += (
            prefix_kv_a[prefix_lens_cu[i] : prefix_lens_cu[i + 1]],
            kv_a[extend_lens_cu[i] : extend_lens_cu[i + 1]],
        )
        k_pe_tuple += (
            prefix_k_pe[prefix_lens_cu[i] : prefix_lens_cu[i + 1]],
            k_pe[extend_lens_cu[i] : extend_lens_cu[i + 1]],
        )
    kv_a = torch.cat(kv_a_tuple, dim=0)
    k_pe = torch.cat(k_pe_tuple, dim=0)
    return kv_a.contiguous(), k_pe.contiguous()


def all_gather_q_for_mla_decode(
    q_nope_out: torch.Tensor,
    q_pe: torch.Tensor,
):
    group = get_parallel().dcp_group
    with use_symmetric_memory(group):
        # transpose q_pe and q_nope_out from [B, H, L] to [H, B, L]
        combined = torch.cat([q_pe.transpose(0, 1), q_nope_out.transpose(0, 1)], dim=-1)
    gathered = group.all_gather(combined, dim=0)
    d_pe = q_pe.size(-1)
    d_nope = q_nope_out.size(-1)
    q_pe, q_nope_out = gathered.split([d_pe, d_nope], dim=-1)
    q_pe = q_pe.transpose(0, 1)
    q_nope_out = q_nope_out.transpose(0, 1)
    return q_nope_out, q_pe


def all_gather_kv_cache_for_mla_extend(
    token_to_kv_pool,
    attn_mqa,
    extend_prefix_lens_cpu: list[int],
    dcp_local_prefix_kv_indices,
    dcp_extend_prefix_lens_sum,
    dcp_kv_buffer,
    kv_lora_rank,
    k_nope,
    k_pe,
):
    # On hip, skip the all-gather when there is no cached prefix to avoid crash
    if not _is_hip or dcp_extend_prefix_lens_sum > 0:
        cache_k_nope, cache_k_rope = token_to_kv_pool.get_mla_kv_buffer(
            attn_mqa,
            dcp_local_prefix_kv_indices,
        )
        extend_prefix_lens_cpu = torch.tensor(extend_prefix_lens_cpu)
        # all gather kv cache into forward_batch.attn_dcp_metadata.dcp_kv_buffer
        gathered_kv = all_gather_kv_cache_for_dcp(
            cache_k_nope,
            cache_k_rope,
            extend_prefix_lens_cpu,
            prefix_starts_cpu=torch.zeros_like(extend_prefix_lens_cpu),
        )
        dcp_kv_buffer[:dcp_extend_prefix_lens_sum] = gathered_kv

    # Attention TP may append dummy tokens to align an extend batch to its
    # group width. The DCP buffer tracks only real sequence tokens.
    extend_num_tokens = dcp_kv_buffer.shape[0] - dcp_extend_prefix_lens_sum
    dcp_kv_buffer[
        dcp_extend_prefix_lens_sum:,
        ...,
        :kv_lora_rank,
    ] = k_nope[:extend_num_tokens]
    dcp_kv_buffer[
        dcp_extend_prefix_lens_sum:,
        ...,
        kv_lora_rank:,
    ] = k_pe[:extend_num_tokens]


# all gather kv cache and re-org to query orders
def all_gather_kv_cache_for_dcp(
    prefix_kv_a: torch.Tensor,
    prefix_k_pe: torch.Tensor,
    prefix_kv_lens_cpu: torch.Tensor,
    prefix_starts_cpu: torch.Tensor = None,
):
    """
    prefix_kv_a and prefix_k_pe should have same shape, expect for last dim
    """
    parallel = get_parallel()
    if not parallel.dcp_enabled:
        return torch.cat([prefix_kv_a, prefix_k_pe], dim=-1)
    # 1. compute max kv_lens for each seq
    dcp_world_size = parallel.dcp_size
    dcp_rank = parallel.dcp_rank

    if prefix_starts_cpu is None:
        prefix_starts_cpu = torch.zeros_like(prefix_kv_lens_cpu)

    left_pads = prefix_starts_cpu % dcp_world_size > dcp_rank
    left_pads = left_pads.to(torch.int32)
    right_pads = (
        prefix_starts_cpu + prefix_kv_lens_cpu - 1
    ) % dcp_world_size < dcp_rank
    right_pads = right_pads.to(torch.int32)
    padded_lens = (
        prefix_kv_lens_cpu + (prefix_starts_cpu % dcp_world_size) + dcp_world_size - 1
    ) // dcp_world_size

    local_kv_lens = padded_lens - left_pads - right_pads
    local_kv_lens_cu = torch.zeros(
        len(prefix_kv_lens_cpu) + 1,
        dtype=torch.int32,
    )
    local_kv_lens_cu[1:] = torch.cumsum(local_kv_lens, dim=0)

    padded_kv_cache_arr = []
    prefix_kv_cache = torch.cat([prefix_kv_a, prefix_k_pe], dim=-1)
    for req_idx in range(len(prefix_kv_lens_cpu)):
        padded_tensor = prefix_kv_cache.new_empty(
            (padded_lens[req_idx].item(),) + prefix_kv_cache.size()[1:]
        )
        padded_tensor[
            left_pads[req_idx] : left_pads[req_idx] + local_kv_lens[req_idx]
        ] = prefix_kv_cache[local_kv_lens_cu[req_idx] : local_kv_lens_cu[req_idx + 1]]
        padded_kv_cache_arr.append(padded_tensor)

    padded_kv_cache = torch.cat(padded_kv_cache_arr, dim=0)

    gatherd_kv_cache = _all_gather_dcp_kv_cache(padded_kv_cache)

    # 2. re-org kv cache to query orders
    padded_lens_cu = torch.zeros(
        len(prefix_kv_lens_cpu) + 1,
        dtype=torch.int32,
    )
    padded_lens_cu[1:] = torch.cumsum(padded_lens, dim=0)
    kv_cache_tuple = ()
    for req_idx in range(len(prefix_kv_lens_cpu)):
        kv_cache_tuple += (
            gatherd_kv_cache[
                padded_lens_cu[req_idx] * dcp_world_size
                + (prefix_starts_cpu[req_idx] % dcp_world_size) :
            ][: prefix_kv_lens_cpu[req_idx]],
        )
    gatherd_kv_cache = torch.cat(kv_cache_tuple, dim=0)

    return gatherd_kv_cache


# ---------------------------------------------------------------------------
# A2A communication backend for DCP decode (alternative to AG+RS above): exchange
# per-head partial outputs + LSEs across DCP ranks, then combine locally with the
# Triton LSE kernel. fi_a2a delegates the exchange to FlashInfer MNNVL (#2951).
# ---------------------------------------------------------------------------

# Per-process singleton: MNNVL workspace + this rank's cp position. Populated
# once, pre-CUDA-graph-capture, by init_fi_a2a_workspace().
_FI_A2A_STATE: Optional[dict] = None


def init_fi_a2a_workspace(cp_group: "GroupCoordinator") -> None:
    # Call once per process BEFORE CUDA-graph capture: the FlashInfer init syncs
    # the stream and barriers cross-rank, neither of which is capturable.
    global _FI_A2A_STATE
    if _FI_A2A_STATE is not None:
        return
    if cp_group.world_size == 1:
        return

    import torch.distributed as dist

    try:
        from flashinfer.comm.dcp_alltoall import (
            decode_cp_a2a_allocate_mnnvl_workspace,
            decode_cp_a2a_init_workspace,
        )
        from flashinfer.comm.mapping import Mapping
        from flashinfer.comm.mnnvl import MnnvlConfig
    except ImportError as e:
        raise ImportError(
            "--dcp-comm-backend fi_a2a requires FlashInfer with the DCP "
            "all-to-all kernel (flashinfer #2951); could not import "
            "flashinfer.comm.dcp_alltoall."
        ) from e

    # Reuse the MoE adapter: its Split() returns a CommBackend (what FlashInfer's
    # Mapping expects); the flashinfer_comm_fusion copy has drifted to return a
    # raw ProcessGroup, so don't swap without re-checking the Split() contract.
    from sglang.srt.layers.moe.token_dispatcher.flashinfer_utils import (
        TorchDistributedCommBackend,
    )

    cp_size = cp_group.world_size
    cp_rank = cp_group.rank_in_group
    parallel = get_parallel()

    if not is_fi_a2a_supported(
        dcp_size=cp_size,
        tp_size=parallel.tp_size,
        pp_size=parallel.pp_size,
        nnodes=parallel.nnodes,
    ):
        raise RuntimeError(
            "--dcp-comm-backend fi_a2a needs a Blackwell system whose DCP group "
            "shares one MNNVL domain: either MNNVL fabric memory (GB200/GB300) "
            f"or a DCP group inside one node (got dcp_size={cp_size}, "
            f"tp_size={parallel.tp_size}, pp_size={parallel.pp_size}, "
            f"nnodes={parallel.nnodes}). Use --dcp-comm-backend a2a or ag_rs "
            "otherwise."
        )

    mapping = Mapping(
        world_size=cp_size,
        rank=cp_rank,
        gpus_per_node=torch.cuda.device_count(),
        cp_size=cp_size,
        tp_size=1,
        pp_size=1,
    )
    workspace = decode_cp_a2a_allocate_mnnvl_workspace(
        mapping,
        mnnvl_config=MnnvlConfig(
            comm_backend=TorchDistributedCommBackend(cp_group.device_group)
        ),
    )
    decode_cp_a2a_init_workspace(workspace, cp_rank, cp_size)
    # REQUIRED barrier before the first alltoall: every rank must finish init,
    # else a rank writes a peer's FIFO before it is ready -> deadlock.
    dist.barrier(group=cp_group.device_group)
    _FI_A2A_STATE = {
        "workspace": workspace,
        "cp_rank": cp_rank,
        "direct": DcpDirectAllToAll(cp_group),
    }


_PUSH_COMBINE_COMM = None


def init_dcp_push_combine(cp_group: "GroupCoordinator", num_heads: int) -> None:
    """Allocate the push plane of the one-kernel DCP reduce (see
    dcp_push_combine_reduce). Call once per process before CUDA-graph capture."""
    global _PUSH_COMBINE_COMM
    from sglang.srt.environ import envs

    if _PUSH_COMBINE_COMM is not None or cp_group.world_size == 1:
        return
    if not envs.SGLANG_DCP_PUSH_COMBINE.get() or num_heads % cp_group.world_size:
        return
    from sglang.kernels.ops.attention import dcp_push_combine as pc
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )

    slot_bytes = (
        envs.SGLANG_DCP_PUSH_COMBINE_MAX_ROWS.get()
        * (num_heads // cp_group.world_size)
        * pc.SLOT_BYTES_PER_ROW
    )
    comm = CustomAllReduceV2(
        cp_group.cpu_group,
        torch.device("cuda", torch.cuda.current_device()),
        max_pull_size=0,
        max_push_size=slot_bytes,
    )
    if comm.disabled:
        logger.warning(
            "DCP push-combine: CustomAllReduceV2 unavailable, keeping the a2a reduce"
        )
        return
    pc.register_comm(comm.obj)
    _PUSH_COMBINE_COMM = comm


def dcp_push_combine_fits(rows: int) -> bool:
    """Whether the push plane is set up and takes ``rows`` (batch x this rank's
    heads) of 128-wide partials."""
    from sglang.kernels.ops.attention import dcp_push_combine as pc

    return (
        _PUSH_COMBINE_COMM is not None
        and rows * pc.SLOT_BYTES_PER_ROW <= _PUSH_COMBINE_COMM.max_push_size
    )


def dcp_push_combine_reduce(
    v: torch.Tensor,
    lse: torch.Tensor,
    cp_group: "GroupCoordinator",
    is_lse_base_on_e: bool = True,
) -> Optional[torch.Tensor]:
    """The DCP reduce of 128-wide head partials ``v`` [B, H, 128] as one push +
    combine kernel; returns this rank's heads [B, H / N * 128], or None when the
    push plane is not set up or too small for ``B`` rows."""
    from sglang.kernels.ops.attention import dcp_push_combine as pc

    n = cp_group.world_size
    if v.shape[-1] != pc.HEAD_DIM or not dcp_push_combine_fits(
        v.shape[0] * (v.shape[1] // n)
    ):
        return None
    return pc.dcp_push_combine(n, v, lse, is_lse_base_on_e=is_lse_base_on_e)


def dcp_a2a_lse_reduce(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    cp_group: "GroupCoordinator",
    is_lse_base_on_e: bool = True,
    cuda_graph_buffers: Optional[dict] = None,
    comm_backend: str = "a2a",
) -> torch.Tensor:
    """A2A DCP reduce: all-to-all exchange of head partials, then local Triton
    combine. Output + fp32 LSE are packed into ONE all_to_all (LSE reinterpreted
    as output-dtype columns along D) -> 1 NCCL call/layer instead of 2.
    is_lse_base_on_e: True=base-e (FlashAttention), False=base-2 (FlashInfer-MLA).
    """
    if cp_group.world_size == 1:
        return cp_attn_out

    if comm_backend == "fi_a2a":
        return _dcp_fi_a2a_lse_reduce(
            cp_attn_out, cp_attn_lse, cp_group, is_lse_base_on_e
        )

    N = cp_group.world_size
    B, H, D = cp_attn_out.shape
    assert H % N == 0, f"num_heads ({H}) must be divisible by dcp_size ({N})"
    H_per_rank = H // N
    out_dtype = cp_attn_out.dtype
    lpd = _lse_pack_dim(out_dtype)  # 2 for bf16/fp16

    if cuda_graph_buffers is not None:
        send_combined = cuda_graph_buffers["send_combined"]
        recv_combined = cuda_graph_buffers["recv_combined"]
    else:
        send_combined = torch.empty(
            N,
            B,
            H_per_rank,
            D + lpd,
            dtype=out_dtype,
            device=cp_attn_out.device,
        )
        recv_combined = torch.empty_like(send_combined)

    send_words = send_combined.view(torch.float32)
    dcp_pack_a2a_send(
        cp_attn_out,
        cp_attn_lse,
        send_combined[:, :, :, :D],
        send_words[:, :, :, D // lpd],
    )

    # Transport as raw bytes (uint8): the output may be fp8 (fp8 KV cache),
    # which pynccl's dtype enum can't send; byte a2a is exact for equal chunks.
    cp_group.all_to_all_single(
        recv_combined.reshape(-1).view(torch.uint8),
        send_combined.reshape(-1).view(torch.uint8),
    )

    recv_output = recv_combined[:, :B, :, :D]
    recv_lse = recv_combined.view(torch.float32)[:, :B, :, D // lpd]

    combined, _ = dcp_lse_combine_triton(
        recv_output, recv_lse, is_lse_base_on_e=is_lse_base_on_e
    )
    return combined


def _dcp_fi_a2a_lse_reduce(
    cp_attn_out: torch.Tensor,
    cp_attn_lse: torch.Tensor,
    cp_group: "GroupCoordinator",
    is_lse_base_on_e: bool = True,
) -> torch.Tensor:
    """fi_a2a: delegate only the cross-rank exchange to FlashInfer's MNNVL kernel,
    then reuse the local Triton LSE combine. FlashInfer takes output + LSE as
    separate tensors: partial_o [B, H_per_rank, cp_size, D] (peer axis 2nd-to-last),
    softmax_stats [B, H_per_rank, cp_size, 2] fp32 (S padded 1->2).
    """
    from flashinfer.comm.dcp_alltoall import decode_cp_a2a_alltoall

    state = _FI_A2A_STATE
    assert state is not None, (
        "fi_a2a workspace not initialized — call init_fi_a2a_workspace(dcp_group) "
        "at model-runner init (before CUDA graph capture)."
    )

    direct = state["direct"](cp_attn_out, cp_attn_lse)
    if direct is not None:
        return dcp_lse_combine_triton(*direct, is_lse_base_on_e=is_lse_base_on_e)[0]

    N = cp_group.world_size
    B, H, D = cp_attn_out.shape
    assert H % N == 0, f"num_heads ({H}) must be divisible by dcp_size ({N})"
    H_per_rank = H // N

    # Note(kpham-sgl): empty(), not zeros() -- the pack below fills partial_o and
    # stats slot 0, and slot 1 is never read by anyone. The a2a moves the stats
    # field as opaque bytes and we only ever read slot 0 back off the wire.
    partial_o = torch.empty(
        B, H_per_rank, N, D, dtype=cp_attn_out.dtype, device=cp_attn_out.device
    )
    softmax_stats = torch.empty(
        B, H_per_rank, N, 2, dtype=torch.float32, device=cp_attn_out.device
    )
    dcp_pack_a2a_send(
        cp_attn_out,
        cp_attn_lse,
        partial_o.permute(2, 0, 1, 3),
        softmax_stats[..., 0].permute(2, 0, 1),
    )

    o_out, stats_out = decode_cp_a2a_alltoall(
        partial_o,
        softmax_stats,
        state["workspace"],
        state["cp_rank"],
        N,
    )

    recv_output = o_out.permute(2, 0, 1, 3)
    recv_lse = stats_out[..., 0].permute(2, 0, 1)

    combined, _ = dcp_lse_combine_triton(
        recv_output, recv_lse, is_lse_base_on_e=is_lse_base_on_e
    )
    return combined
