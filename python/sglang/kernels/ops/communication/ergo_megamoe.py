# SPDX-License-Identifier: Apache-2.0
"""Self-contained SM100/SM103 JIT non-gated ReLU2 MegaMoE kernel wrapper."""

from __future__ import annotations

import math
import os
from typing import Any, Optional

import msgspec
import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

CANDIDATE_BLOCK_M: tuple[int, ...] = (8, 16, 32, 64, 96, 128, 192, 240)
MAX_CANDIDATE_BLOCK_M = 240
LCM_CANDIDATE_BLOCK_M = 1920
SM100_SMEM_CAPACITY = 232448
_MEGAMOE_BLOCK_N = 128
_NUM_CTAS_PER_CLUSTER = 2
_TASK_INFO_BYTES = 32
_COMBINE_CHUNK_SLOTS = 3
_COMBINE_MAX_REGISTERS_FOR_BUFFER = 64

_ERGO_MEGAMOE_CUDA_CFLAGS = [
    "--expt-extended-lambda",
    "--ptxas-options=--register-usage-level=10",
    "--diag-suppress=39,161,174,177,186,940",
]


def _ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def _align(a: int, b: int) -> int:
    return _ceil_div(a, b) * b


def _rank_prefix(rank: Optional[int]) -> str:
    return f"[rank={rank}] " if rank is not None else ""


def _deep_gemm_include_dir(*, rank: Optional[int] = None) -> str:
    # lazy: deep_gemm is an optional SM90/SM100 dependency.
    import deep_gemm

    include_dir = os.path.join(os.path.dirname(deep_gemm.__file__), "include")
    if not os.path.isdir(include_dir):
        raise RuntimeError(
            f"{_rank_prefix(rank)}deep_gemm include directory not found at "
            f"{include_dir}; stock sgl-deep-gemm headers are required for "
            "Ergo MegaMoE JIT."
        )
    return include_dir


def get_num_max_live_pool_blocks_nongated(
    num_total_m_blocks: int,
    num_sms: int,
    hidden: int,
    intermediate_hidden: int,
    *,
    rank: Optional[int] = None,
) -> int:
    cluster_n = _NUM_CTAS_PER_CLUSTER * _MEGAMOE_BLOCK_N
    if intermediate_hidden % cluster_n != 0 or hidden % cluster_n != 0:
        raise ValueError(
            f"{_rank_prefix(rank)}hidden ({hidden}) and intermediate_hidden "
            f"({intermediate_hidden}) must be multiples of {cluster_n}."
        )
    if num_sms <= 0 or num_sms % _NUM_CTAS_PER_CLUSTER != 0:
        raise ValueError(
            f"{_rank_prefix(rank)}num_sms must be a positive even integer; "
            f"got {num_sms}."
        )

    num_clusters = num_sms // _NUM_CTAS_PER_CLUSTER
    num_l1_n_clusters = intermediate_hidden // cluster_n
    num_l2_n_clusters = hidden // cluster_n
    num_l1_clusters = num_total_m_blocks * num_l1_n_clusters
    num_l1_waves = _ceil_div(num_l1_clusters, num_clusters)

    num_first_l2_wave_m_blocks = _ceil_div(num_clusters, num_l2_n_clusters)
    warmup_first_l2 = _ceil_div(
        num_first_l2_wave_m_blocks * num_l1_n_clusters, num_clusters
    )
    interleave_diff = max(0, num_l1_n_clusters - num_l2_n_clusters)
    warmup_interleave = (
        _ceil_div(
            num_l1_n_clusters + (num_total_m_blocks - 1) * interleave_diff, num_clusters
        )
        + 1
    )
    num_l1_warmup_waves = min(max(warmup_first_l2, warmup_interleave), num_l1_waves)
    num_l1_warmup_clusters = min(num_l1_warmup_waves * num_clusters, num_l1_clusters)
    num_live_after_warmup = _ceil_div(num_l1_warmup_clusters, num_l1_n_clusters)

    frontier_growth = (
        _ceil_div(
            num_total_m_blocks * (num_l2_n_clusters - num_l1_n_clusters),
            num_l2_n_clusters,
        )
        if num_l2_n_clusters > num_l1_n_clusters
        else 0
    )
    wave_margin = _ceil_div(num_clusters, min(num_l1_n_clusters, num_l2_n_clusters))
    return min(
        num_total_m_blocks, num_live_after_warmup + frontier_growth + wave_margin
    )


def compute_ergo_megamoe_ring_sizes(
    num_ranks: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_sms: int,
    *,
    rank: Optional[int] = None,
) -> tuple[int, int]:
    if num_ranks <= 0 or num_experts % num_ranks != 0:
        raise ValueError(
            f"{_rank_prefix(rank)}num_experts ({num_experts}) must be "
            f"divisible by num_ranks ({num_ranks})."
        )
    aligned_max = _align(num_max_tokens_per_rank, LCM_CANDIDATE_BLOCK_M)
    num_experts_per_rank = num_experts // num_ranks
    num_active_topk = min(num_topk, num_experts_per_rank)
    num_max_routed_tokens = aligned_max * num_ranks * num_active_topk

    num_ring_tokens = 0
    for block_m in CANDIDATE_BLOCK_M:
        num_pool_blocks = (
            _ceil_div(num_max_routed_tokens, block_m) + num_experts_per_rank
        )
        num_live = get_num_max_live_pool_blocks_nongated(
            num_pool_blocks,
            num_sms,
            hidden,
            intermediate_hidden,
            rank=rank,
        )
        num_ring_tokens = max(num_ring_tokens, num_live * block_m)
    num_ring_tokens = _align(num_ring_tokens, LCM_CANDIDATE_BLOCK_M)
    if aligned_max >= 6144:
        num_ring_tokens = _align(
            num_max_routed_tokens + num_experts_per_rank * (MAX_CANDIDATE_BLOCK_M - 1),
            LCM_CANDIDATE_BLOCK_M,
        )

    num_sf_ring_tokens = max(
        (num_ring_tokens // block_m) * _align(block_m, 128)
        for block_m in CANDIDATE_BLOCK_M
    )
    return num_ring_tokens, num_sf_ring_tokens


def select_ergo_megamoe_combine_chunks(
    hidden: int,
    *,
    smem_reusable: int,
    num_epilogue_warps: int,
    use_fp8_combine: bool,
    rank: Optional[int] = None,
) -> int:
    # FP8 combine loads 16 elements per lane per uint4 (512 elems/iter);
    # BF16 combine loads 8 elements per lane per uint4 (256 elems/iter).
    align_elems = 512 if use_fp8_combine else 256
    hidden_bytes = hidden * 2

    def _valid(chunks: int) -> bool:
        return (
            hidden % chunks == 0
            and (hidden // chunks) % align_elems == 0
            and _COMBINE_CHUNK_SLOTS * num_epilogue_warps * (hidden_bytes // chunks)
            <= smem_reusable
        )

    reg_cap = 32 * _COMBINE_MAX_REGISTERS_FOR_BUFFER
    if _valid(1) and hidden <= reg_cap:
        return 1
    if _valid(2) and (hidden // 2) <= reg_cap:
        return 2
    for chunks in (4, 2, 1):
        if _valid(chunks):
            return chunks
    raise ValueError(
        f"{_rank_prefix(rank)}Unsupported Ergo MegaMoE combine shape: "
        f"hidden={hidden}, use_fp8_combine={use_fp8_combine}, "
        f"num_epilogue_warps={num_epilogue_warps}, smem_reusable={smem_reusable}; "
        f"no chunk count in (1, 2, 4) yields hidden/chunks divisible by "
        f"{align_elems} within SMEM."
    )


class ErgoMegaMoELayoutInfo(msgspec.Struct, frozen=True):
    base_num_bytes: int
    num_ring_tokens: int
    num_sf_ring_tokens: int
    off_x: int
    off_x_sf: int
    off_topk_idx: int
    off_topk_weights: int
    off_l1_acts: int
    off_l1_acts_sf: int
    off_l2_acts: int
    off_l2_acts_sf: int
    off_x_scales: int


class ErgoMegaMoEKernelConfig(msgspec.Struct, frozen=True):
    block_m: int
    block_n: int
    block_k: int
    store_block_m_l1: int
    store_block_m_l2: int
    sf_block_m: int
    sf_block_n: int
    num_ring_tokens: int
    num_sf_ring_tokens: int
    num_stages: int
    smem_size: int
    num_bytes_per_pull: int
    num_dispatch_threads: int
    num_non_epilogue_threads: int
    num_epilogue_threads: int
    use_simt_pull: bool
    num_combine_chunks: int
    uses_full_pool_single_pull: bool


def select_ergo_megamoe_config(
    *,
    num_ranks: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_tokens: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_ring_tokens: int,
    num_sf_ring_tokens: int,
    global_num_tokens: Optional[int] = None,
    use_fp8_combine: bool = False,
    use_simt_pull: bool = False,
    tile_override: Optional[tuple[int, int, int, int, int]] = None,
    rank: Optional[int] = None,
) -> ErgoMegaMoEKernelConfig:
    if global_num_tokens is not None and not (
        0 <= global_num_tokens <= num_max_tokens_per_rank * num_ranks
    ):
        raise ValueError(
            f"{_rank_prefix(rank)}global_num_tokens ({global_num_tokens}) out "
            f"of range [0, {num_max_tokens_per_rank * num_ranks}]."
        )
    if tile_override is not None:
        cluster_size, block_m, store_block_m, block_k, num_epilogue_wgs = tile_override
        if cluster_size != 2:
            raise ValueError(
                f"{_rank_prefix(rank)}Only cluster_size=2 is supported; "
                f"got {cluster_size}."
            )
        store_block_m_l1 = store_block_m
        store_block_m_l2 = store_block_m
    else:
        num_total_tokens = (
            float(global_num_tokens)
            if global_num_tokens is not None
            else float(num_tokens * num_ranks)
        )
        num_expected = num_total_tokens * num_topk / num_experts
        num_covered = num_expected + math.sqrt(num_expected)
        block_m = 16 if num_expected <= 2.0 else 64
        if num_expected > 24.0:
            num_blocks = math.ceil(num_covered / 240.0)
            if (
                num_blocks == 1
                and num_covered > 192.0
                and num_experts // num_ranks < 14
            ):
                num_blocks = 2
            for candidate in (64, 128, 192, 240):
                block_m = candidate
                if num_blocks * candidate >= num_covered:
                    break
        if block_m <= 16:
            store_block_m_l1 = 8
        elif block_m <= 64:
            store_block_m_l1 = 16
        elif block_m <= 128:
            store_block_m_l1 = 32
        elif block_m <= 192:
            store_block_m_l1 = 48
        else:
            store_block_m_l1 = 24
        store_block_m_l2 = 8 if block_m == 240 else store_block_m_l1
        block_k = 128
        num_epilogue_wgs = 2

    if num_ring_tokens % block_m != 0:
        raise ValueError(
            f"{_rank_prefix(rank)}num_ring_tokens ({num_ring_tokens}) must be "
            f"divisible by block_m ({block_m})."
        )

    block_n = _MEGAMOE_BLOCK_N
    load_block_m = block_m // 2
    sf_block_m = _align(block_m, 128)
    sf_block_n = _align(block_n, 128)
    num_dispatch_threads = 128
    num_non_epilogue_threads = 128
    num_epilogue_threads = num_epilogue_wgs * 128
    num_dispatch_warps = num_dispatch_threads // 32
    num_epilogue_warps = num_epilogue_threads // 32

    num_bytes_per_pull = hidden
    while num_bytes_per_pull > 8192:
        if num_bytes_per_pull % 2 != 0:
            raise ValueError(
                f"{_rank_prefix(rank)}hidden ({hidden}) must halve down to <= 8192."
            )
        num_bytes_per_pull //= 2

    smem_alignment = 1024
    smem_expert_count = _align(num_experts * 4, smem_alignment)
    smem_send_buffers = _align(
        16 * num_dispatch_warps
        if use_simt_pull
        else num_bytes_per_pull * num_dispatch_warps,
        smem_alignment,
    )
    smem_dispatch = smem_expert_count + smem_send_buffers

    # Non-gated L1 epilogue stages full block_n (128B swizzle) across 2 TMA stages.
    smem_cd_l1 = num_epilogue_wgs * store_block_m_l1 * block_n * 2
    smem_cd_l2 = num_epilogue_wgs * store_block_m_l2 * block_n * 2
    smem_cd = _align(max(smem_cd_l1, smem_cd_l2), smem_alignment)

    smem_task_info = 2 * _TASK_INFO_BYTES
    smem_barriers = (num_dispatch_warps + 4 + num_epilogue_warps * 2 + 4) * 8
    smem_amax_reduction = store_block_m_l1 * num_epilogue_warps * 4
    smem_tmem_ptr = 4
    smem_fixed = (
        smem_dispatch
        + smem_cd
        + smem_amax_reduction
        + smem_barriers
        + smem_task_info
        + smem_tmem_ptr
    )

    smem_a_per_stage = load_block_m * block_k
    smem_b_per_stage = block_n * block_k
    smem_sfa_per_stage = sf_block_m * (block_k // 32)
    smem_sfb_per_stage = sf_block_n * (block_k // 32)
    smem_stage_barriers = 16
    smem_per_stage = (
        smem_a_per_stage
        + smem_b_per_stage
        + smem_sfa_per_stage
        + smem_sfb_per_stage
        + smem_stage_barriers
    )
    num_stages = (SM100_SMEM_CAPACITY - smem_fixed) // smem_per_stage
    if num_stages < 2:
        raise ValueError(
            f"{_rank_prefix(rank)}Insufficient SMEM for block_m={block_m}, "
            f"num_experts={num_experts}, hidden={hidden}: "
            f"smem_fixed={smem_fixed}, smem_per_stage={smem_per_stage}."
        )
    smem_size = smem_fixed + num_stages * smem_per_stage
    smem_reusable = (
        smem_dispatch
        + smem_cd
        + num_stages
        * (
            smem_a_per_stage
            + smem_b_per_stage
            + smem_sfa_per_stage
            + smem_sfb_per_stage
        )
        + smem_amax_reduction
        + smem_task_info
    )
    num_combine_chunks = select_ergo_megamoe_combine_chunks(
        hidden,
        smem_reusable=smem_reusable,
        num_epilogue_warps=num_epilogue_warps,
        use_fp8_combine=use_fp8_combine,
        rank=rank,
    )

    num_experts_per_rank = num_experts // num_ranks
    num_active_topk = min(num_topk, num_experts_per_rank)
    num_max_routed_tokens = num_max_tokens_per_rank * num_ranks * num_active_topk
    full_pool_tokens = _align(
        num_max_routed_tokens + num_experts_per_rank * (MAX_CANDIDATE_BLOCK_M - 1),
        LCM_CANDIDATE_BLOCK_M,
    )
    uses_full_pool_single_pull = (
        num_ring_tokens >= full_pool_tokens
        and block_k == block_n
        and (intermediate_hidden // block_k) <= 32
        and hidden == num_bytes_per_pull
    )
    return ErgoMegaMoEKernelConfig(
        block_m=block_m,
        block_n=block_n,
        block_k=block_k,
        store_block_m_l1=store_block_m_l1,
        store_block_m_l2=store_block_m_l2,
        sf_block_m=sf_block_m,
        sf_block_n=sf_block_n,
        num_ring_tokens=num_ring_tokens,
        num_sf_ring_tokens=num_sf_ring_tokens,
        num_stages=num_stages,
        smem_size=smem_size,
        num_bytes_per_pull=num_bytes_per_pull,
        num_dispatch_threads=num_dispatch_threads,
        num_non_epilogue_threads=num_non_epilogue_threads,
        num_epilogue_threads=num_epilogue_threads,
        use_simt_pull=use_simt_pull,
        num_combine_chunks=num_combine_chunks,
        uses_full_pool_single_pull=uses_full_pool_single_pull,
    )


@cache_once
def _jit_ergo_megamoe_layout_module():
    return load_jit(
        "ergo_megamoe_layout",
        cuda_files=["ergo/ergo_megamoe_layout.cuh"],
        cuda_wrappers=[("compute", "sglang::ergo_megamoe::ErgoMegaMoELayout::compute")],
        extra_include_paths=[_deep_gemm_include_dir()],
        extra_cuda_cflags=_ERGO_MEGAMOE_CUDA_CFLAGS,
        cuda_arch_policy="family",
    )


def compute_ergo_megamoe_layout(
    *,
    num_ranks: int,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_sms: int,
    use_fp8_combine: bool,
    rank: Optional[int] = None,
) -> ErgoMegaMoELayoutInfo:
    _deep_gemm_include_dir(rank=rank)
    layout = torch.empty(12, dtype=torch.int64, device="cpu")
    _jit_ergo_megamoe_layout_module().compute(
        num_ranks,
        num_experts,
        num_max_tokens_per_rank,
        num_topk,
        hidden,
        intermediate_hidden,
        num_sms,
        use_fp8_combine,
        layout,
    )
    return ErgoMegaMoELayoutInfo(*[int(v) for v in layout.tolist()])


@cache_once
def _jit_ergo_megamoe_kernel_module(
    num_max_tokens_per_rank: int,
    hidden: int,
    intermediate_hidden: int,
    num_experts: int,
    num_topk: int,
    block_m: int,
    block_n: int,
    block_k: int,
    store_block_m_l1: int,
    store_block_m_l2: int,
    sf_block_m: int,
    sf_block_n: int,
    num_ring_tokens: int,
    num_sf_ring_tokens: int,
    num_stages: int,
    smem_size: int,
    num_bytes_per_pull: int,
    num_dispatch_threads: int,
    num_non_epilogue_threads: int,
    num_epilogue_threads: int,
    num_sms: int,
    num_ranks: int,
    use_fp8_combine: bool,
    weight_is_fp4: bool,
    with_post_expert_norm: bool,
    post_norm_has_weight: bool,
    post_norm_per_expert: bool,
    use_simt_pull: bool,
    broadcast_y: bool,
):
    args = make_cpp_args(
        num_max_tokens_per_rank,
        hidden,
        intermediate_hidden,
        num_experts,
        num_topk,
        block_m,
        block_n,
        block_k,
        store_block_m_l1,
        store_block_m_l2,
        sf_block_m,
        sf_block_n,
        num_ring_tokens,
        num_sf_ring_tokens,
        num_stages,
        smem_size,
        num_bytes_per_pull,
        num_dispatch_threads,
        num_non_epilogue_threads,
        num_epilogue_threads,
        num_sms,
        num_ranks,
        use_fp8_combine,
        weight_is_fp4,
        with_post_expert_norm,
        post_norm_has_weight,
        post_norm_per_expert,
        use_simt_pull,
        broadcast_y,
    )
    return load_jit(
        "ergo_sm100_relu2_mega_moe",
        *args,
        cuda_files=["ergo/sm100_fp8_fp4_relu2_mega_moe.cuh"],
        cuda_wrappers=[
            ("run", f"sglang::ergo_megamoe::ErgoMegaMoEKernel<{args}>::run")
        ],
        extra_include_paths=[_deep_gemm_include_dir()],
        extra_cuda_cflags=_ERGO_MEGAMOE_CUDA_CFLAGS,
        cuda_arch_policy="family",
    )


def fp8_fp4_relu2_mega_moe(
    y: torch.Tensor,
    l1_weights: tuple[torch.Tensor, torch.Tensor],
    l2_weights: tuple[torch.Tensor, torch.Tensor],
    sym_buffer: Any,
    *,
    num_sms: int,
    post_expert_norm: bool = True,
    post_expert_norm_weight: Optional[torch.Tensor] = None,
    post_expert_norm_eps: float = 1e-6,
    global_num_tokens: Optional[int] = None,
    broadcast_y: bool = False,
    use_simt_pull: bool = False,
    tile_override: Optional[tuple[int, int, int, int, int]] = None,
    enable_pdl: bool = False,
    sm_locality_domains: Optional[torch.Tensor] = None,
) -> None:
    rank = sym_buffer.rank
    l1_w, l1_sf = l1_weights
    l2_w, l2_sf = l2_weights

    if l1_w.dtype == torch.int8:
        weight_is_fp4 = True
    elif l1_w.dtype == torch.float8_e4m3fn:
        weight_is_fp4 = False
    else:
        raise ValueError(
            f"{_rank_prefix(rank)}Expected int8 (packed FP4) or float8_e4m3fn "
            f"weights; got {l1_w.dtype}."
        )
    if l2_w.dtype != l1_w.dtype:
        raise ValueError(
            f"{_rank_prefix(rank)}l1_weights ({l1_w.dtype}) and l2_weights "
            f"({l2_w.dtype}) dtype mismatch."
        )

    post_norm_has_weight = post_expert_norm_weight is not None
    if post_norm_has_weight and not post_expert_norm:
        raise ValueError(
            f"{_rank_prefix(rank)}post_expert_norm_weight requires "
            "post_expert_norm=True."
        )
    post_norm_per_expert = False
    if post_norm_has_weight:
        if post_expert_norm_weight.dim() == 2:
            post_norm_per_expert = True
        elif post_expert_norm_weight.dim() != 1:
            raise ValueError(
                f"{_rank_prefix(rank)}post_expert_norm_weight must be 1D "
                f"[hidden] or 2D [num_experts, hidden]; got shape "
                f"{tuple(post_expert_norm_weight.shape)}."
            )

    num_ranks_y = sym_buffer.num_ranks if broadcast_y else 1
    if y.size(0) % num_ranks_y != 0:
        raise ValueError(
            f"{_rank_prefix(rank)}y.size(0) ({y.size(0)}) must be divisible by "
            f"{num_ranks_y} when broadcast_y={broadcast_y}."
        )
    num_tokens = y.size(0) // num_ranks_y

    if sm_locality_domains is None:
        # lazy: deep_gemm is an optional SM90/SM100 dependency.
        import deep_gemm

        sm_locality_domains = (
            deep_gemm.locality_domain.get_balanced_sm_locality_domains()
        )

    cfg = select_ergo_megamoe_config(
        num_ranks=sym_buffer.num_ranks,
        num_experts=sym_buffer.num_experts,
        num_max_tokens_per_rank=sym_buffer.num_max_tokens_per_rank,
        num_tokens=num_tokens,
        num_topk=sym_buffer.num_topk,
        hidden=sym_buffer.hidden,
        intermediate_hidden=sym_buffer.intermediate_hidden,
        num_ring_tokens=sym_buffer.num_ring_tokens,
        num_sf_ring_tokens=sym_buffer.num_sf_ring_tokens,
        global_num_tokens=global_num_tokens,
        use_fp8_combine=sym_buffer.use_fp8_combine,
        use_simt_pull=use_simt_pull,
        tile_override=tile_override,
        rank=rank,
    )

    _deep_gemm_include_dir(rank=rank)
    module = _jit_ergo_megamoe_kernel_module(
        sym_buffer.num_max_tokens_per_rank,
        sym_buffer.hidden,
        sym_buffer.intermediate_hidden,
        sym_buffer.num_experts,
        sym_buffer.num_topk,
        cfg.block_m,
        cfg.block_n,
        cfg.block_k,
        cfg.store_block_m_l1,
        cfg.store_block_m_l2,
        cfg.sf_block_m,
        cfg.sf_block_n,
        cfg.num_ring_tokens,
        cfg.num_sf_ring_tokens,
        cfg.num_stages,
        cfg.smem_size,
        cfg.num_bytes_per_pull,
        cfg.num_dispatch_threads,
        cfg.num_non_epilogue_threads,
        cfg.num_epilogue_threads,
        num_sms,
        sym_buffer.num_ranks,
        sym_buffer.use_fp8_combine,
        weight_is_fp4,
        post_expert_norm,
        post_norm_has_weight,
        post_norm_per_expert,
        cfg.use_simt_pull,
        broadcast_y,
    )
    module.run(
        y,
        l1_w,
        l1_sf,
        l2_w,
        l2_sf,
        sym_buffer.buffer,
        sym_buffer.buffer_ptrs_cpu,
        sym_buffer.l1_acts,
        sym_buffer.l1_acts_sf,
        sym_buffer.l2_acts,
        sym_buffer.l2_acts_sf,
        post_expert_norm_weight,
        sm_locality_domains,
        rank,
        float(post_expert_norm_eps),
        enable_pdl,
    )
