# Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
#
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
"""Low-latency W4A8 MoE helper ops for ERNIE 5.5 (T = 17..32)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional, Tuple

import torch
import triton
import triton.language as tl
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from triton.language.extra import libdevice

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_PEER_PTRS_CACHE: dict = {}


def _peer_ptrs_tensor(slots) -> torch.Tensor:
    key = tuple(int(s.data_ptr()) for s in slots)
    t = _PEER_PTRS_CACHE.get(key)
    if t is None:
        t = torch.tensor(key, dtype=torch.int64, device="cpu")
        _PEER_PTRS_CACHE[key] = t
    return t


@triton.jit
def _sigmoid_exact(x):
    return tl.math.div_rn(1.0, 1.0 + libdevice.exp(-x))


@triton.jit
def _multi_router_topk_dispatch_kernel(
    logits_ptr,
    bias_ptr,
    scale_ptr,
    weights_ptr,
    ids_ptr,
    masked_m_ptr,
    src2dst_ptr,
    logits_stride,
    NUM_EXPERTS: tl.constexpr,
    NUM_ROUTERS: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_POW2: tl.constexpr,
    M_MAX: tl.constexpr,
    RENORMALIZE: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    experts = tl.arange(0, NUM_EXPERTS)
    base = logits_ptr + row * logits_stride
    scores = tl.zeros([NUM_EXPERTS], dtype=tl.float32)
    for r in tl.static_range(NUM_ROUTERS):
        router_logits = tl.load(base + r * NUM_EXPERTS + experts).to(tl.float32)
        scores += _sigmoid_exact(router_logits)
    biased = scores + tl.load(bias_ptr + experts).to(tl.float32)

    slots = tl.arange(0, TOPK_POW2)
    top_ids = tl.zeros([TOPK_POW2], dtype=tl.int32)
    top_scores = tl.zeros([TOPK_POW2], dtype=tl.float32)
    for k in tl.static_range(TOPK):
        best = tl.argmax(biased, axis=0).to(tl.int32)
        picked = experts == best
        top_ids = tl.where(slots == k, best, top_ids)
        top_scores = tl.where(
            slots == k, tl.sum(tl.where(picked, scores, 0.0)), top_scores
        )
        biased = tl.where(picked, float("-inf"), biased)

    if RENORMALIZE:
        denom = tl.sum(top_scores)
        top_scores = tl.math.div_rn(top_scores, tl.where(denom != 0, denom, 1.0))
    top_scores = top_scores * tl.load(scale_ptr + top_ids).to(tl.float32)
    tl.store(weights_ptr + row * TOPK + slots, top_scores, mask=slots < TOPK)
    tl.store(ids_ptr + row * TOPK + slots, top_ids, mask=slots < TOPK)

    local_pos = tl.atomic_add(masked_m_ptr + top_ids, 1, mask=slots < TOPK)
    dst = top_ids * M_MAX + local_pos
    tl.store(src2dst_ptr + row * TOPK + slots, dst, mask=slots < TOPK)


@cache_once
def _jit_moe_router_topk_dispatch_module(
    topk: int, renormalize: bool, use_pdl: bool
) -> Module:
    args = make_cpp_args(topk, renormalize, use_pdl)
    return load_jit(
        "ernie55_moe_router_topk_dispatch",
        *args,
        cuda_files=["ernie55/moe_router_topk_dispatch.cuh"],
        cuda_wrappers=[
            ("run", f"sglang::ernie55::MoeRouterTopkDispatchKernel<{args}>::run")
        ],
    )


def multi_router_topk_dispatch(
    logits: torch.Tensor,
    correction_bias: torch.Tensor,
    per_expert_scale: torch.Tensor,
    topk: int,
    renormalize: bool,
    m_max: int,
    *,
    num_routers: int = 2,
    masked_m: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fused multi-router top-k + masked_m/src2dst dispatch for masked MoE."""
    num_tokens, width = logits.shape
    num_experts = width // num_routers
    weights = torch.empty(num_tokens, topk, dtype=torch.float32, device=logits.device)
    ids = torch.empty(num_tokens, topk, dtype=torch.int32, device=logits.device)
    src2dst = torch.empty(num_tokens, topk, dtype=torch.int32, device=logits.device)
    if masked_m is None:
        masked_m = torch.zeros(num_experts, dtype=torch.int32, device=logits.device)
    if num_tokens == 0:
        return weights, ids, masked_m, src2dst
    if (
        num_experts == 512
        and num_routers == 2
        and topk <= 32
        and logits.dtype == torch.float32
        and logits.is_contiguous()
        and correction_bias.dtype == torch.float32
        and correction_bias.is_contiguous()
        and per_expert_scale.dtype == torch.float32
        and per_expert_scale.is_contiguous()
    ):
        _jit_moe_router_topk_dispatch_module(
            int(topk), bool(renormalize), bool(is_arch_support_pdl())
        ).run(
            logits,
            correction_bias,
            per_expert_scale,
            weights,
            ids,
            masked_m,
            src2dst,
            int(m_max),
        )
        return weights, ids, masked_m, src2dst
    _multi_router_topk_dispatch_kernel[(num_tokens,)](
        logits,
        correction_bias,
        per_expert_scale,
        weights,
        ids,
        masked_m,
        src2dst,
        logits.stride(0),
        NUM_EXPERTS=num_experts,
        NUM_ROUTERS=num_routers,
        TOPK=topk,
        TOPK_POW2=triton.next_power_of_2(topk),
        M_MAX=m_max,
        RENORMALIZE=renormalize,
        num_warps=4,
    )
    return weights, ids, masked_m, src2dst


@triton.jit
def _situ_pair8_group32_quant_kernel(
    inp_ptr,
    q_ptr,
    sf_ptr,
    inp_stride,
    q_stride,
    NUM_TOKENS: tl.constexpr,
    D_OUT: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BETA: tl.constexpr,
    LINEAR_BETA: tl.constexpr,
    SWIZZLE_SF: tl.constexpr,
):
    tok = tl.program_id(0)
    g = tl.program_id(1)
    blk = tl.arange(0, 4)[:, None]
    lane = tl.arange(0, 8)[None, :]
    in_base = tok * inp_stride + g * 64 + blk * 16 + lane
    gate = tl.load(inp_ptr + in_base).to(tl.float32)
    up = tl.load(inp_ptr + in_base + 8).to(tl.float32)

    gate_act = BETA * libdevice.tanh(gate * (1.0 / BETA)) * _sigmoid_exact(gate)
    if LINEAR_BETA != 0.0:
        up_act = LINEAR_BETA * libdevice.tanh(up * (1.0 / LINEAR_BETA))
    else:
        up_act = up
    val = tl.reshape(gate_act * up_act, [32])

    amax = tl.maximum(tl.max(tl.abs(val), axis=0), 1e-10)
    raw = amax * (1.0 / 448.0)
    raw_bits = raw.to(tl.uint32, bitcast=True)
    biased_exp = (raw_bits >> 23) & 0xFF
    has_frac = tl.where((raw_bits & 0x007FFFFF) != 0, 1, 0)
    ue8m0 = tl.minimum(biased_exp + has_frac, 254).to(tl.uint32)
    inv_scale = ((254 - ue8m0) << 23).to(tl.float32, bitcast=True)
    q = tl.clamp(val * inv_scale, -448.0, 448.0).to(tl.float8e4nv)

    cols = tl.arange(0, 32)
    tl.store(q_ptr + tok * q_stride + g * 32 + cols, q)

    if SWIZZLE_SF:
        num_k_tiles = NUM_GROUPS // 4
        r = tok % 128
        off = (
            ((tok // 128) * num_k_tiles + (g // 4)) * 512
            + (r % 32) * 16
            + (r // 32) * 4
            + (g % 4)
        )
        tl.store(sf_ptr + off, ue8m0.to(tl.uint8))
    else:
        tl.store(sf_ptr + tok * NUM_GROUPS + g, ue8m0.to(tl.uint8))


def situ_pair8_group32_quant(
    gate_up: torch.Tensor,
    beta: float,
    linear_beta: float,
    *,
    swizzle_sf: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """SiTU + group-32 MXFP8 quant on 8-row gate/up interleaved [T, 2D] bf16."""
    m, two_d = gate_up.shape
    d_out = two_d // 2
    num_groups = d_out // 32
    q = torch.empty((m, d_out), dtype=torch.float8_e4m3fn, device=gate_up.device)
    if swizzle_sf:
        sf_rows = ((m + 127) // 128) * 128
        sf = torch.zeros(
            (sf_rows, num_groups), dtype=torch.uint8, device=gate_up.device
        )
    else:
        sf = torch.empty((m, num_groups), dtype=torch.uint8, device=gate_up.device)
    if m == 0:
        return q, sf
    _situ_pair8_group32_quant_kernel[(m, num_groups)](
        gate_up,
        q,
        sf,
        gate_up.stride(0),
        q.stride(0),
        NUM_TOKENS=m,
        D_OUT=d_out,
        NUM_GROUPS=num_groups,
        BETA=float(beta),
        LINEAR_BETA=float(linear_beta),
        SWIZZLE_SF=swizzle_sf,
        num_warps=1,
        launch_pdl=is_arch_support_pdl(),
    )
    return q, sf


@cache_once
def _jit_moe_rmsnorm_situ_concat_module(use_pdl: bool) -> Module:
    args = make_cpp_args(use_pdl)
    return load_jit(
        "ernie55_moe_rmsnorm_situ_concat_quant",
        *args,
        cuda_files=["ernie55/moe_rmsnorm_situ_concat_quant.cuh"],
        cuda_wrappers=[
            ("run", f"sglang::ernie55::MoeRmsSituConcatQuantKernel<{args}>::run")
        ],
    )


def moe_rmsnorm_situ_concat_quant(
    routed_latent: torch.Tensor,
    norm_weight: torch.Tensor,
    fc1_shared: torch.Tensor,
    k_offset: int,
    latent_shard: int,
    shared_col_offset: int,
    shared_d: int,
    eps: float,
    beta: float,
    linear_beta: float,
    *,
    reset_masked_m: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused full-latent RMSNorm shard + 8-row-interleaved SiTU -> MXFP8 + SfAtom."""
    m = int(routed_latent.shape[0])
    out_dim = int(latent_shard) + int(shared_d)
    sf_rows = ((m + 127) // 128) * 128
    out_q = torch.empty(
        (m, out_dim), dtype=torch.float8_e4m3fn, device=routed_latent.device
    )
    out_sf = torch.empty(
        (sf_rows, out_dim // 32), dtype=torch.uint8, device=routed_latent.device
    )
    if m == 0:
        return out_q, out_sf
    reset_buf = reset_masked_m if reset_masked_m is not None else out_q
    reset_len = int(reset_masked_m.numel()) if reset_masked_m is not None else 0
    _jit_moe_rmsnorm_situ_concat_module(bool(is_arch_support_pdl())).run(
        routed_latent,
        norm_weight,
        fc1_shared,
        out_q,
        out_sf,
        reset_buf,
        reset_len,
        int(k_offset),
        int(latent_shard),
        int(shared_col_offset),
        int(shared_d),
        float(eps),
        float(beta),
        float(linear_beta),
    )
    return out_q, out_sf


@cache_once
def _jit_moe_quant_scatter_module(topk: int, use_pdl: bool, early_pdl: bool) -> Module:
    args = make_cpp_args(topk, use_pdl, early_pdl)
    return load_jit(
        "ernie55_moe_quant_scatter",
        *args,
        cuda_files=["ernie55/moe_quant_scatter.cuh"],
        cuda_wrappers=[("run", f"sglang::ernie55::MoeQuantScatterKernel<{args}>::run")],
    )


def moe_quant_g32_sfatom_scatter(
    hidden: torch.Tensor,
    src2dst: torch.Tensor,
    topk_ids: torch.Tensor,
    top_k: int,
    num_experts: int,
    m_max: int,
    *,
    latent_dim: Optional[int] = None,
    early_pdl: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused group-32 FP8 quant + scatter into [E*m_max, K] with SfAtom scale."""
    k = int(hidden.shape[1]) if latent_dim is None else int(latent_dim)
    out = torch.empty(
        (num_experts, m_max, k), dtype=torch.float8_e4m3fn, device=hidden.device
    )
    sf_rows = num_experts * (128 if m_max <= 32 else m_max)
    sfa = torch.empty((sf_rows, k // 32), dtype=torch.uint8, device=hidden.device)
    use_pdl = bool(is_arch_support_pdl())
    _jit_moe_quant_scatter_module(int(top_k), use_pdl, bool(early_pdl and use_pdl)).run(
        hidden, out, sfa, src2dst, topk_ids, int(top_k)
    )
    return out.view(num_experts * m_max, k), sfa


@cache_once
def _jit_moe_combine_push_module(world_size: int, use_pdl: bool, topk: int) -> Module:
    args = make_cpp_args(world_size, use_pdl, topk)
    return load_jit(
        "ernie55_moe_combine_push",
        *args,
        cuda_files=["ernie55/moe_combine_push.cuh"],
        cuda_wrappers=[("run", f"sglang::ernie55::MoeCombinePushKernel<{args}>::run")],
    )


def moe_combine_push_allreduce(
    comm,
    down_output: torch.Tensor,
    src2dst: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    routed_out: torch.Tensor,
    shared_in: Optional[torch.Tensor] = None,
    shared_out: Optional[torch.Tensor] = None,
) -> bool:
    """Fused routed weighted combine + TP push all-reduce (and optional shared AR).

    Returns True iff ``shared_in`` was also all-reduced into ``shared_out``.
    """
    bs = routed_out.shape[0]
    topk = int(topk_ids.shape[1])
    world_size = 1 if comm is None else int(comm.world_size)
    if world_size == 1 or comm is None or getattr(comm, "disabled", True):
        dummy = routed_out
        _jit_moe_combine_push_module(1, bool(is_arch_support_pdl()), topk).run(
            down_output,
            src2dst,
            topk_ids,
            topk_weights,
            dummy,
            routed_out,
            dummy,
            torch.empty(1, dtype=torch.int64, device="cpu"),
            torch.empty(1, dtype=torch.int64, device=down_output.device),
            0,
            0,
            0,
            max(1, min(bs, 32)),
        )
        if (
            shared_in is not None
            and shared_out is not None
            and shared_in.data_ptr() != shared_out.data_ptr()
        ):
            shared_out.copy_(shared_in)
        return True

    lease = comm._lease
    slot_bytes = int(lease.capacity.push_slot_bytes)
    routed_bytes = routed_out.numel() * routed_out.element_size()
    shared_bytes = (
        0 if shared_in is None else shared_in.numel() * shared_in.element_size()
    )
    fuse_shared = (
        shared_in is not None
        and shared_out is not None
        and (routed_bytes + shared_bytes) <= slot_bytes
    )
    peer_ptrs = _peer_ptrs_tensor(lease.data.push_slots)
    num_blocks = max(1, min(int(comm.config.num_push_blocks), max(bs * 2, 16)))
    _jit_moe_combine_push_module(world_size, bool(is_arch_support_pdl()), topk).run(
        down_output,
        src2dst,
        topk_ids,
        topk_weights,
        shared_in if fuse_shared else routed_out,
        routed_out,
        shared_out if fuse_shared else routed_out,
        peer_ptrs,
        lease.control.epoch,
        int(comm.rank),
        slot_bytes,
        1 if fuse_shared else 0,
        num_blocks,
    )
    return fuse_shared
