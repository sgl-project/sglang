# SPDX-License-Identifier: Apache-2.0
"""Self-contained JIT MegaMoE buffer ownership and execution helpers for Ergo."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import msgspec
import torch
import torch.distributed as dist

from sglang.kernels.ops.communication.ergo_megamoe import (
    LCM_CANDIDATE_BLOCK_M,
    SM100_SMEM_CAPACITY,
    _align,
    compute_ergo_megamoe_layout,
    fp8_fp4_relu2_mega_moe,
    select_ergo_megamoe_combine_chunks,
)
from sglang.kernels.ops.moe.dsv4 import mega_moe_pre_dispatch
from sglang.srt.environ import envs
from sglang.srt.layers.moe.mega_moe import (
    _configure_mega_moe_deep_gemm_num_sms,
    _destroy_mega_moe_localizer,
    _mega_moe_mma_type,
    is_mega_moe_experts_ready,
)
from sglang.srt.runtime_context import get_parallel, get_resources
from sglang.srt.utils import is_sm100_supported

if TYPE_CHECKING:
    from sglang.srt.models.ergo import ErgoMoEFeedForward

logger = logging.getLogger(__name__)

# Covers 16K chunked prefill on TP8 (2048 tokens/rank) while keeping the
# symmetric pool in wrapping mode (~2.77 GiB/rank on TP8, ~1.78 GiB on TP4).
DEFAULT_ERGO_MEGAMOE_MAX_TOKENS_PER_RANK = 2048

_ERGO_MEGAMOE_BUFFER_KEY = "ergo_megamoe_symm_buffers"


class _SingleRankSymmHandle(msgspec.Struct, frozen=True):
    buffer_ptrs: tuple[int, ...]


class ErgoMegaMoESymmBuffer:
    """Symmetric memory buffer laid out for stock DeepGEMM's MegaMoEBuffer ABI."""

    def __init__(
        self,
        group: dist.ProcessGroup,
        num_experts: int,
        num_max_tokens_per_rank: int,
        num_topk: int,
        hidden: int,
        intermediate_hidden: int,
        *,
        num_sms: int,
        mma_type: str = "fp8xfp4",
        use_fp8_combine: bool = False,
        base: Optional[ErgoMegaMoESymmBuffer] = None,
        gather_output: bool = False,
    ) -> None:
        self.group = group
        self.num_ranks = group.size()
        self.rank = group.rank()
        if mma_type not in ("fp8xfp4", "fp8xfp8"):
            raise ValueError(
                f"[rank={self.rank}] Ergo MegaMoE supports fp8xfp4 or fp8xfp8; "
                f"got {mma_type!r}."
            )
        if hidden % 512 != 0 or intermediate_hidden % 256 != 0:
            raise ValueError(
                f"[rank={self.rank}] Ergo MegaMoE requires hidden % 512 == 0 "
                f"and intermediate_hidden % 256 == 0; got hidden={hidden}, "
                f"intermediate_hidden={intermediate_hidden}."
            )
        if use_fp8_combine:
            select_ergo_megamoe_combine_chunks(
                hidden,
                smem_reusable=SM100_SMEM_CAPACITY,
                num_epilogue_warps=8,
                use_fp8_combine=True,
                rank=self.rank,
            )

        num_max_tokens_per_rank = _align(num_max_tokens_per_rank, LCM_CANDIDATE_BLOCK_M)
        self.num_experts = num_experts
        self.num_max_tokens_per_rank = num_max_tokens_per_rank
        self.num_topk = num_topk
        self.hidden = hidden
        self.intermediate_hidden = intermediate_hidden
        self.num_sms = num_sms
        self.mma_type = mma_type
        self.use_fp8_combine = use_fp8_combine

        layout = compute_ergo_megamoe_layout(
            num_ranks=self.num_ranks,
            num_experts=num_experts,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_topk=num_topk,
            hidden=hidden,
            intermediate_hidden=intermediate_hidden,
            num_sms=num_sms,
            use_fp8_combine=use_fp8_combine,
            rank=self.rank,
        )
        self.num_ring_tokens = layout.num_ring_tokens
        self.num_sf_ring_tokens = layout.num_sf_ring_tokens

        num_gathered_bytes = (
            self.num_ranks * num_max_tokens_per_rank * hidden * 2
            if gather_output
            else 0
        )
        total_bytes = _align(layout.base_num_bytes, 128) + num_gathered_bytes

        if base is None:
            # lazy: _symmetric_memory is only needed on multi-rank CUDA allocations.
            import torch.distributed._symmetric_memory as symm_mem

            allocator = torch if self.num_ranks == 1 else symm_mem
            self.buffer = allocator.empty(total_bytes, dtype=torch.int8, device="cuda")
            self.handle = (
                _SingleRankSymmHandle(buffer_ptrs=(self.buffer.data_ptr(),))
                if self.num_ranks == 1
                else symm_mem.rendezvous(self.buffer, group=group)
            )
            self.buffer.zero_()
            self.group.barrier()
            torch.cuda.synchronize()
        else:
            if base.buffer is None or base.handle is None or base.group is not group:
                raise ValueError(
                    f"[rank={self.rank}] Cannot reuse an invalid ErgoMegaMoESymmBuffer."
                )
            if total_bytes > base.buffer.nbytes:
                raise ValueError(
                    f"[rank={self.rank}] Reused buffer has {base.buffer.nbytes} "
                    f"bytes; need {total_bytes}."
                )
            if num_gathered_bytes > 0 and base.gathered_y is None:
                raise ValueError(
                    f"[rank={self.rank}] Reused buffer was not allocated with "
                    "gather_output=True."
                )
            self.buffer = base.buffer
            self.handle = base.handle

        self.buffer_ptrs_cpu = torch.tensor(
            list(self.handle.buffer_ptrs), dtype=torch.int64, device="cpu"
        )
        self.gathered_y = (
            self.buffer[self.buffer.nbytes - num_gathered_bytes :]
            .view(torch.bfloat16)
            .view(-1, hidden)
            if gather_output
            else None
        )

        sf_cols_h = hidden // 128
        sf_cols_i = intermediate_hidden // 128
        self.x = (
            self.buffer[layout.off_x : layout.off_x + num_max_tokens_per_rank * hidden]
            .view(torch.float8_e4m3fn)
            .view(num_max_tokens_per_rank, hidden)
        )
        self.x_sf = (
            self.buffer[
                layout.off_x_sf : layout.off_x_sf
                + num_max_tokens_per_rank * sf_cols_h * 4
            ]
            .view(torch.int32)
            .view(num_max_tokens_per_rank, sf_cols_h)
        )
        self.topk_idx = (
            self.buffer[
                layout.off_topk_idx : layout.off_topk_idx
                + num_max_tokens_per_rank * num_topk * 8
            ]
            .view(torch.int64)
            .view(num_max_tokens_per_rank, num_topk)
        )
        self.topk_weights = (
            self.buffer[
                layout.off_topk_weights : layout.off_topk_weights
                + num_max_tokens_per_rank * num_topk * 4
            ]
            .view(torch.float32)
            .view(num_max_tokens_per_rank, num_topk)
        )
        self.l1_acts = (
            self.buffer[
                layout.off_l1_acts : layout.off_l1_acts
                + layout.num_ring_tokens * hidden
            ]
            .view(torch.float8_e4m3fn)
            .view(layout.num_ring_tokens, hidden)
        )
        self.l1_acts_sf = (
            self.buffer[
                layout.off_l1_acts_sf : layout.off_l1_acts_sf
                + layout.num_sf_ring_tokens * sf_cols_h * 4
            ]
            .view(torch.int32)
            .view(sf_cols_h, layout.num_sf_ring_tokens)
            .transpose(0, 1)
        )
        self.l2_acts = (
            self.buffer[
                layout.off_l2_acts : layout.off_l2_acts
                + layout.num_ring_tokens * intermediate_hidden
            ]
            .view(torch.float8_e4m3fn)
            .view(layout.num_ring_tokens, intermediate_hidden)
        )
        self.l2_acts_sf = (
            self.buffer[
                layout.off_l2_acts_sf : layout.off_l2_acts_sf
                + layout.num_sf_ring_tokens * sf_cols_i * 4
            ]
            .view(torch.int32)
            .view(sf_cols_i, layout.num_sf_ring_tokens)
            .transpose(0, 1)
        )
        self.x_scales = (
            self.buffer[
                layout.off_x_scales : layout.off_x_scales + num_max_tokens_per_rank * 4
            ]
            .view(torch.float32)
            .view(num_max_tokens_per_rank)
        )

    def destroy(self) -> None:
        self.handle = None
        self.buffer = None
        self.group = None
        self.buffer_ptrs_cpu = None
        self.gathered_y = None
        self.x = None
        self.x_sf = None
        self.topk_idx = None
        self.topk_weights = None
        self.l1_acts = None
        self.l1_acts_sf = None
        self.l2_acts = None
        self.l2_acts_sf = None
        self.x_scales = None


def _ergo_megamoe_buffer_cache() -> dict[tuple, ErgoMegaMoESymmBuffer]:
    return get_resources().buffers.setdefault(_ERGO_MEGAMOE_BUFFER_KEY, {})


def destroy_ergo_megamoe_buffers() -> None:
    buffers = get_resources().buffers.pop(_ERGO_MEGAMOE_BUFFER_KEY, None)
    if not buffers:
        return
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        torch.cuda.synchronize()
    for buf in buffers.values():
        buf.destroy()
    buffers.clear()


def ergo_megamoe_token_cap() -> int:
    if envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.is_set():
        return envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    return DEFAULT_ERGO_MEGAMOE_MAX_TOKENS_PER_RANK


def ergo_megamoe_buffer(module: ErgoMoEFeedForward) -> ErgoMegaMoESymmBuffer:
    # lazy: deep_gemm is an optional SM90/SM100 dependency.
    import deep_gemm

    experts = module.experts
    group = get_parallel().moe_ep_group.device_group
    num_max_tokens = ergo_megamoe_token_cap()
    hidden = module.gate_kernel.shape[1]
    intermediate_hidden = experts.intermediate_size_per_partition
    mma_type = _mega_moe_mma_type(experts)
    cache = _ergo_megamoe_buffer_cache()

    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
        num_sms = deep_gemm.get_num_sms()
        key = (
            id(group),
            num_max_tokens,
            experts.num_experts,
            experts.top_k,
            hidden,
            intermediate_hidden,
            mma_type,
            num_sms,
        )
        buf = cache.get(key)
        if buf is None:
            buf = ErgoMegaMoESymmBuffer(
                group,
                experts.num_experts,
                num_max_tokens,
                experts.top_k,
                hidden,
                intermediate_hidden,
                num_sms=num_sms,
                mma_type=mma_type,
            )
            cache[key] = buf
            if is_sm100_supported():
                _destroy_mega_moe_localizer()
    return buf


def allocate_ergo_megamoe_buffers(
    model: torch.nn.Module,
) -> dict[int, ErgoMegaMoESymmBuffer]:
    # lazy: avoid circular import between mega_moe.py and ergo.py.
    from sglang.srt.models.ergo import ErgoMoEFeedForward

    buffers: dict[int, ErgoMegaMoESymmBuffer] = {}
    for module in model.modules():
        if (
            isinstance(module, ErgoMoEFeedForward)
            and module.use_megamoe
            and is_mega_moe_experts_ready(module.experts)
        ):
            buf = ergo_megamoe_buffer(module)
            buffers[id(buf)] = buf
    return buffers


def forward_ergo_megamoe(
    module: ErgoMoEFeedForward,
    hidden_states: torch.Tensor,
    *,
    global_num_tokens: Optional[int],
) -> torch.Tensor:
    # lazy: deep_gemm is an optional SM90/SM100 dependency.
    import deep_gemm

    experts = module.experts
    num_tokens, hidden_size = hidden_states.shape
    top_k = experts.top_k
    buf = ergo_megamoe_buffer(module)

    if num_tokens > 0:
        router_logits = module.compute_router_logits(hidden_states)
        topk_output = module.topk_router(hidden_states, router_logits)
        topk_ids = topk_output.topk_ids.to(torch.int32)
        topk_weights = topk_output.topk_weights.to(torch.float32)
    else:
        topk_ids = hidden_states.new_empty((0, top_k), dtype=torch.int32)
        topk_weights = hidden_states.new_empty((0, top_k), dtype=torch.float32)

    mega_moe_pre_dispatch(
        hidden_states,
        topk_ids,
        topk_weights,
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        quant_group_size=32,
        copy_topk=True,
        topk_weight_scale=1.0,
    )

    y = torch.empty(
        (max(num_tokens, 1), hidden_size),
        dtype=torch.bfloat16,
        device=hidden_states.device,
    )
    enable_pdl = bool(deep_gemm.get_pdl()) if hasattr(deep_gemm, "get_pdl") else False

    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
        fp8_fp4_relu2_mega_moe(
            y,
            experts.mega_l1_weights,
            experts.mega_l2_weights,
            buf,
            num_sms=deep_gemm.get_num_sms(),
            post_expert_norm=True,
            post_expert_norm_weight=module.expert_output_norm.scale,
            post_expert_norm_eps=module.rms_norm_eps,
            global_num_tokens=global_num_tokens,
            broadcast_y=False,
            enable_pdl=enable_pdl,
        )
    return y[:num_tokens]
