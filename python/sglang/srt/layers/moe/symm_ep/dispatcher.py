"""SymmEP token dispatcher implementing SGLang's :class:`BaseDispatcher` interface."""

from __future__ import annotations

from typing import Optional

import msgspec
import torch
from torch.distributed import ProcessGroup

from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.symm_ep.communicator import (
    DEFAULT_SYMM_EP_LANE,
    DRAFT_SYMM_EP_LANE,
    SymmEPCommunicator,
    SymmEPConfig,
)
from sglang.srt.layers.moe.token_dispatcher.base import BaseDispatcher
from sglang.srt.layers.moe.token_dispatcher.standard import (
    StandardCombineInput,
    StandardDispatchOutput,
)
from sglang.srt.layers.moe.topk import (
    StandardTopKOutput,
    TopKOutput,
    TopKOutputChecker,
)
from sglang.srt.layers.moe.utils import uses_speculative_a2a_workspace

DEFAULT_SYMM_EP_MAX_TOKENS_PER_RANK = envs.SGLANG_SYMM_EP_MAX_TOKENS_PER_RANK.default


class _ActiveDispatchState(msgspec.Struct, frozen=True, kw_only=True):
    orig_topk_ids: torch.Tensor
    orig_topk_weights: torch.Tensor
    recv_topk_ids: torch.Tensor
    recv_active_mask: torch.Tensor


class SymmEPDispatcher(BaseDispatcher):
    """Zero-dependency NVLink P2P + NVLS symmetric-memory MoE EP dispatcher.

    Emits :class:`StandardDispatchOutput` with local-expert-filtered ``topk_ids``
    (and pre-quantized FP8 block-128 ``(q, scale)`` via ``hidden_states_pre_quant``
    when FP8 dispatch is enabled), so standard MoE runners (Triton, DeepGEMM) consume
    dispatched activations directly without extra quantization or expert remapping.

    Collective contract: every EP rank in ``group`` MUST invoke ``dispatch()`` and
    ``combine()`` with the exact same local token count ``M = hidden_states.shape[0]``
    (under DP attention, ``dp_attention.py`` enforces ``DpPaddingMode.MAX_LEN`` and
    uniform buckets via ``require_mlp_tp_gather()``). Batches with
    ``M <= max_tokens_per_rank`` run on the zero-overhead single-launch path; larger
    batches (e.g. prefill) are transparently chunked across consecutive epochs on the
    same compact ``max_tokens_per_rank`` symmetric workspace slab.
    """

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        moe_runner_config: MoeRunnerConfig,
        *,
        max_tokens_per_rank: Optional[int] = None,
        lane: Optional[str] = None,
        use_fp8: Optional[bool] = None,
        allow_routes_combine: bool = False,
        semaphores: int = 128,
    ) -> None:
        super().__init__()
        resolved_max_tokens = (
            envs.SGLANG_SYMM_EP_MAX_TOKENS_PER_RANK.get()
            if max_tokens_per_rank is None
            else max_tokens_per_rank
        )
        if resolved_max_tokens is None or resolved_max_tokens <= 0:
            raise ValueError(
                "SymmEPDispatcher requires max_tokens_per_rank > 0, "
                f"got {resolved_max_tokens}."
            )
        self.group = group
        self.device = device
        self.runner_backend = moe_runner_config.runner_backend
        self.moe_runner_config = moe_runner_config
        self.num_experts = moe_runner_config.num_experts
        self.num_local_experts = moe_runner_config.num_local_experts
        self.hidden_size = moe_runner_config.hidden_size
        self.top_k = moe_runner_config.top_k
        self.max_tokens_per_rank = int(resolved_max_tokens)
        self._explicit_use_fp8 = use_fp8
        self._active_state: Optional[_ActiveDispatchState] = None

        resolved_lane = lane
        if resolved_lane is None:
            resolved_lane = (
                DRAFT_SYMM_EP_LANE
                if uses_speculative_a2a_workspace()
                else DEFAULT_SYMM_EP_LANE
            )

        self.communicator = SymmEPCommunicator(
            group=group,
            device=device,
            config=SymmEPConfig(
                max_tokens_per_rank=self.max_tokens_per_rank,
                hidden_size=self.hidden_size,
                top_k=self.top_k,
                num_experts=self.num_experts,
                lane=resolved_lane,
                allow_bf16_dispatch=True,
                allow_routes_combine=allow_routes_combine,
                semaphores=semaphores,
            ),
        )

    @property
    def prebuild_pending(self) -> bool:
        return not self.communicator.finalized

    def prebuild(self) -> None:
        self.communicator.finalize()

    def _should_use_fp8_dispatch(self) -> bool:
        if self._explicit_use_fp8 is not None:
            return self._explicit_use_fp8
        qcfg = self.quant_config or {}
        if qcfg.get("weight_dtype") != torch.float8_e4m3fn:
            return False
        if qcfg.get("use_mxfp8", False):
            return False
        if tuple(qcfg.get("weight_block_size") or ()) != (128, 128):
            return False
        if qcfg.get("scale_fmt") == "ue8m0":
            return False
        if self.hidden_size % 128 != 0:
            return False
        return True

    def _dispatch_fp8_b128(
        self,
        hidden_states: torch.Tensor,
        orig_topk_ids: torch.Tensor,
        orig_topk_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m = hidden_states.shape[0]
        cap = self.max_tokens_per_rank
        if m <= cap:
            return self.communicator.dispatch_fp8_b128(
                hidden_states, orig_topk_ids, orig_topk_weights
            )

        ep = self.communicator.world_size
        hidden_size = hidden_states.shape[1]
        num_groups = hidden_size // 128
        top_k = orig_topk_ids.shape[1]
        device = hidden_states.device

        recv_q = torch.empty(
            (ep, m, hidden_size), dtype=torch.float8_e4m3fn, device=device
        )
        recv_s = torch.empty((ep, m, num_groups), dtype=torch.float32, device=device)
        recv_ids = torch.empty((ep, m, top_k), dtype=torch.int32, device=device)
        recv_w = torch.empty((ep, m, top_k), dtype=torch.float32, device=device)
        recv_mask = torch.empty((ep, m), dtype=torch.uint8, device=device)

        for start in range(0, m, cap):
            end = min(start + cap, m)
            chunk_m = end - start
            cq, cs, cids, cw, cmask = self.communicator.dispatch_fp8_b128(
                hidden_states[start:end],
                orig_topk_ids[start:end],
                orig_topk_weights[start:end],
            )
            recv_q[:, start:end, :] = cq.view(ep, chunk_m, hidden_size)
            recv_s[:, start:end, :] = cs.view(ep, chunk_m, num_groups)
            recv_ids[:, start:end, :] = cids.view(ep, chunk_m, top_k)
            recv_w[:, start:end, :] = cw.view(ep, chunk_m, top_k)
            recv_mask[:, start:end] = cmask.view(ep, chunk_m)

        return (
            recv_q.view(ep * m, hidden_size),
            recv_s.view(ep * m, num_groups),
            recv_ids.view(ep * m, top_k),
            recv_w.view(ep * m, top_k),
            recv_mask.view(ep * m),
        )

    def _dispatch_bf16(
        self,
        hidden_states: torch.Tensor,
        orig_topk_ids: torch.Tensor,
        orig_topk_weights: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        m = hidden_states.shape[0]
        cap = self.max_tokens_per_rank
        if m <= cap:
            return self.communicator.dispatch_bf16(
                hidden_states, orig_topk_ids, orig_topk_weights
            )

        ep = self.communicator.world_size
        hidden_size = hidden_states.shape[1]
        top_k = orig_topk_ids.shape[1]
        device = hidden_states.device

        recv_x = torch.empty((ep, m, hidden_size), dtype=torch.bfloat16, device=device)
        recv_ids = torch.empty((ep, m, top_k), dtype=torch.int32, device=device)
        recv_w = torch.empty((ep, m, top_k), dtype=torch.float32, device=device)
        recv_mask = torch.empty((ep, m), dtype=torch.uint8, device=device)

        for start in range(0, m, cap):
            end = min(start + cap, m)
            chunk_m = end - start
            cx, cids, cw, cmask = self.communicator.dispatch_bf16(
                hidden_states[start:end],
                orig_topk_ids[start:end],
                orig_topk_weights[start:end],
            )
            recv_x[:, start:end, :] = cx.view(ep, chunk_m, hidden_size)
            recv_ids[:, start:end, :] = cids.view(ep, chunk_m, top_k)
            recv_w[:, start:end, :] = cw.view(ep, chunk_m, top_k)
            recv_mask[:, start:end] = cmask.view(ep, chunk_m)

        return (
            recv_x.view(ep * m, hidden_size),
            recv_ids.view(ep * m, top_k),
            recv_w.view(ep * m, top_k),
            recv_mask.view(ep * m),
        )

    def dispatch(
        self, hidden_states: torch.Tensor, topk_output: TopKOutput
    ) -> StandardDispatchOutput:
        if self._active_state is not None:
            raise RuntimeError(
                "SymmEPDispatcher.dispatch() called while a previous dispatch has not "
                "been combined."
            )
        if hidden_states.dtype != torch.bfloat16:
            raise TypeError(
                f"SymmEPDispatcher requires BF16 hidden_states, got {hidden_states.dtype}."
            )
        if TopKOutputChecker.format_is_bypassed(topk_output):
            topk_output = topk_output.to_standard()
        if not TopKOutputChecker.format_is_standard(topk_output):
            raise TypeError(
                "SymmEPDispatcher requires materialized top-k routing, got "
                f"{type(topk_output).__name__}."
            )

        orig_topk_ids = (
            topk_output.topk_ids
            if topk_output.topk_ids.dtype == torch.int32
            else topk_output.topk_ids.to(torch.int32)
        )
        orig_topk_weights = (
            topk_output.topk_weights
            if topk_output.topk_weights.dtype == torch.float32
            else topk_output.topk_weights.to(torch.float32)
        )

        if self._should_use_fp8_dispatch():
            recv_q, recv_s, recv_ids, recv_w, recv_mask = self._dispatch_fp8_b128(
                hidden_states, orig_topk_ids, orig_topk_weights
            )
            # StandardDispatchOutput carries pre-quantized FP8 in hidden_states_pre_quant
            # while hidden_states retains BF16 shape/dtype metadata for runner output buffers.
            out_placeholder = torch.empty(
                recv_q.shape, dtype=torch.bfloat16, device=hidden_states.device
            )
            dispatch_out = StandardDispatchOutput(
                hidden_states=out_placeholder,
                hidden_states_scale=recv_s,
                topk_output=StandardTopKOutput(
                    recv_w, recv_ids, topk_output.router_logits
                ),
                hidden_states_pre_quant=(recv_q, recv_s),
            )
        else:
            recv_x, recv_ids, recv_w, recv_mask = self._dispatch_bf16(
                hidden_states, orig_topk_ids, orig_topk_weights
            )
            dispatch_out = StandardDispatchOutput(
                hidden_states=recv_x,
                hidden_states_scale=None,
                topk_output=StandardTopKOutput(
                    recv_w, recv_ids, topk_output.router_logits
                ),
                hidden_states_pre_quant=None,
            )

        self._active_state = _ActiveDispatchState(
            orig_topk_ids=orig_topk_ids,
            orig_topk_weights=orig_topk_weights,
            recv_topk_ids=recv_ids,
            recv_active_mask=recv_mask,
        )
        return dispatch_out

    def combine(
        self,
        combine_input: StandardCombineInput,
        *,
        routed_scaling_factor: float = 1.0,
    ) -> torch.Tensor:
        state = self._active_state
        if state is None:
            raise RuntimeError(
                "SymmEPDispatcher.combine() requires a matching active dispatch()."
            )
        hidden_states = combine_input.hidden_states
        if hidden_states.dtype != torch.bfloat16:
            raise TypeError(
                f"SymmEPDispatcher.combine() requires BF16 input, got {hidden_states.dtype}."
            )
        m = state.orig_topk_ids.shape[0]
        cap = self.max_tokens_per_rank
        ep = self.communicator.world_size
        try:
            if hidden_states.ndim == 2:
                if m <= cap:
                    return self.communicator.combine_bf16(
                        hidden_states,
                        state.orig_topk_ids,
                        state.recv_active_mask,
                        routed_scaling_factor=routed_scaling_factor,
                    )
                hidden_size = hidden_states.shape[1]
                out = torch.empty(
                    (m, hidden_size),
                    dtype=torch.bfloat16,
                    device=hidden_states.device,
                )
                local_view = hidden_states.reshape(ep, m, hidden_size)
                mask_view = state.recv_active_mask.view(ep, m)
                for start in range(0, m, cap):
                    end = min(start + cap, m)
                    chunk_m = end - start
                    out[start:end] = self.communicator.combine_bf16(
                        local_view[:, start:end, :]
                        .contiguous()
                        .view(ep * chunk_m, hidden_size),
                        state.orig_topk_ids[start:end],
                        mask_view[:, start:end].contiguous().view(ep * chunk_m),
                        routed_scaling_factor=routed_scaling_factor,
                    )
                return out
            if hidden_states.ndim == 3:
                if m <= cap:
                    return self.communicator.combine_routes_bf16(
                        hidden_states,
                        state.orig_topk_ids,
                        state.orig_topk_weights,
                        state.recv_topk_ids,
                        routed_scaling_factor=routed_scaling_factor,
                    )
                top_k = hidden_states.shape[1]
                hidden_size = hidden_states.shape[2]
                out = torch.empty(
                    (m, hidden_size),
                    dtype=torch.bfloat16,
                    device=hidden_states.device,
                )
                local_view = hidden_states.reshape(ep, m, top_k, hidden_size)
                recv_ids_view = state.recv_topk_ids.view(ep, m, top_k)
                for start in range(0, m, cap):
                    end = min(start + cap, m)
                    chunk_m = end - start
                    out[start:end] = self.communicator.combine_routes_bf16(
                        local_view[:, start:end, :, :]
                        .contiguous()
                        .view(ep * chunk_m, top_k, hidden_size),
                        state.orig_topk_ids[start:end],
                        state.orig_topk_weights[start:end],
                        recv_ids_view[:, start:end, :]
                        .contiguous()
                        .view(ep * chunk_m, top_k),
                        routed_scaling_factor=routed_scaling_factor,
                    )
                return out
            raise ValueError(
                "SymmEPDispatcher.combine() expects 2D [EP*M, H] or 3D [EP*M, K, H] "
                f"hidden_states, got shape {tuple(hidden_states.shape)}."
            )
        finally:
            self._active_state = None
