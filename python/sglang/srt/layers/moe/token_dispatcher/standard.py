from __future__ import annotations

from typing import TYPE_CHECKING, NamedTuple, Optional, Tuple

import torch

from sglang.kernels.ops.moe.map_local_experts import map_topk_ids_to_local_experts
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs as _envs
from sglang.srt.layers.dp_attention import (
    get_dp_global_num_tokens,
    get_local_dp_buffer,
    is_allocation_symmetric,
    is_dp_max_padding,
    mask_dp_pad_moe_topk_ids,
    mask_zero_hidden_moe_topk_ids,
)
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.base import (
    BaseDispatcher,
    CombineInput,
    CombineInputFormat,
    DispatchOutput,
    DispatchOutputFormat,
)
from sglang.srt.layers.moe.topk import (
    StandardTopKOutput,
    StandardTopKOutputLocalMapped,
    TopKOutput,
    TopKOutputChecker,
)
from sglang.srt.layers.moe.utils import (
    get_moe_runner_backend,
    should_use_flashinfer_cutlass_moe_fp4_allgather,
)
from sglang.srt.runtime_context import get_exec, get_lora, get_parallel
from sglang.srt.utils.device import get_device, is_cuda, is_hip

_is_cuda = is_cuda()

_MASK_DP_PAD_MOE = _envs.SGLANG_OPT_MASK_DP_PAD_MOE.get()
_MASK_DP_PAD_TOPK_HIP = is_hip() and _envs.SGLANG_HIP_DP_MASK_PAD_TOPK.get()

if TYPE_CHECKING:
    from sglang.srt.layers.moe.utils import MoeRunnerBackendLike


try:
    from flashinfer import (
        nvfp4_block_scale_interleave as nvfp4_block_scale_interleave_flashinfer,
    )

    from sglang.srt.layers.quantization.fp4_utils import (
        fp4_quantize as fp4_quantize_flashinfer,
    )
except ImportError:
    fp4_quantize_flashinfer = None
    nvfp4_block_scale_interleave_flashinfer = None


class GatheredMxfp8Scale(NamedTuple):
    """pre_quant_input whose ``hidden_states`` are already MXFP8 (fp8) rows: their
    group-32 e8m0 scales, carried as ``hidden_states_scale``."""

    scale: torch.Tensor


class StandardDispatchOutput(NamedTuple):
    """Standard dispatch output."""

    hidden_states: torch.Tensor
    hidden_states_scale: Optional[torch.Tensor]
    topk_output: TopKOutput
    # Pre-quantized activation for ``hidden_states``, which itself stays bf16:
    # either a (q, scale) pair (per-token-group-128 fp8, q rows padded to a
    # multiple of 4) or an ``Mxfp8RoutedInputPreQuant``.
    hidden_states_pre_quant: Optional[Tuple] = None

    @property
    def format(self) -> DispatchOutputFormat:
        return DispatchOutputFormat.STANDARD


assert isinstance(StandardDispatchOutput, DispatchOutput)


class StandardCombineInput(NamedTuple):
    """Standard combine input."""

    hidden_states: torch.Tensor
    # With no_combine_rows: hidden_states holds the runner's expert-sorted rows and
    # this [num_tokens, top_k] int32 maps each route to its row (-1: not on this rank).
    route_index: Optional[torch.Tensor] = None

    @property
    def format(self) -> CombineInputFormat:
        return CombineInputFormat.STANDARD


assert isinstance(StandardCombineInput, CombineInput)


def _map_topk_ids_to_local_experts(
    topk_ids: torch.Tensor,
    local_expert_mapping: torch.Tensor,
    *,
    use_triton: Optional[bool] = None,
) -> torch.Tensor:
    """Map global expert ids while preserving the ``-1`` drop sentinel."""
    allow_triton = (
        not _envs.SGLANG_DISABLE_FUSED_EP_REMAP.get()
        if use_triton is None
        else use_triton
    )
    if (
        _is_cuda
        and topk_ids.is_cuda
        and topk_ids.is_contiguous()
        and local_expert_mapping.is_contiguous()
        and allow_triton
    ):
        return map_topk_ids_to_local_experts(
            topk_ids=topk_ids,
            local_expert_mapping=local_expert_mapping,
        )
    return torch.where(
        topk_ids < 0,
        -1,
        local_expert_mapping[topk_ids.clamp_min(0)],
    )


def _keeps_global_expert_ids(backend: Optional[MoeRunnerBackendLike]) -> bool:
    return backend is not None and (
        backend.is_flashinfer_cutlass()
        or backend.is_flashinfer_cutedsl()
        or backend.is_flashinfer_trtllm()
        or backend.is_flashinfer_trtllm_routed()
        or backend.is_hpc_ops()
        or backend.is_flashinfer_megamoe()
        or backend.is_flashinfer_mxfp4()
    )


class StandardDispatcher(BaseDispatcher):
    _disable_fused_ep_remap: bool = False
    _interleaved_experts: bool = False
    _default_local_expert_mapping: Optional[torch.Tensor] = None

    def __init__(self, moe_runner_config: MoeRunnerConfig):
        super().__init__()
        self.moe_ep_size = get_parallel().moe_ep_size
        backend = moe_runner_config.runner_backend
        self.runner_backend = backend
        self.enable_flashinfer_cutlass_moe = (
            backend is not None and backend.is_flashinfer_cutlass()
        )
        self.use_aiter_moe_runner = backend is not None and backend.is_aiter()
        # Decided once for the layer this dispatcher is built for.
        self.fp4_allgather = should_use_flashinfer_cutlass_moe_fp4_allgather()
        self.skip_local_expert_mapping = _keeps_global_expert_ids(backend)
        if (
            self.moe_ep_size > 1
            and (
                _keeps_global_expert_ids(get_moe_runner_backend())
                != self.skip_local_expert_mapping
            )
            and (get_lora().enable_lora or get_lora().lora_paths)
        ):
            raise ValueError(
                "LoRA with expert parallelism requires the layer's MoE runner "
                "to use the requested runner's expert-ID convention."
            )
        self.num_experts = moe_runner_config.num_experts
        self.num_local_experts = moe_runner_config.num_local_experts
        self.num_local_shared_experts = moe_runner_config.num_fused_shared_experts
        self.num_local_routed_experts = (
            self.num_local_experts - self.num_local_shared_experts
        )
        self.moe_ep_rank = get_parallel().moe_ep_rank
        self._disable_fused_ep_remap = _envs.SGLANG_DISABLE_FUSED_EP_REMAP.get()
        self._interleaved_experts = (
            _envs.SGLANG_ENABLE_EP_INTERLEAVED_EXPERTS.get()
            and get_moe_a2a_backend().is_none()
            and not self.skip_local_expert_mapping
            and get_exec().moe.ep_join_mode != "scale"
        )
        self.local_expert_mapping = None
        self._default_local_expert_mapping: Optional[torch.Tensor] = None
        self.expert_mask_gpu = None

    @property
    def prebuild_pending(self) -> bool:
        # Not for aiter, whose expert_mask_gpu follows the mapping;
        # the lazy build skips both for non-standard top-k, known only at dispatch.
        return (
            self.moe_ep_size > 1
            and not self.skip_local_expert_mapping
            and not self.use_aiter_moe_runner
            and self.local_expert_mapping is None
        )

    def prebuild(self) -> None:
        if self.prebuild_pending:
            self._ensure_local_expert_mapping()

    def _build_local_expert_mapping(self) -> torch.Tensor:
        # Global expert id -> local slot, -1 for experts held elsewhere;
        # fused shared experts take the last ids, behind the routed slots.
        device = get_device()
        routed = self.num_local_routed_experts
        mapping = torch.full((self.num_experts,), -1, dtype=torch.int32, device=device)
        if self._interleaved_experts:
            mapping[self.moe_ep_rank : routed * self.moe_ep_size : self.moe_ep_size] = (
                torch.arange(0, routed, dtype=torch.int32, device=device)
            )
        else:
            mapping[self.moe_ep_rank * routed : (self.moe_ep_rank + 1) * routed] = (
                torch.arange(0, routed, dtype=torch.int32, device=device)
            )
        if self.num_local_shared_experts > 0:
            mapping[-self.num_local_shared_experts :] = torch.arange(
                routed,
                routed + self.num_local_shared_experts,
                dtype=torch.int32,
                device=device,
            )
        return mapping

    def _ensure_local_expert_mapping(self) -> None:
        if self.local_expert_mapping is None:
            self._default_local_expert_mapping = None
        if (
            self.moe_ep_size <= 1
            or self.skip_local_expert_mapping
            or self.local_expert_mapping is not None
        ):
            return
        mapping = self._build_local_expert_mapping()
        self._default_local_expert_mapping = mapping
        self.local_expert_mapping = mapping

    def dispatch(
        self, hidden_states: torch.Tensor, topk_output: TopKOutput
    ) -> StandardDispatchOutput:

        needs_dp_allgather = self.fp4_allgather
        use_fp4_payload = (
            needs_dp_allgather
            and self.enable_flashinfer_cutlass_moe
            and self.quant_config.get("input_global_scale") is not None
        )
        if needs_dp_allgather and not use_fp4_payload:
            if TopKOutputChecker.format_is_bypassed(topk_output):
                topk_output = topk_output.to_standard()
            topk_weights, topk_ids, hidden_states = get_parallel().tp_group.all_gatherv(
                [topk_output.topk_weights, topk_output.topk_ids, hidden_states],
                sizes=get_dp_global_num_tokens(),
            )
            topk_output = StandardTopKOutput(
                topk_weights, topk_ids, topk_output.router_logits
            )
            hidden_states_scale = None
        elif needs_dp_allgather:
            # all-gather fp4 hidden states
            if (
                fp4_quantize_flashinfer is None
                or nvfp4_block_scale_interleave_flashinfer is None
            ):
                raise RuntimeError(
                    "FlashInfer fp4_quantize and nvfp4_block_scale_interleave "
                    "are required for the flashinfer_cutlass FP4 all-gather "
                    "path."
                )
            global_scale = self.quant_config.get("input_global_scale", None)
            assert global_scale is not None, "input_global_scale is not set"
            topk_weights, topk_ids = topk_output.topk_weights, topk_output.topk_ids

            # Quantize before comm, swizzle after.
            with use_symmetric_memory(
                get_parallel().tp_group, disabled=not is_allocation_symmetric()
            ):
                if hidden_states.shape[0] > 0:
                    x, x_sf = fp4_quantize_flashinfer(
                        hidden_states, global_scale, is_sf_swizzled_layout=False
                    )
                else:
                    x_col = hidden_states.shape[1]
                    x = torch.zeros(
                        0, x_col // 2, dtype=torch.uint8, device=hidden_states.device
                    )
                    x_sf = torch.zeros(
                        0, x_col // 16, dtype=torch.uint8, device=hidden_states.device
                    )
            topk_weights, topk_ids, x, x_sf = get_parallel().tp_group.all_gatherv(
                [topk_weights, topk_ids, x, x_sf], sizes=get_dp_global_num_tokens()
            )
            # TODO: fuse into cutlass moe
            x_sf = nvfp4_block_scale_interleave_flashinfer(x_sf)

            hidden_states = x
            hidden_states_scale = x_sf
            topk_output = StandardTopKOutput(
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                router_logits=topk_output.router_logits,  # never tested
            )
        else:
            hidden_states_scale = None

        if TopKOutputChecker.format_is_standard(topk_output):
            self._ensure_local_expert_mapping()

        has_custom_mapping = (
            self.local_expert_mapping is not None
            and self.local_expert_mapping is not self._default_local_expert_mapping
        )
        if isinstance(topk_output, StandardTopKOutputLocalMapped):
            if has_custom_mapping:
                raise ValueError(
                    "StandardDispatcher received StandardTopKOutputLocalMapped with a "
                    "custom local_expert_mapping; set "
                    "TopKConfig.use_custom_local_expert_mapping=True so the router "
                    "preserves global expert IDs."
                )
            if not self.skip_local_expert_mapping and not self.use_aiter_moe_runner:
                if _MASK_DP_PAD_MOE and is_dp_max_padding():
                    mask_dp_pad_moe_topk_ids(topk_output.topk_ids)
                return StandardDispatchOutput(
                    hidden_states=hidden_states,
                    hidden_states_scale=hidden_states_scale,
                    topk_output=topk_output,
                )

        if self.local_expert_mapping is not None and not self.skip_local_expert_mapping:
            if self.use_aiter_moe_runner and self.expert_mask_gpu is None:
                self.expert_mask_gpu = (
                    (
                        (self.local_expert_mapping >= 0)
                        & (self.local_expert_mapping < self.num_local_experts)
                    )
                    .to(torch.int32)
                    .to(device="cuda")
                )
            if (
                self.use_aiter_moe_runner
                and _MASK_DP_PAD_TOPK_HIP
                and is_dp_max_padding()
                and TopKOutputChecker.format_is_standard(topk_output)
            ):
                # Any routed id outside this rank's local range is masked off by
                # expert_mask_gpu; aiter's sort reads the mask unchecked, so -1 is unsafe.
                pad_id = 0 if self.moe_ep_rank > 0 else self.num_local_routed_experts
                mask_zero_hidden_moe_topk_ids(
                    hidden_states, topk_output.topk_ids, pad_id
                )
            elif not self.use_aiter_moe_runner:
                if TopKOutputChecker.format_is_standard(topk_output):
                    topk_ids_local = _map_topk_ids_to_local_experts(
                        topk_ids=topk_output.topk_ids,
                        local_expert_mapping=self.local_expert_mapping,
                        use_triton=not self._disable_fused_ep_remap,
                    )
                    # Drop dp-attention MAX_LEN pad rows from the dispatch:
                    # pad rows carry stale hidden through the router and
                    # their expert outputs are discarded downstream — pure
                    # wasted compute (and a masked-grouped-GEMM workspace
                    # blow-up when they collide on the same top-k). -1 is the
                    # drop sentinel both the triton and deep_gemm runners honor.
                    if _MASK_DP_PAD_MOE and is_dp_max_padding():
                        mask_dp_pad_moe_topk_ids(topk_ids_local)
                    topk_output = topk_output._replace(topk_ids=topk_ids_local)

        return StandardDispatchOutput(
            hidden_states=hidden_states,
            hidden_states_scale=hidden_states_scale,
            topk_output=topk_output,
        )

    def combine(self, combine_input: StandardCombineInput) -> torch.Tensor:
        hidden_states = combine_input.hidden_states
        if self.fp4_allgather:
            hidden_states, global_hidden_states = (
                get_local_dp_buffer(get_parallel().tp_group),
                hidden_states,
            )
            get_parallel().tp_group.reduce_scatterv(
                global_hidden_states,
                output=hidden_states,
                sizes=get_dp_global_num_tokens(),
            )
        return hidden_states
