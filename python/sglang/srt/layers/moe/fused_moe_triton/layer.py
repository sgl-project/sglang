# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted from https://github.com/vllm-project/vllm/blob/a6221a144af772fd1a68fe7e627935dc53e81738/vllm/model_executor/layers/fused_moe/layer.py

import inspect
import logging
from enum import Enum
from functools import cached_property
from typing import Dict, List, Optional, Tuple

import torch
from torch.nn.parameter import UninitializedParameter

from sglang.srt.batch_overlap.single_batch_overlap import DownGemmOverlapArgs
from sglang.srt.batch_overlap.two_batch_overlap import MaybeTboDeepEPDispatcher
from sglang.srt.configs.moe_model_registry import model_requires_fp32_silu_mul
from sglang.srt.distributed import (
    tensor_model_parallel_all_reduce,
)
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
from sglang.srt.layers.dp_attention import is_allocation_symmetric
from sglang.srt.layers.moe import (
    MoeRunnerConfig,
    get_deepep_mode,
    get_moe_a2a_backend,
    get_moe_ascend_ops_config,
    get_moe_runner_backend,
)
from sglang.srt.layers.moe.ep_to_tp_transform import (
    is_load_tp_by_experts_enabled,
)
from sglang.srt.layers.moe.kt_ep_wrapper import (
    KTEPWrapperMethod,
    create_kt_config_from_server_args,
)
from sglang.srt.layers.moe.token_dispatcher import CombineInput, DispatchOutput
from sglang.srt.layers.moe.token_dispatcher.ascend_ops import AscendOpsDispatcher
from sglang.srt.layers.moe.token_dispatcher.base import BaseDispatcher
from sglang.srt.layers.moe.token_dispatcher.deepep_v2 import DeepEPv2Dispatcher
from sglang.srt.layers.moe.token_dispatcher.flashinfer import FlashinferDispatcher
from sglang.srt.layers.moe.token_dispatcher.standard import (
    GatheredMxfp8Scale,
    StandardDispatcher,
)
from sglang.srt.layers.moe.topk import (
    BypassedTopKOutput,
    StandardTopKOutput,
    TopKConfig,
    TopKOutput,
    TopKOutputChecker,
)
from sglang.srt.layers.moe.utils import (
    DispatcherOutputDtype,
    RoutingMethodType,
    get_deepep_v2_dispatcher_output_dtype,
    has_per_rank_fused_shared_slots,
    is_draft_moe_model,
    is_w4a4_mxfp4_megamoe_enabled,
    uses_per_rank_fused_shared_slots,
)
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    QuantizationConfig,
)
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsFusedMoEMethod,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsMxInt4MoE,
)
from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod
from sglang.srt.layers.quantization.fp8_utils import quantize_block_fp8_weight_to_mxfp4
from sglang.srt.layers.quantization.minimax_m3_nvfp4 import MiniMaxM3Nvfp4MoE
from sglang.srt.layers.quantization.modelopt_quant import ModelOptNvFp4FusedMoEMethod
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    get_tc_piecewise_forward_context,
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.model_loader.weight_utils import narrow_padded_param_and_loaded_weight
from sglang.srt.runtime_context import (
    get_exec,
    get_global_dwdp_manager,
    get_parallel,
    get_server_args,
    process_model_config,
)
from sglang.srt.utils import (
    get_bool_env_var,
    is_cpu,
    is_hip,
    is_npu,
    is_sail,
    round_up,
)
from sglang.srt.utils.aiter import use_aiter
from sglang.srt.utils.custom_op import register_custom_op

_is_hip = is_hip()
_is_sail = is_sail()
_is_cpu = is_cpu()
_is_npu = is_npu()
_use_aiter = use_aiter()

# Log the deferred-finalize config at most once per process (rank). Different MoE
# layers can resolve to different quant methods, so print_info_once (keyed on the
# full message) would otherwise fire once per distinct quant method.
_deferred_finalize_info_logged = False


def _fuses_routed_scaling_factor_in_topk(quant_method, runner_backend) -> bool:
    # The LoRA MoE runner applies routed scaling in its own finalize.
    if runner_backend is not None and runner_backend.is_lora():
        return False
    return (
        getattr(quant_method, "fuse_routed_scaling_factor_in_topk", False)
        or (
            isinstance(quant_method, ModelOptNvFp4FusedMoEMethod)
            and (runner_backend is None or not runner_backend.is_marlin())
        )
        or (
            runner_backend is not None
            and (
                # Materialized TRT-LLM routes carry the final weights, including
                # when a quantization wrapper delegates to a layer-owned scheme.
                runner_backend.is_flashinfer_trtllm()
                or runner_backend.is_flashinfer_trtllm_routed()
                or isinstance(quant_method, Fp8MoEMethod)
                and runner_backend.is_cutlass()
            )
        )
    )


def _validate_gluon_quant_method(layer, quant_method) -> None:
    if not get_moe_runner_backend().is_gluon():
        return

    from sglang.srt.layers.moe.glm_mxfp4_gluon import (
        validate_gluon_quant_method,
    )

    validate_gluon_quant_method(layer, quant_method)


def _copy_weight_view_before_h2d(loaded_weight: torch.Tensor) -> torch.Tensor:
    """Copy a CPU tensor view into independent contiguous storage."""
    if loaded_weight.device.type != "cpu":
        return loaded_weight
    tensor_bytes = loaded_weight.numel() * loaded_weight.element_size()
    needs_copy = not (
        loaded_weight.is_contiguous()
        and loaded_weight.storage_offset() == 0
        and loaded_weight.untyped_storage().nbytes() == tensor_bytes
    )
    if not needs_copy:
        return loaded_weight
    return loaded_weight.clone(memory_format=torch.contiguous_format)


def _maybe_copy_weight_view_before_h2d(
    loaded_weight: torch.Tensor,
) -> torch.Tensor:
    if not envs.SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D.get():
        return loaded_weight
    return _copy_weight_view_before_h2d(loaded_weight)


def _shard_gguf_expert_weight(
    *,
    loaded_weight: torch.Tensor,
    shard_id: str,
    w2_weight_type: Optional[int],
    tp_size: int,
    tp_rank: int,
) -> torch.Tensor:
    # A GGUF expert is [out_features, packed in_features bytes]. Gate/up are
    # column-parallel and shard rows; down is row-parallel and shards the packed axis.
    if shard_id == "w2":
        from gguf import GGML_QUANT_SIZES

        shard_dim = 1
        block_size, type_size = GGML_QUANT_SIZES[w2_weight_type]
        # Quantized tensors arrive as raw bytes, F16 as elements.
        align = type_size if loaded_weight.dtype == torch.uint8 else block_size
    else:
        shard_dim = 0
        align = 1
    full_size = loaded_weight.size(shard_dim)
    if full_size % (tp_size * align) != 0:
        raise ValueError(
            f"GGUF expert {shard_id} with shape {tuple(loaded_weight.shape)} cannot "
            f"be split into {tp_size} TP shards of whole quant blocks."
        )
    shard_size = full_size // tp_size
    return loaded_weight.narrow(shard_dim, tp_rank * shard_size, shard_size).clone()


def _weight_layout_method(layer):
    """The method whose weight layout the loaders follow: the method a wrapper loads for
    (``weight_load_method``, set by paged experts) or the layer's own quant method."""
    return getattr(layer, "weight_load_method", None) or layer.quant_method


def _get_deepep_comm_group(a2a_backend):
    group = get_parallel().tp_group.device_group

    if a2a_backend.is_mori():
        group = get_parallel().tp_group

    elif _is_npu:
        group = get_parallel().moe_ep_group.device_group

    return group


def _validate_ascend_no_a2a_layout(moe_runner_config: MoeRunnerConfig) -> None:
    """Reject the one layout the Ascend no-A2A routing cannot express.

    The routing op indexes the checkpoint's full expert space, and the grouped
    matmuls consume that same range, so every rank must hold all experts.
    With ``ep_size > 1`` the community dispatcher rewrites the top-k ids to
    rank-local ones while the Ascend kernels would still index the global
    range; route that configuration to a backend that implements EP instead of
    silently mismatching experts.
    """
    if get_parallel().dwdp_size > 1:
        # DWDP collapses the EP view onto full weights after construction.
        return
    if moe_runner_config.num_local_experts == moe_runner_config.num_experts:
        return
    raise ValueError(
        "Expert parallelism (ep_size > 1) is not supported on Ascend NPU with "
        "--moe-a2a-backend none: that path runs the Ascend routing over the "
        "full expert range on every rank, but this layer holds "
        f"{moe_runner_config.num_local_experts} of "
        f"{moe_runner_config.num_experts} experts. Use "
        "--moe-a2a-backend deepep (or ascend_fuseep) for EP on NPU, or keep "
        "ep_size=1."
    )


def create_moe_dispatcher(
    moe_runner_config: MoeRunnerConfig,
    quant_method: FusedMoEMethodBase,
) -> BaseDispatcher:
    a2a_backend = get_moe_a2a_backend()
    if (
        a2a_backend.is_none()
        or a2a_backend.is_megamoe()
        or a2a_backend.is_flashinfer_megamoe()
        or a2a_backend.is_ascend_fuseep()
    ):
        # ascend_fuseep bypasses the dispatcher abstraction (see
        # forward_fuseep in hardware_backend/npu/moe/fuseep.py); a
        # StandardDispatcher is created but never invoked.
        # flashinfer_megamoe does its EP all-to-all inside the kernel, so the
        # dispatcher stays a pure noop passthrough.
        # On NPU the no-A2A path is this same dispatcher: the Ascend routing
        # (expert permutation with fused activation quantization, and the
        # weighted unpermute) runs in the MoE runner's permute hooks, see
        # moe_runner/ascend.py.
        if _is_npu and a2a_backend.is_none():
            _validate_ascend_no_a2a_layout(moe_runner_config)
        return StandardDispatcher(moe_runner_config)
    elif (
        a2a_backend.is_deepep()
        or a2a_backend.is_mooncake()
        or a2a_backend.is_mori()
        or a2a_backend.is_nixl()
        or a2a_backend.is_pplx()
    ):
        # A SAIL-only knob; every other platform keeps the upstream default.
        use_recv_hook = envs.SGLANG_SAIL_DEEPEP_RECV_HOOK.get() if _is_sail else True
        return MaybeTboDeepEPDispatcher(
            runner_backend=moe_runner_config.runner_backend,
            group=_get_deepep_comm_group(a2a_backend),
            router_topk=moe_runner_config.top_k,
            permute_fusion=True,
            num_experts=moe_runner_config.num_experts,
            num_local_experts=moe_runner_config.num_local_experts,
            hidden_size=moe_runner_config.hidden_size,
            params_dtype=moe_runner_config.params_dtype,
            deepep_mode=get_deepep_mode(),
            async_finish=True,
            return_recv_hook=use_recv_hook,
        )
    elif a2a_backend.is_deepep_v2():
        output_dtype = get_deepep_v2_dispatcher_output_dtype(
            _deepep_v2_experts_are_fp8(quant_method)
        )
        return DeepEPv2Dispatcher(
            group=get_parallel().tp_group.device_group,
            router_topk=moe_runner_config.top_k,
            num_experts=moe_runner_config.num_experts,
            num_local_experts=moe_runner_config.num_local_experts,
            hidden_size=moe_runner_config.hidden_size,
            params_dtype=moe_runner_config.params_dtype,
            use_fp8_dispatch=output_dtype is DispatcherOutputDtype.FP8,
            activation_scale_block_size=(
                32
                if isinstance(quant_method, Fp8MoEMethod) and quant_method.use_mxfp8
                else 128
            ),
        )
    elif a2a_backend.is_ascend_ops():
        return AscendOpsDispatcher(moe_runner_config, get_moe_ascend_ops_config())
    elif a2a_backend.is_flashinfer():
        return FlashinferDispatcher(
            group=get_parallel().tp_group.device_group,
            router_topk=moe_runner_config.top_k,
            num_experts=moe_runner_config.num_experts,
            num_local_experts=moe_runner_config.num_local_experts,
            hidden_size=moe_runner_config.hidden_size,
            moe_runner_config=moe_runner_config,
        )
    else:
        raise NotImplementedError(f"Unsupported a2a backend: {a2a_backend}")


class FusedMoeWeightScaleSupported(Enum):
    TENSOR = "tensor"
    CHANNEL = "channel"
    GROUP = "group"
    BLOCK = "block"


def _validate_hpc_ops_quant_method(quant_method) -> None:
    """--moe-runner-backend hpc_ops makes the standard dispatcher keep global
    expert ids for every MoE layer, so the resolved quant method must be the
    FP8 one the hpc_ops runner supports. Quant methods that never construct a
    MoeRunner (e.g. W4AFp8 calls its kernel directly from apply()) bypass the
    MoeRunner-level guard, so validate here at layer init.
    """
    if get_moe_runner_backend().is_hpc_ops() and not isinstance(
        quant_method, Fp8MoEMethod
    ):
        raise ValueError(
            "--moe-runner-backend hpc_ops only supports Fp8MoEMethod "
            "(FP8 blockwise or per-tensor MoE), but this layer selected "
            f"{type(quant_method).__name__}. Remove --moe-runner-backend "
            "hpc_ops for this model."
        )


def _deepep_v2_experts_are_fp8(quant_method) -> bool:
    # All other supported quantization methods are blockwise FP8.
    return not isinstance(quant_method, UnquantizedFusedMoEMethod)


def _validate_deepep_v2_quant_method(quant_method) -> None:
    """Validate the expert formats the DeepEP v2 adapter can feed."""
    if not get_moe_a2a_backend().is_deepep_v2():
        return

    if isinstance(quant_method, UnquantizedFusedMoEMethod):
        return

    from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod

    if isinstance(quant_method, Mxfp4MoEMethod) and quant_method.use_deep_gemm:
        return

    config = (
        quant_method.quant_config if isinstance(quant_method, Fp8MoEMethod) else None
    )
    reason = None
    if not isinstance(quant_method, Fp8MoEMethod):
        reason = f"selected {type(quant_method).__name__}"
    elif quant_method.is_fp4_expert:
        reason = "selected FP4 experts"
    elif list(quant_method.weight_block_size or []) != (
        [1, 32] if quant_method.use_mxfp8 else [128, 128]
    ):
        quant_format = "MXFP8 " if quant_method.use_mxfp8 else ""
        reason = f"has {quant_format}weight_block_size={quant_method.weight_block_size}"
    elif config.activation_scheme != "dynamic":
        reason = f"has activation_scheme={config.activation_scheme!r}"

    if reason is not None:
        raise ValueError(
            "--moe-a2a-backend deepep_v2 requires 128x128 blockwise FP8 or 1x32 MXFP8 "
            "experts with dynamic activation scaling, MXFP4 experts on the DeepGEMM "
            f"runner, or unquantized BF16 experts, but this layer {reason}. Use a compatible checkpoint or "
            "--moe-a2a-backend deepep."
        )


class FusedMoE(torch.nn.Module):
    """FusedMoE layer for MoE models.

    This layer contains both MergedColumnParallel weights (gate_up_proj /
    w13) and RowParallelLinear weights (down_proj/ w2).

    Note: Mixtral uses w1, w2, and w3 for gate, up, and down_proj. We
    copy that naming convention here and handle any remapping in the
    load_weights function in each model implementation.

    Args:
        num_experts: Number of experts in the model
        top_k: Number of experts selected for each token
        hidden_size: Input hidden state size of the transformer
        intermediate_size: Intermediate size of the experts
        params_dtype: Data type for the parameters.
        reduce_results: Whether to apply all_reduce on the output of the layer
        quant_config: Quantization configuration.
        quant_method: Explicit quant method, overriding selection from quant_config.
        inplace: suggestion to compute inplace (modify input activation).
        enable_qwen35_fp8_deferred_finalize: Whether this concrete Qwen3.5
            layer may expose FlashInfer's block-FP8 deferred MoE output.
    """

    # True on shared-expert FusedMoE subclasses (e.g. Inkling's sink); lets
    # backend resolution distinguish them from routed experts.
    is_shared_fused_moe = False

    # Attached by quant methods for a quantized MoE layer; see LinearBase.scheme.
    scheme = None

    _skip_aiter_moe_shuffle: bool = False

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        layer_id: int,
        top_k: Optional[int] = None,
        num_fused_shared_experts: int = 0,
        params_dtype: Optional[torch.dtype] = None,
        reduce_results: bool = False,
        quant_config: Optional[QuantizationConfig] = None,
        serves_fused_mxfp4: bool = True,
        prefix: str = "",
        activation: str = "silu",
        apply_router_weight_on_input: bool = False,
        use_presharded_weights: bool = False,
        inplace: bool = True,
        no_combine: bool = False,
        no_combine_rows: bool = False,
        routed_scaling_factor: Optional[float] = None,
        gemm1_alpha: Optional[float] = None,
        gemm1_beta: Optional[float] = None,
        gemm1_clamp_limit: Optional[float] = None,
        swiglu_limit: Optional[float] = None,
        use_weight_loader_fused: bool = False,
        with_bias=False,
        routing_method_type: Optional[RoutingMethodType] = None,
        is_gated: bool = True,
        gate_up_interleaved: bool = True,
        enable_qwen35_fp8_deferred_finalize: bool = False,
        quant_method: Optional[FusedMoEMethodBase] = None,
        uses_expert_location: bool = True,
        allow_fp8_blockwise_tail: bool = False,
        host_backed_weights: bool = False,
    ):
        super().__init__()
        if params_dtype is None:
            params_dtype = torch.get_default_dtype()

        self.params_dtype = params_dtype
        # False for a model whose loader keeps compressed-tensors' `weight_packed`
        # expert names; Mxfp4MoEMethod's fused `w13_weight`/`w2_weight` cannot
        # serve those, so such a model routes to a compressed-tensors MoE scheme.
        self.serves_fused_mxfp4 = serves_fused_mxfp4
        self.layer_name = prefix
        self.layer_id = layer_id
        self.is_draft = is_draft_moe_model()
        self.uses_expert_location = uses_expert_location and not self.is_draft
        self.top_k = top_k
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.with_bias = with_bias
        self.num_fused_shared_experts = num_fused_shared_experts
        self.allow_fp8_blockwise_tail = allow_fp8_blockwise_tail

        self.enable_flashinfer_cutlass_moe = (
            get_moe_runner_backend().is_flashinfer_cutlass()
        )
        self.moe_ep_size = get_parallel().moe_ep_size
        self.moe_ep_rank = get_parallel().moe_ep_rank
        self.moe_tp_size = get_parallel().moe_tp_size
        self.moe_tp_rank = get_parallel().moe_tp_rank

        # When flag is true, load weights as-if using EP instead, then redistribute
        # via all_to_all after loading. This results in better disk IO patterns.
        # Only applies to pure TP (ep_size==1); with real EP this is a no-op.
        self._ep_load_for_tp = is_load_tp_by_experts_enabled() and self.moe_ep_size == 1
        if self._ep_load_for_tp:
            self._orig_moe_tp_size = self.moe_tp_size
            self._orig_moe_tp_rank = self.moe_tp_rank
            self._orig_intermediate_size_per_partition = (
                intermediate_size // self.moe_tp_size
            )
            self.moe_ep_size = self.moe_tp_size
            self.moe_ep_rank = self.moe_tp_rank
            self.moe_tp_size = 1
            self.moe_tp_rank = 0

        # For fused shared experts, DeepEP-class and MegaMOE backends use
        # per-rank physical shared slots, while other backends keep fused
        # shared experts as global shared slots. When fusion is disabled,
        # num_fused_shared_experts is 0 and no shared slots are added here.
        if has_per_rank_fused_shared_slots(num_fused_shared_experts):
            num_shared_slots = num_fused_shared_experts * self.moe_ep_size
        else:
            num_shared_slots = num_fused_shared_experts

        self._num_global_routed = num_experts - num_shared_slots
        # Offset > 0: launch-cohort storage so DeepGEMM cache and MoE shapes match.
        if get_parallel().ep_join_rank_offset > 0:
            storage_ep_size = get_parallel().elastic_ep_initial_size
            assert storage_ep_size is not None
            self._expert_storage_rank = (
                get_parallel().ep_join_rank_offset + self.moe_ep_rank
            )
        else:
            storage_ep_size = self.moe_ep_size
            self._expert_storage_rank = self.moe_ep_rank
        assert self._num_global_routed % storage_ep_size == 0
        self._num_local_routed = self._num_global_routed // storage_ep_size
        self.num_local_experts = self._num_local_routed + num_fused_shared_experts
        self._has_fused_shared = num_fused_shared_experts > 0
        # Set by the quant method when it repacks experts for MegaMoE.
        self._mega_moe_weights_built = False
        self._mega_moe_nvfp4 = False
        self._mega_moe_trtllm_layout = False
        # Read at construction: the model's MoE choices carry the draft's own value.
        self._mega_moe_w4a4 = is_w4a4_mxfp4_megamoe_enabled()
        self._pending_fp8_shared_weights: dict[tuple[int, str], torch.Tensor] = {}
        self._pending_fp8_shared_scales: dict[tuple[int, str], torch.Tensor] = {}

        assert intermediate_size % self.moe_tp_size == 0
        self.intermediate_size_per_partition = intermediate_size // self.moe_tp_size
        self.reduce_results = reduce_results
        self.use_presharded_weights = use_presharded_weights

        self.use_flashinfer_trtllm_moe = (
            get_moe_runner_backend().is_flashinfer_trtllm()
            or get_moe_runner_backend().is_flashinfer_trtllm_routed()
        )
        # Unquantized BF16 LoRA uses DeepGEMM's resident weight layout.
        self.use_deep_gemm = (
            get_moe_runner_backend().is_deep_gemm()
            or get_moe_runner_backend().is_lora()
        )

        if self._ep_load_for_tp:
            # Layer-level target width for the TP view. Recomputed from the true
            # per-rank width rather than derived from the EP-shaped value above:
            # the padding just applied does not commute with the TP split, i.e.
            # round_up(I // tp, a) != round_up(I, a) // tp in general.
            _tp_isp = intermediate_size // self._orig_moe_tp_size
            if self.use_flashinfer_trtllm_moe and _tp_isp % 128 != 0:
                _tp_isp = round_up(_tp_isp, 128)
            self._orig_intermediate_size_per_partition = _tp_isp
            # Unpadded checkpoint width. A rank's stride can run past this (the
            # last ranks then hold partial or no real data), exactly as
            # get_actual_shard_size() clamps during a normal TP load.
            self._ep_real_intermediate_size = intermediate_size

        self.quant_config = quant_config
        self.use_flashinfer_mxfp4_moe = get_moe_runner_backend().is_flashinfer_mxfp4()
        # TODO maybe we should remove this `if`, since `Mxfp4MoEMethod` does another round-up logic
        # Keep the pre-round value: the mxfp4 SM90 CUTLASS post-load processor
        # needs to know which trailing K columns are padding, because the
        # loader never writes them and their scale entries keep the buffer's
        # _UE8M0_ONE fill.
        self.hidden_size_unpadded = hidden_size
        if (
            self.quant_config is not None
            and self.quant_config.get_name() == "mxfp4"
            and self.use_flashinfer_mxfp4_moe
        ):
            hidden_size = round_up(hidden_size, 256)
        self.hidden_size = hidden_size

        self.moe_runner_config = MoeRunnerConfig(
            num_experts=num_experts,
            num_local_experts=self.num_local_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=self.intermediate_size_per_partition,
            layer_id=layer_id,
            top_k=top_k,
            num_fused_shared_experts=num_fused_shared_experts,
            params_dtype=params_dtype,
            activation=activation,
            apply_router_weight_on_input=apply_router_weight_on_input,
            inplace=inplace,
            no_combine=no_combine,
            no_combine_rows=no_combine_rows,
            routed_scaling_factor=routed_scaling_factor,
            gemm1_alpha=gemm1_alpha,
            gemm1_beta=gemm1_beta,
            gemm1_clamp_limit=gemm1_clamp_limit,
            swiglu_limit=swiglu_limit,
            is_gated=is_gated,
            routing_method_type=routing_method_type,
            gate_up_interleaved=gate_up_interleaved,
            layer=self,
        )

        self.quant_method = quant_method
        # The method whose weight layout the loader follows when quant_method wraps another
        # one (None: quant_method itself).
        self.weight_load_method = None
        server_args = get_server_args()
        kt_config = create_kt_config_from_server_args(server_args, layer_id)
        if host_backed_weights and (
            kt_config is not None or get_exec().moe.enable_paged_experts
        ):
            raise ValueError(
                f"Host-backed experts (rank={self.moe_ep_rank}, layer={layer_id}) "
                "cannot be combined with paged experts or KT-EP."
            )
        a2a_backend = get_moe_a2a_backend()
        if host_backed_weights and (
            a2a_backend.is_megamoe() or a2a_backend.is_flashinfer_megamoe()
        ):
            raise ValueError(
                f"Host-backed experts (rank={self.moe_ep_rank}, layer={layer_id}) "
                f"cannot be combined with --moe-a2a-backend {a2a_backend.value!r}."
            )
        if kt_config is not None:
            if self.quant_method is not None:
                gpu_method = self.quant_method
            elif quant_config is not None:
                gpu_method = quant_config.get_quant_method(self, prefix)
            else:
                gpu_method = UnquantizedFusedMoEMethod()
            self.quant_method = KTEPWrapperMethod(gpu_method, kt_config)
        else:
            if self.quant_method is None and quant_config is not None:
                self.quant_method = quant_config.get_quant_method(self, prefix)
            if self.quant_method is None:
                self.quant_method = UnquantizedFusedMoEMethod(
                    self.use_flashinfer_trtllm_moe,
                    self.use_deep_gemm,
                )
            if get_exec().moe.enable_paged_experts:
                from sglang.srt.layers.moe.paged_experts import make_for_layer

                self.quant_method = make_for_layer(
                    layer=self, base_method=self.quant_method
                )
        # flashinfer_trtllm pads intermediate_size to a multiple of 128 here, except
        # NVFP4 which aligns it in create_weights
        if (
            self.use_flashinfer_trtllm_moe
            and not isinstance(self.quant_method, ModelOptNvFp4FusedMoEMethod)
            and self.intermediate_size_per_partition % 128 != 0
        ):
            self.intermediate_size_per_partition = round_up(
                self.intermediate_size_per_partition, 128
            )
        self.moe_runner_config.intermediate_size_per_partition = (
            self.intermediate_size_per_partition
        )

        _validate_hpc_ops_quant_method(self.quant_method)
        _validate_deepep_v2_quant_method(self.quant_method)
        if (
            get_moe_a2a_backend().is_deepep_v2()
            and isinstance(self.quant_method, Fp8MoEMethod)
            and self.quant_method.use_mxfp8
        ):
            self.moe_runner_config.silu_mul_keep_fp32 = model_requires_fp32_silu_mul(
                process_model_config().hf_config
            )
        nvfp4_deferred = envs.SGLANG_ENABLE_MOE_DEFERRED_FINALIZE.get() and isinstance(
            self.quant_method, ModelOptNvFp4FusedMoEMethod
        )
        qwen35_fp8_deferred = (
            enable_qwen35_fp8_deferred_finalize
            and isinstance(self.quant_method, Fp8MoEMethod)
            and self.quant_method.block_quant
        )
        # Packed NVFP4 experts on the routed TRT-LLM runner also return the
        # do_finalize=False triple; their compressed-tensors method holds the scheme.
        packed_nvfp4_routed_deferred = (
            isinstance(self.quant_method, CompressedTensorsFusedMoEMethod)
            and isinstance(self.scheme, MiniMaxM3Nvfp4MoE)
            and self.scheme.use_flashinfer_trtllm
        )
        qwen4_bf16_deferred = (
            isinstance(self.quant_method, UnquantizedFusedMoEMethod)
            and params_dtype == torch.bfloat16
            and hidden_size == 2560
            and num_experts == 512
            and top_k == 10
        )
        self.supports_deferred_finalize = False

        # Under torch.device("meta") (e.g. structural signatures), keep meta tensors
        # without querying CUDA or allocating pinned host memory.
        self._has_host_backed_weights = (
            host_backed_weights and torch.get_default_device().type != "meta"
        )
        self._host_backed_weights: Dict[str, torch.Tensor] = {}

        self.quant_method.create_weights(
            layer=self,
            num_experts=self.num_local_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=self.intermediate_size_per_partition,
            params_dtype=params_dtype,
            weight_loader=(
                self.weight_loader
                if not use_weight_loader_fused
                else self.weight_loader_fused
            ),
            with_bias=with_bias,
            moe_intermediate_size=intermediate_size,
        )
        if self._has_host_backed_weights and set(self._host_backed_weights) != {
            "w13_weight",
            "w2_weight",
        }:
            raise RuntimeError(
                f"Host-backed experts (rank={self.moe_ep_rank}, "
                f"layer={layer_id}): quant method "
                f"{type(self.quant_method).__name__} did not allocate "
                "host-backed w13_weight and w2_weight."
            )

        _validate_gluon_quant_method(self, self.quant_method)
        self.quant_method.create_moe_runner(self, self.moe_runner_config)
        self.runner_backend = self.quant_method.get_moe_runner_backend(self)
        self.moe_runner_config.runner_backend = self.runner_backend
        self._set_runner_flags()
        self.supports_deferred_finalize = (
            self.runner_backend is not None
            and self.runner_backend.is_flashinfer_trtllm()
            and (nvfp4_deferred or qwen35_fp8_deferred or qwen4_bf16_deferred)
        ) or packed_nvfp4_routed_deferred
        # The routed kernel defers the same way; the standard dispatcher passes
        # the deferred triple through, an A2A combine cannot.
        self.supports_routed_deferred_finalize = (
            self.runner_backend is not None
            and self.runner_backend.is_flashinfer_trtllm_routed()
            and nvfp4_deferred
            and get_moe_a2a_backend().is_none()
            # No deferred consumer rescales, so the top-k weights must carry it.
            and _fuses_routed_scaling_factor_in_topk(
                self.quant_method, self.runner_backend
            )
        )
        global _deferred_finalize_info_logged
        if not _deferred_finalize_info_logged:
            _deferred_finalize_info_logged = True
            deferred_finalize_supported = (
                self.supports_deferred_finalize
                or self.supports_routed_deferred_finalize
            )
            logging.getLogger(__name__).debug(
                "FlashInfer TRTLLM MoE deferred finalize is "
                f"{'enabled' if deferred_finalize_supported else 'disabled'} "
                f"(moe_runner_backend={self.runner_backend}, "
                f"quant_method={type(self.quant_method).__name__})."
            )

        self.dispatcher = create_moe_dispatcher(
            self.moe_runner_config, quant_method=self.quant_method
        )
        # Dispatchers are not nn.Modules, so they cannot register their own
        # buffers; the AITER expert mask would not survive a memory-saver resume.
        expert_mask = getattr(self.dispatcher, "expert_mask_gpu", None)
        if expert_mask is not None:
            self.register_buffer("expert_mask_gpu", expert_mask, persistent=False)
        self._use_ascend_fuseep = get_moe_a2a_backend().is_ascend_fuseep()
        # Expose swigluoai alpha/clamp on the layer so deepep's W8A8 apply
        # (apply_without_routing_weights) picks swiglu_oai_quant instead of plain
        # npu_swiglu. fuseep injects these via fuseep_activation (aclnnFusedDeepMoe
        # internal); deepep reads them here via getattr(layer, "swiglu_alpha").
        # Default None (no-op for non-swigluoai models).
        self.swiglu_alpha = gemm1_alpha
        self.swiglu_clamp_limit = gemm1_clamp_limit

        if self.use_flashinfer_trtllm_moe:
            self.moe_runner_config.inplace = False

        # SAIL's DeepEP needs its wire format before the weights are loaded;
        # elsewhere the quant method configures the dispatcher itself once the
        # checkpoint dtype is final. Writing a still-empty dict back here would
        # build MORI EPv2's op with the wrong format.
        if _is_sail:
            from sglang.srt.hardware_backend.sail.moe.dispatcher_quant import (
                build_early_dispatcher_quant_config,
            )

            self.dispatcher.set_quant_config(build_early_dispatcher_quant_config(self))

        self.should_fuse_routed_scaling_factor_in_topk = (
            _fuses_routed_scaling_factor_in_topk(self.quant_method, self.runner_backend)
        )

        self.routing_method_type = self.quant_method.get_moe_routing_method_type(
            self, routing_method_type
        )
        self.moe_runner_config.routing_method_type = self.routing_method_type

        # overlap args
        self.down_gemm_overlap_args: Optional[DownGemmOverlapArgs] = None
        self.meta_overlap_args: Optional[dict] = None

        self._dwdp_bound = False

        self.runner = self.quant_method.runner

    def _set_runner_flags(self) -> None:
        backend = self.runner_backend
        self.enable_flashinfer_cutlass_moe = (
            backend is not None and backend.is_flashinfer_cutlass()
        )
        self.use_flashinfer_mxfp4_moe = (
            backend is not None and backend.is_flashinfer_mxfp4()
        )
        self.use_deep_gemm = backend is not None and backend.is_deep_gemm()
        self.use_flashinfer_trtllm_moe = backend is not None and (
            backend.is_flashinfer_trtllm() or backend.is_flashinfer_trtllm_routed()
        )

    @property
    def num_global_routed_experts(self) -> int:
        return self._num_global_routed

    def bind_full_expert_weights(self, weights: Dict[str, torch.Tensor]) -> None:
        """Rebind this layer's expert weight tensors to externally provided
        full [num_experts, ...] tensors and collapse its EP view to a single
        rank that owns every routed expert (ep_size=1, no expert remapping).

        Callers are weight-replication schemes that materialize all expert
        weights locally after load time (e.g. DWDP's composite-VA prefetch).
        """
        self.moe_ep_size = 1
        self.moe_ep_rank = 0
        self._num_local_routed = self._num_global_routed
        self.num_local_experts = self.num_experts
        self.moe_runner_config.num_local_experts = self.num_local_experts

        self.dispatcher.moe_ep_size = 1
        self.dispatcher.moe_ep_rank = 0
        self.dispatcher.num_local_experts = self.num_local_experts
        self.dispatcher.num_local_routed_experts = self._num_local_routed
        self.dispatcher.local_expert_mapping = None
        self.dispatcher.expert_mask_gpu = None

        for name, tensor in weights.items():
            self.replace_expert_tensor(name, tensor)

        self._dwdp_bound = True

    def named_per_expert_tensors(
        self, num_local_experts: int
    ) -> List[Tuple[str, torch.Tensor]]:
        """Expert-sharded side tensors (dim0 == num_local_experts): quant
        scales, alphas, biases. Excludes the main w13/w2 expert weights."""
        found: Dict[str, torch.Tensor] = {}
        for name, param in self._parameters.items():
            if param is not None:
                found[name] = param.data
        for name, buf in self._buffers.items():
            if buf is not None and name not in found:
                found[name] = buf
        for name, value in vars(self).items():
            if isinstance(value, torch.Tensor) and name not in found:
                found[name] = value
        return [
            (name, tensor)
            for name, tensor in sorted(found.items())
            if name not in ("w13_weight", "w2_weight")
            and tensor.ndim > 0
            and tensor.shape[0] == num_local_experts
        ]

    def replace_expert_tensor(self, name: str, tensor: torch.Tensor) -> None:
        param = self._parameters.get(name)
        if param is not None:
            param.data = tensor
        else:
            setattr(self, name, tensor)

    @cached_property
    def use_padded_loading(self) -> bool:
        # This handles the case where the loaded weights are smaller than the padded expert_data
        # Use narrow_padded_param_and_loaded_weight for:
        # 1. CPU (always)
        # 2. GPU with flashinfer_trtllm padding (intermediate_size padded to 128, or 64 for gated NVFP4)
        # 3. GPU with Aiter padding
        aiter_padded = (
            _use_aiter
            and hasattr(self, "w2_weight")
            and getattr(self.w2_weight, "weight_padded", False)
        )

        return _is_cpu or self.use_flashinfer_trtllm_moe or aiter_padded

    def _load_per_tensor_weight_scale(
        self,
        shard_id: str,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        expert_id: int,
    ):
        param_data = param.data
        # for per tensor weight quantization
        if shard_id in ("w1", "w3"):
            # We have to keep the weight scales of w1 and w3 because
            # we need to re-quantize w1/w3 weights after weight loading.
            idx = 0 if shard_id == "w1" else 1
            if self.moe_runner_config.is_gated:
                param_data[expert_id][idx] = loaded_weight
            else:
                param_data[expert_id] = loaded_weight
        # If we are in the row parallel case (down_proj)
        elif shard_id == "w2":
            param_data[expert_id] = loaded_weight

    def _load_model_weight_or_group_weight_scale(
        self,
        shard_dim: int,
        expert_data: torch.Tensor,
        shard_id: str,
        loaded_weight: torch.Tensor,
        is_bias: bool = False,
        load_full_w2: bool = False,
    ):
        # Load grouped weight scales for group quantization
        # or model weights
        if shard_id == "w2":
            self._load_w2(
                shard_id=shard_id,
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
                is_bias=is_bias,
                load_full=load_full_w2,
            )
        elif shard_id in ("w1", "w3", "w13"):
            self._load_w13(
                shard_id=shard_id,
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
                is_bias=is_bias,
            )

    def _load_per_channel_weight_scale(
        self,
        expert_data: torch.Tensor,
        shard_dim: int,
        shard_id: str,
        loaded_weight: torch.Tensor,
    ):
        # for per channel weight quantization
        if shard_id == "w2":
            loaded_weight = _maybe_copy_weight_view_before_h2d(loaded_weight)
            expert_data.copy_(loaded_weight)
        elif shard_id in ("w1", "w3"):
            self._load_w13(
                shard_id=shard_id,
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
            )

    def _load_w13(
        self,
        expert_data: torch.Tensor,
        shard_dim: int,
        shard_id: str,
        loaded_weight: torch.Tensor,
        is_bias: bool = False,
    ):
        # Index the loaded weight for tp sharding.
        # gate_up_proj: "MergedColumnParallel", so tp sharding on output_dim
        assert shard_id in {"w1", "w3", "w13"}

        if is_bias:
            # if this weight is a bias, the last dimension must be the sharded dimension
            shard_dim = -1

        if shard_id in {"w1", "w3"} and self.moe_runner_config.is_gated:
            # non-fused version
            shard_size = expert_data.shape[shard_dim] // 2
        elif shard_id in {"w13"} or (
            shard_id in {"w1", "w3"} and not self.moe_runner_config.is_gated
        ):
            # fused version
            shard_size = expert_data.shape[shard_dim]
        else:
            raise NotImplementedError

        # Narrow parameter and load.
        # w1, gate_proj: Load into first logical weight of w13.
        # w3, up_proj: Load into second logical weight of w13.
        # trtllm cutlass kernel assumes differently
        switch_w13 = getattr(
            _weight_layout_method(self),
            "load_up_proj_weight_first",
            False,
        )
        if (
            (switch_w13 and shard_id == "w1") or (not switch_w13 and shard_id == "w3")
        ) and self.moe_runner_config.is_gated:
            start = shard_size
        else:
            start = 0

        if self.use_padded_loading:
            if _is_cpu and is_bias:
                shard_dim = 1
            weight_start = shard_size * self.moe_tp_rank
            # Pre-sharded CPU weights are rank-local; do not apply the TP offset again.
            if _is_cpu and self.use_presharded_weights:
                weight_start = 0
            expert_data, loaded_weight = narrow_padded_param_and_loaded_weight(
                expert_data,
                loaded_weight,
                start,
                weight_start,
                shard_dim,
                shard_size,
                not self.use_presharded_weights,
            )
        else:
            if not self.use_presharded_weights:
                # When the buffer is padded (e.g., MXFP4 SM100 rounds
                # intermediate up to 256), shard_size from the buffer may
                # exceed the checkpoint's per-TP slice.  Derive the actual
                # shard size from the loaded weight so we index correctly.
                loaded_shard_size = loaded_weight.shape[shard_dim] // self.moe_tp_size
                loaded_weight = loaded_weight.narrow(
                    shard_dim, loaded_shard_size * self.moe_tp_rank, loaded_shard_size
                )

            expert_data = expert_data.narrow(shard_dim, start, shard_size)

        loaded_weight = _maybe_copy_weight_view_before_h2d(loaded_weight)
        # loaded_weight may be smaller than expert_data along shard_dim when
        # the buffer is padded. Initialize padding even if a runner fallback
        # disabled use_padded_loading. Rank-mismatched tensors (bias / scalar
        # scales) don't carry shard_dim; they keep the plain broadcast copy.
        if (
            loaded_weight.dim() == expert_data.dim()
            and shard_dim < expert_data.dim()
            and loaded_weight.shape[shard_dim] < expert_data.shape[shard_dim]
        ):
            loaded_size = loaded_weight.shape[shard_dim]
            expert_data.narrow(
                shard_dim, loaded_size, expert_data.shape[shard_dim] - loaded_size
            ).zero_()
            expert_data.narrow(shard_dim, 0, loaded_size).copy_(loaded_weight)
        else:
            expert_data.copy_(loaded_weight)

    def _load_w2(
        self,
        expert_data: torch.Tensor,
        shard_dim: int,
        shard_id: str,
        loaded_weight: torch.Tensor,
        is_bias: bool = False,
        load_full: bool = False,
    ):
        """Load w2 weights for down projection.

        Args:
            expert_data: The expert data tensor to load into
            shard_dim: The dimension to shard along
            shard_id: The shard ID (must be "w2")
            loaded_weight: The weight tensor to load from
            load_full: Whether to load the complete w2 tensor without TP sharding.
        """
        if not isinstance(expert_data, torch.Tensor) or not isinstance(
            loaded_weight, torch.Tensor
        ):
            raise ValueError("expert_data and loaded_weight must be torch.Tensor")

        if (
            self.quant_config is not None
            and "modelopt" in self.quant_config.get_name()
            and (expert_data.dim() != 2 or loaded_weight.dim() != 2)
        ):
            raise ValueError(
                f"Expected 2D tensors, got expert_data shape {expert_data.shape} and loaded_weight shape {loaded_weight.shape}"
            )

        if shard_id != "w2":
            raise ValueError(f"shard_id must be 'w2', got {shard_id}")

        # Index the loaded weight for tp sharding.
        # down_proj: "RowParallel" so tp sharding on input_dim
        # Narrow parameter and load.
        if is_bias:
            # this expert_data is a bias, not weight,
            # for w2_weight_bias in TP, it does not need to be sharded
            shard_size = expert_data.shape[-1]
        else:
            # this parameter is a weight matrix
            # for w2 in TP, it shards the input_features, i.e., shard_dim=2
            shard_size = expert_data.shape[shard_dim]

        if not load_full:
            if self.use_padded_loading:
                if _is_cpu and is_bias:
                    shard_dim = 1
                weight_start = shard_size * self.moe_tp_rank
                # Pre-sharded CPU weights are rank-local; do not apply the TP offset again.
                if _is_cpu and self.use_presharded_weights:
                    weight_start = 0
                expert_data, loaded_weight = narrow_padded_param_and_loaded_weight(
                    expert_data,
                    loaded_weight,
                    0,  # param_data_start
                    weight_start,
                    shard_dim,
                    shard_size,
                    not self.use_presharded_weights,
                )
            elif not is_bias and not self.use_presharded_weights:
                # Derive shard size from the loaded weight so padded buffers
                # do not cause out-of-bounds indexing into the checkpoint.
                loaded_shard_size = loaded_weight.shape[shard_dim] // self.moe_tp_size
                loaded_weight = loaded_weight.narrow(
                    shard_dim, loaded_shard_size * self.moe_tp_rank, loaded_shard_size
                )

        # w2, down_proj: Load into only logical weight of w2.
        loaded_weight = _maybe_copy_weight_view_before_h2d(loaded_weight)
        # loaded_weight may be smaller than expert_data along shard_dim when
        # the buffer is padded. Zero the untouched tail before copying the
        # leading slice. See the rank-mismatch note in _load_w13.
        if (
            loaded_weight.dim() == expert_data.dim()
            and shard_dim < expert_data.dim()
            and loaded_weight.shape[shard_dim] < expert_data.shape[shard_dim]
        ):
            loaded_size = loaded_weight.shape[shard_dim]
            expert_data.narrow(
                shard_dim, loaded_size, expert_data.shape[shard_dim] - loaded_size
            ).zero_()
            expert_data.narrow(shard_dim, 0, loaded_size).copy_(loaded_weight)
        else:
            expert_data.copy_(loaded_weight)

    def _maybe_load_bf16_shared_expert_as_fp4(
        self,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        shard_id: str,
        expert_id: int,
        shard_dim: int,
    ) -> bool:
        """Quantize an unquantized fused shared expert into its FP4 slot.

        Some FP4 checkpoints exclude the shared expert body from quantization,
        so it arrives in the model dtype while the routed experts it is fused
        with are already packed FP4.  It is quantized here, after the expert id
        has been mapped to a local slot, so that the TP sharding and padding
        below stay shared with the routed experts.

        A rank only sees its own shard, but it still reproduces what an
        offline-quantized checkpoint would carry: the tensor is quantized whole
        and sharded afterwards, and MX blocks run along K, which TP either
        leaves intact (gate/up) or splits at a multiple of the block size
        (down).
        """
        scheme = getattr(self, "scheme", None)
        if (
            not self._has_fused_shared
            or expert_id < self._num_local_routed
            or not getattr(scheme, "quantize_shared_expert_online", False)
            or loaded_weight.dtype not in (torch.bfloat16, torch.float16, torch.float32)
        ):
            return False

        weight_param = self.w2_weight if shard_id == "w2" else self.w13_weight
        if param is not weight_param:
            return False

        if shard_id not in ("w1", "w2", "w3"):
            # make_expert_params_mapping_fused emits "w13" for a checkpoint that
            # ships gate and up already concatenated, which this cannot convert:
            # the helpers below place one half of w13 at a time.  Returning False
            # would hand the unquantized tensor to the normal loader, which
            # copies it into the packed FP4 buffer and serves garbage with
            # nothing raised, so refuse loudly instead.  Unreachable from the
            # Qwen3.5/Qwen3.8 checkpoints the gate admits today, which use the
            # unfused mapping; it is here for the next model that does not.
            raise ValueError(
                f"Quantizing the shared expert at load time supports the w1, w2 "
                f"and w3 shards, not the pre-fused {shard_id!r}. Drop "
                f"--enforce-shared-experts-fusion to serve this checkpoint with "
                f"a standalone shared expert."
            )

        scale_param = (
            self.w2_weight_scale if shard_id == "w2" else self.w13_weight_scale
        )

        fp4_weight, fp4_scale = scheme.quantize_shared_expert(
            loaded_weight, self._load_device
        )
        self._load_model_weight_or_group_weight_scale(
            shard_dim=shard_dim,
            expert_data=weight_param.data[expert_id],
            shard_id=shard_id,
            loaded_weight=fp4_weight,
        )
        self._load_model_weight_or_group_weight_scale(
            shard_dim=shard_dim,
            expert_data=scale_param.data[expert_id],
            shard_id=shard_id,
            loaded_weight=fp4_scale,
        )
        return True

    def _maybe_load_fp8_shared_expert_as_fp4(
        self,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
        shard_dim: int,
    ) -> bool:
        if (
            not self._has_fused_shared
            or expert_id < self._num_local_routed
            or self.quant_config is None
            or not getattr(self.quant_config, "is_fp4_experts", False)
            or shard_id not in ("w1", "w2", "w3")
        ):
            return False

        is_weight = (
            "weight" in weight_name
            and "scale" not in weight_name
            and loaded_weight.dtype == torch.float8_e4m3fn
        )
        is_scale = "weight_scale_inv" in weight_name and loaded_weight.dtype in (
            torch.float8_e8m0fnu,
            torch.float32,
        )
        if not is_weight and not is_scale:
            return False

        weight_param = self.w2_weight if shard_id == "w2" else self.w13_weight
        scale_param = (
            self.w2_weight_scale_inv if shard_id == "w2" else self.w13_weight_scale_inv
        )
        if param is not weight_param and param is not scale_param:
            return False

        key = (expert_id, shard_id)
        if is_weight:
            fp8_weight = loaded_weight
            fp8_scale = self._pending_fp8_shared_scales.pop(key, None)
            if fp8_scale is None:
                self._pending_fp8_shared_weights[key] = loaded_weight
                return True
        else:
            fp8_weight = self._pending_fp8_shared_weights.pop(key, None)
            fp8_scale = loaded_weight
            if fp8_weight is None:
                self._pending_fp8_shared_scales[key] = loaded_weight
                return True

        logging.getLogger(__name__).warning_once(
            "Loading FP8 shared expert weights into FP4 fused MoE weights. "
            "The shared expert is quantized at load time and may differ "
            "slightly from a checkpoint that stores shared experts directly "
            "in FP4."
        )

        weight_block_size = getattr(self.quant_config, "weight_block_size", None)
        if weight_block_size is None:
            raise ValueError(
                "Loading FP8 shared expert weights into FP4 fused MoE weights "
                "requires block-FP8 weight_block_size."
            )
        fp4_weight, fp4_scale = quantize_block_fp8_weight_to_mxfp4(
            fp8_weight, fp8_scale, weight_block_size
        )

        weight_data = weight_param.data[expert_id]
        scale_data = scale_param.data[expert_id]
        self._load_model_weight_or_group_weight_scale(
            shard_dim=shard_dim,
            expert_data=weight_data,
            shard_id=shard_id,
            loaded_weight=fp4_weight,
        )
        self._load_model_weight_or_group_weight_scale(
            shard_dim=shard_dim,
            expert_data=scale_data,
            shard_id=shard_id,
            loaded_weight=fp4_scale,
        )
        return True

    def _load_single_value(
        self, param: torch.nn.Parameter, loaded_weight: torch.Tensor, expert_id: int
    ):
        param_data = param.data

        # Input scales can be loaded directly and should be equal.
        param_data[expert_id] = loaded_weight

    def _load_g_idx(
        self,
        shard_id: str,
        expert_data: torch.Tensor,
        shard_dim: int,
        loaded_weight: torch.Tensor,
    ):
        if shard_id == "w2":
            self._load_w2(
                shard_id=shard_id,
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
            )
        else:
            assert shard_id in ("w1", "w3")
            expert_data.copy_(loaded_weight)

    def _map_global_expert_id_to_local_expert_id(self, expert_id: int) -> int:
        start_idx = self._expert_storage_rank * self._num_local_routed
        end_idx = start_idx + self._num_local_routed
        if start_idx <= expert_id < end_idx:
            return expert_id - start_idx
        elif self._has_fused_shared and expert_id >= self._num_global_routed:
            return expert_id - self._num_global_routed + self._num_local_routed
        else:
            return -1

    def _local_routed_expert_ids(self, physical_expert_ids: List[int]) -> List[int]:
        start_idx = self._expert_storage_rank * self._num_local_routed
        end_idx = start_idx + self._num_local_routed
        return [i for i in physical_expert_ids if start_idx <= i < end_idx]

    def ep_to_tp_transform(self, *, group: torch.distributed.ProcessGroup) -> None:
        """Transform EP-loaded weights to TP layout via all_to_all.

        After load_tp_by_experts loading, each rank holds a disjoint subset of
        experts with full intermediate_size. This redistributes so every rank holds
        all experts with sharded intermediate_size (normal TP layout).

        The caller must provide a pre-allocated buffer ``_ep_to_tp_buf`` on each
        parameter that needs transformation (sized for the all_to_all output).
        Each buffer is cloned into the parameter and then deleted, so the same
        buffer may be reused across layers — but not across parameters within a
        single call (each parameter must have its own buffer for the duration).
        """
        if not self._ep_load_for_tp:
            return

        import torch.distributed as dist

        tp_size = self._orig_moe_tp_size
        tp_rank = self._orig_moe_tp_rank
        tp_group = group
        num_shared = self.num_fused_shared_experts
        num_routed_local = self.num_local_experts - num_shared
        src_isp, dst_isp = self._ep_to_tp_isp_pair()

        for name, param in self.named_parameters():
            if not hasattr(param, "_ep_to_tp_buf"):
                continue

            # Params with _sglang_require_global_experts=True (e.g. NVFP4
            # input_scale) already hold scales for ALL experts on every rank,
            # so they need no redistribution — just drop the buffer.
            if getattr(param, "_sglang_require_global_experts", False):
                del param._ep_to_tp_buf
                continue

            assert "input_scale" not in name, (
                f"input_scale param {name} reached ep_to_tp_transform without "
                "_sglang_require_global_experts=True"
            )

            data = param.data  # [num_routed_local + shared, ...]

            # Separate routed and shared portions
            routed = data[:num_routed_local]  # [R, ...]
            shared = data[num_routed_local:] if num_shared > 0 else None

            # Determine which dim holds intermediate_size to split
            shard_dim = self._get_ep_to_tp_shard_dim(name)

            is_w13 = "w13" in name

            if shard_dim is not None:
                # The shard dim spans `halves` independently-sharded regions
                # (w13 fuses gate and up), each `src_half` wide in the EP view
                # and `dst_half` wide in the TP view. Those two are NOT related
                # by tp_size: each is separately rounded up to the backend's
                # alignment. Only the leading `real_*` elements of each region
                # are checkpoint data; the remainder is alignment padding that
                # must stay zero, so we move real content and let the
                # zero-filled target buffer supply the padding.
                halves = 2 if is_w13 else 1
                src_half = routed.shape[shard_dim] // halves
                # Buffer width comes from the *method's* padding; the shard
                # stride comes from the *layer's* per-partition width. TP
                # loading strides by the latter and zero-fills up to the
                # former, so a rank's real region is `stride` wide inside a
                # `dst_half`-wide slot. Conflating the two overruns or
                # under-fills whenever the two paddings differ.
                dst_half = src_half * dst_isp // src_isp
                real_shard = self._ep_to_tp_real_width(
                    self._orig_intermediate_size_per_partition, src_half, src_isp
                )

                src_real_half = self._ep_to_tp_real_width(
                    self._ep_real_intermediate_size, src_half, src_isp
                )

                chunks = []
                for i in range(tp_size):
                    start = i * real_shard
                    avail = max(0, min(real_shard, src_real_half - start))
                    parts = []
                    for h in range(halves):
                        if avail == real_shard:
                            # Fully covered: a view is enough, no copy.
                            parts.append(
                                routed.narrow(shard_dim, h * src_half + start, avail)
                            )
                            continue
                        # Trailing rank whose stride runs past the real data:
                        # take what exists and leave the rest zero.
                        piece = torch.zeros(
                            routed.shape[:shard_dim]
                            + (real_shard,)
                            + routed.shape[shard_dim + 1 :],
                            dtype=routed.dtype,
                            device=routed.device,
                        )
                        if avail > 0:
                            piece.narrow(shard_dim, 0, avail).copy_(
                                routed.narrow(shard_dim, h * src_half + start, avail)
                            )
                        parts.append(piece)
                    chunks.append(
                        parts[0] if halves == 1 else torch.cat(parts, dim=shard_dim)
                    )
                    del parts

                stacked = torch.stack(chunks, dim=0)  # [P, R, ...]
                del chunks
                new_shape = (tp_size * num_routed_local,) + stacked.shape[2:]
                send_buf = stacked.reshape(new_shape).contiguous()
                del stacked

                # Free original param data before the collective
                param.data = torch.empty(0, dtype=data.dtype, device=data.device)
                del data, routed

                # Received payload is compact (real content only); scatter it
                # into the padded target regions afterwards.
                recv_buf = torch.empty(
                    (num_routed_local * tp_size,) + send_buf.shape[1:],
                    dtype=send_buf.dtype,
                    device=send_buf.device,
                )
                dist.all_to_all_single(recv_buf, send_buf, group=tp_group)
                del send_buf

                routed_dst = param._ep_to_tp_buf[: num_routed_local * tp_size]
                for h in range(halves):
                    routed_dst.narrow(shard_dim, h * dst_half, real_shard).copy_(
                        recv_buf.narrow(shard_dim, h * real_shard, real_shard)
                    )
                del recv_buf

                if num_shared > 0:
                    # Shared experts are already replicated, so each rank just
                    # takes its own slice — same padded-target placement as the
                    # routed path above.
                    shared_dst = param._ep_to_tp_buf[num_routed_local * tp_size :]
                    start = tp_rank * real_shard
                    avail = max(0, min(real_shard, src_real_half - start))
                    if avail > 0:
                        for h in range(halves):
                            shared_dst.narrow(shard_dim, h * dst_half, avail).copy_(
                                shared.narrow(shard_dim, h * src_half + start, avail)
                            )
                    del shared
            else:
                # Expert-only dimension (scales with no intermediate dim to shard)
                # Just all_gather along expert dim
                routed_contig = routed.contiguous()

                # Free original param data before the collective
                param.data = torch.empty(0, dtype=data.dtype, device=data.device)
                del data, routed

                recv_buf = param._ep_to_tp_buf[: num_routed_local * tp_size]
                dist.all_gather_into_tensor(recv_buf, routed_contig, group=tp_group)
                del routed_contig

                if num_shared > 0:
                    param._ep_to_tp_buf[num_routed_local * tp_size :] = shared
                    del shared

            # Clone buffer into param so the buffer can be reused for the next layer
            param.data = param._ep_to_tp_buf.clone()
            del param._ep_to_tp_buf

        # Restore TP/EP fields to normal TP values
        self.moe_tp_size = self._orig_moe_tp_size
        self.moe_tp_rank = self._orig_moe_tp_rank
        self.moe_ep_size = 1
        self.moe_ep_rank = 0
        self._expert_storage_rank = 0
        self._num_local_routed = self._num_global_routed
        self.num_local_experts = self._num_global_routed + num_shared
        self.intermediate_size_per_partition = (
            self._orig_intermediate_size_per_partition
        )

        # Update MoeRunnerConfig (mutable dataclass, referenced by runners)
        self.moe_runner_config.num_local_experts = self.num_local_experts
        self.moe_runner_config.intermediate_size_per_partition = (
            self.intermediate_size_per_partition
        )

        # Quant methods that cached per-partition dims during create_weights
        # captured the EP-shaped view; re-point them at the TP one. No-op for
        # methods that read dims off the layer.
        self.quant_method.rebind_partition_dims(
            num_experts=self.num_local_experts,
            intermediate_size_per_partition=self.intermediate_size_per_partition,
        )

        # Keep the dispatcher's view in sync (it snapshotted the EP-load counts
        # from moe_runner_config at construction), same as bind_full_expert_weights.
        self.dispatcher.moe_ep_size = 1
        self.dispatcher.moe_ep_rank = 0
        self.dispatcher.num_local_experts = self.num_local_experts
        self.dispatcher.num_local_routed_experts = self._num_local_routed
        self.dispatcher.local_expert_mapping = None
        self.dispatcher.expert_mask_gpu = None

        # Mark transform as complete so forward() can verify
        self._ep_load_for_tp = False

    def _ep_to_tp_isp_pair(self) -> Tuple[int, int]:
        """(source, target) per-partition intermediate widths for the transform.

        Source is what ``create_weights`` allocated for under the EP-shaped
        view; target is what it *would* allocate for the TP view. They are not
        related by ``// tp_size`` because each is independently rounded up, so
        the target has to be asked for rather than derived.
        """
        pad = self.quant_method.padded_intermediate_size
        return pad(self.intermediate_size_per_partition), pad(
            self._orig_intermediate_size_per_partition
        )

    def ep_to_tp_target_shape(
        self, param_name: str, param: torch.nn.Parameter
    ) -> torch.Size:
        """Shape this parameter must have once redistributed to the TP view.

        The shard dim is *not* simply ``// tp_size``: source and target widths
        are each independently rounded up to the backend's alignment, so the
        target is scaled from the target intermediate width instead. Shared by
        the buffer allocator and the transform so the two cannot disagree.
        """
        shape = list(param.data.shape)
        shape[0] = self._num_global_routed + self.num_fused_shared_experts
        shard_dim = self._get_ep_to_tp_shard_dim(param_name)
        if shard_dim is not None:
            halves = 2 if "w13" in param_name else 1
            src_isp, dst_isp = self._ep_to_tp_isp_pair()
            src_half = shape[shard_dim] // halves
            shape[shard_dim] = halves * (src_half * dst_isp // src_isp)
        return torch.Size(shape)

    @staticmethod
    def _ep_to_tp_real_width(isp_width: int, half_extent: int, isp: int) -> int:
        """Convert an intermediate-denominated width into element units.

        A block-scale parameter carries a fraction of an element per unit of
        intermediate size (e.g. 1/32), so widths must be rescaled rather than
        used directly.
        """
        return isp_width * half_extent // isp

    def _get_ep_to_tp_shard_dim(self, param_name: str) -> int | None:
        """Return the dimension holding intermediate_size for a given parameter,
        or None if the parameter has no intermediate dimension to shard (e.g. per-tensor scales).

        Shape abbreviations used in comments below:
            E  = num_local_experts (number of experts on this rank)
            I  = moe_intermediate_size (expert FFN intermediate width)
            H  = hidden_size (model hidden dimension)
            bn = block rows, bk = block cols (quantization block sizes)
        """
        if (
            "w13_weight" in param_name
            and "scale" not in param_name
            and "bias" not in param_name
        ):
            # w13_weight: [E, 2*I, H]
            return 1
        elif (
            "w2_weight" in param_name
            and "scale" not in param_name
            and "bias" not in param_name
        ):
            # w2_weight: [E, H, I]
            return 2
        elif "w13_weight_bias" in param_name:
            return 1  # [E, 2*I]
        elif "weight_scale_2" in param_name:
            # Per-tensor scales: scalar per expert, no intermediate dim
            return None
        elif "w13_weight_scale" in param_name:
            # Block scale: [E, 2*ceil(I/bn), ceil(H/bk)] — shard dim 1
            # Also covers w13_weight_scale_inv, w13_weight_scale1
            return 1
        elif "w2_weight_scale" in param_name:
            # Block scale: [E, ceil(H/bn), ceil(I/bk)] — shard dim 2
            # Also covers w2_weight_scale_inv, w2_weight_scale1
            return 2
        elif "weight_scale" in param_name:
            # Remaining per-tensor scales: [E, 2] or [E] — no intermediate dim, just gather
            return None
        else:
            return None

    def weight_loader(
        self,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: Optional[int],
    ) -> None:
        # if expert_id is None, then
        # all the experts are loaded at the same time
        if (
            expert_id is None
            and self.quant_config is not None
            and self.quant_config.get_name() == "mxfp4"
            and self.quant_config.is_static_cfg()
        ):
            if "bias" in weight_name:
                dim1 = loaded_weight.shape[1]
                param.data[:, :dim1].copy_(loaded_weight)
            else:
                dim1 = loaded_weight.shape[1]
                dim2 = loaded_weight.shape[2]
                param.data[:, :dim1, :dim2].copy_(loaded_weight)
            return

        if expert_id is None:
            # A stacked [num_experts, ...] tensor loads in one copy where that
            # equals loading its experts one by one.
            if not self._load_stacked(
                param=param,
                loaded_weight=loaded_weight,
                weight_name=weight_name,
                shard_id=shard_id,
            ):
                for expert_id in range(loaded_weight.shape[0]):
                    self.weight_loader(
                        param=param,
                        loaded_weight=loaded_weight[expert_id],
                        weight_name=weight_name,
                        shard_id=shard_id,
                        expert_id=expert_id,
                    )
            return

        for local_expert_id in self._weight_loader_expert_ids(param, expert_id):
            self._weight_loader_impl(
                param=param,
                loaded_weight=loaded_weight,
                weight_name=weight_name,
                shard_id=shard_id,
                expert_id=local_expert_id,
            )

    def _weight_loader_expert_ids(self, param: torch.nn.Parameter, expert_id: int):
        """Resolve destinations before online loaders allocate a source tensor."""
        global_expert_location_metadata = (
            get_global_expert_location_metadata() if self.uses_expert_location else None
        )
        if global_expert_location_metadata is None:
            if not getattr(param, "_sglang_require_global_experts", False):
                expert_id = self._map_global_expert_id_to_local_expert_id(expert_id)
                if expert_id == -1:
                    return
            yield expert_id
            return

        require_global_experts = getattr(param, "_sglang_require_global_experts", False)
        shared_expert_id = (
            expert_id - global_expert_location_metadata.num_logical_experts
            if self._has_fused_shared and expert_id is not None
            else -1
        )
        if 0 <= shared_expert_id < self.num_fused_shared_experts:
            # Checkpoint shared experts start after logical routed experts, while
            # local fused MoE weights store them after physical routed experts.
            if require_global_experts and uses_per_rank_fused_shared_slots():
                physical_expert_ids = [
                    rank * self.num_local_experts
                    + self._num_local_routed
                    + shared_expert_id
                    for rank in range(self.moe_ep_size)
                ]
            else:
                physical_expert_ids = [self._num_global_routed + shared_expert_id]
        else:
            physical_expert_ids = (
                global_expert_location_metadata.logical_to_all_physical(
                    self.layer_id, expert_id, require_global_experts
                )
            )
            if not require_global_experts:
                # Before the local mapping: after an elastic EP scale-up, another rank's
                # routed slot can lie past _num_global_routed and map to the shared slot.
                physical_expert_ids = self._local_routed_expert_ids(physical_expert_ids)

        for expert_id in physical_expert_ids:
            # Expert IDs are local unless this parameter explicitly requires
            # global expert storage. Preserve EPLB replicas and shared slots.
            if not getattr(param, "_sglang_require_global_experts", False):
                expert_id = self._map_global_expert_id_to_local_expert_id(expert_id)
                if expert_id < 0 or expert_id >= self.num_local_experts:
                    continue
            if isinstance(self.quant_method, KTEPWrapperMethod):
                if self.quant_method.num_gpu_experts != -1:
                    if expert_id >= self.quant_method.num_gpu_experts:
                        continue
            yield expert_id

    def _load_gguf_weight(
        self,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        shard_id: str,
        expert_id: int,
    ) -> bool:
        """Handle GGUF weight loading.

        Args:
            param: The parameter to load the weight into.
            loaded_weight: The weight tensor to load.
            shard_id: The shard ID (w1, w2, or w3).
            expert_id: The expert ID.

        Returns:
            True if the weight was handled as a GGUF weight, False otherwise.
        """
        is_gguf_weight = getattr(param, "is_gguf_weight", False)
        is_gguf_weight_type = getattr(param, "is_gguf_weight_type", False)

        if is_gguf_weight_type:
            # Store weight type for this expert
            param.weight_type = loaded_weight.item()
            return True

        if is_gguf_weight:
            if self.moe_tp_size > 1 and shard_id in ("w1", "w3", "w2"):
                loaded_weight = _shard_gguf_expert_weight(
                    loaded_weight=loaded_weight,
                    shard_id=shard_id,
                    w2_weight_type=(
                        self.w2_qweight_type.weight_type if shard_id == "w2" else None
                    ),
                    tp_size=self.moe_tp_size,
                    tp_rank=self.moe_tp_rank,
                )

            # Store in data_container with expert/shard info
            if not hasattr(param, "expert_data_map"):
                param.expert_data_map = {}

            key = (expert_id, shard_id)
            param.expert_data_map[key] = loaded_weight
            param.data_container.append(loaded_weight)
            return True

        return False

    def _weight_loader_impl(
        self,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
        expert_id: int,
    ) -> None:
        # Special case for GGUF weights
        if self._load_gguf_weight(param, loaded_weight, shard_id, expert_id):
            return

        # compressed-tensors checkpoints with packed weights are stored flipped
        # TODO (mgoin): check self.quant_method.quant_config.quant_format
        # against known CompressionFormat enum values that have this quality
        method = _weight_layout_method(self)
        if self.scheme is not None:
            method = self.scheme
        if method.__class__.__name__ == "KTEPWrapperMethod":
            method = method.gpu_method

        # For flashinfer TRT-LLM BF16 path, process_weights_after_loading reshapes
        # expert weights into block layout. During weight update, we must restore
        # canonical load-time shapes before copying checkpoint tensors.
        if isinstance(method, UnquantizedFusedMoEMethod):
            method.maybe_restore_flashinfer_trtllm_bf16_weight_shape_for_load(
                layer=self,
                param=param,
                weight_name=weight_name,
            )
        elif isinstance(method, Fp8MoEMethod) and (self.use_flashinfer_trtllm_moe):
            # Drop the GPU mxfp8 shuffle-index cache on every reload for mxfp8 trtllm, trtllm_routed
            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                clear_mxfp8_shuffle_index_cache,
            )

            clear_mxfp8_shuffle_index_cache()

        loaded_weight = (
            loaded_weight.t().contiguous()
            if (
                method.__class__.__name__
                in [
                    "CompressedTensorsWNA16MarlinMoE",
                    "CompressedTensorsWNA16MoE",
                    "CompressedTensorsWNA16TritonMoE",
                    "CompressedTensorsWNA16DeepGemmMoE",
                ]
            )
            and "zero" not in weight_name
            else loaded_weight
        )

        if shard_id not in ("w1", "w2", "w3"):
            raise ValueError(f"shard_id must be ['w1','w2','w3'] but got {shard_id}.")

        # ModelOpt NVFP4 reorders weights and block scales in _load_w13;
        # its per-tensor global scales retain the logical [gate, up] order.
        # These other methods also reorder their per-tensor scales.
        if self.use_flashinfer_trtllm_moe and (
            isinstance(method, Fp8MoEMethod)
            or isinstance(method, UnquantizedFusedMoEMethod)
            or isinstance(method, CompressedTensorsMxInt4MoE)
        ):
            shard_id = {"w1": "w3", "w3": "w1", "w2": "w2"}[shard_id]

        WEIGHT_SCALE_SUPPORTED = [e.value for e in FusedMoeWeightScaleSupported]
        # Fetch the dim to shard the parameter/loaded weight
        # based on the shard id. This will be whatever
        # dimension intermediate_size is used.
        SHARD_ID_TO_SHARDED_DIM = {"w1": 0, "w2": 1, "w3": 0}

        expert_data = param.data[expert_id]

        # is_transposed: if the dim to shard the weight
        # should be flipped. Required by GPTQ, compressed-tensors
        # should be whatever dimension intermediate_size is
        is_transposed = getattr(param, "is_transposed", False)
        shard_dim = SHARD_ID_TO_SHARDED_DIM[shard_id]
        if is_transposed:
            shard_dim = int(not shard_dim)

        if self._maybe_load_bf16_shared_expert_as_fp4(
            param=param,
            loaded_weight=loaded_weight,
            shard_id=shard_id,
            expert_id=expert_id,
            shard_dim=shard_dim,
        ):
            return

        if self._maybe_load_fp8_shared_expert_as_fp4(
            param=param,
            loaded_weight=loaded_weight,
            weight_name=weight_name,
            shard_id=shard_id,
            expert_id=expert_id,
            shard_dim=shard_dim,
        ):
            return

        # Case input scale: input_scale loading is only supported for fp8
        if "input_scale" in weight_name:
            # INT4-FP8 (INT4 MoE Weight, FP8 Compute): Adjust input_scale for e4m3fnuz (AMD)
            if _is_hip and get_bool_env_var("SGLANG_INT4_WEIGHT"):
                loaded_weight = loaded_weight * 2.0

            # this is needed for compressed-tensors only
            loaded_weight = loaded_weight.to(param.data.device)

            if (
                (
                    "compressed" in method.__class__.__name__.lower()
                    or "w4afp8" in self.quant_config.get_name()
                )
                and (param.data[expert_id] != 1).any()
                and ((param.data[expert_id] - loaded_weight).abs() > 1e-5).any()
            ):
                raise ValueError(
                    "input_scales of w1 and w3 of a layer "
                    f"must be equal. But got {param.data[expert_id]} "
                    f"vs. {loaded_weight}"
                )

            self._load_single_value(
                param=param, loaded_weight=loaded_weight, expert_id=expert_id
            )
            return

        # Case g_idx
        if "g_idx" in weight_name:
            self._load_g_idx(
                shard_dim=0,
                shard_id=shard_id,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
            )
            return

        if "ModelOpt" in method.__class__.__name__:
            # Determine per-tensor weight scale patterns based on variant
            is_fp4_variant = isinstance(method, ModelOptNvFp4FusedMoEMethod)

            # FP4 uses "weight_scale_2" for per-tensor, FP8 uses "weight_scale" for per-tensor
            per_tensor_conditions = (
                "weight_scale_2" in weight_name
                if is_fp4_variant
                else "weight_scale" in weight_name
            ) or "input_scale" in weight_name

            if per_tensor_conditions:
                self._load_per_tensor_weight_scale(
                    shard_id=shard_id,
                    param=param,
                    loaded_weight=loaded_weight,
                    expert_id=expert_id,
                )
            elif "weight" in weight_name:
                self._load_model_weight_or_group_weight_scale(
                    shard_id=shard_id,
                    shard_dim=shard_dim,
                    loaded_weight=loaded_weight,
                    expert_data=expert_data,
                    load_full_w2=getattr(param, "load_full_w2", False),
                )
            return

        # Case weight scales and zero_points
        if "scale" in weight_name or "zero" in weight_name or "offset" in weight_name:
            # load the weight scales and zp based on the quantization scheme
            # supported weight scales/zp can be found in
            # FusedMoeWeightScaleSupported
            # TODO @dsikka: once hardened, refactor to use vLLM Parameters
            # specific to each case
            quant_method = getattr(param, "quant_method", None)
            if quant_method == FusedMoeWeightScaleSupported.CHANNEL.value:
                # INT4-FP8 (INT4 MoE Weight, FP8 Compute): Adjust INT4 column-wise scaling number to e4m3fnuz (AMD)
                if _is_hip and get_bool_env_var("SGLANG_INT4_WEIGHT"):
                    loaded_weight = loaded_weight * 0.5

                self._load_per_channel_weight_scale(
                    shard_id=shard_id,
                    shard_dim=shard_dim,
                    loaded_weight=loaded_weight,
                    expert_data=expert_data,
                )
            elif quant_method in [
                FusedMoeWeightScaleSupported.GROUP.value,
                FusedMoeWeightScaleSupported.BLOCK.value,
            ]:
                self._load_model_weight_or_group_weight_scale(
                    shard_id=shard_id,
                    shard_dim=shard_dim,
                    loaded_weight=loaded_weight,
                    expert_data=expert_data,
                    load_full_w2=getattr(param, "load_full_w2", False),
                )
            elif quant_method == FusedMoeWeightScaleSupported.TENSOR.value:
                # INT4-FP8 (INT4 MoE Weight, FP8 Compute): Adjust FP8 per-tensor scaling number for e4m3fnuz (AMD)
                if _is_hip and get_bool_env_var("SGLANG_INT4_WEIGHT"):
                    loaded_weight = loaded_weight * 2.0

                self._load_per_tensor_weight_scale(
                    shard_id=shard_id,
                    param=param,
                    loaded_weight=loaded_weight,
                    expert_id=expert_id,
                )
            else:
                raise ValueError(
                    f"quant method must be one of {WEIGHT_SCALE_SUPPORTED}"
                )
            return

        # Case weight_shape
        if "weight_shape" in weight_name:
            # only required by compressed-tensors
            self._load_single_value(
                param=param, loaded_weight=loaded_weight, expert_id=expert_id
            )
            return

        # Case model weights
        if "weight" in weight_name:
            fp8_dtypes = (torch.float8_e4m3fn, torch.float8_e4m3fnuz)
            if (
                isinstance(method, Fp8MoEMethod)
                and method.use_mxfp8
                and expert_data.dtype in fp8_dtypes
                and loaded_weight.dtype not in fp8_dtypes
            ):
                # Once the experts are quantized in place, a plain copy would
                # cast silently and leave the scales describing the old weights.
                raise ValueError(
                    f"{weight_name} is {loaded_weight.dtype}, but the MXFP8 "
                    f"experts hold {expert_data.dtype}; an update of a quantized "
                    "layer has to deliver the experts already quantized."
                )
            self._load_model_weight_or_group_weight_scale(
                shard_id=shard_id,
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
                load_full_w2=getattr(param, "load_full_w2", False),
            )
            return

        if (
            "bias" in weight_name
            and self.quant_config.quant_description["quant_method"] == "modelslim"
        ):
            self._load_per_channel_weight_scale(
                shard_id=shard_id,
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
            )

    def _load_stacked(
        self,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
    ) -> bool:
        """Load a stacked [num_experts, ...] w1/w2/w3 tensor as weight_loader would
        expert by expert; returns False, loading nothing, when it cannot."""
        if shard_id not in ("w1", "w2", "w3"):
            return False
        # Only the methods _weight_loader_impl loads with a plain narrow + copy.
        method = self.scheme if self.scheme is not None else self.quant_method
        if self.weight_load_method is not None or type(method) not in (
            Fp8MoEMethod,
            UnquantizedFusedMoEMethod,
        ):
            return False
        # A ModelOpt config reaches those methods too, for a mixed-precision
        # checkpoint or an excluded layer, and _load_w2 takes 2D tensors only.
        if self.quant_config is not None and "modelopt" in self.quant_config.get_name():
            return False
        # A cast is left to the per-expert path, which checks it.
        if (
            loaded_weight.dim() != param.data.dim()
            or loaded_weight.shape[0] != param.data.shape[0]
            or loaded_weight.dtype != param.data.dtype
        ):
            return False
        # A transposed view is gathered element by element on the CPU, and one
        # gather of the whole stack is slower than one per expert.
        if loaded_weight.stride(-1) != 1:
            return False
        # Local expert ids must equal checkpoint expert ids.
        if (
            self.moe_ep_size != 1
            or self.num_local_experts != param.data.shape[0]
            or self._has_fused_shared
        ):
            return False
        if self.uses_expert_location:
            metadata = get_global_expert_location_metadata()
            if metadata is not None:
                physical_to_logical = metadata.physical_to_logical_map_cpu[
                    self.layer_id
                ]
                if physical_to_logical.numel() != param.data.shape[0] or not (
                    torch.equal(
                        physical_to_logical,
                        torch.arange(
                            physical_to_logical.numel(),
                            dtype=physical_to_logical.dtype,
                            device=physical_to_logical.device,
                        ),
                    )
                ):
                    return False
        if "scale" in weight_name or "zero" in weight_name or "offset" in weight_name:
            # Those methods load only a blockwise weight scale this way.
            if "input_scale" in weight_name or not (
                isinstance(method, Fp8MoEMethod) and method.block_quant
            ):
                return False
        elif (
            "weight" not in weight_name
            or "g_idx" in weight_name
            or "weight_shape" in weight_name
            or "bias" in weight_name
        ):
            return False

        if isinstance(method, UnquantizedFusedMoEMethod):
            method.maybe_restore_flashinfer_trtllm_bf16_weight_shape_for_load(
                layer=self,
                param=param,
                weight_name=weight_name,
            )
        elif self.use_flashinfer_trtllm_moe:
            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                clear_mxfp8_shuffle_index_cache,
            )

            clear_mxfp8_shuffle_index_cache()
        if self.use_flashinfer_trtllm_moe:
            shard_id = {"w1": "w3", "w3": "w1", "w2": "w2"}[shard_id]
        # The expert dim leads, so the shard dim moves one to the right.
        shard_dim = {"w1": 0, "w2": 1, "w3": 0}[shard_id] + 1
        self._load_model_weight_or_group_weight_scale(
            shard_id=shard_id,
            shard_dim=shard_dim,
            loaded_weight=loaded_weight,
            expert_data=param.data,
            load_full_w2=False,
        )
        return True

    def weight_loader_fused(
        self,
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
    ) -> None:
        # Mirror _weight_loader_impl: the trtllm bf16 prep reshapes expert weights
        # into block layout; hot weight updates must restore canonical shapes first.
        method = _weight_layout_method(self)
        if isinstance(method, KTEPWrapperMethod):
            method = method.gpu_method
        if isinstance(method, UnquantizedFusedMoEMethod):
            method.maybe_restore_flashinfer_trtllm_bf16_weight_shape_for_load(
                layer=self,
                param=param,
                weight_name=weight_name,
            )

        if (
            self.quant_config is not None
            and self.quant_config.get_name() == "mxfp4"
            and self.quant_config.is_static_cfg()
        ):
            if "bias" in weight_name:
                dim1 = loaded_weight.shape[1]
                param.data[:, :dim1].copy_(loaded_weight)
            elif "scale" in weight_name:
                param.data.copy_(loaded_weight)
            else:
                dim1 = loaded_weight.shape[1]
                dim2 = loaded_weight.shape[2]
                param.data[:, :dim1, :dim2].copy_(loaded_weight)
            return

        # compressed-tensors checkpoints with packed weights are stored flipped
        # TODO: check self.quant_method.quant_config.quant_format
        # against known CompressionFormat enum values that have this quality
        method = _weight_layout_method(self)
        if self.scheme is not None:
            method = self.scheme
        if isinstance(method, Fp8MoEMethod) and (self.use_flashinfer_trtllm_moe):
            # Drop the GPU mxfp8 shuffle-index cache on every reload for mxfp8 trtllm, trtllm_routed
            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                clear_mxfp8_shuffle_index_cache,
            )

            clear_mxfp8_shuffle_index_cache()
        loaded_weight = (
            loaded_weight.t().contiguous()
            if (
                method.__class__.__name__
                in [
                    "CompressedTensorsWNA16MoE",
                    "CompressedTensorsWNA16TritonMoE",
                    "CompressedTensorsWNA16DeepGemmMoE",
                ]
            )
            and "zero" not in weight_name
            else loaded_weight
        )

        if shard_id not in ("w13", "w2"):
            raise ValueError(f"shard_id must be ['w13','w2'] but got {shard_id}.")

        # Fetch the dim to shard the parameter/loaded weight
        # based on the shard id. This will be whatever
        # dimension intermediate_size is used.
        SHARD_ID_TO_SHARDED_DIM = {"w13": 1, "w2": 2}
        SHARD_ID_TO_SHARDED_DIM_TRANSPOSE = {"w13": 2, "w2": 1}

        expert_data = param.data
        is_bias = expert_data.dim() == 2

        # is_transposed: if the dim to shard the weight
        # should be flipped. Required by GPTQ, compressed-tensors
        # should be whatever dimension intermediate_size is
        is_transposed = getattr(param, "is_transposed", False)
        shard_dim = (
            SHARD_ID_TO_SHARDED_DIM[shard_id]
            if not is_transposed
            else SHARD_ID_TO_SHARDED_DIM_TRANSPOSE[shard_id]
        )

        # Case model weights
        if "weight" in weight_name:
            self._load_model_weight_or_group_weight_scale(
                shard_id=shard_id,
                shard_dim=shard_dim,
                loaded_weight=loaded_weight,
                expert_data=expert_data,
                is_bias=is_bias,
            )
            return
        else:
            logging.warning(
                f"Unsupported weight_name {weight_name} for FusedMoE weight_loader_fused. Nothing is loaded."
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
        pre_quant_input: Optional[Tuple] = None,
    ):
        if self._ep_load_for_tp:
            raise RuntimeError(
                "Internal error: forward() called while model is still in EP-load state. "
                "ep_to_tp_transform() must be called after load_weights() before inference for TP."
            )
        if self._use_ascend_fuseep:
            from sglang.srt.hardware_backend.npu.moe.fuseep import forward_fuseep

            return forward_fuseep(self, hidden_states, topk_output)
        if is_in_tc_piecewise_cuda_graph():
            if TopKOutputChecker.format_is_bypassed(topk_output) and (
                topk_output.needs_select_experts
                or topk_output.num_token_non_padded is not None
            ):
                # The opaque logits-only op carries neither the padding bound nor the
                # full TopK config that select_experts needs.
                return self.forward_impl(
                    hidden_states, topk_output, pre_quant_input=pre_quant_input
                )
            if TopKOutputChecker.format_is_standard(topk_output):
                return moe_forward_piecewise_cuda_graph_impl(
                    hidden_states,
                    topk_output.topk_weights,
                    topk_output.topk_ids,
                    topk_output.router_logits,
                    self.layer_id,
                )
            elif TopKOutputChecker.format_is_bypassed(topk_output):
                return fused_moe_bypassed_piecewise_cuda_graph_impl(
                    hidden_states,
                    topk_output.router_logits,
                    topk_output.topk_config.top_k,
                    topk_output.topk_config.topk_group,
                    topk_output.topk_config.num_expert_group,
                    topk_output.topk_config.correction_bias,
                    topk_output.topk_config.renormalize,
                    self.layer_id,
                    topk_output.topk_config.allow_routed_experts_capture,
                )
            else:
                # Make sure there is torch lib op registration for the whole moe layer
                return self.forward_impl(
                    hidden_states, topk_output, pre_quant_input=pre_quant_input
                )
        else:
            return self.forward_impl(
                hidden_states, topk_output, pre_quant_input=pre_quant_input
            )

    def forward_impl(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
        pre_quant_input: Optional[Tuple] = None,
    ):
        origin_hidden_states_dim = hidden_states.shape[-1]
        assert self.quant_method is not None

        if self._dwdp_bound:
            dwdp_mgr = get_global_dwdp_manager()
            dwdp_mgr.wait_prefetch(self.layer_id)

        dispatch_output = self._dispatch_with_pre_quant(
            hidden_states, topk_output, pre_quant_input
        )

        combine_input = self.run_moe_core(
            dispatch_output=dispatch_output,
        )

        if self._dwdp_bound:
            dwdp_mgr.record_compute_and_prefetch_next(self.layer_id)

        with use_symmetric_memory(
            get_parallel().tp_group, disabled=not is_allocation_symmetric()
        ):
            final_hidden_states = self.dispatcher.combine(combine_input=combine_input)

            # TODO: should we add some conditions here?
            final_hidden_states = final_hidden_states[
                ..., :origin_hidden_states_dim
            ].contiguous()

        if self.reduce_results and (self.moe_tp_size > 1 or self.moe_ep_size > 1):
            final_hidden_states = tensor_model_parallel_all_reduce(final_hidden_states)

        return final_hidden_states

    def _dispatch_with_pre_quant(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
        pre_quant_input: Optional[Tuple],
    ) -> DispatchOutput:
        dispatch_output = self.dispatcher.dispatch(
            hidden_states=hidden_states, topk_output=topk_output
        )
        if isinstance(pre_quant_input, GatheredMxfp8Scale):
            return dispatch_output._replace(hidden_states_scale=pre_quant_input.scale)
        if (
            pre_quant_input is not None
            and dispatch_output.format.is_standard()
            and dispatch_output.hidden_states_scale is None
        ):
            # Dropping an Mxfp8RoutedInputPreQuant here would leave its side
            # stream unjoined under CUDA-graph capture.
            dispatch_output = dispatch_output._replace(
                hidden_states_pre_quant=pre_quant_input
            )
        return dispatch_output

    def forward_deferred_finalize(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
        pre_quant_input: Optional[Tuple] = None,
    ):
        assert self.quant_method is not None
        from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
            flashinfer_trtllm_deferred_finalize_context,
        )

        dispatch_output = self._dispatch_with_pre_quant(
            hidden_states, topk_output, pre_quant_input
        )

        with flashinfer_trtllm_deferred_finalize_context():
            combine_input = self.run_moe_core(dispatch_output=dispatch_output)

        return self.dispatcher.combine(combine_input=combine_input)

    def run_moe_core(self, dispatch_output: DispatchOutput) -> CombineInput:
        # TODO: consider using symmetric memory
        return self.quant_method.apply(
            layer=self,
            dispatch_output=dispatch_output,
        )

    @staticmethod
    def load_stacked_expert_weights(
        param: torch.nn.Parameter,
        loaded_weight: torch.Tensor,
        weight_name: str,
        shard_id: str,
    ) -> None:
        """Load a checkpoint tensor that stacks every expert on its leading dim."""
        weight_loader = param.weight_loader
        # Only FusedMoE's own loader takes the stack (expert_id None); a quant
        # method's wrapper around it expects one expert per call.
        if (
            inspect.ismethod(weight_loader)
            and weight_loader.__func__ is FusedMoE.weight_loader
        ):
            weight_loader(param, loaded_weight, weight_name, shard_id, None)
            return
        for expert_id in range(loaded_weight.shape[0]):
            weight_loader(
                param, loaded_weight[expert_id], weight_name, shard_id, expert_id
            )

    @classmethod
    def make_expert_params_mapping(
        cls,
        ckpt_gate_proj_name: str,
        ckpt_down_proj_name: str,
        ckpt_up_proj_name: str,
        num_experts: int,
    ) -> List[Tuple[str, str, int, str]]:
        return [
            # (param_name, weight_name, expert_id, shard_id)
            (
                (
                    "experts.w13_"
                    if weight_name in [ckpt_gate_proj_name, ckpt_up_proj_name]
                    else "experts.w2_"
                ),
                f"experts.{expert_id}.{weight_name}.",
                expert_id,
                shard_id,
            )
            for expert_id in range(num_experts)
            for shard_id, weight_name in [
                ("w1", ckpt_gate_proj_name),
                ("w2", ckpt_down_proj_name),
                ("w3", ckpt_up_proj_name),
            ]
        ]

    @classmethod
    def make_expert_params_mapping_fused(
        cls,
        ckpt_gate_up_proj_name: str,
        ckpt_down_proj_name: str,
        ckpt_gate_up_proj_bias_name: str,
        ckpt_down_proj_bias_name: str,
    ):
        return [
            ("experts.w13_weight", f"experts.{ckpt_gate_up_proj_name}", "w13"),
            (
                "experts.w13_weight_bias",
                f"experts.{ckpt_gate_up_proj_bias_name}",
                "w13",
            ),
            ("experts.w2_weight", f"experts.{ckpt_down_proj_name}", "w2"),
            ("experts.w2_weight_bias", f"experts.{ckpt_down_proj_bias_name}", "w2"),
        ]

    @classmethod
    def make_expert_params_mapping_fused_mxfp4(
        cls,
        ckpt_gate_up_proj_name: str,
        ckpt_down_proj_name: str,
        ckpt_gate_up_proj_bias_name: str,
        ckpt_down_proj_bias_name: str,
        ckpt_gate_up_proj_scale_name: str,
        ckpt_down_proj_scale_name: str,
    ):
        return [
            ("experts.w13_weight", f"experts.{ckpt_gate_up_proj_name}", "w13"),
            (
                "experts.w13_weight_bias",
                f"experts.{ckpt_gate_up_proj_bias_name}",
                "w13",
            ),
            ("experts.w2_weight", f"experts.{ckpt_down_proj_name}", "w2"),
            ("experts.w2_weight_bias", f"experts.{ckpt_down_proj_bias_name}", "w2"),
            (
                "experts.w13_weight_scale",
                f"experts.{ckpt_gate_up_proj_scale_name}",
                "w13",
            ),
            ("experts.w2_weight_scale", f"experts.{ckpt_down_proj_scale_name}", "w2"),
        ]

    @classmethod
    def make_expert_input_scale_params_mapping(
        cls,
        num_experts: int,
    ) -> List[Tuple[str, str, int, str]]:
        # (param_name, weight_name, expert_id, shard_id)
        return [
            (
                "experts.w13_" if shard_id in ["w1", "w3"] else "experts.w2_",
                f"experts.{expert_id}.{shard_id}.",
                expert_id,
                shard_id,
            )
            for expert_id in range(num_experts)
            for shard_id in ["w1", "w2", "w3"]
        ]

    def set_overlap_args(
        self, down_gemm_overlap_args: DownGemmOverlapArgs, meta_overlap_args: dict
    ):
        if self.runner is not None:
            self.runner.set_overlap_args(down_gemm_overlap_args, meta_overlap_args)
        else:
            # TODO: remove this branch after MoE refactor
            self.down_gemm_overlap_args = down_gemm_overlap_args
            self.meta_overlap_args = meta_overlap_args

    def clear_overlap_args(self) -> None:
        if self.runner is not None:
            self.runner.clear_overlap_args()
        else:
            # TODO: remove this branch after MoE refactor
            self.down_gemm_overlap_args = None
            self.meta_overlap_args = None

    def materialize_gguf_weights(self) -> None:
        """Process weights after loading, especially for GGUF quantization.

        This materializes GGUF UninitializedParameters from their data_containers.
        """

        for name, param in list(self.named_parameters()):
            is_gguf_weight = getattr(param, "is_gguf_weight", False)

            if is_gguf_weight and isinstance(param, UninitializedParameter):
                data_container = getattr(param, "data_container", [])
                expert_data_map = getattr(param, "expert_data_map", {})
                tensor_shape = getattr(param, "tensor_shape", None)

                if data_container and tensor_shape:
                    # Determine the structure from expert_data_map
                    num_experts = tensor_shape[0]

                    # Collect weights by expert
                    expert_weights = {}
                    for (expert_id, shard_id), weight in expert_data_map.items():
                        if expert_id not in expert_weights:
                            expert_weights[expert_id] = {}
                        expert_weights[expert_id][shard_id] = weight

                    # Build the full tensor
                    if "w13" in name:
                        # w13 is gate+up fused
                        weight_list = []
                        for e in range(num_experts):
                            if e in expert_weights:
                                w1 = expert_weights[e].get("w1")
                                w3 = expert_weights[e].get("w3")

                                if w1 is not None and w3 is not None:
                                    fused = torch.cat([w1, w3], dim=0)
                                    weight_list.append(fused)

                        if weight_list:
                            stacked = torch.stack(weight_list, dim=0)
                            param.materialize(stacked.shape, dtype=stacked.dtype)
                            param.data.copy_(stacked)
                    elif "w2" in name:
                        # w2 is down projection
                        weight_list = []
                        for e in range(num_experts):
                            if e in expert_weights and "w2" in expert_weights[e]:
                                w2_weight = expert_weights[e]["w2"]
                                weight_list.append(w2_weight)

                        if weight_list:
                            stacked = torch.stack(weight_list, dim=0)
                            param.materialize(stacked.shape, dtype=stacked.dtype)
                            param.data.copy_(stacked)


@register_custom_op(out_shape="hidden_states")
def moe_forward_piecewise_cuda_graph_impl(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    router_logits: torch.Tensor,
    layer_id: int,
) -> torch.Tensor:
    # only standard topk output is supported for piecewise cuda graph
    topk_output = StandardTopKOutput(
        topk_weights=topk_weights, topk_ids=topk_ids, router_logits=router_logits
    )
    forward_context = get_tc_piecewise_forward_context()
    moe_layer = forward_context.moe_layers[layer_id]
    return moe_layer.forward_impl(hidden_states, topk_output)


@register_custom_op(out_shape="hidden_states")
def fused_moe_bypassed_piecewise_cuda_graph_impl(
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    top_k: int,
    topk_group: Optional[int],
    num_expert_group: Optional[int],
    correction_bias: Optional[torch.Tensor],
    renormalize: bool,
    layer_id: int,
    allow_routed_experts_capture: bool,
) -> torch.Tensor:
    topk_output = BypassedTopKOutput(
        hidden_states=hidden_states,
        raw_router_logits=router_logits,
        topk_config=TopKConfig(
            top_k=top_k,
            topk_group=topk_group,
            num_expert_group=num_expert_group,
            correction_bias=correction_bias,
            renormalize=renormalize,
            allow_routed_experts_capture=allow_routed_experts_capture,
            layer_id=layer_id,
        ),
    )
    forward_context = get_tc_piecewise_forward_context()
    moe_layer = forward_context.moe_layers[layer_id]
    return moe_layer.forward_impl(hidden_states, topk_output)
