# Copyright 2023-2024 SGLang Team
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
"""Mega-MoE forward path and expert-weight prep shared by Deepseek V2/V4."""

from __future__ import annotations

import functools
import inspect
import logging
import os
from contextlib import contextmanager, nullcontext
from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.kernels.ops.moe.dsv4 import mega_moe_pre_dispatch
from sglang.srt.configs.moe_model_registry import model_supports_deepep_v2
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers.attention.dsa.utils import is_dsa_enable_prefill_cp
from sglang.srt.layers.dp_attention import get_dp_global_num_tokens
from sglang.srt.layers.moe.mega_gate import run_mega_gate, should_use_mega_gate
from sglang.srt.layers.moe.mega_moe_sm90 import (
    build_sm90_mxfp4_mega_moe_experts_weights,
    is_sm90_fp8_mega_moe_available,
    run_sm90_mega_routed,
)
from sglang.srt.layers.moe.utils import MoeA2ABackend, get_moe_a2a_backend
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.multimodal.dsv41.vl_routing import vision_topk
from sglang.srt.runtime_context import get_context, get_forward, get_lora, get_parallel
from sglang.srt.utils import get_device_sm, is_hip, is_sm100_supported

if TYPE_CHECKING:
    from deep_gemm import SymmBuffer

    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE


logger = logging.getLogger(__name__)

_MEGA_MOE_SYMM_BUFFER: dict = {}
_is_hip = is_hip()
_device_sm = get_device_sm()


def _use_amd_flydsl_mega_moe(a2a_backend: MoeA2ABackend) -> bool:
    # DeepGEMM MegaMoE has no ROCm kernels: megamoe on ROCm is aiter MegaMoEv2.
    return _is_hip and a2a_backend.is_megamoe()


@functools.cache
def mega_moe_uses_fp8_combine() -> bool:
    return int(os.environ.get("DG_USE_FP8_COMBINE", "0") or 0) != 0


_MEGA_MOE_ONLINE_UPDATE_ERROR_BASE = (
    "Online weight updates are not supported with --moe-a2a-backend megamoe: "
    "DeepGEMM MegaMoE transforms expert weights and scales in place and "
    "captured CUDA graphs retain those buffers."
)
MEGA_MOE_ONLINE_UPDATE_ERROR = (
    f"{_MEGA_MOE_ONLINE_UPDATE_ERROR_BASE} "
    "Restart with a non-MegaMoE --moe-a2a-backend for online weight updates."
)
MEGA_MOE_ONLINE_UPDATE_ERROR_DEEPEP_V2 = (
    f"{_MEGA_MOE_ONLINE_UPDATE_ERROR_BASE} "
    "Restart with --moe-a2a-backend deepep_v2 for online weight updates."
)


def mega_moe_online_update_error(hf_config=None) -> str:
    if hf_config is not None and model_supports_deepep_v2(hf_config):
        return MEGA_MOE_ONLINE_UPDATE_ERROR_DEEPEP_V2
    return MEGA_MOE_ONLINE_UPDATE_ERROR


def _config_has_routed_experts(hf_config) -> bool:
    if hf_config is None:
        return False
    for cfg in (hf_config, getattr(hf_config, "text_config", None)):
        if cfg is None:
            continue
        for attr in ("n_routed_experts", "num_experts", "num_local_experts"):
            val = getattr(cfg, attr, None)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return True
    return False


def is_mega_moe_relu2(experts_or_config) -> bool:
    config = getattr(experts_or_config, "moe_runner_config", experts_or_config)
    return (
        config is not None
        and not getattr(config, "is_gated", True)
        and getattr(config, "activation", None) == "relu2"
    )


def _mega_moe_ep_rank(layer=None) -> Optional[int]:
    if layer is not None and (rank := getattr(layer, "moe_ep_rank", None)) is not None:
        return rank
    try:
        return get_parallel().moe_ep_rank
    except RuntimeError:
        return None


def _mega_moe_mma_type(experts) -> str:
    if experts._mega_moe_nvfp4:
        return "nvfp4xnvfp4"
    # Per layer: a draft may differ from the target (its resolved MoE choices).
    if experts._mega_moe_w4a4:
        return "mxf4xmxf4"
    # The kernel dispatches on the weight dtype: E4M3 weights are the W8A8
    # (fp8xfp8) kind, packed E2M1 weights (int8/uint8) are W4A8.
    return "fp8xfp8" if experts.w13_weight.dtype == torch.float8_e4m3fn else "fp8xfp4"


@functools.lru_cache(maxsize=4)
def _mega_moe_max_num_sms(min_reserved_num_sms: int = 0) -> Optional[int]:
    if _device_sm < 90:
        return None

    # Physical count, not deep_gemm.get_num_sms(): two-batch overlap and the DSA
    # indexer reconfigure that process-wide, so reserving on top would compound.
    num_sms = torch.cuda.get_device_properties(device="cuda").multi_processor_count
    reserved_num_sms = max(
        envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS.get(), min_reserved_num_sms, 0
    )
    return max(2, num_sms - reserved_num_sms)


@contextmanager
def _deep_gemm_num_sms(num_sms: int):
    """DeepGEMM launches inside use at most ``num_sms`` SMs (rounded down to even)."""
    import deep_gemm

    current = deep_gemm.get_num_sms()
    deep_gemm.set_num_sms(max(2, min(num_sms - num_sms % 2, current)))
    try:
        yield
    finally:
        deep_gemm.set_num_sms(current)


def _mega_moe_target_num_sms(
    current_num_sms: int, min_reserved_num_sms: int = 0
) -> int:
    max_num_sms = _mega_moe_max_num_sms(min_reserved_num_sms)
    if max_num_sms is None:
        return current_num_sms
    # Stay under an outer context's budget instead of claiming SMs back from it.
    target_num_sms = min(max_num_sms, current_num_sms)
    # Round down: the clustered launch needs an even CTA count.
    return target_num_sms - (target_num_sms % 2)


@contextmanager
def _configure_mega_moe_deep_gemm_num_sms(deep_gemm, min_reserved_num_sms: int = 0):
    if _mega_moe_max_num_sms(min_reserved_num_sms) is None:
        yield
        return

    current_num_sms = deep_gemm.get_num_sms()
    target_num_sms = _mega_moe_target_num_sms(current_num_sms, min_reserved_num_sms)
    if target_num_sms < 2:
        raise RuntimeError(
            f"MegaMoE needs at least 2 SMs; the enclosing DeepGEMM budget is "
            f"{current_num_sms}"
        )
    if target_num_sms == current_num_sms:
        yield
        return

    deep_gemm.set_num_sms(target_num_sms)
    try:
        yield
    finally:
        deep_gemm.set_num_sms(current_num_sms)


def check_mega_moe_shapes(
    hidden: int, intermediate: int, mma_type: str, *, relu2: bool = False
) -> None:
    # SGLang's pre-dispatch requires 16-byte input SF rows (hidden % 512).
    # The pinned DeepGEMM FP8/FP4 path copies intermediate scales separately
    # from token TMA loads, so intermediate % 128 suffices, including V4.1
    # Flash's 2304-wide intermediate dimension. The MXFP4 path writes and loads
    # the intermediate SFs MN-major (token-contiguous) as well, so it needs the
    # same 128 only. Non-gated ReLU2 requires intermediate % 256.
    # Keep the existing restrictions on the other MMA paths.
    scale_group = 16 if mma_type == "nvfp4xnvfp4" else 32
    if relu2:
        align = 256
    else:
        align = (
            128 if mma_type in ("fp8xfp4", "fp8xfp8", "mxf4xmxf4") else 16 * scale_group
        )
    hidden_align = 16 * scale_group
    if hidden % hidden_align != 0 or intermediate % align != 0:
        raise ValueError(
            f"DeepGEMM MegaMoE ({mma_type}) needs hidden_size to be a multiple "
            f"of {hidden_align} and moe_intermediate_size to be a multiple of "
            f"{align}; got "
            f"hidden_size={hidden}, moe_intermediate_size={intermediate}. "
            "Use another --moe-a2a-backend for this model."
        )


# MegaMoESignals limits in sgl-deep-gemm.
_DEEPGEMM_MEGA_MOE_MAX_EXPERTS = 2048
_DEEPGEMM_MEGA_MOE_MAX_EXPERTS_PER_RANK = 512


def check_mega_moe_num_experts(num_experts: int, ep_size: int) -> None:
    num_experts_per_rank = num_experts // ep_size
    if (
        num_experts <= _DEEPGEMM_MEGA_MOE_MAX_EXPERTS
        and num_experts_per_rank <= _DEEPGEMM_MEGA_MOE_MAX_EXPERTS_PER_RANK
    ):
        return
    raise ValueError(
        "DeepGEMM MegaMoE supports at most "
        f"{_DEEPGEMM_MEGA_MOE_MAX_EXPERTS} routed experts and "
        f"{_DEEPGEMM_MEGA_MOE_MAX_EXPERTS_PER_RANK} routed experts per rank; got "
        f"{num_experts} experts over an EP group of {ep_size} rank(s) = "
        f"{num_experts_per_rank} per rank. --moe-a2a-backend megamoe sets the EP "
        "size to --tp-size, so raise --tp-size until the experts per rank fit, "
        "or use another --moe-a2a-backend for this model."
    )


def _get_mega_moe_symm_buffer(
    group,
    num_experts: int,
    num_max_tokens_per_rank: int,
    num_topk: int,
    hidden: int,
    intermediate_hidden: int,
    num_shared_experts: int = 0,
    *,
    mma_type: str,
    activation: str = "swiglu",
) -> SymmBuffer:
    import deep_gemm

    # Allocate the symmetric buffer at the full (min_reserved_num_sms=0) SM budget
    # so launching fp8_fp4_mega_moe with a lower active SM cap during CUDA graph
    # capture reuses this buffer instead of triggering a fresh NVSHMEM allocation.
    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
        key = (
            id(group),
            num_max_tokens_per_rank,
            num_experts,
            num_topk,
            hidden,
            intermediate_hidden,
            mma_type,
            activation,
            num_shared_experts,
            deep_gemm.get_num_sms(),
        )
        buf = _MEGA_MOE_SYMM_BUFFER.get(key)
        if buf is None:
            shape = (
                group,
                num_experts,
                num_max_tokens_per_rank,
                num_topk,
                hidden,
                intermediate_hidden,
            )
            if _device_sm == 90 and mma_type == "fp8xfp4":
                assert num_shared_experts == 0
                buf = deep_gemm.get_symm_buffer_for_sm90_mega_moe(
                    *shape, use_fp8_fp4=True, activation=activation
                )
            else:
                buf = deep_gemm.get_symm_buffer_for_mega_moe(
                    *shape,
                    num_shared_experts=num_shared_experts,
                    mma_type=mma_type,
                    activation=activation,
                )
            _MEGA_MOE_SYMM_BUFFER[key] = buf
            # Only the SM100 kernels read the SM locality map.
            # Cache it and stop the MLOPart MPS helper, which blocks cuda-checkpoint.
            if is_sm100_supported():
                _destroy_mega_moe_localizer()
    return buf


def _destroy_mega_moe_localizer() -> None:
    """Stop DeepGEMM's MLOPart helper and wait for its MPS daemon and server to exit;
    `deep_gemm.destroy_localizer` returns before the server frees its device memory."""
    import deep_gemm
    import psutil

    mps = []
    try:
        from deep_gemm.utils import mlopart

        helper = mlopart._mlopart
        if helper is not None:
            mps = psutil.Process(helper.client.pid).children(recursive=True)
    except (ImportError, AttributeError, psutil.Error):
        pass
    deep_gemm.destroy_localizer()
    # On B300 a 5 s pause was enough for the MPS server to free its memory;
    # not tuned further.
    _, alive = psutil.wait_procs(mps, timeout=5)
    if alive:
        logger.warning(
            f"MLOPart MPS processes still running after 5 s: {[p.pid for p in alive]}"
        )


def is_mega_moe_experts_ready(experts) -> bool:
    if not experts._mega_moe_weights_built:
        return False
    if _device_sm == 90:
        return experts._mega_moe_sm90_mxfp4 or is_sm90_fp8_mega_moe_available(experts)
    # The SM100 mega kernels exist for compute capability 10.x only.
    return _device_sm // 10 == 10


def should_use_mega_moe(moe: DeepseekV2MoE, hidden_states: torch.Tensor) -> bool:
    if _use_amd_flydsl_mega_moe(moe.moe_a2a_backend):
        from sglang.srt.layers.moe.mega_moe_flydsl import (
            should_use_mega_moe as should_use_flydsl_mega_moe,
        )

        return should_use_flydsl_mega_moe(moe, hidden_states)

    if not moe.moe_a2a_backend.is_megamoe():
        return False
    if not getattr(moe.experts, "_mega_moe_weights_built", False):
        ep_size = getattr(moe.experts, "moe_ep_size", getattr(moe, "moe_ep_size", 1))
        if ep_size > 1:
            ep_rank = getattr(moe.experts, "moe_ep_rank", 0)
            raise RuntimeError(
                f"MegaMoE layer {getattr(moe, 'layer_id', '?')} (ep_rank={ep_rank}, "
                f"ep_size={ep_size}) has _mega_moe_weights_built=False; set "
                "--speculative-moe-a2a-backend none for unquantized draft layers."
            )
        return False
    if not is_mega_moe_experts_ready(moe.experts):
        return False
    if get_is_capture_mode():
        return True

    global_num_tokens = get_dp_global_num_tokens()
    if global_num_tokens and not is_dsa_enable_prefill_cp():
        max_tokens_per_rank = max(global_num_tokens)
    else:
        max_tokens_per_rank = hidden_states.shape[0]
    cap = envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    if max_tokens_per_rank <= cap:
        return True
    assert not (
        (_device_sm == 90 and moe.experts._mega_moe_sm90_mxfp4)
        or getattr(moe.experts, "_mega_moe_weights_localized", False)
    ), (
        f"mega MoE: {max_tokens_per_rank} tokens per rank exceed "
        f"SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK={cap}; repacked "
        f"weights have no non-mega fallback — raise the env var to cover the "
        f"per-rank rows"
    )
    return False


def _has_canonical_shared_weight_layout(linear) -> bool:
    weight = getattr(linear, "weight", None)
    if weight is None or weight.ndim != 2:
        return False
    if getattr(weight, "is_shuffled", False) or getattr(
        linear, "aiter_bpreshuffled", False
    ):
        return False
    qm = getattr(linear, "quant_method", None)
    backend = getattr(qm, "mxfp8_dense_backend", None)
    if backend is not None and backend.is_flashinfer_trtllm():
        return bool(
            getattr(linear, "keep_plain_weight_layout", False)
            or getattr(linear, "weight_mxfp8_shuffled", None) is not None
        )
    if (
        getattr(linear, "weight_scale_inv_shuffled", None) is not None
        and getattr(linear, "weight_mxfp8_shuffled", None) is None
    ):
        return False
    return True


def _is_localized_routed_weights(experts) -> bool:
    w13 = getattr(experts, "w13_weight", None)
    w2 = getattr(experts, "w2_weight", None)
    return (
        w13 is None
        or w13.ndim != 3
        or (w2 is not None and w2.ndim != 3)
        or _is_mega_moe_localization_enabled()
    )


def should_fuse_mega_moe_shared_experts(moe: DeepseekV2MoE) -> bool:
    # DeepGEMM's in-kernel shared expert takes canonical FP8 weights on SM100 gate_up_block8 layouts.
    mma_type = _mega_moe_mma_type(moe.experts)
    layout = getattr(moe.experts, "_mega_moe_weight_layout", None)
    se = moe.shared_experts
    if (
        not moe.moe_a2a_backend.is_megamoe()
        or not getattr(moe.experts, "_mega_moe_weights_built", False)
        or not is_sm100_supported()
        or mma_type not in ("fp8xfp4", "fp8xfp8")
        or layout not in (None, "gate_up_block8")
        or se is None
        or moe.num_fused_shared_experts != 0
        or not moe.shared_experts_is_fp8
        or moe.shared_experts_weight_block_size is None
        or moe.shared_experts_weight_block_size[1] % 32 != 0
        or not _has_canonical_shared_weight_layout(getattr(se, "gate_up_proj", None))
        or not _has_canonical_shared_weight_layout(getattr(se, "down_proj", None))
    ):
        return False
    if mma_type == "fp8xfp8" and _is_localized_routed_weights(moe.experts):
        return False
    return True


def _deep_gemm_supports_mega_moe_030() -> bool:
    """Whether installed sgl-deep-gemm supports the 0.3.0 MegaMoE recipe API."""
    try:
        import deep_gemm
    except ImportError:
        return False
    fn = getattr(deep_gemm, "get_symm_buffer_for_mega_moe", None)
    if fn is None:
        return False
    try:
        return "recipe" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _is_lora_enabled() -> bool:
    if not get_context().is_config_namespace_published("lora"):
        return False
    lora = get_lora()
    return bool(lora.enable_lora or lora.lora_paths)


def should_auto_fuse_mega_moe_shared_experts(moe: DeepseekV2MoE) -> bool:
    """Auto-enable in-kernel MegaMoE shared experts on Blackwell native MXFP8
    (`weight_block_size == [1, 32]`) with sgl-deep-gemm >= 0.3.0.

    Strictly excludes Block-128 FP8, Hopper/ROCm, older DeepGEMM (< 0.3.0),
    LoRA-enabled or LoRA-wrapped shared projections, non-canonical shared
    layouts, and localized routed weights.
    """
    if (
        _is_lora_enabled()
        or not should_fuse_mega_moe_shared_experts(moe)
        or _mega_moe_mma_type(moe.experts) != "fp8xfp8"
        or list(moe.shared_experts_weight_block_size or []) != [1, 32]
        or not _deep_gemm_supports_mega_moe_030()
    ):
        return False
    se = moe.shared_experts
    gu = getattr(se, "gate_up_proj", None)
    dn = getattr(se, "down_proj", None)
    if gu is None or dn is None:
        return False
    from sglang.srt.lora.layers import BaseLayerWithLoRA

    # In-kernel shared execution bypasses LoRA wrappers and expects plain linear
    # quantization attributes (weight_scale_inv).
    if isinstance(gu, BaseLayerWithLoRA) or isinstance(dn, BaseLayerWithLoRA):
        return False
    _, n2, k = moe.experts.w13_weight.shape
    return bool(
        getattr(gu, "bias", None) is None
        and getattr(dn, "bias", None) is None
        and gu.weight.shape[1] == k
        and gu.weight.shape[0] % n2 == 0
        and dn.weight.shape == (k, gu.weight.shape[0] // 2)
    )


def forward_mega_moe(
    moe: DeepseekV2MoE,
    hidden_states: torch.Tensor,
    forward_batch: Optional[ForwardBatch] = None,
    input_ids_global: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if _use_amd_flydsl_mega_moe(moe.moe_a2a_backend):
        from sglang.srt.layers.moe.mega_moe_flydsl import (
            forward_mega_moe as forward_flydsl_mega_moe,
        )

        return forward_flydsl_mega_moe(
            moe, hidden_states, forward_batch, input_ids_global
        )

    num_tokens = hidden_states.shape[0]
    fused_shared = moe.mega_shared_l1_weights is not None
    is_capture = get_is_capture_mode()
    eager_fork = (
        not is_capture
        and not fused_shared
        and moe.num_fused_shared_experts == 0
        and not is_in_breakable_cuda_graph()
        and not is_in_tc_piecewise_cuda_graph()
    )
    fork_mega_moe = (
        moe.alt_stream is not None
        and not fused_shared
        and moe.num_fused_shared_experts == 0
        and num_tokens > 0
        and (is_capture or eager_fork)
    )

    if fork_mega_moe:
        current_stream = torch.cuda.current_stream()
        moe.alt_stream.wait_stream(current_stream)
        if not is_capture:
            hidden_states.record_stream(moe.alt_stream)
            if input_ids_global is not None:
                input_ids_global.record_stream(moe.alt_stream)
        mega_stream_ctx = torch.cuda.stream(moe.alt_stream)
    else:
        mega_stream_ctx = nullcontext()

    # A shared expert running beside MegaMoE holds SMs its persistent grid waits
    # for; only reserve SMs during uniform capture so eager active/idle EP ranks
    # never diverge in num_sms.
    reserved_num_sms = 0
    if (
        is_capture
        and fork_mega_moe
        and not fused_shared
        and forward_batch is not None
        and (
            forward_batch.forward_mode.is_decode()
            or forward_batch.forward_mode.is_target_verify()
        )
    ):
        reserved_num_sms = moe.mega_moe_decode_reserved_sms
    with _deep_gemm_num_sms(reserved_num_sms) if reserved_num_sms else nullcontext():
        shared_output = (
            None if fused_shared else moe._forward_shared_experts(hidden_states)
        )

    # MegaMoE counts the layer's EPLB load in-kernel; the router must not count it too.
    eplb_load_row = _local_eplb_load_row(moe)
    with (
        mega_stream_ctx,
        (
            get_global_expert_distribution_recorder().disable_this_region()
            if eplb_load_row is not None
            else nullcontext()
        ),
    ):
        y = _run_mega_routed(
            moe,
            hidden_states,
            forward_batch,
            input_ids_global,
            num_tokens,
            eplb_load_row=eplb_load_row,
            reserved_num_sms=reserved_num_sms,
        )

    if fork_mega_moe:
        if not is_capture:
            y.record_stream(current_stream)
        current_stream.wait_stream(moe.alt_stream)

    if shared_output is not None:
        if get_forward().defer_moe_finalize:
            from sglang.srt.layers.layer_boundary.fusions.moe_finalize import (
                SharedExpertAdd,
            )

            return SharedExpertAdd(routed_output=y, shared_output=shared_output)
        y.add_(shared_output)
    return y


def _mega_moe_buffer(moe: DeepseekV2MoE):
    from sglang.srt.runtime_context import get_parallel

    return _get_mega_moe_symm_buffer(
        get_parallel().moe_ep_group.device_group,
        num_experts=moe.experts.num_experts,
        num_max_tokens_per_rank=(
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
        ),
        num_topk=moe.config.num_experts_per_tok + moe.num_fused_shared_experts,
        hidden=moe.config.hidden_size,
        intermediate_hidden=moe.config.moe_intermediate_size,
        num_shared_experts=(
            0 if moe.mega_shared_l1_weights is None else moe.n_shared_experts
        ),
        mma_type=_mega_moe_mma_type(moe.experts),
    )


_FUSED_SHARED_WEIGHT_UPDATE_ERROR = (
    "Online weight updates are not supported while MegaMoE fused shared-expert "
    "derived weights are active: captured CUDA graphs and MegaMoE buffers retain "
    "copied shared weights. Reload the model instead."
)


def _mark_fused_shared_weight_cache_error(target) -> None:
    if (
        target is not None
        and getattr(target, "_derived_weight_cache_error", None) is None
    ):
        target._derived_weight_cache_error = _FUSED_SHARED_WEIGHT_UPDATE_ERROR


def allocate_mega_moe_buffers(model: torch.nn.Module) -> None:
    """Allocate the MegaMoE symmetric buffers before the KV cache is sized, so the
    KV budget charges them like the weights rather than the runtime slack."""
    a2a_backend = get_moe_a2a_backend()
    if not a2a_backend.is_megamoe() or _use_amd_flydsl_mega_moe(a2a_backend):
        return
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

    buffers = {}
    shared_cache = {}
    for module in model.modules():
        if isinstance(module, DeepseekV2MoE) and is_mega_moe_experts_ready(
            module.experts
        ):
            if (
                module.mega_shared_l1_weights is None
                and should_auto_fuse_mega_moe_shared_experts(module)
            ):
                se = module.shared_experts
                gu, dn = se.gate_up_proj, se.down_proj
                skey = (gu.weight.data_ptr(), dn.weight.data_ptr())
                shared = shared_cache.get(skey)
                if shared is None:
                    shared = build_mega_moe_shared_weights(se)
                    shared_cache[skey] = shared
                module.mega_shared_l1_weights, module.mega_shared_l2_weights = shared
                _mark_fused_shared_weight_cache_error(module)
            elif (
                module.mega_shared_l1_weights is not None
                and should_fuse_mega_moe_shared_experts(module)
            ):
                _mark_fused_shared_weight_cache_error(module)
            buf = _mega_moe_buffer(module)
            buffers[id(buf)] = buf
        elif callable(getattr(module, "mega_moe_buffer", None)) and (
            is_mega_moe_experts_ready(module.experts)
        ):
            # A model-owned MoE block that sizes its own buffer.
            buf = module.mega_moe_buffer()
            buffers[id(buf)] = buf
        elif callable(getattr(module, "allocate_mega_moe_buffer", None)):
            buf = module.allocate_mega_moe_buffer()
            if buf is not None:
                buffers[id(buf)] = buf
    num_fused = sum(
        isinstance(m, DeepseekV2MoE) and m.mega_shared_l1_weights is not None
        for m in model.modules()
    )
    if num_fused > 0:
        logger.info(f"MegaMoE runs the shared expert in-kernel in {num_fused} layers")
    if buffers:
        logger.info(
            "MegaMoE symmetric buffers resident before KV cache sizing: "
            f"{len(buffers)}, "
            f"{sum(b.buffer.nbytes for b in buffers.values()) / (1 << 30):.2f} GB"
        )
    hf_config = getattr(model, "config", None)
    if getattr(model, "_derived_weight_cache_error", None) is None and (
        buffers or _config_has_routed_experts(hf_config)
    ):
        model._derived_weight_cache_error = mega_moe_online_update_error(hf_config)
    if _is_mega_moe_localization_enabled():
        # Localization (re)started the MLOPart helper. The stop on buffer creation
        # misses a reused buffer (MTP draft) and one created at the first forward.
        _destroy_mega_moe_localizer()


MEGA_MOE_INPUT_TAG = "_mega_moe_input_in_buffer"


class MegaMoeInput(NamedTuple):
    buf: SymmBuffer
    num_tokens: int
    x: torch.Tensor
    routed_sf: torch.Tensor
    shared_sf: torch.Tensor
    shared_block_m: int

    def views(self):
        return (self.x, self.routed_sf, self.shared_sf, self.shared_block_m)

    def mark(self, rows: torch.Tensor) -> None:
        setattr(rows, MEGA_MOE_INPUT_TAG, (self.buf, self.num_tokens))


def _mega_moe_input_in_buffer(rows: torch.Tensor, buf, num_tokens: int) -> bool:
    tag = getattr(rows, MEGA_MOE_INPUT_TAG, None)
    return tag is not None and tag[0] is buf and tag[1] == num_tokens


def mega_moe_input_target(
    moe: DeepseekV2MoE, hidden_states: torch.Tensor, forward_batch
) -> Optional[MegaMoeInput]:
    if not (
        should_use_mega_gate(moe, hidden_states, forward_batch)
        and moe.moe_a2a_backend.is_megamoe()
        and is_mega_moe_experts_ready(moe.experts)
        and moe.mega_shared_l1_weights is not None
        and _mega_moe_mma_type(moe.experts) == "fp8xfp4"
    ):
        return None
    import deep_gemm

    buf = _mega_moe_buffer(moe)
    num_tokens = hidden_states.shape[0]
    x = buf.x[:num_tokens]
    if x.dtype != torch.float8_e4m3fn:
        x = x.view(torch.float8_e4m3fn)
    routed_sf = buf.x_sf[:num_tokens]
    if not routed_sf.is_contiguous():
        return None
    shared_block_m = deep_gemm.get_block_m_for_mega_moe(
        num_ranks=buf.group.size(),
        num_experts=buf.num_experts,
        num_max_tokens_per_rank=buf.num_max_tokens_per_rank,
        num_tokens=num_tokens,
        num_topk=buf.num_topk,
        mma_type=buf.mma_type,
        global_num_tokens=_mega_moe_global_tokens_hint(buf),
    )
    return MegaMoeInput(
        buf,
        num_tokens,
        x,
        routed_sf,
        buf.shared_l1_acts_sf[:num_tokens],
        shared_block_m,
    )


def _run_mega_routed(
    moe: DeepseekV2MoE,
    hidden_states: torch.Tensor,
    forward_batch: Optional[ForwardBatch],
    input_ids_global: Optional[torch.Tensor],
    num_tokens: int,
    eplb_load_row: Optional[torch.Tensor] = None,
    reserved_num_sms: int = 0,
) -> torch.Tensor:
    hidden_size = moe.config.hidden_size
    buf = _mega_moe_buffer(moe)

    routing = None
    if should_use_mega_gate(moe, hidden_states, forward_batch):
        import deep_gemm

        with _configure_mega_moe_deep_gemm_num_sms(deep_gemm, reserved_num_sms):
            routing = run_mega_gate(
                moe,
                hidden_states,
                input_ids_global,
                # Only the fp8xfp4 pre-dispatch can skip its top-k copy (kCopyTopk).
                buf if _mega_moe_mma_type(moe.experts) == "fp8xfp4" else None,
                forward_batch,
            )

    pre_dispatched = False
    if routing is not None:
        topk_ids = routing.topk_ids
        topk_weights = routing.topk_weights
        routed_scaling_factor = routing.routed_scaling_factor
    elif num_tokens > 0:
        router_logits = moe.gate(hidden_states, forward_batch=forward_batch)
        topk_kwargs = {"input_ids": input_ids_global} if moe.is_hash else {}
        if (
            not moe.is_hash
            and getattr(moe.gate, "e_score_correction_bias_vl", None) is not None
        ):
            topk_output = vision_topk(
                moe,
                router_logits,
                input_ids_global,
            )
        elif _fused_route_pre_dispatch(moe, hidden_states, router_logits, buf):
            pre_dispatched = True
            topk_output = None
        else:
            topk_output = moe.topk(
                hidden_states,
                router_logits,
                **topk_kwargs,
            )
        topk_ids = None if pre_dispatched else topk_output.topk_ids
        topk_weights = None if pre_dispatched else topk_output.topk_weights
    else:
        topk_ids = None
        topk_weights = None
    if routing is None:
        routed_scaling_factor = (
            1.0
            if moe.routed_scaling_factor_fused_in_topk
            else float(moe.routed_scaling_factor)
        )

    return run_mega_routed_experts(
        moe.experts,
        hidden_states,
        topk_ids,
        topk_weights,
        hidden_size=hidden_size,
        intermediate_size=moe.config.moe_intermediate_size,
        top_k=moe.config.num_experts_per_tok + moe.num_fused_shared_experts,
        num_tokens=num_tokens,
        activation_clamp=moe.experts.moe_runner_config.swiglu_limit,
        routed_scaling_factor=routed_scaling_factor,
        num_shared_experts=(
            0 if moe.mega_shared_l1_weights is None else moe.n_shared_experts
        ),
        shared_l1_weights=moe.mega_shared_l1_weights,
        shared_l2_weights=moe.mega_shared_l2_weights,
        routing_in_buffer=routing is not None and routing.in_buffer,
        buf=buf,
        eplb_load_row=eplb_load_row,
        pre_dispatched=pre_dispatched,
        min_reserved_num_sms=reserved_num_sms,
    )


def _fused_route_bias(moe: DeepseekV2MoE) -> Optional[torch.Tensor]:
    """The fp32 correction bias when the layer's static config is one the fused
    MegaMoE front reproduces, else None; decided once per layer."""
    cache = moe.__dict__
    if "_fused_route_bias" in cache:
        return cache["_fused_route_bias"]
    topk = moe.topk
    config = getattr(topk, "topk_config", None)
    bias = None if config is None else config.correction_bias
    eligible = (
        bias is not None
        and bias.dtype == torch.float32
        and bias.ndim == 1
        and not _is_hip
        and _device_sm // 10 == 10
        and not moe.is_hash
        and _mega_moe_mma_type(moe.experts) == "fp8xfp8"
        and config.aot_gate_numerics
        and config.use_grouped_topk
        and config.num_expert_group == 1
        and config.scoring_func == "sigmoid"
        and config.num_shared_topk_slots == 0
        and config.custom_routing_function is None
        and not topk.enable_waterfill
        and topk.waterfill_balancer is None
        and not topk.is_torch_compile
    )
    cache["_fused_route_bias"] = bias if eligible else None
    return cache["_fused_route_bias"]


def _lookup_mega_moe_buffer(moe: DeepseekV2MoE):
    """Return an already-allocated MegaMoE symmetric buffer for ``moe``, or None."""
    import deep_gemm

    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().moe_ep_group.device_group
    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
        key = (
            id(group),
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get(),
            moe.experts.num_experts,
            moe.config.num_experts_per_tok + moe.num_fused_shared_experts,
            moe.config.hidden_size,
            moe.config.moe_intermediate_size,
            _mega_moe_mma_type(moe.experts),
            "swiglu",
            0 if moe.mega_shared_l1_weights is None else moe.n_shared_experts,
            deep_gemm.get_num_sms(),
        )
        return _MEGA_MOE_SYMM_BUFFER.get(key)


def make_mega_prequant_provider(moe: DeepseekV2MoE):
    """Return a closure supplying ``(buf, shared_x_sf, shared_block_m)`` so
    ``post_attention_layernorm`` can fuse group-32 FP8/UE8M0 pre-quantization
    into the residual-add + RMSNorm pass for ``_fused_route_pre_dispatch``."""
    from sglang.kernels.ops.moe import sigmoid_topk_mega_pre_dispatch as fused
    from sglang.srt.layers.moe.topk import routing_simulation_enabled
    from sglang.srt.runtime_context import get_exec
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

    def _provide(num_tokens: int):
        if (
            num_tokens <= 0
            or not moe.moe_a2a_backend.is_megamoe()
            or not is_mega_moe_experts_ready(moe.experts)
            or _fused_route_bias(moe) is None
            or getattr(moe.gate, "e_score_correction_bias_vl", None) is not None
            or not fused.available()
        ):
            return None
        topk = moe.topk
        config = topk.topk_config
        if (
            routing_simulation_enabled()
            or (
                config.allow_routed_experts_capture
                and get_global_experts_capturer() is not None
            )
            or get_exec().moe.expert_distribution_recorder_mode is not None
        ):
            return None
        buf = _lookup_mega_moe_buffer(moe)
        if buf is None or num_tokens > buf.num_max_tokens_per_rank:
            return None
        if buf.x.dtype != torch.float8_e4m3fn or buf.x_sf.dtype != torch.int32:
            return None
        shared_x_sf = None
        shared_block_m = 0
        if moe.mega_shared_l1_weights is not None:
            import deep_gemm

            shared_x_sf = buf.shared_l1_acts_sf
            shared_block_m = deep_gemm.get_block_m_for_mega_moe(
                num_ranks=buf.group.size(),
                num_experts=buf.num_experts,
                num_max_tokens_per_rank=buf.num_max_tokens_per_rank,
                num_tokens=max(int(num_tokens), 1),
                num_topk=buf.num_topk,
                mma_type=buf.mma_type,
                global_num_tokens=_mega_moe_global_tokens_hint(buf),
            )
        return buf, shared_x_sf, shared_block_m

    return _provide


def _fused_route_pre_dispatch(
    moe: DeepseekV2MoE,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    buf,
) -> bool:
    """Route + mask + pre-dispatch straight into ``buf`` in one launch (GLM-5).

    Returns False, having written nothing, unless the result is bitwise what
    moe.topk followed by mega_moe_pre_dispatch would leave in the buffer."""
    from sglang.kernels.ops.moe import sigmoid_topk_mega_pre_dispatch as fused
    from sglang.srt.layers.moe.topk import routing_simulation_enabled
    from sglang.srt.runtime_context import get_exec
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

    prequant_meta = hidden_states.__dict__.pop("_mega_prequant_meta", None)
    bias = _fused_route_bias(moe)
    if bias is None:
        return False
    topk = moe.topk
    config = topk.topk_config
    if (
        routing_simulation_enabled()
        or (
            config.allow_routed_experts_capture
            and get_global_experts_capturer() is not None
        )
        or get_exec().moe.expert_distribution_recorder_mode is not None
    ):
        return False
    num_token_non_padded, dispatch_info = topk.routing_inputs()
    if dispatch_info is not None:
        return False
    if not (
        fused.covered(
            router_logits, bias, config.top_k, hidden_states, num_token_non_padded
        )
        and fused.available()
    ):
        return False
    shared_x_sf = None
    shared_block_m = 0
    if moe.mega_shared_l1_weights is not None:
        import deep_gemm

        shared_x_sf = buf.shared_l1_acts_sf
        shared_block_m = deep_gemm.get_block_m_for_mega_moe(
            num_ranks=buf.group.size(),
            num_experts=buf.num_experts,
            num_max_tokens_per_rank=buf.num_max_tokens_per_rank,
            num_tokens=max(int(hidden_states.shape[0]), 1),
            num_topk=buf.num_topk,
            mma_type=buf.mma_type,
            global_num_tokens=_mega_moe_global_tokens_hint(buf),
        )
    skip_quant = (
        prequant_meta is not None
        and prequant_meta[0] is buf
        and prequant_meta[1] == hidden_states.shape[0]
        and prequant_meta[2] == shared_block_m
    )
    fused.sigmoid_topk_mega_pre_dispatch(
        router_logits,
        bias,
        hidden_states,
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        renormalize=config.renormalize,
        routed_scaling_factor=(
            1.0
            if config.routed_scaling_factor is None
            else config.routed_scaling_factor
        ),
        apply_scale=bool(config.apply_routed_scaling_factor_on_output),
        topk_weight_scale=(
            1.0
            if moe.routed_scaling_factor_fused_in_topk
            else float(moe.routed_scaling_factor)
        ),
        num_token_non_padded=num_token_non_padded,
        shared_x_sf=shared_x_sf,
        shared_block_m=shared_block_m,
        skip_quant=skip_quant,
    )
    return True


def _local_eplb_load_row(moe: DeepseekV2MoE) -> Optional[torch.Tensor]:
    # MegaMoE adds the rows each local expert receives to this rank's slice of the
    # physical count row; the cross-rank sum at dump time gives the global counts.
    if (
        _device_sm == 90
        or _mega_moe_mma_type(moe.experts) != "fp8xfp4"
        # Per-rank shared slots are physical experts EPLB does not know about.
        or moe.num_fused_shared_experts > 0
    ):
        return None
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().moe_ep_group.device_group
    return (
        get_global_expert_distribution_recorder().get_current_pass_local_count_buffer(
            num_experts=moe.experts.num_experts,
            ep_rank=group.rank(),
            ep_size=group.size(),
        )
    )


def mega_moe_symm_buffer(
    experts,
    *,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    activation: str = "swiglu",
    num_shared_experts: int = 0,
    num_max_tokens_per_rank: Optional[int] = None,
    mma_type: Optional[str] = None,
) -> SymmBuffer:
    """The symmetric buffer `run_mega_routed_experts` uses for these experts.
    Callers that already hold the token cap or the MMA type pass them in."""
    from sglang.srt.runtime_context import get_parallel

    if num_max_tokens_per_rank is None:
        num_max_tokens_per_rank = (
            envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
        )
    return _get_mega_moe_symm_buffer(
        get_parallel().moe_ep_group.device_group,
        num_experts=experts.num_experts,
        num_max_tokens_per_rank=num_max_tokens_per_rank,
        num_topk=top_k,
        hidden=hidden_size,
        intermediate_hidden=intermediate_size,
        num_shared_experts=num_shared_experts,
        mma_type=mma_type or _mega_moe_mma_type(experts),
        activation=activation,
    )


def run_mega_routed_experts(
    experts,
    hidden_states: torch.Tensor,
    topk_ids: Optional[torch.Tensor],
    topk_weights: Optional[torch.Tensor],
    *,
    hidden_size: int,
    intermediate_size: int,
    top_k: int,
    num_tokens: int,
    activation_clamp: Optional[float] = None,
    routed_scaling_factor: float = 1.0,
    activation: str = "swiglu",
    num_shared_experts: int = 0,
    shared_l1_weights=None,
    shared_l2_weights=None,
    routing_in_buffer: bool = False,
    buf: Optional[SymmBuffer] = None,
    eplb_load_row: Optional[torch.Tensor] = None,
    pre_dispatched: bool = False,
    min_reserved_num_sms: int = 0,
    combine_epilogue=None,
    inputs_staged: bool = False,
) -> torch.Tensor:
    # Rows are this rank's tokens; the returned rows are fully combined.
    # min_reserved_num_sms: SMs to leave for kernels the caller overlaps on another stream.
    # inputs_staged: the routing and the nvfp4 activations are already in `buf`
    # (megamoe_route_stage), so the pre-dispatch is skipped.
    import deep_gemm

    num_max_tokens_per_rank = (
        envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    )
    assert num_tokens <= num_max_tokens_per_rank, (
        f"mega MoE: num_tokens={num_tokens} exceeds cap "
        f"SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK="
        f"{num_max_tokens_per_rank}; raise the env var or lower "
        f"--cuda-graph-max-bs-decode / --chunked-prefill-size accordingly"
    )

    mma_type = _mega_moe_mma_type(experts)
    if buf is None:
        buf = mega_moe_symm_buffer(
            experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            top_k=top_k,
            activation=activation,
            num_shared_experts=num_shared_experts,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            mma_type=mma_type,
        )

    if pre_dispatched:
        assert num_tokens > 0 and _device_sm != 90 and mma_type == "fp8xfp8"
        topk_ids_in = topk_weights_in = None
    elif routing_in_buffer:
        assert num_tokens > 0 and _device_sm != 90 and mma_type == "fp8xfp4"
        topk_ids_in = topk_weights_in = None
    elif inputs_staged:
        assert num_tokens > 0 and mma_type == "nvfp4xnvfp4"
        topk_ids_in = topk_weights_in = None
    elif num_tokens > 0:
        topk_ids_in = topk_ids.to(torch.int32)
        topk_weights_in = topk_weights.to(torch.float32)
    else:
        topk_ids_in = hidden_states.new_empty((0, top_k), dtype=torch.int32)
        topk_weights_in = hidden_states.new_empty((0, top_k), dtype=torch.float32)

    if _device_sm == 90:
        assert combine_epilogue is None, (
            "SM90 MegaMoE does not support combine_epilogue"
        )
        with _configure_mega_moe_deep_gemm_num_sms(deep_gemm, min_reserved_num_sms):
            return run_sm90_mega_routed(
                experts,
                hidden_states,
                topk_ids_in,
                topk_weights_in,
                buf,
                num_tokens,
                hidden_size=hidden_size,
                activation_clamp=activation_clamp,
                routed_scaling_factor=routed_scaling_factor,
            )

    # Both FP8 types go through the JIT pre-dispatch below, which folds the scale
    # in-kernel; scaling here as well would apply it twice.
    jit_pre_dispatch = mma_type in ("fp8xfp4", "fp8xfp8")
    if routed_scaling_factor != 1.0:
        assert not routing_in_buffer and not inputs_staged
        if not jit_pre_dispatch:
            topk_weights_in = topk_weights_in * routed_scaling_factor

    global_num_tokens = _mega_moe_global_tokens_hint(buf)
    mega_kwargs = {"recipe": (1, 1, 32)}
    if mma_type == "nvfp4xnvfp4":
        # Per-token outer scales go to buf.x_scales; the kernel folds them with
        # the per-expert alphas in the L1 / L2 epilogues.
        if not inputs_staged:
            deep_gemm.mega_moe_pre_dispatch(
                hidden_states,
                topk_ids_in,
                topk_weights_in,
                buf.x,
                buf.x_sf,
                buf.topk_idx,
                buf.topk_weights,
                num_tokens=num_tokens,
                group_size=16,
                mma_type=mma_type,
                buf_x_scales=buf.x_scales,
            )
        mega_kwargs = {
            "recipe": (1, 1, 16),
            "use_x_scales": True,
            "l1_alphas": experts.mega_l1_alphas,
            "l2_alphas": experts.mega_l2_alphas,
            "l2_act_scales": experts.mega_l2_act_scales,
        }
    elif mma_type == "mxf4xmxf4":
        # FP4 path goes through DeepGEMM's mega_moe_pre_dispatch which
        # handles the E2M1 packing variant. The jit implementation
        # only emits FP8.
        deep_gemm.mega_moe_pre_dispatch(
            hidden_states,
            topk_ids_in,
            topk_weights_in,
            buf.x,
            buf.x_sf,
            buf.topk_idx,
            buf.topk_weights,
            num_tokens=num_tokens,
            group_size=32,
            mma_type=mma_type,
        )
    else:
        shared_block_m = 0
        if shared_l1_weights is not None:
            shared_block_m = deep_gemm.get_block_m_for_mega_moe(
                num_ranks=buf.group.size(),
                num_experts=buf.num_experts,
                # DeepGEMM rounds the requested capacity up for its buffer.
                num_max_tokens_per_rank=buf.num_max_tokens_per_rank,
                # Match the non-null output allocation passed to DeepGEMM.
                num_tokens=max(num_tokens, 1),
                num_topk=buf.num_topk,
                mma_type=buf.mma_type,
                global_num_tokens=global_num_tokens,
            )
        if not pre_dispatched and not (
            routing_in_buffer
            and _mega_moe_input_in_buffer(hidden_states, buf, num_tokens)
        ):
            mega_moe_pre_dispatch(
                hidden_states,
                buf.topk_idx if routing_in_buffer else topk_ids_in,
                buf.topk_weights if routing_in_buffer else topk_weights_in,
                buf.x,
                buf.x_sf,
                buf.topk_idx,
                buf.topk_weights,
                quant_group_size=32,
                shared_x_sf=(
                    buf.shared_l1_acts_sf if shared_l1_weights is not None else None
                ),
                shared_block_m=shared_block_m,
                copy_topk=not routing_in_buffer,
                topk_weight_scale=routed_scaling_factor,
            )

    weight_layout = getattr(experts, "_mega_moe_weight_layout", None)
    if weight_layout is None and experts._mega_moe_trtllm_layout:
        weight_layout = "trtllm"
    if weight_layout is not None:
        mega_kwargs["weight_layout"] = weight_layout
    if global_num_tokens is not None:
        mega_kwargs["global_num_tokens"] = global_num_tokens
    if eplb_load_row is not None:
        mega_kwargs["cumulative_local_expert_recv_stats"] = eplb_load_row
    use_epilogue = combine_epilogue is not None and num_tokens > 0
    if use_epilogue:
        mega_kwargs["combine_epilogue"] = combine_epilogue
    output_dtype = (
        torch.float8_e4m3fn
        if use_epilogue and getattr(combine_epilogue, "y_sf", None) is not None
        else torch.bfloat16
    )

    # Allocate at least one row so y has a non-null CUDA data_ptr;
    # the DeepGEMM tvm-ffi binding rejects nullptr in convert_to_torch_tensor().
    y = torch.empty(
        (max(num_tokens, 1), hidden_size),
        dtype=output_dtype,
        device=hidden_states.device,
    )
    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm, min_reserved_num_sms):
        deep_gemm.fp8_fp4_mega_moe(
            y,
            experts.mega_l1_weights,
            experts.mega_l2_weights,
            buf,
            shared_l1_weights=shared_l1_weights,
            shared_l2_weights=shared_l2_weights,
            activation=activation,
            activation_clamp=activation_clamp,
            fast_math=True,
            **mega_kwargs,
        )
    return y[:num_tokens]


def _mega_moe_global_tokens_hint(buf) -> Optional[int]:
    counts = get_dp_global_num_tokens()
    if not counts or buf.group.size() % len(counts) != 0:
        return None
    if get_is_capture_mode() or is_dsa_enable_prefill_cp():
        return None
    return min(int(sum(counts)), buf.group.size() * buf.num_max_tokens_per_rank)


def _interleave_mega_moe_gate_up(t: torch.Tensor, gran: int = 8) -> torch.Tensor:
    # Match DeepGEMM's L1 gate/up layouts. FP8 activations use contiguous
    # gran-8 chunks; packed MXFP4 activations use even/odd gran-16 chunks.
    num_groups, n, *rest = t.shape
    half = n // 2
    gate = t[:, :half].reshape(num_groups, half // gran, gran, *rest)
    up = t[:, half:].reshape(num_groups, half // gran, gran, *rest)
    if gran == 16:
        result = torch.cat(
            [gate[:, :, 0::2], up[:, :, 0::2], gate[:, :, 1::2], up[:, :, 1::2]],
            dim=2,
        ).reshape(num_groups, n, *rest)
    else:
        result = torch.stack([gate, up], dim=2).reshape(num_groups, n, *rest)
    return torch.empty_like(t).copy_(result)


def _transpose_mega_moe_sf_for_utccp(sf: torch.Tensor) -> torch.Tensor:
    num_groups, mn, packed_sf_k = sf.shape
    assert sf.dtype == torch.int and mn % 128 == 0
    result = (
        sf.reshape(num_groups, -1, 4, 32, packed_sf_k)
        .transpose(2, 3)
        .reshape(num_groups, mn, packed_sf_k)
    )
    return torch.empty_like(sf).copy_(result)


def _mega_moe_sf_as_fp32(sf: torch.Tensor) -> torch.Tensor:
    """Scale factor as fp32 multipliers, whatever form the quantizer left it in.

    MXFP4 experts carry fp32 per-32 scales; MXFP8 experts carry UE8M0 exponent
    bytes (``format_ue8m0``), which `transform_sf_into_required_layout` takes as
    fp32 powers of two.
    """
    if sf.dtype == torch.uint8:
        return (sf.to(torch.int32) << 23).view(torch.float32)
    return sf


def build_mega_moe_experts_weights(experts) -> None:
    if _use_amd_flydsl_mega_moe(get_moe_a2a_backend()):
        from sglang.srt.layers.moe.mega_moe_flydsl import (
            build_mega_moe_experts_weights as build_flydsl_mega_moe_weights,
        )

        build_flydsl_mega_moe_weights(experts)
        return

    if getattr(experts, "_mega_moe_weights_built", False):
        return

    mma_type = _mega_moe_mma_type(experts)
    w13 = experts.w13_weight.data
    num_groups, n1, packed_k1 = w13.shape
    # Packed E2M1 weights hold two K elements per byte; E4M3 holds one.
    k1 = packed_k1 * (1 if mma_type == "fp8xfp8" else 2)
    is_gated = getattr(experts.moe_runner_config, "is_gated", True)
    relu2 = is_mega_moe_relu2(experts)
    if relu2 and mma_type not in ("fp8xfp8", "fp8xfp4"):
        raise ValueError(
            f"DeepGEMM MegaMoE has no ReLU2 path for {mma_type!r} "
            f"(ep_rank={_mega_moe_ep_rank(experts)})."
        )
    check_mega_moe_shapes(
        hidden=k1,
        intermediate=n1 if not is_gated else n1 // 2,
        mma_type=mma_type,
        relu2=relu2,
    )
    experts._derived_weight_cache_error = MEGA_MOE_ONLINE_UPDATE_ERROR
    if _device_sm == 90 and mma_type == "fp8xfp4":
        if not is_gated:
            raise ValueError("SM90 MXFP4 MegaMoE requires SwiGLU experts.")
        build_sm90_mxfp4_mega_moe_experts_weights(experts)
        return

    from deep_gemm import transform_sf_into_required_layout

    w13_sf_fp32 = _mega_moe_sf_as_fp32(experts.w13_weight_scale_inv.data)
    w2 = experts.w2_weight.data
    w2_sf_fp32 = _mega_moe_sf_as_fp32(experts.w2_weight_scale_inv.data)
    _, n2, packed_k2 = w2.shape
    k2 = packed_k2 * (1 if mma_type == "fp8xfp8" else 2)

    w13_sf = transform_sf_into_required_layout(
        w13_sf_fp32,
        mn=n1,
        k=k1,
        recipe=(1, 32),
        num_groups=num_groups,
        disable_ue8m0_cast=False,
    )
    w2_sf = transform_sf_into_required_layout(
        w2_sf_fp32,
        mn=n2,
        k=k2,
        recipe=(1, 32),
        num_groups=num_groups,
        disable_ue8m0_cast=False,
    )

    # Build the interleaved L1 weight + scale once; share the weight buffer
    # between `w13_weight.data` (normal deep-ep path) and `mega_l1_weights[0]`
    # (mega moe path). Mega moe additionally needs a UTCCP-transposed scale;
    # the deep-ep path consumes the non-transposed interleaved scale and a
    # swizzle-aware activation kernel. L2 weight is untouched by the mega
    # transform, so the existing `w2_weight.data` is shared directly.
    if not is_gated:
        w13_sf_interleaved, w13_interleaved = w13_sf, w13
    else:
        gran = 16 if mma_type == "mxf4xmxf4" else 8
        w13_sf_interleaved = _interleave_mega_moe_gate_up(w13_sf, gran=gran)
        w13_interleaved = _interleave_mega_moe_gate_up(w13, gran=gran)
    w13_sf_utccp = _transpose_mega_moe_sf_for_utccp(w13_sf_interleaved)
    w2_sf_utccp = _transpose_mega_moe_sf_for_utccp(w2_sf)

    localize = _is_mega_moe_localization_enabled()
    mega_l1, mega_l2 = w13_interleaved, w2
    if localize:
        import deep_gemm

        # (domains, experts, N / domains, K) for the kernel; the parameters get the
        # expert-major view of the same memory.
        mega_l1, mega_l2 = deep_gemm.localize(mega_l1), deep_gemm.localize(mega_l2)
        w13_interleaved, w2 = mega_l1.transpose(0, 1), mega_l2.transpose(0, 1)
        experts._mega_moe_no_fallback = True

    if relu2:
        # DeepGEMM ReLU2 MegaMoE has no non-mega fallback; drop plain scales.
        w13_sf_interleaved, w2_sf = w13_sf_utccp, w2_sf_utccp
    experts.w13_weight.data = w13_interleaved
    experts.w2_weight.data = w2
    experts.w13_weight_scale_inv.data = w13_sf_interleaved
    experts.w2_weight_scale_inv.data = w2_sf
    experts.w13_weight_scale_inv.format_ue8m0 = True
    experts.w2_weight_scale_inv.format_ue8m0 = True

    _set_mega_moe_weights(experts, mega_l1, w13_sf_utccp, mega_l2, w2_sf_utccp)
    if localize:
        del w13, w13_sf, w13_sf_fp32, w2_sf_fp32
        torch.cuda.empty_cache()


def _set_mega_moe_weights(experts, l1, l1_sf, l2, l2_sf) -> None:
    experts.mega_l1_weights = (l1, l1_sf)
    experts.mega_l2_weights = (l2, l2_sf)
    # EPLB moves each expert's slice of every parameter, so the UTCCP copies
    # move with the scales they are transposed from.
    experts.register_parameter(
        "mega_w13_weight_scale_utccp", torch.nn.Parameter(l1_sf, requires_grad=False)
    )
    experts.register_parameter(
        "mega_w2_weight_scale_utccp", torch.nn.Parameter(l2_sf, requires_grad=False)
    )
    experts._mega_moe_weights_built = True


def build_mega_moe_shared_weights(
    shared_experts,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    from deep_gemm import transform_weights_for_mega_moe

    gate_up_proj, down_proj = shared_experts.gate_up_proj, shared_experts.down_proj
    # L1 is copied interleaved (2*moe_intermediate*hidden FP8 bytes per layer).
    # Without localization the original stays for the forward_normal fallback
    # above the token cap; with it, both originals are freed below.
    l1, l2 = transform_weights_for_mega_moe(
        (gate_up_proj.weight.data, _transform_mega_moe_shared_sf(gate_up_proj)),
        (down_proj.weight.data, _transform_mega_moe_shared_sf(down_proj)),
    )
    if _is_mega_moe_localization_enabled():
        import deep_gemm

        l1 = (deep_gemm.localize(l1[0]), l1[1])
        l2 = (deep_gemm.localize(l2[0]), l2[1])
        gate_up_proj.weight.data = gate_up_proj.weight.data.new_empty(0)
        down_proj.weight.data = down_proj.weight.data.new_empty(0)
        torch.cuda.empty_cache()
    _mark_fused_shared_weight_cache_error(shared_experts)
    return l1, l2


def _is_mega_moe_localization_enabled() -> bool:
    return (
        envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_LOCALIZE.get()
        and _device_sm in (100, 103)
        and _is_deep_gemm_localization_available()
    )


@functools.cache
def _is_deep_gemm_localization_available() -> bool:
    import deep_gemm

    available = deep_gemm.is_localization_available()
    if not available:
        logger.warning(
            "SGLANG_OPT_DEEPGEMM_MEGA_MOE_LOCALIZE is set, but DeepGEMM has no "
            "locality domains on this GPU (no CUDA 13.4 support or MLOPart helper); "
            "Mega MoE weights are not localized."
        )
    return available


def _transform_mega_moe_shared_sf(linear) -> torch.Tensor:
    from deep_gemm import transform_sf_into_required_layout

    from sglang.srt.layers.quantization.fp8_utils import inverse_transform_scale_ue8m0

    n, k = linear.weight.shape
    sf = _mega_moe_sf_as_fp32(linear.weight_scale_inv.data)
    if sf.dtype == torch.int32:
        # Requantized for the DeepGEMM linear runner.
        sf = inverse_transform_scale_ue8m0(sf, mn=n)[:, : k // 128]
        block_m, block_k = 128, 128
    else:
        block_m, block_k = linear.quant_method.quant_config.weight_block_size
    sf = sf.repeat_interleave(block_k // 32, dim=-1)
    if block_m == 128:
        return transform_sf_into_required_layout(
            sf, mn=n, k=k, recipe=(128, 32), disable_ue8m0_cast=False
        )
    if block_m != 1:
        sf = sf.repeat_interleave(block_m, dim=0)
    return transform_sf_into_required_layout(
        sf.unsqueeze(0).contiguous(),
        mn=n,
        k=k,
        recipe=(1, 32),
        num_groups=1,
        disable_ue8m0_cast=False,
    ).squeeze(0)
