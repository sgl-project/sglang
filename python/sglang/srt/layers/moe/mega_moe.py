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
from sglang.srt.multimodal.dsv41.vl_routing import vision_topk
from sglang.srt.runtime_context import (
    get_parallel,
    get_platform,
    side_stream_reserved_sms,
)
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


@functools.lru_cache(maxsize=8)
def _mega_moe_max_num_sms_cached(
    min_reserved_num_sms: int,
    side_stream_reserved: int,
) -> Optional[int]:
    if _device_sm < 100:
        # The SM90 MegaMoE implementation does not use the whole-grid clustered
        # launch that needs a residency margin.
        return None

    # Physical count, not deep_gemm.get_num_sms(): two-batch overlap and the DSA
    # indexer reconfigure that process-wide, so reserving on top would compound.
    num_sms = torch.cuda.get_device_properties(device="cuda").multi_processor_count
    env_reserved_num_sms = max(envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS.get(), 0)
    reserved_num_sms = max(
        env_reserved_num_sms + side_stream_reserved,
        min_reserved_num_sms,
    )
    return max(2, num_sms - reserved_num_sms)


def _mega_moe_max_num_sms(
    min_reserved_num_sms: int = 0,
    *,
    include_side_streams: bool = True,
) -> Optional[int]:
    if _device_sm < 100:
        return None
    side_stream_reserved = side_stream_reserved_sms() if include_side_streams else 0
    return _mega_moe_max_num_sms_cached(min_reserved_num_sms, side_stream_reserved)


_mega_moe_max_num_sms.cache_clear = _mega_moe_max_num_sms_cached.cache_clear


def _clamp_mega_moe_num_sms(current_num_sms: int, max_num_sms: int) -> int:
    # Stay under an outer context's budget instead of claiming SMs back from it.
    target_num_sms = min(max_num_sms, current_num_sms)
    # Round down: the clustered launch needs an even CTA count.
    return target_num_sms - (target_num_sms % 2)


def _mega_moe_target_num_sms(
    current_num_sms: int,
    min_reserved_num_sms: int = 0,
    *,
    include_side_streams: bool = True,
) -> int:
    max_num_sms = _mega_moe_max_num_sms(
        min_reserved_num_sms,
        include_side_streams=include_side_streams,
    )
    if max_num_sms is None:
        return current_num_sms
    return _clamp_mega_moe_num_sms(current_num_sms, max_num_sms)


@contextmanager
def _configure_mega_moe_deep_gemm_num_sms(
    deep_gemm,
    min_reserved_num_sms: int = 0,
    *,
    include_side_streams: bool = True,
):
    max_num_sms = _mega_moe_max_num_sms(
        min_reserved_num_sms,
        include_side_streams=include_side_streams,
    )
    if max_num_sms is None:
        yield
        return

    current_num_sms = deep_gemm.get_num_sms()
    target_num_sms = _clamp_mega_moe_num_sms(current_num_sms, max_num_sms)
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

    # Allocate the symmetric buffer at the full (no per-launch or side-stream
    # deduction) SM budget so pre-pool allocation does not freeze the
    # side-stream SM registry, and launching fp8_fp4_mega_moe with a lower
    # active SM cap during CUDA graph capture reuses this buffer instead of
    # triggering a fresh NVSHMEM allocation.
    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm, include_side_streams=False):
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
    if get_platform().is_sail:
        from sglang.srt.hardware_backend.sail.moe import mega_moe

        return mega_moe.is_mega_moe_experts_ready(experts)
    if not experts._mega_moe_weights_built:
        return False
    if _device_sm == 90:
        return experts._mega_moe_sm90_mxfp4 or is_sm90_fp8_mega_moe_available(experts)
    # The SM100 mega kernels exist for compute capability 10.x only.
    return _device_sm // 10 == 10


def should_use_mega_moe(moe: DeepseekV2MoE, hidden_states: torch.Tensor) -> bool:
    if get_platform().is_sail:
        from sglang.srt.hardware_backend.sail.moe import mega_moe

        return mega_moe.should_use_mega_moe(moe, hidden_states)
    if _use_amd_flydsl_mega_moe(moe.moe_a2a_backend):
        from sglang.srt.layers.moe.mega_moe_flydsl import (
            should_use_mega_moe as should_use_flydsl_mega_moe,
        )

        return should_use_flydsl_mega_moe(moe, hidden_states)

    if not moe.moe_a2a_backend.is_megamoe():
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


def should_fuse_mega_moe_shared_experts(moe: DeepseekV2MoE) -> bool:
    # DeepGEMM's in-kernel shared expert takes FP8 weights on SM100 fp8xfp4 only.
    return (
        moe.moe_a2a_backend.is_megamoe()
        and getattr(moe.experts, "_mega_moe_weights_built", False)
        and is_sm100_supported()
        and _mega_moe_mma_type(moe.experts) == "fp8xfp4"
        and moe.shared_experts_is_fp8
        and moe.shared_experts_weight_block_size is not None
        and moe.shared_experts_weight_block_size[1] % 32 == 0
    )


def forward_mega_moe(
    moe: DeepseekV2MoE,
    hidden_states: torch.Tensor,
    forward_batch: Optional[ForwardBatch] = None,
    input_ids_global: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if get_platform().is_sail:
        from sglang.srt.hardware_backend.sail.moe import mega_moe

        return mega_moe.forward_mega_moe(
            moe, hidden_states, forward_batch, input_ids_global
        )
    if _use_amd_flydsl_mega_moe(moe.moe_a2a_backend):
        from sglang.srt.layers.moe.mega_moe_flydsl import (
            forward_mega_moe as forward_flydsl_mega_moe,
        )

        return forward_flydsl_mega_moe(
            moe, hidden_states, forward_batch, input_ids_global
        )

    return _forward_mega_moe(
        moe,
        hidden_states,
        forward_batch,
        input_ids_global,
        _run_mega_routed,
        _local_eplb_load_row,
    )


def _forward_mega_moe(
    moe, hidden_states, forward_batch, input_ids_global, routed_forward, load_row
):
    num_tokens = hidden_states.shape[0]
    fused_shared = moe.mega_shared_l1_weights is not None
    fork_mega_moe = (
        moe.alt_stream is not None
        and not fused_shared
        and moe.num_fused_shared_experts == 0
        and num_tokens > 0
        and get_is_capture_mode()
    )

    if fork_mega_moe:
        current_stream = torch.cuda.current_stream()
        moe.alt_stream.wait_stream(current_stream)
        mega_stream_ctx = torch.cuda.stream(moe.alt_stream)
    else:
        mega_stream_ctx = nullcontext()

    shared_output = None if fused_shared else moe._forward_shared_experts(hidden_states)

    # MegaMoE counts the layer's EPLB load in-kernel; the router must not count it too.
    eplb_load_row = load_row(moe)
    with (
        mega_stream_ctx,
        (
            get_global_expert_distribution_recorder().disable_this_region()
            if eplb_load_row is not None
            else nullcontext()
        ),
    ):
        y = routed_forward(
            moe,
            hidden_states,
            forward_batch,
            input_ids_global,
            num_tokens,
            eplb_load_row=eplb_load_row,
        )

    if fork_mega_moe:
        current_stream.wait_stream(moe.alt_stream)

    if shared_output is not None:
        y.add_(shared_output)
    return y


def _mega_moe_buffer(moe: DeepseekV2MoE):
    return mega_moe_symm_buffer(
        moe.experts,
        top_k=moe.config.num_experts_per_tok + moe.num_fused_shared_experts,
        hidden_size=moe.config.hidden_size,
        intermediate_size=moe.config.moe_intermediate_size,
        num_shared_experts=(
            0 if moe.mega_shared_l1_weights is None else moe.n_shared_experts
        ),
    )


def _collect_mega_moe_buffers(model):
    buffers = {}
    for module in model.modules():
        # Each MoE block that can run MegaMoE sizes its own buffer.
        if callable(getattr(module, "mega_moe_buffer", None)) and (
            is_mega_moe_experts_ready(module.experts)
        ):
            buf = module.mega_moe_buffer()
            buffers[id(buf)] = buf
        elif callable(getattr(module, "allocate_mega_moe_buffer", None)):
            buf = module.allocate_mega_moe_buffer()
            if buf is not None:
                buffers[id(buf)] = buf
        elif get_platform().is_sail and hasattr(module, "experts"):
            from sglang.srt.hardware_backend.sail.moe.mega_moe import (
                reserve_expert_workspace,
            )

            buf = reserve_expert_workspace(module)
            if buf is not None:
                buffers[id(buf)] = buf
    return buffers


def allocate_mega_moe_buffers(model: torch.nn.Module, forward_stream=None) -> None:
    """Allocate the MegaMoE symmetric buffers before the KV cache is sized, so the
    KV budget charges them like the weights rather than the runtime slack."""
    a2a_backend = get_moe_a2a_backend()
    if not a2a_backend.is_megamoe() or _use_amd_flydsl_mega_moe(a2a_backend):
        return
    if get_platform().is_sail:
        from sglang.srt.hardware_backend.sail.moe.mega_moe import (
            mega_moe_allocation_stream,
        )

        with mega_moe_allocation_stream(forward_stream):
            buffers = _collect_mega_moe_buffers(model)
    else:
        buffers = _collect_mega_moe_buffers(model)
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
) -> torch.Tensor:
    hidden_size = moe.config.hidden_size
    buf = _mega_moe_buffer(moe)

    routing = None
    if should_use_mega_gate(moe, hidden_states, forward_batch):
        import deep_gemm

        with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
            routing = run_mega_gate(
                moe,
                hidden_states,
                input_ids_global,
                # Only the fp8xfp4 pre-dispatch can skip its top-k copy (kCopyTopk).
                buf if _mega_moe_mma_type(moe.experts) == "fp8xfp4" else None,
                forward_batch,
            )

    inputs_staged = False
    if (
        routing is None
        and num_tokens > 0
        and envs.SGLANG_OPT_MEGAMOE_NVFP4_ROUTE_STAGE.get()
        and not moe.is_hash
        and getattr(moe.gate, "e_score_correction_bias_vl", None) is None
        and _is_fused_nvfp4_route_stage_eligible(moe)
    ):
        router_logits = moe.gate(hidden_states, forward_batch=forward_batch)
        if _fused_route_stage_nvfp4(moe, hidden_states, router_logits, buf):
            inputs_staged = True
            topk_ids = None
            topk_weights = None
            routed_scaling_factor = 1.0
        else:
            topk_output = moe.topk(hidden_states, router_logits)
            topk_ids = topk_output.topk_ids
            topk_weights = topk_output.topk_weights
            routed_scaling_factor = (
                1.0
                if moe.routed_scaling_factor_fused_in_topk
                else float(moe.routed_scaling_factor)
            )
    else:
        topk_ids, topk_weights, routed_scaling_factor = _select_mega_moe_routes(
            moe, hidden_states, forward_batch, input_ids_global, num_tokens, routing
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
        inputs_staged=inputs_staged,
    )


_DEVICE_SM_COUNTS: dict[int, int] = {}
_NVFP4_ROUTE_STAGE_LOGGED = False


def _device_sm_count(device: torch.device) -> int:
    idx = 0 if device.index is None else int(device.index)
    count = _DEVICE_SM_COUNTS.get(idx)
    if count is None:
        count = int(torch.cuda.get_device_properties(device).multi_processor_count)
        _DEVICE_SM_COUNTS[idx] = count
    return count


def _is_fused_nvfp4_route_stage_eligible(moe: DeepseekV2MoE) -> bool:
    """Immutable layer eligibility for 3-in-1 NVFP4 route_and_stage_nvfp4.

    Mutable runtime state (``torch_native``, ``is_torch_compile``, waterfill,
    ``correction_bias``, etc.) is evaluated per call in
    ``_fused_route_stage_nvfp4`` so transitions never hit a stale cache entry.
    """
    cache = moe.__dict__
    if "_fused_nvfp4_route_stage_ok" in cache:
        return cache["_fused_nvfp4_route_stage_ok"]
    topk = moe.topk
    config = getattr(topk, "topk_config", None)
    eligible = (
        config is not None
        and not _is_hip
        and _device_sm // 10 == 10
        and not moe.is_hash
        and moe.num_fused_shared_experts == 0
        and moe.mega_shared_l1_weights is None
        and moe.routed_scaling_factor_fused_in_topk
        and _mega_moe_mma_type(moe.experts) == "nvfp4xnvfp4"
        and (
            not config.use_grouped_topk
            or (
                config.num_expert_group == 1
                and (config.topk_group is None or config.topk_group == 1)
            )
        )
        and config.scoring_func == "sigmoid"
        and config.num_shared_topk_slots == 0
        and config.custom_routing_function is None
    )
    cache["_fused_nvfp4_route_stage_ok"] = eligible
    return eligible


def _fused_route_stage_nvfp4(
    moe: DeepseekV2MoE,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    buf,
) -> bool:
    """Route, mask, and NVFP4-stage straight into ``buf`` in one launch.

    Returns False without writing to ``buf`` unless the staged bytes match
    ``moe.topk`` + ``deep_gemm.mega_moe_pre_dispatch(mma_type='nvfp4xnvfp4')``
    and the full launch grid (token + tail-pad CTAs) fits in a single wave
    (``launch_blocks <= num_sms``).

    Forwards ``TopKConfig.aot_gate_numerics`` when present; upstream models
    without that field default to ``route_warp`` numerics (``False``).
    """
    global _NVFP4_ROUTE_STAGE_LOGGED
    if not envs.SGLANG_OPT_MEGAMOE_NVFP4_ROUTE_STAGE.get():
        return False
    if not _is_fused_nvfp4_route_stage_eligible(moe):
        return False
    if hidden_states.ndim != 2 or router_logits.ndim != 2:
        return False
    topk = moe.topk
    config = topk.topk_config
    if (
        config.torch_native
        or getattr(config, "fused_gate_packed_ids", False)
        or getattr(config, "_sigmoid_pad_mask_eligible", False)
        or topk.enable_waterfill
        or topk.waterfill_balancer is not None
        or topk.is_torch_compile
    ):
        return False
    aot_numerics = bool(getattr(config, "aot_gate_numerics", False))
    if aot_numerics and not (config.use_grouped_topk and config.num_expert_group == 1):
        return False
    # Grouped non-AOT top_k==1 can route through FlashInfer fused_topk_deepseek.
    if not aot_numerics and config.use_grouped_topk and config.top_k == 1:
        return False
    from sglang.kernels.fused_op import get_fused_op_backend
    from sglang.kernels.ops.moe import megamoe_route_stage
    from sglang.srt.layers.moe.topk import (
        _resolve_dp_real_rows,
        routing_simulation_enabled,
    )
    from sglang.srt.runtime_context import get_exec
    from sglang.srt.state_capturer.routed_experts import get_global_experts_capturer

    num_tokens = hidden_states.shape[0]
    buf_rows = buf.topk_idx.shape[0]
    if num_tokens <= 0 or num_tokens > buf_rows:
        return False
    if megamoe_route_stage.launch_blocks(
        num_tokens, buf_rows, config.top_k, hidden_states.shape[1]
    ) > _device_sm_count(hidden_states.device):
        return False
    if get_fused_op_backend() is not None or _resolve_dp_real_rows() is not None:
        return False
    # Read correction_bias dynamically so weight remapping across aliased layers
    # is always reflected.
    bias = config.correction_bias
    if (
        bias is None
        or bias.dtype != torch.float32
        or bias.ndim != 1
        or bias.shape[0] != router_logits.shape[1]
        or router_logits.device != hidden_states.device
        or bias.device != hidden_states.device
    ):
        return False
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
    if num_token_non_padded is not None and (
        num_token_non_padded.dtype != torch.int32
        or num_token_non_padded.numel() != 1
        or num_token_non_padded.device != hidden_states.device
    ):
        return False
    if not megamoe_route_stage.covered(
        router_logits,
        bias,
        hidden_states,
        config.top_k,
        aot_gate_numerics=aot_numerics,
    ):
        return False
    megamoe_route_stage.route_and_stage_nvfp4(
        router_logits,
        bias,
        hidden_states,
        buf,
        config.top_k,
        renormalize=config.renormalize,
        routed_scaling_factor=(
            1.0
            if config.routed_scaling_factor is None
            else config.routed_scaling_factor
        ),
        apply_routed_scaling_factor_on_output=config.apply_routed_scaling_factor_on_output,
        num_token_non_padded=num_token_non_padded,
        aot_gate_numerics=aot_numerics,
    )
    if not _NVFP4_ROUTE_STAGE_LOGGED:
        _NVFP4_ROUTE_STAGE_LOGGED = True
        logger.info(
            "MegaMoE NVFP4 fused route_and_stage active "
            "(first: E=%d, K=%d, H=%d, T=%d, aot=%s)",
            router_logits.shape[1],
            config.top_k,
            hidden_states.shape[1],
            num_tokens,
            aot_numerics,
        )
    return True


def _select_mega_moe_routes(
    moe, hidden_states, forward_batch, input_ids_global, num_tokens, routing
):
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
        else:
            topk_output = moe.topk(
                hidden_states,
                router_logits,
                **topk_kwargs,
            )
        topk_ids = topk_output.topk_ids
        topk_weights = topk_output.topk_weights
    else:
        topk_ids = None
        topk_weights = None
    if routing is None:
        routed_scaling_factor = (
            1.0
            if moe.routed_scaling_factor_fused_in_topk
            else float(moe.routed_scaling_factor)
        )
    return topk_ids, topk_weights, routed_scaling_factor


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
    if get_platform().is_sail:
        from sglang.srt.hardware_backend.sail.moe import mega_moe

        return mega_moe._get_mega_moe_symm_buffer(
            get_parallel().moe_ep_group.device_group,
            num_experts=experts.num_experts,
            num_max_tokens_per_rank=num_max_tokens_per_rank,
            num_topk=top_k,
            hidden=hidden_size,
            intermediate_hidden=intermediate_size,
            num_shared_experts=num_shared_experts,
            mma_type=mma_type or mega_moe._mega_moe_mma_type(experts),
            activation=activation,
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
    min_reserved_num_sms: int = 0,
    combine_epilogue=None,
    inputs_staged: bool = False,
) -> torch.Tensor:
    if get_platform().is_sail:
        from sglang.srt.hardware_backend.sail.moe import mega_moe

        return mega_moe.run_mega_routed_experts(
            experts,
            hidden_states,
            topk_ids,
            topk_weights,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            top_k=top_k,
            num_tokens=num_tokens,
            activation_clamp=activation_clamp,
            routed_scaling_factor=routed_scaling_factor,
            activation=activation,
            num_shared_experts=num_shared_experts,
            shared_l1_weights=shared_l1_weights,
            shared_l2_weights=shared_l2_weights,
            routing_in_buffer=routing_in_buffer,
            buf=buf,
            eplb_load_row=eplb_load_row,
            min_reserved_num_sms=min_reserved_num_sms,
            combine_epilogue=combine_epilogue,
            inputs_staged=inputs_staged,
        )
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

    if routing_in_buffer:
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
        if experts._mega_moe_trtllm_layout:
            mega_kwargs["weight_layout"] = "trtllm"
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
        if not (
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
        experts._mega_moe_weights_localized = True

    if relu2:
        # DeepGEMM ReLU2 MegaMoE has no non-mega fallback; drop plain scales.
        w13_sf_interleaved, w2_sf = w13_sf_utccp, w2_sf_utccp
    experts.w13_weight.data = w13_interleaved
    experts.w2_weight.data = w2
    experts.w13_weight_scale_inv.data = w13_sf_interleaved
    experts.w2_weight_scale_inv.data = w2_sf
    experts.w13_weight_scale_inv.format_ue8m0 = True
    experts.w2_weight_scale_inv.format_ue8m0 = True

    experts.mega_l1_weights = (mega_l1, w13_sf_utccp)
    experts.mega_l2_weights = (mega_l2, w2_sf_utccp)
    # EPLB moves each expert's slice of every parameter, so the UTCCP copies
    # move with the scales they are transposed from.
    experts.register_parameter(
        "mega_w13_weight_scale_utccp",
        torch.nn.Parameter(w13_sf_utccp, requires_grad=False),
    )
    experts.register_parameter(
        "mega_w2_weight_scale_utccp",
        torch.nn.Parameter(w2_sf_utccp, requires_grad=False),
    )

    experts._mega_moe_weights_built = True
    if localize:
        del w13, w13_sf, w13_sf_fp32, w2_sf_fp32
        torch.cuda.empty_cache()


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
    return l1, l2


def _is_mega_moe_localization_enabled() -> bool:
    return envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_LOCALIZE.get() and _device_sm in [
        100,
        103,
        107,
    ]


def _transform_mega_moe_shared_sf(linear) -> torch.Tensor:
    from deep_gemm import transform_sf_into_required_layout

    from sglang.srt.layers.quantization.fp8_utils import inverse_transform_scale_ue8m0

    n, k = linear.weight.shape
    sf = linear.weight_scale_inv.data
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
