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
"""The plain residual: add and RMSNorm, and the fused all-reduce + add + norm
kernels."""

from dataclasses import dataclass
from enum import Enum, auto
from typing import Optional

import torch
import torch.nn as nn

from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.flashinfer_comm_fusion import (
    is_flashinfer_allreduce_unavailable,
    uses_cutedsl_ar_fusion,
)
from sglang.srt.layers.layer_boundary.adapters.attention import (
    attn_tp_gather,
    attn_tp_slice,
    get_attn_tp_context,
)
from sglang.srt.layers.layer_boundary.residual import LayerResidualOps
from sglang.srt.layers.layernorm import GemmaRMSNorm, RMSNorm
from sglang.srt.layers.quantization.fp8_utils import (
    emit_transposed_bpreshuffle_scale,
    materialize_bpreshuffle_fp8_scale_tuple,
    view_aiter_fused_rms_transposed_fp8_scale_tuple,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_exec, get_parallel, get_platform
from sglang.srt.utils import (
    is_cuda,
    is_flashinfer_available,
    is_gfx95_supported,
    is_gfx1250_supported,
)
from sglang.srt.utils.aiter import use_aiter, use_aiter_bpreshuffle_gfx95

_use_aiter_bpreshuffle_gfx95 = use_aiter_bpreshuffle_gfx95()
_is_cuda = is_cuda()
_is_flashinfer_available = is_flashinfer_available()
_is_sm90_supported = _is_cuda and get_platform().is_sm90
_is_sm100_supported = _is_cuda and get_platform().is_sm100
_use_aiter = use_aiter()
_is_gfx95_supported = is_gfx95_supported()
_is_gfx1250_supported = is_gfx1250_supported()


if _use_aiter:
    from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype as _aiter_fp8_dtype
    from sglang.srt.layers.layer_boundary.residual import add_norm_hip as _hip

    if _is_gfx1250_supported:
        from aiter.ops.triton.fused_fp8_quant import fused_rms_fp8_group_quant
    else:
        from aiter.ops.rmsnorm import add_rmsnorm_quant as _aiter_add_rmsnorm_quant
        from aiter.ops.rmsnorm import rmsnorm_quant as _aiter_rmsnorm_quant

    if _is_gfx95_supported:
        from aiter.ops.triton.fused_fp8_quant import fused_rms_fp8_group_quant

        from sglang.srt.layers.quantization.rocm_mxfp4_utils import (
            fused_rms_mxfp4_quant,
        )


def _fused_rmsnorm_fp8_per_token_quant(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    epsilon: float,
    residual: Optional[torch.Tensor] = None,
):
    """Fused (optional residual-add +) RMSNorm + FP8 per-token quantization.

    Only used with the aiter (ROCm) backend.

    Args:
        residual: if provided, computes hidden_states + residual before RMSNorm
                  and returns updated residual_out as second element.

    Returns:
        If residual is None:  (out_fp8, scale)
        If residual provided: ((out_fp8, scale), residual_out)
    """
    if _is_gfx1250_supported:
        # per-token quant == group quant with group_size == hidden size, giving
        # an (M, 1) scale.
        N = hidden_states.shape[-1]
        (out_fp8, scale), _out1, _out2, residual_out = fused_rms_fp8_group_quant(
            hidden_states,
            weight,
            epsilon,
            group_size=N,
            dtype_quant=_aiter_fp8_dtype,
            res1=residual,
        )
        if residual is not None:
            return (out_fp8, scale), residual_out
        return (out_fp8, scale)

    M, N = hidden_states.shape
    out_fp8 = torch.empty((M, N), dtype=_aiter_fp8_dtype, device=hidden_states.device)
    scale = torch.empty(M, dtype=torch.float32, device=hidden_states.device)
    if residual is not None:
        residual_out = torch.empty_like(hidden_states)
        _aiter_add_rmsnorm_quant(
            out_fp8,
            hidden_states,
            residual,
            residual_out,
            scale,
            weight,
            epsilon,
            0,  # group_size=0 → per-token
        )
        return (out_fp8, scale.unsqueeze(1)), residual_out
    else:
        _aiter_rmsnorm_quant(
            out_fp8,
            hidden_states,
            scale,
            weight,
            epsilon,
            0,  # group_size=0 → per-token
        )
        return (out_fp8, scale.unsqueeze(1))


# Largest batch the non-CuTe-DSL FlashInfer all-reduce fusion runs on;
# it also sizes that fusion's workspace, pre-allocated before graph capture.
FUSE_ALLREDUCE_MAX_BATCH_SIZE = 2048


def flashinfer_ar_fusion_applies(batch_size: int):
    return (
        (_is_sm90_supported or _is_sm100_supported)
        and _is_flashinfer_available
        and not is_dp_attention_enabled()
        and get_exec().comm.flashinfer_allreduce_fusion_backend is not None
        # cutedsl runs its own fused path from its stage fusion (fusions/cutedsl.py).
        and not uses_cutedsl_ar_fusion()
        and not is_flashinfer_allreduce_unavailable()
        # Symbolic size checks stay last: under Dynamo tracing they guard on
        # the dynamic token dim, so statically-off configs must short-circuit
        # before reaching them.
        and batch_size > 0
        and batch_size <= FUSE_ALLREDUCE_MAX_BATCH_SIZE
    )


def aiter_ar_fusion_enabled_for(forward_mode: ForwardMode) -> bool:
    comm = get_exec().comm
    if not comm.enable_aiter_allreduce_fusion:
        return False
    if forward_mode.is_extend_or_draft_extend_or_mixed():
        return not comm.disable_aiter_allreduce_fusion_in_prefill
    return not comm.disable_aiter_allreduce_fusion_in_decode


def aiter_ar_fusion_applies(input_tensor: torch.Tensor, forward_batch: ForwardBatch):
    n = input_tensor.shape[-1]
    total_bytes = input_tensor.numel() * input_tensor.element_size()
    # Aiter's should_custom_ar uses <= max_size/2 (64 MB); match that boundary.
    return (
        _use_aiter
        and total_bytes > 0
        and n <= 16384
        and total_bytes <= 8 * 1024 * 8192
        and get_parallel().tp_size != 6
        and not is_dp_attention_enabled()
        and aiter_ar_fusion_enabled_for(forward_batch.forward_mode)
    )


def _update_and_read_residual_plain(
    norm, hidden_states, residual, post_residual_addition
):
    if residual is None:
        return norm(hidden_states), hidden_states
    return norm(hidden_states, residual, post_residual_addition)


def _update_and_read_residual_aiter_mxfp4(
    norm, hidden_states, residual, post_residual_addition
):
    # post_residual_addition is not applied on this path.
    output, *_, residual_out = fused_rms_mxfp4_quant(
        hidden_states,
        norm.weight,
        norm.variance_epsilon,
        None,
        None,
        None,
        residual,
    )
    return output, hidden_states if residual is None else residual_out


def _update_and_read_residual_aiter_fp8_group(
    norm, hidden_states, residual, post_residual_addition
):
    """aiter (ROCm gfx95) fused RMSNorm + FP8 group quant. Under DSA the
    unquantized bf16 output rides along as a third element, so the DSA indexer
    can skip dequantizing. post_residual_addition is not applied on this path
    unless the norm is a Gemma norm."""
    needs_bf16 = get_attn_tp_context().is_dsa
    if isinstance(norm, GemmaRMSNorm):
        return _hip.gemma_norm_fp8(
            norm, hidden_states, residual, post_residual_addition, "fp8", needs_bf16
        )
    emit_transposed_scale = emit_transposed_bpreshuffle_scale(
        hidden_states.shape[0],
        on_bpreshuffle_gfx95=_use_aiter_bpreshuffle_gfx95,
    )
    output, unquantized, _, residual_out = fused_rms_fp8_group_quant(
        hidden_states,
        norm.weight,
        norm.variance_epsilon,
        inp2=None,
        inp2_weight=None,
        inp2_epsilon=None,
        group_size=128,
        dtype_quant=torch.float8_e4m3fn,
        res1=residual,
        output_unquantized_inp1=needs_bf16,
        transpose_scale=emit_transposed_scale,
    )
    if emit_transposed_scale:
        output = view_aiter_fused_rms_transposed_fp8_scale_tuple(output)
    elif _use_aiter_bpreshuffle_gfx95:
        output = materialize_bpreshuffle_fp8_scale_tuple(output)
    if needs_bf16:
        output = (output[0], output[1], unquantized)
    return output, hidden_states if residual is None else residual_out


def _update_and_read_residual_aiter_fp8_per_token(
    norm, hidden_states, residual, post_residual_addition
):
    if _is_gfx95_supported and isinstance(norm, GemmaRMSNorm):
        return _hip.gemma_norm_fp8(
            norm, hidden_states, residual, post_residual_addition, "fp8_per_token"
        )
    if residual is None:
        output = _fused_rmsnorm_fp8_per_token_quant(
            hidden_states, norm.weight.data, norm.variance_epsilon
        )
        return output, hidden_states
    if post_residual_addition is not None:
        residual = residual + post_residual_addition
    return _fused_rmsnorm_fp8_per_token_quant(
        hidden_states, norm.weight.data, norm.variance_epsilon, residual=residual
    )


def _update_and_read_residual_cuda_fp8_group(
    norm, hidden_states, residual, post_residual_addition
):
    """Blackwell (SM100/SM103) fused (residual-add +) RMSNorm + 1x128 UE8M0
    FP8 group quant emitting DeepGEMM's native packed int32 column-major scales."""
    from sglang.kernels.fused_op import get_fused_op_backend
    from sglang.kernels.ops.layernorm.rmsnorm_fp8_group_quant import (
        fused_rmsnorm_fp8_group_quant_ue8m0,
        is_supported_rmsnorm_fp8_group_quant_hidden_size,
    )

    has_overlapping_residual = (
        residual is not None
        and residual.ndim == 2
        and residual.shape[0] > 1
        and residual.stride(0) < residual.shape[1]
    )

    if (
        post_residual_addition is not None
        or type(norm) is not RMSNorm
        or not norm.has_weight
        or norm.cast_x_before_out_mul
        or norm.override_orig_dtype is not None
        or norm.fp32_residual
        or norm.variance_size_override is not None
        or (norm._forward_method or norm._resolve_forward_method()) != norm.forward_cuda
        or norm.is_torch_compile
        or bool(norm._forward_hooks)
        or bool(norm._forward_pre_hooks)
        or bool(nn.modules.module._global_forward_hooks)
        or bool(nn.modules.module._global_forward_pre_hooks)
        or getattr(norm, "x_pad_to_multiple", 0) > 0
        or get_fused_op_backend() is not None
        or norm.weight.dtype != torch.bfloat16
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_cuda
        or hidden_states.ndim != 2
        or hidden_states.stride(1) != 1
        or hidden_states.data_ptr() % 32 != 0
        or hidden_states.stride(0) % 16 != 0
        or norm.weight.data_ptr() % 32 != 0
        or not is_supported_rmsnorm_fp8_group_quant_hidden_size(hidden_states.shape[1])
        or (
            residual is not None
            and (
                residual.dtype != torch.bfloat16
                or residual.device != hidden_states.device
                or residual.shape != hidden_states.shape
                or residual.stride(1) != 1
                or residual.data_ptr() % 32 != 0
                or residual.stride(0) % 16 != 0
                or has_overlapping_residual
            )
        )
    ):
        if has_overlapping_residual:
            # Plain RMSNorm.forward_cuda also updates residual in place per row,
            # so materialize independent row storage before falling back.
            residual = residual.contiguous()
        return _update_and_read_residual_plain(
            norm, hidden_states, residual, post_residual_addition
        )
    return fused_rmsnorm_fp8_group_quant_ue8m0(
        hidden_states,
        norm.weight.data,
        norm.variance_epsilon,
        residual=residual,
    )


_FUSED_AR_FP8_MAX_TOKENS = 384
# Empirically calibrated BF16 payload-byte crossover (M * H * 2) on Blackwell NVLink 5:
# TP=2 always stays 1-shot; TP=4 crosses at 440 KiB (M=44@H=5120, M=28@H=8192);
# TP=8 crosses at 160 KiB (M=16@H=5120, M=20@H=4096, M=10@H=8192).
_FUSED_AR_FP8_TWO_SHOT_MIN_BYTES = {2: 1 << 60, 4: 440 * 1024, 8: 160 * 1024}


def should_use_fused_ar_fp8_two_shot(
    world_size: int, num_tokens: int, hidden_size: int
) -> bool:
    """Rank-uniform 1-shot vs 2-shot selection for fused AR + RMSNorm + FP8 quant."""
    if world_size <= 2:
        return False
    payload_bytes = num_tokens * hidden_size * 2
    return payload_bytes >= _FUSED_AR_FP8_TWO_SHOT_MIN_BYTES.get(world_size, 440 * 1024)


def sync_fused_ar_fp8_hook_eligibility(
    model: torch.nn.Module,
    tp_group=None,
) -> None:
    """Synchronize per-RMSNorm hook/dumper disable flags and ``small_m_w8a16``
    projection eligibility across ``tp_group`` in a single CPU-group reduction.

    Called once during model initialization after ``sync_after_load`` succeeds
    (so per-rank load failures never contend with this collective) and before
    CUDA Graph capture. May be called again at any rank-uniform safepoint after
    dynamically adding or removing hooks; if CUDA Graphs are already captured,
    they must be recaptured for changes to take effect.

    When ``tp_group`` is omitted, resolves ``get_parallel().tp_group`` so callers
    never accidentally drop multi-rank synchronization. Skips cleanly across all
    ranks on non-SM100 platforms or when ``SGLANG_DISABLE_FUSED_AR_QUANT=1``.

    Reducing across ``tp_group.cpu_group`` with ``MAX`` writes identical flags on
    every TP rank:
      - Built-in non-intrusive ``dumper.may_enable`` or any global PyTorch
        pre/post forward hook on any rank disables fusion uniformly on all ranks.
      - A module-level pre/post forward hook on any rank's ``RMSNorm`` disables
        fusion for that layer across all ranks while keeping other layers fused.
      - Any linear layer carrying ``small_m_w8a16`` is logically ANDed across
        ranks (``MAX`` on the negated bit) so rank-local weight storage offsets
        cannot cause cross-rank quant-format or collective divergence.
    Hot-path dispatch reads only these synchronized attributes (never mutable
    process-local ``dumper.may_enable`` or rank-local hook dicts), ensuring zero
    per-layer communication and zero collective protocol divergence.
    """
    from sglang.srt.utils import get_bool_env_var

    if (
        not isinstance(model, nn.Module)
        or not _is_sm100_supported
        or get_bool_env_var("SGLANG_DISABLE_FUSED_AR_QUANT", default="false")
    ):
        return

    import torch.distributed as dist

    from sglang.srt.debug_utils.dumper import dumper
    from sglang.srt.runtime_context import get_parallel

    norms = [m for m in model.modules() if type(m) is RMSNorm]
    w8a16_layers = [m for m in model.modules() if hasattr(m, "small_m_w8a16")]
    if not norms and not w8a16_layers:
        return

    if tp_group is None:
        try:
            tp_group = get_parallel().tp_group
        except Exception:
            tp_group = None

    global_disable = int(
        dumper.may_enable
        or bool(nn.modules.module._global_forward_hooks)
        or bool(nn.modules.module._global_forward_pre_hooks)
    )
    n_norms = len(norms)
    flags = torch.empty(1 + n_norms + len(w8a16_layers), dtype=torch.int32)
    flags[0] = global_disable
    for idx, norm in enumerate(norms):
        flags[1 + idx] = int(bool(norm._forward_hooks) or bool(norm._forward_pre_hooks))
    for idx, layer in enumerate(w8a16_layers):
        flags[1 + n_norms + idx] = int(not bool(layer.small_m_w8a16))

    cpu_group = getattr(tp_group, "cpu_group", None)
    world_size = getattr(tp_group, "world_size", 1)
    if (
        world_size > 1
        and cpu_group is not None
        and dist.is_available()
        and dist.is_initialized()
    ):
        dist.all_reduce(flags, op=dist.ReduceOp.MAX, group=cpu_group)

    any_global = bool(flags[0].item())
    for idx, norm in enumerate(norms):
        norm._fused_ar_fp8_disabled_by_hooks = any_global or bool(flags[1 + idx].item())
    for idx, layer in enumerate(w8a16_layers):
        layer.small_m_w8a16 = not bool(flags[1 + n_norms + idx].item())


def try_fused_allreduce_residual_norm_cuda_fp8_group(
    group,
    partial: torch.Tensor,
    residual: torch.Tensor,
    norm: torch.nn.Module,
    forward_batch: ForwardBatch,
    post_residual_addition: Optional[torch.Tensor] = None,
    quant_format: str = "",
):
    """Try Blackwell single-kernel TP push AllReduce + Residual Add + RMSNorm +
    1x128 UE8M0 FP8 group quant reusing ``group.ca_comm``'s symmetric push plane.

    Collective eligibility is decided strictly from rank-uniform inputs (never
    per-rank pointer alignment, local contiguity, local JIT cache state, mutable
    process-local ``dumper`` state, or per-rank Python hook dicts) so every rank
    in ``group`` enters the exact same collective protocol. Rank-uniform SGLang
    instrumentation (``--forward-hooks``, ``--debug-tensor-dump-output-folder``,
    NVTX markers, ``SGLANG_DISABLE_FUSED_AR_QUANT=1``) and TP-synchronized
    dumper/PyTorch hook state (``sync_fused_ar_fp8_hook_eligibility``) cleanly
    disable fusion across all ranks. Local alignment/stride normalization happens
    after the rank-uniform decision, mirroring ``CustomAllReduceV2.all_reduce_rmsnorm``.

    Returns ``((output_q, output_s), residual_out)`` when fused, or ``None`` to
    keep the caller's existing all-reduce + norm path.
    """
    if (
        not _is_sm100_supported
        or quant_format != "fp8_ue8m0"
        or post_residual_addition is not None
        or residual is None
        or group is None
    ):
        return None

    from sglang.kernels.fused_op import get_fused_op_backend
    from sglang.kernels.ops.communication.fused_all_reduce.push import (
        all_reduce_residual_norm_fp8_group_quant_ue8m0,
    )
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
        CustomAllReduceV2,
    )
    from sglang.srt.layers.communication.ar_fusion import get_cluster_size
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
        is_in_breakable_cuda_graph,
    )
    from sglang.srt.runtime_context import get_observability
    from sglang.srt.utils import get_bool_env_var

    if get_bool_env_var("SGLANG_DISABLE_FUSED_AR_QUANT", default="false"):
        return None

    ca_comm = getattr(group, "ca_comm", None)
    if (
        not isinstance(ca_comm, CustomAllReduceV2)
        or ca_comm.disabled
        or ca_comm.forced_algo is not None
        or ca_comm.world_size not in (2, 4, 8)
        or ca_comm._max_push_size <= 0
    ):
        return None

    exec_ctx = get_exec()
    obs_ctx = get_observability()
    if (
        type(norm) is not RMSNorm
        or not norm.has_weight
        or norm.cast_x_before_out_mul
        or norm.override_orig_dtype is not None
        or norm.fp32_residual
        or norm.variance_size_override is not None
        or (norm._forward_method or norm._resolve_forward_method()) != norm.forward_cuda
        or norm.is_torch_compile
        or getattr(norm, "x_pad_to_multiple", 0) > 0
        or bool(obs_ctx.forward_hooks)
        or obs_ctx.debug_tensor_dump_output_folder is not None
        or bool(getattr(norm, "_fused_ar_fp8_disabled_by_hooks", False))
        or exec_ctx.comm.enable_layerwise_nvtx_marker
        or get_fused_op_backend() is not None
        or torch.compiler.is_compiling()
        or forward_batch.can_run_tbo
        or is_in_breakable_cuda_graph()
        or exec_ctx.deterministic.enable_deterministic_inference
        or exec_ctx.deterministic.rl_on_policy_target is not None
        or is_batch_invariant_mode_enabled()
        or exec_ctx.comm.enable_quant_communications
        or partial.dtype != torch.bfloat16
        or not partial.is_cuda
        or partial.ndim != 2
        or norm.weight.dtype != torch.bfloat16
        or norm.weight.device != partial.device
        or norm.weight.ndim != 1
        or norm.weight.shape[0] != partial.shape[1]
        or residual.dtype != torch.bfloat16
        or residual.device != partial.device
        or residual.shape != partial.shape
    ):
        return None

    num_tokens, hidden_size = partial.shape
    # Defer when FlashInfer AR fusion is explicitly enabled for this batch:
    # respects the user's CLI backend selection and preserves layer_boundary's
    # ``preserves_residual`` ownership contract for EAGLE3/DFlash aux capture.
    if (
        num_tokens <= 0
        or num_tokens > _FUSED_AR_FP8_MAX_TOKENS
        or hidden_size < 256
        or hidden_size % 256 != 0
        or num_tokens * hidden_size * 2 > ca_comm._max_push_size
        or flashinfer_ar_fusion_applies(num_tokens)
        or getattr(exec_ctx.comm, "flashinfer_allreduce_fusion_backend", None)
        == "cutedsl"
    ):
        return None

    try:
        cluster_size = get_cluster_size(hidden_size)
    except ValueError:
        return None

    # Local alignment/contiguity handling happens strictly AFTER the rank-uniform
    # collective decision so ranks can never diverge onto different protocols.
    partial_in = (
        partial
        if partial.is_contiguous() and partial.data_ptr() % 16 == 0
        else partial.contiguous()
    )
    if partial_in.data_ptr() % 16 != 0:
        partial_in = partial_in.clone()

    weight_in = norm.weight.data
    if not weight_in.is_contiguous() or weight_in.data_ptr() % 16 != 0:
        weight_in = weight_in.contiguous()
        if weight_in.data_ptr() % 16 != 0:
            weight_in = weight_in.clone()

    # Only write back into caller's residual storage when its layout is provably
    # non-overlapping (unit inner stride and non-overlapping rows). Any broadcast
    # or strided/aliased layout (e.g. stride (5120, 0) or (0, 1)) returns fresh
    # contiguous storage instead of failing or aliasing on in-place copy_.
    provably_non_overlapping = residual.stride(1) == 1 and (
        num_tokens == 1 or residual.stride(0) >= residual.shape[1]
    )
    copy_back_residual = False
    if (
        residual.is_contiguous()
        and residual.data_ptr() % 16 == 0
        and provably_non_overlapping
    ):
        residual_in = residual
        residual_out = residual
    else:
        residual_in = residual.contiguous()
        if residual_in.data_ptr() % 16 != 0:
            residual_in = residual_in.clone()
        residual_out = residual_in
        copy_back_residual = provably_non_overlapping

    two_shot = should_use_fused_ar_fp8_two_shot(
        ca_comm.world_size, num_tokens, hidden_size
    )
    quant_out, res_out = all_reduce_residual_norm_fp8_group_quant_ue8m0(
        ca_comm.obj,
        partial_in,
        residual_in,
        weight_in,
        norm.variance_epsilon,
        cluster_size=cluster_size,
        two_shot=two_shot,
        residual_out=residual_out,
    )
    if copy_back_residual:
        residual.copy_(res_out)
        res_out = residual
    return quant_out, res_out


def _norm_quant_kernel(quant_format: str):
    """Add the previous layer's output to the residual and read the attention
    input from it: the input norm, fused with the quantization this format
    wants. Without a residual (the first layer, or one already folded into
    hidden_states) the input itself becomes the residual."""
    if not quant_format:
        return _update_and_read_residual_plain
    if _is_sm100_supported and quant_format == "fp8_ue8m0":
        return _update_and_read_residual_cuda_fp8_group
    if _use_aiter and _is_gfx95_supported and "mxfp4" in quant_format:
        return _update_and_read_residual_aiter_mxfp4
    if _use_aiter and _is_gfx95_supported and quant_format == "fp8":
        return _update_and_read_residual_aiter_fp8_group
    if _use_aiter and quant_format == "fp8_per_token":
        return _update_and_read_residual_aiter_fp8_per_token
    return _update_and_read_residual_plain


class PlainAdd:
    """A plain residual: the output is added into it."""

    bind = None
    replay_update = None

    is_plain_add = True
    applied_at_exit = False
    outlives_layer = True
    writes_stream = False
    quantized_sum = True

    def update(self, hidden_states, residual):
        hidden_states += residual
        return hidden_states

    def slice_residual_attn_tp(self, residual):
        return attn_tp_slice(residual)

    def gather_residual_attn_tp(self, residual):
        return attn_tp_gather(residual)


class ReplaceAtExit:
    """The producer computes the next stream itself (its own add, norms and
    scaling, in whatever kernels it uses) and writes it at its exit; the
    previous residual is dropped. The stream is complete: the producer has its
    boundary complete each part's sum first (StageBoundary.sum_part)."""

    bind = None
    replay_update = None

    is_plain_add = False
    applied_at_exit = True
    outlives_layer = True
    writes_stream = True
    quantized_sum = False

    def update(self, hidden_states, residual):
        return hidden_states

    def slice_residual_attn_tp(self, residual):
        return attn_tp_slice(residual)

    def gather_residual_attn_tp(self, residual):
        return attn_tp_gather(residual)


class Fp8Input(Enum):
    """Additional input forms a projection can consume after a fused norm."""

    TUPLE = auto()
    TUPLE_AND_BF16 = auto()


@dataclass(frozen=True)
class NormQuantReadout:
    """The input is the residual's norm, fused with the quantization the
    consumer asks for (``quant_format``) and a post-residual addition; a plain
    add of the previous output runs in the same kernel. An empty batch skips
    the norm.

    ``post_residual_addition`` is added after a plain add and before the norm.
    It is not applied by the aiter mxfp4 and fp8-group kernels, after an
    update other than a plain add, or by ``read``, which has no add."""

    bind = None

    is_plain_norm = True
    completing_fusions = ()
    gathering_reads = ()
    reads_before_dp_gather: bool = False
    reads_after_attn_tp_gather = False
    fp8_input: Optional[Fp8Input] = None

    def init_residual(self, hidden_states):
        return hidden_states

    def read(self, residual, norm, quant_format="", post_residual_addition=None):
        if residual.shape[0] == 0:
            return residual, residual
        return _norm_quant_kernel(quant_format)(norm, residual, None, None)

    def update_and_read(
        self,
        update,
        hidden_states,
        residual,
        norm,
        quant_format="",
        post_residual_addition=None,
    ):
        if not update.is_plain_add:
            return self.read(update.update(hidden_states, residual), norm, quant_format)
        if hidden_states.shape[0] == 0:
            return hidden_states, hidden_states
        return _norm_quant_kernel(quant_format)(
            norm, hidden_states, residual, post_residual_addition
        )


@dataclass(frozen=True)
class NormReadout:
    """The input is the residual's norm; a plain add of the previous output
    runs in the same kernel. An empty batch skips the norm. It rejects a
    ``quant_format`` and a ``post_residual_addition``, except that the latter
    is not applied after an update other than a plain add."""

    bind = None

    is_plain_norm = True
    completing_fusions = ()
    gathering_reads = ()
    reads_before_dp_gather: bool = False
    reads_after_attn_tp_gather = False

    def init_residual(self, hidden_states):
        return hidden_states

    def read(self, residual, norm, quant_format="", post_residual_addition=None):
        if quant_format or post_residual_addition is not None:
            raise NotImplementedError(
                f"a norm read with {quant_format=} or a post-residual addition"
            )
        if residual.shape[0] == 0:
            return residual, residual
        return norm(residual), residual

    def update_and_read(
        self,
        update,
        hidden_states,
        residual,
        norm,
        quant_format="",
        post_residual_addition=None,
    ):
        if residual is None:
            # The layer stack starts at this stage: its input is the residual.
            return self.read(hidden_states, norm, quant_format, post_residual_addition)
        if not update.is_plain_add:
            return self.read(update.update(hidden_states, residual), norm, quant_format)
        if quant_format or post_residual_addition is not None:
            raise NotImplementedError(
                f"a norm read with {quant_format=} or a post-residual addition"
            )
        if hidden_states.shape[0] == 0:
            return hidden_states, residual
        return norm(hidden_states, residual)


@dataclass(frozen=True)
class UnfusedNormReadout(NormReadout):
    """The input is the norm of the residual after the producer's update, in
    two steps: the update rounds to the activation dtype before the norm, as
    in models that add their residual themselves. No fused kernel takes it."""

    bind = None

    is_plain_norm = False
    completing_fusions = ()
    gathering_reads = ()

    def update_and_read(
        self,
        update,
        hidden_states,
        residual,
        norm,
        quant_format="",
        post_residual_addition=None,
    ):
        if residual is not None:
            hidden_states = update.update(hidden_states, residual)
        return self.read(hidden_states, norm, quant_format, post_residual_addition)


PLAIN_ADD = PlainAdd()
REPLACE_AT_EXIT = ReplaceAtExit()
NORM_QUANT_READOUT = NormQuantReadout()
NORM_READOUT = NormReadout()
UNFUSED_NORM_READOUT = UnfusedNormReadout()
# A plain residual: the attention reads with its input norm and the quantization
# it wants, the FFN with its norm, and each stage's output is added.
PLAIN_RESIDUAL_OPS = LayerResidualOps(
    attn_readout=NORM_QUANT_READOUT,
    attn_update=PLAIN_ADD,
    ffn_readout=NORM_READOUT,
    ffn_update=PLAIN_ADD,
)
