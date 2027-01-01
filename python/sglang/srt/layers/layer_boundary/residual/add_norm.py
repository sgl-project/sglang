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


def _resolved_forward_method(norm):
    method = norm._forward_method
    if method is None:
        method = norm._forward_method = norm._resolve_forward_method()
    return method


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
        or _resolved_forward_method(norm) != norm.forward_cuda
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
    nvfp4_consumer: Optional[torch.nn.Module] = None
    nvfp4_keep_bf16: bool = False

    def _try_nvfp4_read(self, norm, x, residual, quant_format, post_residual_addition):
        if (
            quant_format != "nvfp4"
            or self.nvfp4_consumer is None
            or post_residual_addition is not None
            or type(norm) is not GemmaRMSNorm
            or _resolved_forward_method(norm) != norm.forward_cuda
            or norm.is_torch_compile
            or bool(norm._forward_hooks)
            or bool(norm._forward_pre_hooks)
            or bool(nn.modules.module._global_forward_hooks)
            or bool(nn.modules.module._global_forward_pre_hooks)
            or norm.weight.dtype != torch.bfloat16
        ):
            return None
        from sglang.kernels.fused_op import get_fused_op_backend
        from sglang.srt.layers.quantization.nvfp4_norm_quant_fusion import (
            can_run_nvfp4_norm_quant,
            get_nvfp4_input_scale,
        )

        if get_fused_op_backend() is not None or not can_run_nvfp4_norm_quant(
            self.nvfp4_consumer, x, residual
        ):
            return None
        from sglang.kernels.ops.layernorm.rmsnorm_nvfp4_quant import (
            fused_gemma_rmsnorm_nvfp4_quant,
        )

        fp4_pair, normed = fused_gemma_rmsnorm_nvfp4_quant(
            x,
            norm.weight,
            get_nvfp4_input_scale(self.nvfp4_consumer),
            norm.variance_epsilon,
            residual=residual,
            return_normed=self.nvfp4_keep_bf16,
        )
        out = (normed, fp4_pair) if self.nvfp4_keep_bf16 else fp4_pair
        return out, x if residual is None else residual

    def init_residual(self, hidden_states):
        return hidden_states

    def read(self, residual, norm, quant_format="", post_residual_addition=None):
        if residual.shape[0] == 0:
            return residual, residual
        fused = self._try_nvfp4_read(
            norm, residual, None, quant_format, post_residual_addition
        )
        if fused is not None:
            return fused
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
        fused = self._try_nvfp4_read(
            norm, hidden_states, residual, quant_format, post_residual_addition
        )
        if fused is not None:
            return fused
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
