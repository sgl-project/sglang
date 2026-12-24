import logging
import weakref
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter

from sglang.srt.hardware_backend.npu.utils import (
    NPUACLFormat,
    is_npu_arch35,
    npu_format_cast,
)
from sglang.srt.layers.quantization.base_config import LinearMethodBase
from sglang.srt.layers.quantization.npu_mxfp4_utils import MXFP4_BLOCK_SIZE

if TYPE_CHECKING:
    from sglang.srt.layers.quantization.base_config import QuantizationConfig

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.quantization.dtype_utils import (
    _get_float4_e2m1fn_x2_dtype,
    _get_float8_e8m0fnu_dtype,
)
from sglang.srt.hardware_backend.npu.quantization.linear_utils import (
    cache_linear_bias_fp32,
    create_unquantized_linear_weight,
    get_linear_bias_fp32,
    prepare_w8a8_int8_linear_weights,
)
from sglang.srt.utils.device import is_npu

if is_npu():
    from sgl_kernel_npu.operators import matmul as npu_matmul_ops
    from sgl_kernel_npu.operators import quant as npu_quant_ops

logger = logging.getLogger(__name__)

MXFP8_BLOCK_SIZE = 32


def _empty_quant_matmul_output(
    x: torch.Tensor, layer: torch.nn.Module, dtype: torch.dtype
) -> torch.Tensor:
    # npu_quant_matmul raises "QuantMatmul not support to process empty tensor
    # currently" on 0-row inputs, which attn-DP idle ranks legitimately produce
    # (0-token keep-alive batches). Mirror GEMM semantics ([M, K] x [K, N] ->
    # [M, N]) using the pre-transposed [K, N] NPU weight layout.
    return x.new_empty((*x.shape[:-1], layer.weight.shape[1]), dtype=dtype)


def _prepare_mxfp4_w4a8_bias(
    bias: Optional[torch.Tensor],
) -> Optional[torch.Tensor]:
    """A8W4 matmul requires BF16 bias with shape [1, N]."""
    if bias is None:
        return None
    bias = bias.to(torch.bfloat16)
    return bias.unsqueeze(0) if bias.ndim == 1 else bias


def _prepare_dual_level_weight_l0_scale(
    weight_l0_scale: torch.Tensor,
) -> torch.Tensor:
    """Transpose online weight L0 scales without dropping singleton dimensions."""
    return (
        weight_l0_scale.reshape(weight_l0_scale.shape[0], -1)
        .transpose(0, 1)
        .contiguous()
    )


class _NPULinearMethodBase(LinearMethodBase):
    def __init__(
        self,
        quant_config: Optional["QuantizationConfig"] = None,
    ):
        self.quant_config = quant_config


class NPUW8A8Int8LinearMethod(_NPULinearMethodBase):
    def process_weights_after_loading(self, layer: torch.nn.Module):
        prepare_w8a8_int8_linear_weights(layer, weight_scale_required=False)

        expanding_factor = layer.weight.data.shape[0]
        layer.aclnn_input_scale = torch.nn.Parameter(
            layer.input_scale.data.repeat(expanding_factor).to(device="npu"),
            requires_grad=False,
        )
        layer.aclnn_input_scale_reciprocal = 1 / torch.nn.Parameter(
            layer.input_scale.data.repeat(expanding_factor).to(device="npu"),
            requires_grad=False,
        )
        layer.aclnn_input_offset = torch.nn.Parameter(
            layer.input_offset.data.repeat(expanding_factor).to(device="npu"),
            requires_grad=False,
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from sglang.srt.layers.linear import RowParallelLinear

        original_dtype = x.dtype
        if x.numel() == 0:
            return _empty_quant_matmul_output(x, layer, original_dtype)
        original_shape = x.shape
        x_2d = x.reshape(-1, original_shape[-1]) if x.ndim > 2 else x
        if original_dtype != torch.int8:
            x_2d = torch.ops.npu.npu_quantize(
                x_2d,
                layer.aclnn_input_scale_reciprocal,
                layer.aclnn_input_offset,
                torch.qint8,
                -1,
                False,
            )
        # Only fuse bias add into GEMM for rank 0 (this ensures that
        # bias will not get added more than once in Attention TP>1 case)
        if (
            isinstance(layer, RowParallelLinear)
            and layer.tp_group is not None
            and layer.tp_group.rank_in_group > 0
        ):
            quant_bias = None
        else:
            quant_bias = layer.quant_bias
        out = npu_matmul_ops.quant_matmul(
            x_2d,
            layer.weight,
            layer.deq_scale,
            bias=quant_bias,
            output_dtype=original_dtype,
        )
        if x.ndim > 2:
            out = out.reshape(*original_shape[:-1], out.shape[-1])
        return out


class NPUW8A8Int8DynamicLinearMethod(_NPULinearMethodBase):
    def process_weights_after_loading(self, layer: torch.nn.Module):
        prepare_w8a8_int8_linear_weights(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:

        if isinstance(x, tuple):
            """dynamic_scale is calculated in malprolog kernel"""
            original_dtype = torch.bfloat16
            quant_out, dynamic_scale = x
            if quant_out.numel() == 0:
                return _empty_quant_matmul_output(quant_out, layer, original_dtype)
            return npu_matmul_ops.quant_matmul(
                quant_out,
                layer.weight,
                layer.weight_scale,
                pertoken_scale=dynamic_scale.flatten(),
                bias=bias,
                output_dtype=original_dtype,
            )

        # The vision encoder feeds linears a 3-D (seq, 1, hidden) layout that
        # the NPU quant ops only accept flattened to 2-D.  Fold the leading
        # batch dims into m for the quantized GEMM, then restore the layout.
        original_dtype = x.dtype
        original_shape = x.shape
        x_2d = x.reshape(-1, original_shape[-1]) if x.ndim > 2 else x
        quant_out, dynamic_scale = npu_quant_ops.dynamic_quant(x_2d)
        if quant_out.numel() == 0:
            return _empty_quant_matmul_output(quant_out, layer, original_dtype)
        out = npu_matmul_ops.quant_matmul(
            quant_out,
            layer.weight,
            layer.weight_scale,
            pertoken_scale=dynamic_scale.flatten(),
            bias=bias,
            output_dtype=original_dtype,
        )
        if x.ndim > 2:
            out = out.reshape(*original_shape[:-1], out.shape[-1])
        return out


def _npu_w8a8_mxfp8_quant_matmul(
    quantized_x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    input_scale: torch.Tensor,
    output_dtype: torch.dtype,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute the shared Ascend 950 W8A8 MXFP8 quantized matmul."""
    e8m0_dtype = _get_float8_e8m0fnu_dtype()
    return npu_matmul_ops.quant_matmul(
        quantized_x,
        weight,
        scale=weight_scale,
        scale_dtype=e8m0_dtype,
        pertoken_scale=input_scale,
        pertoken_scale_dtype=e8m0_dtype,
        bias=bias,
        output_dtype=output_dtype,
        group_sizes=(1, 1, MXFP8_BLOCK_SIZE),
    )


class NPUMXFP8LinearMethod(_NPULinearMethodBase):
    """NPU MXFP8 linear method for LLM (SRT) models.

    Shared kernel for both the online config path (``--quantization mxfp8``) and
    the offline ModelSlimMXFP8Scheme (which delegates to this as ``self.kernel``).
    process_weights_after_loading branches on weight dtype: FP16/BF16 weights are
    quantised to MXFP8 at load time (online); pre-quantised float8_e4m3fn weights
    are only re-laid-out (offline). Inference: dynamic MXFP8 activation quant +
    MXFP8 matmul (block_size=32).
    """

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes,
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        create_unquantized_linear_weight(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            params_dtype,
            **extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = layer.weight.data
        if weight.dtype == torch.float8_e4m3fn:
            # Offline (ModelSlim) path: weight is already MXFP8-quantised and
            # layer.weight_scale holds one uint8 scale per 32 input elements.
            # Pair the scales for the NPU kernel, padding an odd final count
            # (e.g. K=4304 -> 135 scales -> 136 -> 68 pairs).
            n_dim, k_dim = layer.weight_scale.data.shape
            scale_data = layer.weight_scale.data
            if k_dim % 2 != 0:
                scale_data = F.pad(scale_data, (0, 1), mode="constant", value=0)
                k_dim += 1
            scale = scale_data.reshape(n_dim, k_dim // 2, 2)
            layer.weight = Parameter(weight.transpose(0, 1), requires_grad=False)
            layer.weight_scale_inv = Parameter(
                scale.transpose(0, 1), requires_grad=False
            )
            # weight_scale is now folded into weight_scale_inv (which keeps the
            # underlying storage alive via its view); drop the stale parameter so
            # it doesn't linger in named_parameters() / state_dict().
            del layer.weight_scale
        else:
            # Online path: quantise FP16/BF16 weights to MXFP8 at load time.
            if weight.dtype not in (torch.float16, torch.bfloat16):
                logger.warning(
                    "NPUMXFP8LinearMethod: weight dtype %s is not float16/bfloat16; "
                    "casting to bfloat16 before MXFP8 quantisation.",
                    weight.dtype,
                )
                weight = weight.to(torch.bfloat16)
            # Move weight to NPU if needed (cpu offload may move it back to CPU).
            if not weight.is_npu:
                weight = weight.to(f"npu:{torch.npu.current_device()}")
            # Online MXFP8 quantisation of weights (block_size=32).
            # qw: [out, in] float8_e4m3fn, w_scale: [out, in//64, 2] uint8.
            qw, w_scale = npu_quant_ops.dynamic_mx_quant(
                weight, dst_type=torch.float8_e4m3fn
            )
            layer.weight = Parameter(qw.transpose(0, 1), requires_grad=False)
            layer.weight_scale_inv = Parameter(
                w_scale.transpose(0, 1), requires_grad=False
            )

        # Both paths produce weight [in, out] and weight_scale_inv [in//64, out,
        # 2] as strided transpose views — DO NOT call .contiguous(). The matmul
        # reduction loop scans the in-dim per output column; the [out, in]
        # row-major source gives stride-1 access for that scan via the transpose
        # view, matching msmodelslim's offline layout. Calling .contiguous()
        # physically reorders to [in, out] row-major, making the inner-loop stride
        # equal to out and tanking HBM bandwidth.

        # Cache FP32 bias once to avoid a per-forward dtype conversion + alloc.
        cache_linear_bias_fp32(layer)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor | Tuple[torch.Tensor, torch.Tensor],
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if isinstance(x, tuple):
            # Pre-quantized MXFP8 activation from fused norm/swiglu/gate+mx_quant or MLAProlog.
            qx, input_scale = x
            input_shape = qx.shape
            if input_scale.dtype == torch.uint8:
                input_scale = input_scale.view(_get_float8_e8m0fnu_dtype())
            if not (input_scale.ndim == 3 and input_scale.is_contiguous()):
                input_scale = input_scale.reshape(
                    qx.shape[0], qx.shape[1] // (2 * MXFP8_BLOCK_SIZE), 2
                ).contiguous()
            original_dtype = torch.bfloat16
        else:
            original_dtype = x.dtype
            if original_dtype not in (torch.float16, torch.bfloat16):
                x = x.to(torch.bfloat16)
                original_dtype = torch.bfloat16

            # Flatten to 2D [tokens, hidden] for npu_dynamic_mx_quant
            input_shape = x.shape
            x_2d = x.reshape(-1, x.shape[-1])

            # Dynamic MXFP8 activation quantisation
            qx, input_scale = npu_quant_ops.dynamic_mx_quant(
                x_2d, dst_type=torch.float8_e4m3fn
            )

        # MXFP8 matmul (weight & scale already transposed at load time)
        # Use the cached FP32 bias from process_weights_after_loading; fall back
        # to per-call conversion if the cache was bypassed (e.g. dynamic bias).
        quant_bias = get_linear_bias_fp32(layer, bias)

        output = _npu_w8a8_mxfp8_quant_matmul(
            qx,
            layer.weight,
            layer.weight_scale_inv,
            input_scale,
            output_dtype=original_dtype,
            bias=quant_bias,
        )

        # Restore original shape (replace last dim with output features)
        output_shape = list(input_shape[:-1]) + [output.shape[-1]]
        return output.reshape(output_shape)

    def apply_with_weight(
        self,
        x: torch.Tensor | Tuple[torch.Tensor, torch.Tensor],
        weight: torch.Tensor,
        weight_scale_inv: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Apply MXFP8 linear using an externally managed packed weight/scale."""
        if isinstance(x, tuple):
            qx, input_scale = x
            input_shape = qx.shape
            if input_scale.dtype == torch.uint8:
                input_scale = input_scale.view(_get_float8_e8m0fnu_dtype())
            if not (input_scale.ndim == 3 and input_scale.is_contiguous()):
                input_scale = input_scale.reshape(
                    qx.shape[0], qx.shape[1] // (2 * MXFP8_BLOCK_SIZE), 2
                ).contiguous()
            original_dtype = torch.bfloat16
        else:
            original_dtype = x.dtype
            if original_dtype not in (torch.float16, torch.bfloat16):
                x = x.to(torch.bfloat16)
                original_dtype = torch.bfloat16
            input_shape = x.shape
            x_2d = x.reshape(-1, x.shape[-1])
            qx, input_scale = npu_quant_ops.dynamic_mx_quant(
                x_2d, dst_type=torch.float8_e4m3fn
            )
        quant_bias = (
            bias.to(torch.float32)
            if bias is not None and bias.dtype != torch.float32
            else bias
        )
        output = _npu_w8a8_mxfp8_quant_matmul(
            qx,
            weight,
            weight_scale_inv,
            input_scale,
            output_dtype=original_dtype,
            bias=quant_bias,
        )
        output_shape = list(input_shape[:-1]) + [output.shape[-1]]
        return output.reshape(output_shape)


def npu_w8a8_mxfp8_linear(
    input: torch.Tensor,
    weight: torch.Tensor,
    block_size: List[int],
    weight_scale: torch.Tensor,
    input_scale: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Block-FP8 linear on Ascend 950, used as the ``w8a8_block_fp8_linear``
    backend on NPU (see ``fp8_utils._dispatch_auto_backend``).

    The loading path requantizes block-FP8 weights into the Ascend 950 MXFP8 layout;
    activations are quantized per call. ``block_size`` is retained for the shared
    block-FP8 backend interface and ``input_scale`` is unused because activation
    scales are always dynamic here.
    """
    if weight.dtype != torch.float8_e4m3fn:
        raise ValueError(
            f"npu_w8a8_mxfp8_linear expects float8_e4m3fn weights, got {weight.dtype}"
        )

    original_dtype = input.dtype
    if original_dtype not in (torch.float16, torch.bfloat16):
        input = input.to(torch.bfloat16)
        original_dtype = torch.bfloat16

    orig_shape = input.shape
    input_2d = input.view(-1, orig_shape[-1]).contiguous()

    x_fp8, x_scale = npu_quant_ops.dynamic_mx_quant(
        input_2d, dst_type=torch.float8_e4m3fn
    )
    quant_bias = (
        bias.to(torch.float32)
        if bias is not None and bias.dtype != torch.float32
        else bias
    )
    output_2d = _npu_w8a8_mxfp8_quant_matmul(
        x_fp8,
        weight,
        weight_scale,
        x_scale,
        output_dtype=original_dtype,
        bias=quant_bias,
    )

    return output_2d.reshape(*orig_shape[:-1], output_2d.shape[-1])


_NPU_ARCH35_MXFP8_WEIGHT_CACHE: Dict[int, tuple] = {}
_NPU_ARCH35_W4A8_WEIGHT_CACHE: Dict[int, tuple] = {}
# Above M=160, Ascend 950PR W8A8 FRACTAL_NZ lm_head beats W4A8 NZ (and avoids
# the M=240..256 W4A8 compute-bound crossover).
_NPU_ARCH35_W4A8_LM_HEAD_MAX_TOKENS = 160


def _quantize_online_mxfp8_weight_pair(
    w_in: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize BF16/FP16 weight [N, K] to MXFP8, casting to FRACTAL_NZ when aligned.

    Returns ``(w_q_t, w_scale_t, w_q_base)`` where ``w_q_base`` is the pre-transpose
    contiguous storage suitable for capture-stable ``copy_()`` on internal formats.
    """
    qw, w_scale = npu_quant_ops.dynamic_mx_quant(w_in, dst_type=torch.float8_e4m3fn)
    if qw.shape[0] % 16 == 0 and qw.shape[1] % 32 == 0:
        qw_base = npu_format_cast(qw, NPUACLFormat.ACL_FORMAT_FRACTAL_NZ)
    else:
        qw_base = qw
    return qw_base.transpose(0, 1), w_scale.transpose(0, 1), qw_base


def _quantize_online_w4a8_weight_pair(
    w_in: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize BF16/FP16 weight [N, K] to packed FP4 FRACTAL_NZ for W4A8 matmul.

    Returns ``(w_q_t, w_scale_t, w_q_base, w_scale_base)`` for capture-stable refresh.
    """
    fp4_dtype = _get_float4_e2m1fn_x2_dtype()
    qw, w_scale = npu_quant_ops.dynamic_mx_quant(
        w_in,
        dst_type=fp4_dtype,
        round_mode="rint",
        scale_alg=2,
        dst_type_max=7.25,
    )
    qw_base = npu_format_cast(
        qw.view(torch.uint8),
        NPUACLFormat.ACL_FORMAT_FRACTAL_NZ,
        customize_dtype=torch.float8_e4m3fn,
        input_dtype=fp4_dtype,
    )
    if w_scale.dim() == 2:
        n, k = w_scale.shape
        w_scale = w_scale.reshape(n, k // 2, 2)
    return (
        qw_base.transpose(-1, -2),
        w_scale.transpose(-3, -2),
        qw_base,
        w_scale,
    )


def concat_npu_w4a8_weights_nd_to_nz(
    weights_and_slices: Tuple[Tuple[torch.Tensor, Optional[slice]], ...],
    scales_and_slices: Tuple[Tuple[torch.Tensor, Optional[slice]], ...],
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Concatenate FRACTAL_NZ packed-FP4 W4A8 weights & scales along output dim N.

    Each weight is ``[K // 2, N_i]`` (transpose view of FRACTAL_NZ ``[N_i, K // 2]``),
    and each scale is ``[K // 64, N_i, 2]`` (transpose view of ND ``[N_i, K // 64, 2]``).
    Performs an ND round-trip so arbitrary output-channel slicing and concatenation work
    without mutating canonical parameters, then recasts back to FRACTAL_NZ.

    Returns ``(w_cat_t, s_cat_t, w_cat_base, s_cat_base)`` where ``*_base`` are the
    pre-transpose storages suitable for capture-stable in-place ``copy_()``.
    """
    fp4_dtype = _get_float4_e2m1fn_x2_dtype()
    with torch.inference_mode(False), torch.no_grad():
        w_nd_parts = []
        for w, col_slice in weights_and_slices:
            w_t = w.detach().transpose(-1, -2)
            if w_t.is_inference():
                w_t = w_t.clone()
            w_nd = npu_format_cast(w_t, NPUACLFormat.ACL_FORMAT_ND)
            if col_slice is not None:
                w_nd = w_nd[col_slice]
            w_nd_parts.append(w_nd)
        w_cat_nd = (
            w_nd_parts[0].contiguous()
            if len(w_nd_parts) == 1
            else torch.cat(w_nd_parts, dim=0).contiguous()
        )
        w_cat_base = npu_format_cast(
            w_cat_nd,
            NPUACLFormat.ACL_FORMAT_FRACTAL_NZ,
            customize_dtype=torch.float8_e4m3fn,
            input_dtype=fp4_dtype,
        )

        s_parts = []
        for s, col_slice in scales_and_slices:
            s_t = s.detach().transpose(-3, -2)
            if s_t.is_inference():
                s_t = s_t.clone()
            if col_slice is not None:
                s_t = s_t[col_slice]
            s_parts.append(s_t)
        s_cat_base = (
            s_parts[0].contiguous()
            if len(s_parts) == 1
            else torch.cat(s_parts, dim=0).contiguous()
        )
    return (
        w_cat_base.transpose(-1, -2),
        s_cat_base.transpose(-3, -2),
        w_cat_base,
        s_cat_base,
    )


def _is_valid_online_mxfp8_weight(w: Optional[torch.Tensor]) -> bool:
    return (
        w is not None
        and w.is_floating_point()
        and w.ndim == 2
        and w.dtype in (torch.bfloat16, torch.float16)
        and w.shape[1] % (2 * MXFP8_BLOCK_SIZE) == 0
    )


def _tensor_version_token(t: torch.Tensor) -> Optional[int]:
    """Return tensor version counter, or None for inference-mode tensors."""
    if t.is_inference():
        return None
    return t._version


def _get_or_quantize_mxfp8_weight(
    w: torch.Tensor, *, allow_create: bool = True
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    key = w.data_ptr()
    w_ver = _tensor_version_token(w)
    entry = _NPU_ARCH35_MXFP8_WEIGHT_CACHE.get(key)
    if entry is not None:
        w_live = entry[0]()
        if w_live is not None:
            w_live_ver = _tensor_version_token(w_live)
            if w_live is w and entry[7] == w_ver:
                return entry[1], entry[2]
            if (
                w_live.data_ptr() == key
                and entry[3] == w.shape
                and entry[4] == w.stride()
                and entry[5] == w.dtype
                and entry[6] == w.device
                and entry[7] == w_live_ver
                and entry[7] == w_ver
            ):
                return entry[1], entry[2]
    if not allow_create or torch.get_device_module().is_current_stream_capturing():
        return None
    # Allocate cached quantized weights outside inference_mode so they are
    # ordinary tensors that can be refreshed in-place under torch.no_grad().
    with torch.inference_mode(False), torch.no_grad():
        w_src = w.detach()
        if w_src.is_inference():
            w_src = w_src.clone()
        w_in = (
            w_src
            if w_src.dtype in (torch.bfloat16, torch.float16)
            else w_src.to(torch.bfloat16)
        )
        w_q_t, w_scale_t, w_q_base = _quantize_online_mxfp8_weight_pair(w_in)
    w_ref = weakref.ref(w)
    _NPU_ARCH35_MXFP8_WEIGHT_CACHE[key] = (
        w_ref,
        w_q_t,
        w_scale_t,
        w.shape,
        w.stride(),
        w.dtype,
        w.device,
        w_ver,
        w_q_base,
    )

    def _evict(_k=key, _ref=w_ref):
        cur = _NPU_ARCH35_MXFP8_WEIGHT_CACHE.get(_k)
        if cur is not None and cur[0] is _ref:
            _NPU_ARCH35_MXFP8_WEIGHT_CACHE.pop(_k, None)

    weakref.finalize(w, _evict)
    return w_q_t, w_scale_t


def _get_or_quantize_w4a8_weight(
    w: torch.Tensor, *, allow_create: bool = True
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    if w.ndim != 2 or w.shape[0] % 16 != 0 or w.shape[1] % 64 != 0:
        return None
    key = w.data_ptr()
    w_ver = _tensor_version_token(w)
    entry = _NPU_ARCH35_W4A8_WEIGHT_CACHE.get(key)
    if entry is not None:
        w_live = entry[0]()
        if w_live is not None:
            w_live_ver = _tensor_version_token(w_live)
            if w_live is w and entry[7] == w_ver:
                return entry[1], entry[2]
            if (
                w_live.data_ptr() == key
                and entry[3] == w.shape
                and entry[4] == w.stride()
                and entry[5] == w.dtype
                and entry[6] == w.device
                and entry[7] == w_live_ver
                and entry[7] == w_ver
            ):
                return entry[1], entry[2]
    if not allow_create or torch.get_device_module().is_current_stream_capturing():
        return None
    with torch.inference_mode(False), torch.no_grad():
        w_src = w.detach()
        if w_src.is_inference():
            w_src = w_src.clone()
        w_in = (
            w_src
            if w_src.dtype in (torch.bfloat16, torch.float16)
            else w_src.to(torch.bfloat16)
        )
        w_q_t, w_scale_t, w_q_base, w_scale_base = _quantize_online_w4a8_weight_pair(
            w_in
        )
    w_ref = weakref.ref(w)
    _NPU_ARCH35_W4A8_WEIGHT_CACHE[key] = (
        w_ref,
        w_q_t,
        w_scale_t,
        w.shape,
        w.stride(),
        w.dtype,
        w.device,
        w_ver,
        w_q_base,
        w_scale_base,
    )

    def _evict(_k=key, _ref=w_ref):
        cur = _NPU_ARCH35_W4A8_WEIGHT_CACHE.get(_k)
        if cur is not None and cur[0] is _ref:
            _NPU_ARCH35_W4A8_WEIGHT_CACHE.pop(_k, None)

    weakref.finalize(w, _evict)
    return w_q_t, w_scale_t


def refresh_npu_mxfp8_weight_cache(
    weight: Optional[torch.Tensor] = None,
) -> None:
    """Re-quantize cached online MXFP8 weights after in-place weight updates.

    Copies into the existing quantized buffers when shapes/dtypes match so
    captured NPUGraphs retain valid addresses without recapture.
    """
    keys = (
        [weight.data_ptr()]
        if weight is not None
        else list(_NPU_ARCH35_MXFP8_WEIGHT_CACHE.keys())
    )
    with torch.inference_mode(False), torch.no_grad():
        for key in keys:
            entry = _NPU_ARCH35_MXFP8_WEIGHT_CACHE.get(key)
            if entry is None:
                continue
            w_ref, old_q_t, old_scale_t = entry[0], entry[1], entry[2]
            old_q_base = entry[8] if len(entry) > 8 else old_q_t
            w_live = weight if weight is not None else w_ref()
            if w_live is None:
                _NPU_ARCH35_MXFP8_WEIGHT_CACHE.pop(key, None)
                continue
            if not _is_valid_online_mxfp8_weight(w_live):
                _NPU_ARCH35_MXFP8_WEIGHT_CACHE.pop(key, None)
                continue
            w_src = w_live.detach()
            if w_src.is_inference():
                w_src = w_src.clone()
            w_in = (
                w_src
                if w_src.dtype in (torch.bfloat16, torch.float16)
                else w_src.to(torch.bfloat16)
            )
            new_q_t, new_scale_t, new_q_base = _quantize_online_mxfp8_weight_pair(w_in)
            if (
                not old_q_base.is_inference()
                and not old_scale_t.is_inference()
                and old_q_base.shape == new_q_base.shape
                and old_q_base.dtype == new_q_base.dtype
                and old_q_base.device == new_q_base.device
                and old_scale_t.shape == new_scale_t.shape
                and old_scale_t.dtype == new_scale_t.dtype
                and old_scale_t.device == new_scale_t.device
            ):
                old_q_base.copy_(new_q_base)
                old_scale_t.copy_(new_scale_t)
                q_dst, s_dst, q_base_dst = old_q_t, old_scale_t, old_q_base
            else:
                q_dst, s_dst, q_base_dst = new_q_t, new_scale_t, new_q_base
            _NPU_ARCH35_MXFP8_WEIGHT_CACHE[key] = (
                weakref.ref(w_live),
                q_dst,
                s_dst,
                w_live.shape,
                w_live.stride(),
                w_live.dtype,
                w_live.device,
                _tensor_version_token(w_live),
                q_base_dst,
            )

        w4_keys = (
            [weight.data_ptr()]
            if weight is not None
            else list(_NPU_ARCH35_W4A8_WEIGHT_CACHE.keys())
        )
        for key in w4_keys:
            entry = _NPU_ARCH35_W4A8_WEIGHT_CACHE.get(key)
            if entry is None:
                continue
            w_ref, old_q_t, old_scale_t = entry[0], entry[1], entry[2]
            old_q_base, old_scale_base = entry[8], entry[9]
            w_live = weight if weight is not None else w_ref()
            if w_live is None or not _is_valid_online_mxfp8_weight(w_live):
                _NPU_ARCH35_W4A8_WEIGHT_CACHE.pop(key, None)
                continue
            w_src = w_live.detach()
            if w_src.is_inference():
                w_src = w_src.clone()
            w_in = (
                w_src
                if w_src.dtype in (torch.bfloat16, torch.float16)
                else w_src.to(torch.bfloat16)
            )
            new_q_t, new_scale_t, new_q_base, new_scale_base = (
                _quantize_online_w4a8_weight_pair(w_in)
            )
            if (
                not old_q_base.is_inference()
                and not old_scale_base.is_inference()
                and old_q_base.shape == new_q_base.shape
                and old_q_base.dtype == new_q_base.dtype
                and old_q_base.device == new_q_base.device
                and old_scale_base.shape == new_scale_base.shape
                and old_scale_base.dtype == new_scale_base.dtype
                and old_scale_base.device == new_scale_base.device
            ):
                old_q_base.copy_(new_q_base)
                old_scale_base.copy_(new_scale_base)
                q_dst, s_dst = old_q_t, old_scale_t
                q_base_dst, s_base_dst = old_q_base, old_scale_base
            else:
                q_dst, s_dst = new_q_t, new_scale_t
                q_base_dst, s_base_dst = new_q_base, new_scale_base
            _NPU_ARCH35_W4A8_WEIGHT_CACHE[key] = (
                weakref.ref(w_live),
                q_dst,
                s_dst,
                w_live.shape,
                w_live.stride(),
                w_live.dtype,
                w_live.device,
                _tensor_version_token(w_live),
                q_base_dst,
                s_base_dst,
            )


def npu_arch35_online_mxfp8_matmul(
    x: torch.Tensor,
    weight_holder: Optional[torch.nn.Module] = None,
    *,
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Online BF16/FP16 -> MXFP8 matmul on Ascend 950 without mutating weight."""
    w = weight if weight is not None else weight_holder.weight
    pair = _get_or_quantize_mxfp8_weight(w, allow_create=True)
    if pair is None:
        return F.linear(x.to(w.dtype), w, bias)
    w_q_t, w_scale_t = pair
    orig_shape, orig_dtype = x.shape, x.dtype
    x_2d = x.reshape(-1, orig_shape[-1])
    if x_2d.dtype not in (torch.float16, torch.bfloat16):
        x_2d = x_2d.to(torch.bfloat16)
    qx, x_scale = npu_quant_ops.dynamic_mx_quant(x_2d, dst_type=torch.float8_e4m3fn)
    out_dtype = (
        orig_dtype if orig_dtype in (torch.float16, torch.bfloat16) else torch.bfloat16
    )
    out = _npu_w8a8_mxfp8_quant_matmul(
        qx,
        w_q_t,
        w_scale_t,
        x_scale,
        output_dtype=out_dtype,
        bias=bias.to(torch.float32) if bias is not None else None,
    )
    return out.reshape(*orig_shape[:-1], out.shape[-1])


def npu_arch35_online_w4a8_matmul(
    x: torch.Tensor,
    weight_holder: Optional[torch.nn.Module] = None,
    *,
    weight: Optional[torch.Tensor] = None,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Online BF16/FP16 -> W4A8 (FP4 NZ weight, MXFP8 act) matmul without mutating weight."""
    w = weight if weight is not None else weight_holder.weight
    pair = _get_or_quantize_w4a8_weight(w, allow_create=True)
    if pair is None:
        return F.linear(x.to(w.dtype), w, bias)
    w_q_t, w_scale_t = pair
    return npu_w4a8_mxfp4_linear(x, w_q_t, w_scale_t, bias=bias)


def npu_arch35_mxfp8_lm_head_enabled(*, is_draft: bool) -> bool:
    mode = envs.SGLANG_NPU_ARCH35_MXFP8_LM_HEAD.get().strip().lower()
    if is_draft:
        return mode in ("draft", "all", "w4a8_all", "1", "true")
    return mode in ("all", "w4a8_all")


def npu_arch35_maybe_project_mxfp8_lm_head(
    hidden_states: torch.Tensor,
    lm_head: torch.nn.Module,
    *,
    is_draft: bool = True,
) -> Optional[torch.Tensor]:
    """Ascend 950 online MXFP8/W4A8 LM-head projection for LogitsProcessor and DFlash."""
    if not is_npu() or hidden_states.shape[0] <= 0:
        return None
    if not npu_arch35_mxfp8_lm_head_enabled(is_draft=is_draft):
        return None
    weight = getattr(lm_head, "weight", None)
    if not _is_valid_online_mxfp8_weight(weight):
        return None
    if not is_npu_arch35():
        return None
    mode = envs.SGLANG_NPU_ARCH35_MXFP8_LM_HEAD.get().strip().lower()
    num_tokens = int(hidden_states.reshape(-1, hidden_states.shape[-1]).shape[0])
    # Draft lm_head is 100% lossless w.r.t. target verification and W4A8 cuts HBM
    # traffic in half for M <= 160 (above M=160, W8A8 FRACTAL_NZ is faster).
    # Target lm_head stays MXFP8 FRACTAL_NZ by default unless mode == "w4a8_all".
    use_w4a8 = num_tokens <= _NPU_ARCH35_W4A8_LM_HEAD_MAX_TOKENS and (
        is_draft or mode == "w4a8_all"
    )
    if use_w4a8:
        # Ensure MXFP8 NZ fallback is also populated outside graph capture so
        # larger-batch graph tiers (M > 160) never miss during capture.
        if not torch.get_device_module().is_current_stream_capturing():
            _get_or_quantize_mxfp8_weight(lm_head.weight, allow_create=True)
        return npu_arch35_online_w4a8_matmul(hidden_states, lm_head)
    return npu_arch35_online_mxfp8_matmul(hidden_states, lm_head)


class NPU_W4A4DynamicLinearMethod(_NPULinearMethodBase):
    def process_weights_after_loading(self, layer):
        layer.weight.data = layer.weight.data.transpose(0, 1).contiguous()
        layer.weight_scale.data = layer.weight_scale.data.flatten()
        layer.weight_scale_fp32 = layer.weight_scale.data.to(torch.float32)
        layer.weight_offset.data = layer.weight_offset.data.flatten()
        if envs.SGLANG_NPU_W4A4_NEW_PACKING.get():
            layer.weight.data = layer.weight.data.view(torch.int32).contiguous()
        else:
            layer.weight.data = torch.ops.npu.npu_convert_weight_to_int4pack(
                layer.weight.data.to(torch.int32)
            )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        tp_rank: Optional[int] = 0,
    ) -> torch.Tensor:
        original_dtype = x.dtype
        quant_out, dynamic_scale = npu_quant_ops.dynamic_quant(
            x, dst_type=torch.quint4x2
        )
        return npu_matmul_ops.quant_matmul(
            quant_out,
            layer.weight,
            layer.weight_scale,
            pertoken_scale=dynamic_scale.flatten(),
            bias=bias,
            output_dtype=original_dtype,
        )


def npu_w4a8_mxfp4_linear(
    x: torch.Tensor | Tuple[torch.Tensor, torch.Tensor],
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Execute W4A8 with a prepared packed-FP4 weight and paired UE8M0 scales.

    Online and offline callers prepare the FRACTAL_NZ transposed weight and
    transposed scales in their own post-load paths. Accepts either a BF16/FP16
    activation tensor or a pre-quantized ``(qx_fp8, dynamic_scale_e8m0)`` tuple
    produced by fused norm/SwiGLU/sigmoid-mul MXFP8 prologues.
    """
    e8m0_dtype = _get_float8_e8m0fnu_dtype()
    fp4_dtype = _get_float4_e2m1fn_x2_dtype()

    if isinstance(x, tuple):
        quantized_x, dynamic_scale = x
        input_shape = quantized_x.shape
        if quantized_x.ndim != 2:
            quantized_x = quantized_x.reshape(-1, quantized_x.shape[-1])
        if dynamic_scale.dtype == torch.uint8:
            dynamic_scale = dynamic_scale.view(e8m0_dtype)
        if not (dynamic_scale.ndim == 3 and dynamic_scale.is_contiguous()):
            dynamic_scale = dynamic_scale.reshape(
                quantized_x.shape[0],
                quantized_x.shape[1] // (2 * MXFP4_BLOCK_SIZE),
                2,
            ).contiguous()
        original_dtype = torch.bfloat16
    else:
        original_dtype = x.dtype
        if original_dtype not in (torch.float16, torch.bfloat16):
            x = x.to(torch.bfloat16)
            original_dtype = torch.bfloat16

        # Flatten to 2D [tokens, hidden] for npu_dynamic_mx_quant.
        input_shape = x.shape
        x_2d = x.reshape(-1, x.shape[-1])

        # Dynamic MXFP8 activation quantisation (A8 — FP8, not FP4).
        quantized_x, dynamic_scale = npu_quant_ops.dynamic_mx_quant(
            x_2d, dst_type=torch.float8_e4m3fn
        )

    # A8W4 requires BF16 bias with shape [1, out_features].
    quant_bias = _prepare_mxfp4_w4a8_bias(bias)
    output = npu_matmul_ops.quant_matmul(
        quantized_x,
        weight,
        weight_scale,
        scale_dtype=e8m0_dtype,
        pertoken_scale=dynamic_scale,
        pertoken_scale_dtype=e8m0_dtype,
        bias=quant_bias,
        output_dtype=original_dtype,
        x2_dtype=fp4_dtype,
        group_sizes=[0, 0, MXFP4_BLOCK_SIZE],
    )

    # Restore original shape (replace last dim with output features).
    output_shape = list(input_shape[:-1]) + [output.shape[-1]]
    return output.reshape(output_shape)


class NPUMXFP4W4A8LinearMethod(_NPULinearMethodBase):
    """Quantize complete FP16/BF16 Linear weights to MXFP4 during loading.

    Inference uses the offline packed-weight layout with dynamic MXFP8 inputs.
    """

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes,
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        """Allocate lazily and convert as soon as the logical weight is loaded."""
        from sglang.srt.hardware_backend.npu.quantization.online_weight_loader import (
            NPUOnlineDenseWeightLoader,
        )

        loader = NPUOnlineDenseWeightLoader(
            layer,
            params_dtype,
            extra_weight_attrs.get("weight_loader"),
            lambda: self._quantize_weights(layer),
        )
        with torch.device("meta"):
            create_unquantized_linear_weight(
                layer,
                input_size_per_partition,
                output_partition_sizes,
                params_dtype,
                **{**extra_weight_attrs, "weight_loader": loader.weight_loader},
            )
        loader.register_source(layer.weight)
        layer._npu_online_dense_loader = loader

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer._npu_online_dense_loader.finish_post_load()

    def _quantize_weights(self, layer: torch.nn.Module) -> None:
        # Online single-level MXFP4 weight quant, then lay the weight out exactly
        # like the offline W4A8 path so the same npu_quant_matmul(x2_dtype=fp4)
        # kernel accepts it. Quantization and matmul ops resolve lazily
        # through sgl-kernel-npu.
        fp4_dtype = _get_float4_e2m1fn_x2_dtype()

        weight_fp = layer.weight.data
        if weight_fp.dtype not in (torch.float16, torch.bfloat16):
            weight_fp = weight_fp.to(torch.bfloat16)
        # Move to NPU if needed (cpu offload may have put it on CPU).
        if not weight_fp.is_npu:
            weight_fp = weight_fp.to(f"npu:{torch.npu.current_device()}")

        # BF16 -> packed FP4 (float4_e2m1fn_x2, [out, in//2]) + UE8M0 block scale.
        # npu_dynamic_mx_quant returns the scale as [out, in//64, 2] (3D); older
        # builds may return [out, in//32] (2D) — handle both before the transpose.
        qw, w_scale = npu_quant_ops.dynamic_mx_quant(
            weight_fp,
            dst_type=fp4_dtype,
            round_mode="rint",
            scale_alg=2,
            dst_type_max=7.25,
        )

        # weight: packed FP4 -> FRACTAL_NZ (float8_e4m3fn view) -> transpose
        # [in//2, out]. Mirror the offline path (no .contiguous() on the NZ view);
        # view as uint8 first because npu_format_cast only accepts int-dtype tensors.
        qw_nz = npu_format_cast(
            qw.view(torch.uint8),
            NPUACLFormat.ACL_FORMAT_FRACTAL_NZ,
            customize_dtype=torch.float8_e4m3fn,
            input_dtype=fp4_dtype,
        )
        layer.weight = Parameter(qw_nz.transpose(-1, -2), requires_grad=False)

        # weight_scale -> [in//64, out, 2] to match npu_quant_matmul.
        if w_scale.dim() == 2:
            n, k = w_scale.shape
            w_scale = w_scale.reshape(n, k // 2, 2)
        layer.weight_scale = Parameter(w_scale.transpose(-3, -2), requires_grad=False)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return npu_w4a8_mxfp4_linear(x, layer.weight, layer.weight_scale, bias)

    def apply_with_weight(
        self,
        x: torch.Tensor | Tuple[torch.Tensor, torch.Tensor],
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return npu_w4a8_mxfp4_linear(x, weight, weight_scale, bias)


class NPUMXFP4W4A8OfflineLinearMethod(_NPULinearMethodBase):
    """NPU offline W4A8 (ModelSlim ``W4A8_MXFP``): packed-FP4 weights + MXFP8 activations.

    Kernel for the offline ModelSlimMXFP4W4A8Scheme (delegated as ``self.kernel``).
    The msmodelslim ``W4A8_MXFP`` checkpoint stores weights as *packed FP4*
    (``pack_fp4_to_uint8`` → ``uint8`` shape ``[out, in//2]``) plus UE8M0 block
    scales (``uint8`` shape ``[out, in//group_size]``):

      process_weights_after_loading:
        weight (uint8 packed FP4 [out, in//2]) → npu_format_cast(29,
            customize_dtype=float8_e4m3fn, input_dtype=float4_e2m1fn_x2) → FRACTAL_NZ
            → transpose [in//2, out]
        weight_scale [out, in/32] → reshape [out, in/64, 2] → transpose → [in/64, out, 2]

      apply:
        BF16/FP16 activation → npu_dynamic_mx_quant(dst=float8_e4m3fn)  (A8, MXFP8)
        → npu_quant_matmul(x2_dtype=float4_e2m1fn_x2, group_sizes=[0, 0, block])

    The weight is cast to FRACTAL_NZ then transposed; ``npu_dynamic_mx_quant`` already
    returns a 3D ``[tokens, in//64, 2]`` block scale so the matmul needs no extra
    scale-layout normalization.

    ⚠️ REQUIRES a recent torch_npu build for the FP4 ``npu_quant_matmul``. On the
    Ascend 950 this device forces ``allow_internal_format=False`` (the NZ cast still produces
    a ``FRACTAL_NZ_C0_16`` tensor, which is fine). Older torch_npu (e.g.
    ``2.10.0.dev20260320``) had a broken FP4 matmul that rejected the NZ weight in
    *prefill* with ``x2 should be in ... nz format, but it is 2``;
    ``2.10.0.post1.dev20260624`` (and later) runs the FRACTAL_NZ path correctly.
    If you hit ``it is 2``, update torch_npu — do NOT "fix" it by
    switching the weight to ND.

    ⚠️ A ``atb::OperationSetup`` *segfault during decode* (not prefill) is a
    DIFFERENT, unrelated issue: it is the eager-decode ``ascend`` attention
    backend, NOT this matmul (verified by stage-sync bisection — qkv's matmul
    syncs clean, the fault surfaces at the entry-sync of the next layer, i.e. the
    decode attention between qkv and o_proj). Run with the NPU decode graph (do
    NOT pass ``--disable-decode-cuda-graph --disable-prefill-cuda-graph``); graph mode is the NPU default. This
    attention issue is model-agnostic and out of scope for W4A8.

    This is a true W4(weight) A8(activation) single-level matmul. The *online*
    ``NPUMXFP4W4A8LinearMethod`` now uses this exact apply path — the only
    difference is that it quantizes BF16/FP16 weights to FP4 at load time instead
    of loading them from a msmodelslim checkpoint. ``group_size`` is fixed at 32
    by the ``W4A8_MXFP`` export format.
    """

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Cast the packed-FP4 weight to FRACTAL_NZ then transpose. All NPU ops go
        # through sgl-kernel-npu. A recent torch_npu build is
        # required (see class docstring): older builds reject the NZ weight
        # ("x2 ... it is 2").
        fp4_dtype = _get_float4_e2m1fn_x2_dtype()

        # weight: packed-FP4 uint8 [out, in//2] -> FRACTAL_NZ (float8_e4m3fn view)
        # -> transpose to [in//2, out].
        layer.weight.data = npu_format_cast(
            layer.weight.data,
            NPUACLFormat.ACL_FORMAT_FRACTAL_NZ,
            customize_dtype=torch.float8_e4m3fn,
            input_dtype=fp4_dtype,
        )
        layer.weight.data = layer.weight.data.transpose(-1, -2)
        # weight_scale: [out, in/32] uint8 -> [in/64, out, 2].
        n, k = layer.weight_scale.data.shape
        layer.weight_scale.data = layer.weight_scale.data.reshape(
            n, k // 2, 2
        ).transpose(-3, -2)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return npu_w4a8_mxfp4_linear(x, layer.weight, layer.weight_scale, bias)

    def apply_with_weight(
        self,
        x: torch.Tensor | Tuple[torch.Tensor, torch.Tensor],
        weight: torch.Tensor,
        weight_scale: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return npu_w4a8_mxfp4_linear(x, weight, weight_scale, bias)


class NPUSingleLevelMXFP4LinearMethod(_NPULinearMethodBase):
    """NPU W4A4 online quantization: single-level MXFP4.

    True W4(weight) A4(activation): both weights and activations are quantised to
    single-level MXFP4 (``float4_e2m1fn_x2``), unlike the W4A8 path which keeps FP8
    activations. Quantization and matmul ops resolve lazily through
    sgl-kernel-npu; the fp4 dtype comes from
    ``_get_float4_e2m1fn_x2_dtype()``.

    Weight quantization (process_weights_after_loading):
        BF16/FP16 weight → npu_dynamic_mx_quant(dst=float4_e2m1fn_x2)
        → (packed FP4 [out, in//2], UE8M0 block scale) → transpose [in//2, out]

    Inference (apply):
        BF16/FP16 activation → npu_dynamic_mx_quant(dst=float4_e2m1fn_x2)  (A4)
        → npu_quant_matmul(x1_dtype = x2_dtype = float4_e2m1fn_x2,
                           group_sizes=[1, 1, MXFP4_BLOCK_SIZE])

    Triggered by ``--quantization mxfp4`` on NPU. Hardware: Ascend 950 NPU with a recent
    torch_npu exposing ``float4_e2m1fn_x2``.
    """

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes,
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        """Register an unquantized (``params_dtype``) weight placeholder.

        The checkpoint still holds full-precision BF16/FP16 weights: the loader
        fills this buffer, then ``process_weights_after_loading`` quantizes it to
        MXFP4 in place.
        """
        create_unquantized_linear_weight(
            layer,
            input_size_per_partition,
            output_partition_sizes,
            params_dtype,
            **extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Online single-level MXFP4 weight quant. All NPU ops go through
        # sgl-kernel-npu; the fp4 dtype comes from the shared
        # _get_float4_e2m1fn_x2_dtype() helper (the torch_npu int enum).
        fp4_dtype = _get_float4_e2m1fn_x2_dtype()

        weight_fp = layer.weight.data
        if weight_fp.dtype not in (torch.float16, torch.bfloat16):
            weight_fp = weight_fp.to(torch.bfloat16)
        # Move to NPU if needed (cpu offload may have put it on CPU).
        if not weight_fp.is_npu:
            weight_fp = weight_fp.to(f"npu:{torch.npu.current_device()}")

        # BF16 -> packed FP4 (float4_e2m1fn_x2, [out, in//2]) + UE8M0 block scale.
        qw, w_scale = npu_quant_ops.dynamic_mx_quant(
            weight_fp, dst_type=fp4_dtype, round_mode="round"
        )
        # Pre-transpose the weight to [in//2, out] for npu_quant_matmul; use
        # .data= to preserve the non-contiguous transpose view (npu_quant_matmul
        # reads strides directly — .contiguous() would reorder data and break
        # block-scale alignment).
        layer.weight = Parameter(qw, requires_grad=False)
        layer.weight.data = layer.weight.data.transpose(0, 1)

        # weight_scale -> [in//64, out, 2] (3D), matching the offline W4A4 and
        # W4A8 paths. npu_dynamic_mx_quant
        # already returns the scale as [out, in//64, 2] (3D) on current builds;
        # older builds may return [out, in//32] (2D) — reshape those first so the
        # transpose always yields the 3D layout npu_quant_matmul requires.
        if w_scale.dim() == 2:
            n, k = w_scale.shape
            w_scale = w_scale.reshape(n, k // 2, 2)
        layer.weight_scale = Parameter(w_scale.transpose(-3, -2), requires_grad=False)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        e8m0_dtype = _get_float8_e8m0fnu_dtype()
        fp4_dtype = _get_float4_e2m1fn_x2_dtype()

        original_dtype = x.dtype
        if original_dtype not in (torch.float16, torch.bfloat16):
            x = x.to(torch.bfloat16)
            original_dtype = torch.bfloat16

        # Flatten to 2D [tokens, hidden] for npu_dynamic_mx_quant.
        input_shape = x.shape
        x_2d = x.reshape(-1, x.shape[-1])

        # Dynamic single-level MXFP4 activation quantisation (A4 — FP4).
        qx, input_scale = npu_quant_ops.dynamic_mx_quant(
            x_2d, dst_type=fp4_dtype, round_mode="round"
        )

        # Single-level MXFP4 matmul (weight & scale already transposed at load
        # time): x1_dtype = x2_dtype = fp4, group_sizes=[1, 1, block].
        output = npu_matmul_ops.quant_matmul(
            qx,
            layer.weight,
            layer.weight_scale,
            scale_dtype=e8m0_dtype,
            pertoken_scale=input_scale,
            pertoken_scale_dtype=e8m0_dtype,
            bias=bias.to(torch.float32) if bias is not None else None,
            output_dtype=original_dtype,
            x1_dtype=fp4_dtype,
            x2_dtype=fp4_dtype,
            group_sizes=[1, 1, MXFP4_BLOCK_SIZE],
        )

        # Restore original shape (replace last dim with output features).
        output_shape = list(input_shape[:-1]) + [output.shape[-1]]
        return output.reshape(output_shape)


class NPUSingleLevelMXFP4OfflineLinearMethod(NPUSingleLevelMXFP4LinearMethod):
    """NPU offline W4A4 (ModelSlim ``W4A4_MXFP4``): packed FP4 weights.

    Kernel for the offline ``ModelSlimMXFP4Scheme`` (delegated as ``self.kernel``).
    The msmodelslim ``W4A4_MXFP4`` checkpoint stores weights as packed ``uint8``
    [out, in//2] (two FP4 values per byte) plus UE8M0 block scales (``uint8``
    [out, in//32]). The weight is transposed and the scale reshaped to 3D; it then
    shares the online :class:`NPUSingleLevelMXFP4LinearMethod` matmul (``apply``)
    exactly — only the weight source differs (msmodelslim checkpoint vs online RTN).
    """

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = layer.weight.data
        if not weight.is_npu:
            weight = weight.to(f"npu:{torch.npu.current_device()}")
        # The checkpoint is already packed two-FP4-per-byte. Preserve the strided
        # transpose used by the online path.
        layer.weight = Parameter(weight.transpose(0, 1), requires_grad=False)

        weight_scale = layer.weight_scale.data
        if not weight_scale.is_npu:
            weight_scale = weight_scale.to(f"npu:{torch.npu.current_device()}")
        # npu_quant_matmul with float4_e2m1fn_x2 requires x2Scale to be 3D:
        # [out, in/32] -> [out, in/64, 2] -> transpose to [in/64, out, 2].
        n_dim, k_dim = weight_scale.shape
        layer.weight_scale = Parameter(
            weight_scale.reshape(n_dim, k_dim // 2, 2).transpose(0, 1),
            requires_grad=False,
        )


class NPUDualLevelMXFP4LinearMethod(NPUSingleLevelMXFP4LinearMethod):
    """NPU W4A4 online quantization: dual-level MXFP4 (higher accuracy).

    This is the sole online ``--quantization mxfp4`` linear path. Instead of a single
    UE8M0 (power-of-2) block scale, dual-level MX quant produces a finer L0 (FP8 E4M3)
    block scale plus a coarser L1 scale, so per-block dynamic range is captured far
    more accurately — this fixed the online-RTN degradation that made single-level
    decoding loop (never emitting EOS) under greedy sampling. (The single-level
    :class:`NPUSingleLevelMXFP4LinearMethod` is retained only as the offline path's
    base — msmodelslim checkpoints ship single-level UE8M0 scales.)

    Quantization and matmul ops resolve lazily through sgl-kernel-npu. Only
    ``create_weights`` (the BF16/FP16 placeholder) is shared with the single-level
    base; weight post-processing and the matmul are fully dual-level.

    Weight quantization (process_weights_after_loading):
        BF16/FP16 weight → npu_dynamic_dual_level_mx_quant
        → (packed FP4 weight, L0 scale, L1 scale); weight cast to FRACTAL_NZ,
          L0 scale transposed to [in//l0_block, out].

    Inference (apply):
        BF16/FP16 activation → npu_dynamic_dual_level_mx_quant  (A4, dual-level)
        → npu_dual_level_quant_matmul(act, weight, act_l0, w_l0, act_l1, w_l1)

    Reference: Diffusion ``NPUMXFP4DiffusionLinearMethod``. Hardware: Ascend 950 NPU
    only — the ``DualLevelQuantBatchMatmul`` op is unavailable on A2/A3.
    """

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight_fp = layer.weight.data
        if weight_fp.dtype not in (torch.float16, torch.bfloat16):
            weight_fp = weight_fp.to(torch.bfloat16)
        # Move to NPU if needed (cpu offload may have put it on CPU).
        if not weight_fp.is_npu:
            weight_fp = weight_fp.to(f"npu:{torch.npu.current_device()}")

        # Dual-level MXFP4 weight quant: packed FP4 weight + L0 (fine, FP8 E4M3)
        # and L1 (coarse) block scales.
        qw, w_l0_scale, w_l1_scale = npu_quant_ops.dynamic_dual_level_mx_quant(
            weight_fp, smooth_scale=None
        )

        # npu_dual_level_quant_matmul requires the weight (x2) in FRACTAL_NZ.
        # View the packed FP4 as int8 first (npu_format_cast takes int dtypes).
        qw_nz = npu_format_cast(
            qw.view(torch.int8),
            NPUACLFormat.ACL_FORMAT_FRACTAL_NZ,
            customize_dtype=torch.int8,
        )

        # Accept both [out, in//l0_block] and [out, in//l0_block, 1].
        w_l0_scale = _prepare_dual_level_weight_l0_scale(w_l0_scale)

        layer.weight = Parameter(qw_nz, requires_grad=False)
        layer.weight_l0_scale = Parameter(w_l0_scale, requires_grad=False)
        layer.weight_l1_scale = Parameter(w_l1_scale, requires_grad=False)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        original_dtype = x.dtype
        if original_dtype not in (torch.float16, torch.bfloat16):
            x = x.to(torch.bfloat16)
            original_dtype = torch.bfloat16

        # Flatten to 2D [tokens, hidden] for the quant operators.
        input_shape = x.shape
        x_2d = x.reshape(-1, x.shape[-1])

        # Dynamic dual-level MXFP4 activation quant (A4): packed FP4 + L0/L1 scales.
        qx, act_l0_scale, act_l1_scale = npu_quant_ops.dynamic_dual_level_mx_quant(
            x_2d, smooth_scale=None
        )

        # Dual-level matmul. Arg order (act, weight, act_l0, w_l0, act_l1, w_l1);
        # the weight is NOT transposed here (unlike the single-level path).
        output = npu_matmul_ops.dual_level_quant_matmul(
            qx,
            layer.weight,
            act_l0_scale,
            layer.weight_l0_scale,
            act_l1_scale,
            layer.weight_l1_scale,
            bias=bias.to(torch.float32) if bias is not None else None,
            output_dtype=original_dtype,
        )

        # Restore original shape (replace last dim with output features).
        output_shape = list(input_shape[:-1]) + [output.shape[-1]]
        return output.reshape(output_shape)


_NPU_MXFP8_ACT_LINEAR_METHOD_TYPES = (
    NPUMXFP8LinearMethod,
    NPUMXFP4W4A8LinearMethod,
    NPUMXFP4W4A8OfflineLinearMethod,
)

_MODELSLIM_MXFP8_ACT_SCHEMES = frozenset({"W8A8_MXFP8", "W4A8_MXFP"})


def resolve_npu_linear_method(
    linear: Optional[torch.nn.Module],
) -> Optional[LinearMethodBase]:
    """Return the underlying NPU linear kernel method for ``linear``, or ``None``.

    Returns ``None`` when ``linear`` is ``None`` or wrapped by a LoRA adapter
    (``base_layer``), because LoRA wrappers require dense tensor activations
    and must not be bypassed by packed-weight shortcuts. Unwraps scheme-based
    wrappers (such as ``ModelSlimLinearMethod``) to their delegated
    ``scheme.kernel``.
    """
    if linear is None or hasattr(linear, "base_layer"):
        return None
    qm = getattr(linear, "quant_method", None)
    if qm is None:
        return None
    if isinstance(qm, _NPU_MXFP8_ACT_LINEAR_METHOD_TYPES):
        return qm
    scheme = getattr(linear, "scheme", None)
    if scheme is None:
        scheme = getattr(qm, "scheme", None)
    kernel = getattr(scheme, "kernel", None) if scheme is not None else None
    if kernel is not None:
        return kernel
    return qm


def is_npu_mxfp8_act_linear(linear: Optional[torch.nn.Module]) -> bool:
    """Return True if ``linear`` consumes pre-quantized MXFP8 (A8) activations.

    Handles direct online/offline NPU linear methods as well as ModelSlim
    wrappers (``ModelSlimMXFP8Scheme``, ``ModelSlimMXFP4W4A8Scheme``). Returns
    False for LoRA-wrapped modules (``base_layer``) or unaligned ModelSlim TP
    shards (``mxfp8_tp_padding``) that require dense inputs for block padding.
    """
    if not is_npu() or linear is None or getattr(linear, "mxfp8_tp_padding", None):
        return False
    return isinstance(
        resolve_npu_linear_method(linear), _NPU_MXFP8_ACT_LINEAR_METHOD_TYPES
    )


def is_npu_w8a8_mxfp8_linear(linear: Optional[torch.nn.Module]) -> bool:
    """Return True strictly for W8A8 MXFP8 linears supporting ND weight concat/slicing."""
    if not is_npu() or linear is None or getattr(linear, "mxfp8_tp_padding", None):
        return False
    return isinstance(resolve_npu_linear_method(linear), NPUMXFP8LinearMethod)


def is_npu_mxfp8_act_quant_config(
    quant_config: Optional["QuantizationConfig"],
    prefix: Optional[str] = None,
) -> bool:
    """Return True if ``quant_config`` selects an NPU MXFP8-activation linear scheme.

    For online quantization, detects ``Fp8Config(use_mxfp8=True)`` and
    ``Mxfp4W4A8Config``. For offline ModelSlim checkpoints, inspects
    ``quant_description`` metadata (at ``prefix`` when provided).
    """
    if not is_npu() or quant_config is None:
        return False
    if getattr(quant_config, "use_mxfp8", False):
        return True
    from sglang.srt.layers.quantization.npu_mxfp4 import Mxfp4W4A8Config

    if isinstance(quant_config, Mxfp4W4A8Config):
        return True
    from sglang.srt.layers.quantization.modelslim.modelslim import ModelSlimConfig

    if isinstance(quant_config, ModelSlimConfig):
        desc = quant_config.quant_description
        if prefix:
            try:
                quant_prefixes = quant_config._resolve_linear_quant_prefixes(prefix)
            except ValueError:
                return False
            return (
                desc.get(quant_prefixes[0] + ".weight") in _MODELSLIM_MXFP8_ACT_SCHEMES
            )
        return any(val in _MODELSLIM_MXFP8_ACT_SCHEMES for val in desc.values())
    return False


def can_fuse_npu_mxfp8_qkv(
    quant_config: Optional["QuantizationConfig"], prefix: str
) -> bool:
    """Return True when Q, K, V, and qkv_proj share one homogeneous NPU MXFP decision."""
    if not is_npu() or quant_config is None:
        return False

    from sglang.srt.layers.quantization.modelslim.modelslim import ModelSlimConfig
    from sglang.srt.layers.utils.common import add_prefix

    qkv_prefix = add_prefix("qkv_proj", prefix)
    if isinstance(quant_config, ModelSlimConfig):
        try:
            quant_prefixes = quant_config._resolve_linear_quant_prefixes(qkv_prefix)
        except ValueError:
            return False
        desc = quant_config.quant_description
        scheme_name = desc.get(quant_prefixes[0] + ".weight")
        if scheme_name in _MODELSLIM_MXFP8_ACT_SCHEMES:
            return True
        if scheme_name == "FLOAT" and any(
            val in _MODELSLIM_MXFP8_ACT_SCHEMES for val in desc.values()
        ):
            return True
        return False

    from sglang.srt.layers.quantization.npu_mxfp4 import Mxfp4W4A8Config

    is_online_mxfp_cfg = bool(
        getattr(quant_config, "use_mxfp8", False)
        or isinstance(quant_config, Mxfp4W4A8Config)
    )
    if not is_online_mxfp_cfg:
        return False
    ignored = getattr(quant_config, "ignored_layers", None)
    if not ignored:
        return True
    from sglang.srt.layers.quantization.utils import (
        _module_path_match,
        is_layer_skipped,
    )

    packed = getattr(quant_config, "packed_modules_mapping", None) or {}
    # Preserve explicit fused-name exclusions (e.g. ignored_layers=["...qkv_proj"])
    # by retaining QKVParallelLinear, which resolves to UnquantizedLinearMethod.
    if any(_module_path_match(ig, qkv_prefix) for ig in ignored):
        return True
    shard_decisions = {
        is_layer_skipped(add_prefix(name, prefix), ignored, fused_mapping=packed)
        for name in ("q_proj", "k_proj", "v_proj")
    }
    if len(shard_decisions) != 1:
        return False
    try:
        qkv_skipped = is_layer_skipped(qkv_prefix, ignored, fused_mapping=packed)
    except ValueError:
        return False
    return qkv_skipped == next(iter(shard_decisions))
