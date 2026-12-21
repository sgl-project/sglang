# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/model_executor/layers/linear.py

from abc import abstractmethod

import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.distributed.tensor import DTensor
from torch.nn.parameter import Parameter

from sglang.kernels.kernel_api_logging import wrap_method_with_debug_kernel_once
from sglang.kernels.ops.gemm import tlx as tlx_gemm
from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.distributed import (
    divide,
    get_tp_group,
    split_tensor_along_last_dim,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.base_config import (
    QuantizationConfig,
    QuantizeMethodBase,
)
from sglang.multimodal_gen.runtime.layers.utils import (
    get_group_rank,
    get_group_size,
    register_custom_op,
)

# yapf: disable
from sglang.multimodal_gen.runtime.models.parameter import (
    BasevLLMParameter,
    BlockQuantScaleParameter,
    PackedColumnParameter,
    PackedvLLMParameter,
    PerTensorScaleParameter,
    RowvLLMParameter,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.platforms.aiter import USE_AITER_GFX1250
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

# yapf: enable
from sglang.multimodal_gen.runtime.utils.weight_attrs import set_weight_attrs
from sglang.srt.environ import envs as srt_envs
from sglang.srt.layers.amx_utils import _amx_process_weight_after_loading
from sglang.srt.utils import cpu_has_amx_support, use_intel_amx_backend
from sglang.srt.utils.device import is_gfx1250_supported

logger = init_logger(__name__)

IS_AMP_SUPPORTED = current_platform.is_amp_supported()
USE_CPU_AMX = current_platform.is_cpu() and cpu_has_amx_support()
_USE_TLX_GEMM = (
    srt_envs.SGLANG_USE_TLX_GEMM.get()
    and current_platform.is_rocm()
    and is_gfx1250_supported()
)


@register_custom_op(
    op_name="tlx_gfx1250_linear",
    fake_impl=lambda x, weight: x.new_empty(*x.shape[:-1], weight.shape[0]),
)
def _tlx_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return tlx_gemm.linear(x, weight, use_gfx1250=True)


@register_custom_op(
    op_name="tlx_gfx1250_image_qkv",
    fake_impl=lambda x, wq, wk, wv, stream_k=True, split_tail=False: tuple(
        x.new_empty(*x.shape[:-1], weight.shape[0]) for weight in (wq, wk, wv)
    ),
)
def _tlx_image_qkv(
    x: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    stream_k: bool = True,
    split_tail: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return tlx_gemm.grouped_image_qkv(
        x, (wq, wk, wv), stream_k=stream_k, split_tail=split_tail
    )


def try_tlx_image_qkv(x, layers):
    """Bounded image-QKV experiment on plain TP=1 BF16 projections."""
    if (
        not _USE_TLX_GEMM
        or len(layers) != 3
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
        or x.ndim < 2
        or x.shape[-1] != 6144
        or x.numel() != 3600 * 6144
    ):
        return None
    for layer in layers:
        if (
            type(layer) is not ColumnParallelLinear
            or type(layer.quant_method) is not UnquantizedLinearMethod
            or layer.tp_size != 1
            or layer.bias is not None
            or layer.gather_output
            or "forward" in vars(layer)
            or "apply_quant_method" in vars(layer)
            or layer._forward_hooks
            or layer._forward_pre_hooks
            or not tlx_gemm.gfx1250_mm_supported(x, layer.weight)
            or layer.weight.shape != (6144, 6144)
        ):
            return None
    return _tlx_image_qkv(
        x, *(layer.weight for layer in layers), stream_k=False, split_tail=True
    )


@register_custom_op(
    op_name="tlx_gfx1250_ff_input",
    fake_impl=lambda image, text, wi, wt: (
        image.new_empty(*image.shape[:-1], wi.shape[0]),
        text.new_empty(*text.shape[:-1], wt.shape[0]),
    ),
)
def _tlx_ff_input(
    image: torch.Tensor, text: torch.Tensor, wi: torch.Tensor, wt: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return tlx_gemm.grouped_ff_input(image, text, wi, wt)


def can_tlx_ff_input(image, text, image_layer, text_layer):
    """Restrict paired FF inputs to plain, inference-only TP1 BF16 layers."""
    if (
        not _USE_TLX_GEMM
        or torch.is_grad_enabled()
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
    ):
        return False
    for x, layer, rows in ((image, image_layer, 3600), (text, text_layer, 512)):
        if (
            not isinstance(x, torch.Tensor)
            or type(layer) is not MergedColumnParallelLinear
            or type(layer.quant_method) is not UnquantizedLinearMethod
            or layer.tp_size != 1
            or layer.bias is not None
            or layer.gather_output
            or "forward" in vars(layer)
            or "apply_quant_method" in vars(layer)
            or layer._forward_hooks
            or layer._forward_pre_hooks
            or not tlx_gemm.gfx1250_mm_supported(x, layer.weight)
            or x.numel() != rows * 6144
            or layer.weight.shape != (36864, 6144)
        ):
            return False
    return True


def try_tlx_ff_input(image, text, image_layer, text_layer):
    if not can_tlx_ff_input(image, text, image_layer, text_layer):
        return None
    return _tlx_ff_input(image, text, image_layer.weight, text_layer.weight)


@register_custom_op(
    op_name="tlx_gfx1250_grouped_output",
    fake_impl=lambda image, text, wi, wt, block_m=256, stream_k=True, split_tail=False: (
        image.new_empty(*image.shape[:-1], wi.shape[0]),
        text.new_empty(*text.shape[:-1], wt.shape[0]),
    ),
)
def _tlx_grouped_output(
    image: torch.Tensor,
    text: torch.Tensor,
    wi: torch.Tensor,
    wt: torch.Tensor,
    block_m: int = 256,
    stream_k: bool = True,
    split_tail: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    return tlx_gemm.grouped_output(
        image, text, wi, wt, block_m=block_m, stream_k=stream_k, split_tail=split_tail
    )


def try_tlx_grouped_output(image, text, image_layer, text_layer):
    if (
        not _USE_TLX_GEMM
        or torch.is_grad_enabled()
        or torch.nn.modules.module._global_forward_hooks
        or torch.nn.modules.module._global_forward_pre_hooks
    ):
        return None
    for x, layer, rows in ((image, image_layer, 3600), (text, text_layer, 512)):
        if (
            not isinstance(x, torch.Tensor)
            or type(layer) is not RowParallelLinear
            or type(layer.quant_method) is not UnquantizedLinearMethod
            or layer.tp_size != 1
            or layer.bias is not None
            or not layer.input_is_parallel
            or "forward" in vars(layer)
            or "apply_quant_method" in vars(layer)
            or layer._forward_hooks
            or layer._forward_pre_hooks
            or not tlx_gemm.gfx1250_mm_supported(x, layer.weight)
            or x.shape[-1] not in (6144, 18432)
            or x.numel() != rows * x.shape[-1]
            or layer.weight.shape != (6144, x.shape[-1])
        ):
            return None
    if image.shape[-1] != text.shape[-1] or image.device != text.device:
        return None
    return _tlx_grouped_output(image, text, image_layer.weight, text_layer.weight)


_USE_AITER_TGEMM = current_platform.is_rocm() and envs.SGLANG_USE_ROCM_AITER_TGEMM
if _USE_AITER_TGEMM:
    from aiter.tuned_gemm import tgemm
# gfx1250 has no tuned hipBLASLt bf16 kernels. For FLUX.2 shapes FlyDSL's a16w16
# runs 930-960 TFLOPS vs 650-700 for Inductor's templates and ~880 for tgemm, and
# the TDM kernel another 9-15% on top of that once tuned, loaded or idle. Both are
# used where available: the TDM kernel takes whole K tiles only and 16-byte-aligned
# operands, and the a16w16 one serves everything it turns down.
_TDM_BLOCK_K = 128
# The TDM kernel addresses A, B and C with 32-bit signed byte offsets. Shapes past
# that (Wan 2.2's large-M QKV projection is one) must stay on the a16w16 kernel;
# aiter raises rather than reading out of range, so the check has to happen here.
_TDM_MAX_LEADING_OFFSET = (2**32 - 1) // 2
_USE_FLYDSL_TDM_GEMM = False
if USE_AITER_GFX1250:
    from aiter.ops.flydsl.gemm_a16w16_gfx1250 import gemm_a16w16 as _flydsl_gemm

    try:
        from aiter.ops.flydsl.gemm_a16w16_tdm import gemm_a16w16_tdm as _flydsl_tdm_gemm
    except ImportError:
        _flydsl_tdm_gemm = None
    _USE_FLYDSL_TDM_GEMM = _flydsl_tdm_gemm is not None

    def _flydsl_tile_m(m: int, n: int, device: torch.device) -> int:
        num_cus = torch.cuda.get_device_properties(device).multi_processor_count
        # Measured on FLUX.2 shapes; 128-row tiles only when 256x256 underfills the CUs.
        return 256 if -(-m // 256) * -(-n // 256) >= num_cus else 128

    def _flydsl_default_gemm_2d(
        x_2d: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        return _flydsl_gemm(
            x_2d,
            weight,
            bias=bias,
            dtype=x_2d.dtype,
            tile_m=_flydsl_tile_m(x_2d.shape[0], weight.shape[0], x_2d.device),
            tile_n=256,
            tile_k=64,
            m_warp=2,
            n_warp=4,
            num_buffers=4,
            variant="compute_bound",
        )

    # A partial last M tile costs a whole tile: FLUX.2's M=4112 and 3600 both end
    # on 16 rows of a 256-row tile (~6% of the GEMM). Up to this many leftover rows
    # go to a 16-row-tile launch instead. Measured at 16 only.
    _TDM_TAIL_MAX_ROWS = 16
    # The tail re-reads all of B; with few N tiles it is latency bound, so split K.
    _TDM_TAIL_SPLIT_K = 4
    _TDM_TAIL_SPLIT_K_MAX_N_TILES = 64

    def _flydsl_tdm_tail_gemm(
        x_2d: torch.Tensor,
        weight_t: torch.Tensor,
        bias: torch.Tensor | None,
        out: torch.Tensor,
    ) -> None:
        n, k = weight_t.shape[1], weight_t.shape[0]
        split_k = (
            _TDM_TAIL_SPLIT_K
            if -(-n // 256) < _TDM_TAIL_SPLIT_K_MAX_N_TILES
            and k % (_TDM_TAIL_SPLIT_K * _TDM_BLOCK_K) == 0
            else 1
        )
        _flydsl_tdm_gemm(
            x_2d,
            weight_t,
            out=out,
            bias=bias,
            block_m=16,
            block_n=256,
            block_k=_TDM_BLOCK_K,
            m_waves=1,
            n_waves=4 if split_k == 1 else 2,
            group_m=1,
            split_k=split_k,
        )

    def _flydsl_tdm_gemm_2d(
        x_2d: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
    ) -> torch.Tensor:
        m, n = x_2d.shape[0], weight.shape[0]
        block_m = _flydsl_tile_m(m, n, x_2d.device)
        tail = m % block_m
        if not (m > block_m and 0 < tail <= _TDM_TAIL_MAX_ROWS):
            tail = 0
        # B is the logical [K, N] view of weight.
        weight_t = weight.t()
        out = torch.empty((m, n), device=x_2d.device, dtype=x_2d.dtype)
        # 2x2 waves + interleave is the TDM config with the best FLOPs per joule:
        # measured with both halves of a package at the shared 1600 W cap, where
        # 2x4 waves is 4% slower.
        _flydsl_tdm_gemm(
            x_2d[: m - tail],
            weight_t,
            out=out[: m - tail],
            bias=bias,
            block_m=block_m,
            block_n=256,
            block_k=_TDM_BLOCK_K,
            m_waves=2,
            n_waves=2,
            group_m=8,
            interleave=True,
        )
        if tail:
            _flydsl_tdm_tail_gemm(x_2d[m - tail :], weight_t, bias, out[m - tail :])
        return out

    def _tdm_offsets_fit(x_2d: torch.Tensor, weight: torch.Tensor) -> bool:
        """Whether A, B and the widest C stay inside the kernel's 32-bit offsets."""
        n = weight.shape[0]
        return (
            max(
                x_2d.shape[0] * x_2d.stride(0),
                n * weight.stride(0),
                x_2d.shape[0] * n,
            )
            <= _TDM_MAX_LEADING_OFFSET
        )

    def _tdm_gemm_supported(
        x_2d: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
    ) -> bool:
        n, k = weight.shape
        operands = (x_2d, weight) if bias is None else (x_2d, weight, bias)
        return (
            k % _TDM_BLOCK_K == 0
            # 8 elements = 16 bytes: the leading strides and the output row pitch.
            and n % 8 == 0
            and x_2d.stride(0) % 8 == 0
            and weight.stride(0) % 8 == 0
            and _tdm_offsets_fit(x_2d, weight)
            and all(t.data_ptr() % 16 == 0 for t in operands)
        )

    @register_custom_op(
        op_name="flydsl_gfx1250_linear",
        fake_impl=lambda x, weight, bias=None: x.new_empty(
            *x.shape[:-1], weight.shape[0]
        ),
    )
    def _flydsl_linear(
        x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        x_2d = x.reshape(-1, x.shape[-1])
        if _USE_FLYDSL_TDM_GEMM and _tdm_gemm_supported(x_2d, weight, bias):
            out = _flydsl_tdm_gemm_2d(x_2d, weight, bias)
        else:
            out = _flydsl_default_gemm_2d(x_2d, weight, bias)
        return out.view(*x.shape[:-1], weight.shape[0])


# Only M >= 256 was measured; below it torch.compile fuses the small GEMMs into
# neighbours (modulation mm + SiLU). K must give the 4-stage pipeline 3+ tiles.
_FLYDSL_MIN_M = 256
_FLYDSL_MIN_K = 256


def _use_flydsl_linear(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> bool:
    return (
        USE_AITER_GFX1250
        and x.dtype in (torch.bfloat16, torch.float16)
        and weight.dtype == x.dtype
        and (bias is None or bias.dtype == x.dtype)
        and x.numel() // x.shape[-1] >= _FLYDSL_MIN_M
        and x.shape[-1] >= _FLYDSL_MIN_K
        and x.stride(-1) == 1
        and weight.stride(-1) == 1
    )


# aiter gemm_a16w16 kernels index operands with int32 offsets and fault beyond this.
_AITER_TGEMM_MAX_NUMEL = 2**31
WEIGHT_LOADER_V2_SUPPORTED = [
    "CompressedTensorsLinearMethod",
    "AWQMarlinLinearMethod",
    "AWQLinearMethod",
    "GPTQMarlinLinearMethod",
    "Fp8LinearMethod",
    "MarlinLinearMethod",
    "QQQLinearMethod",
    "GPTQMarlin24LinearMethod",
    "TPUInt8LinearMethod",
    "GPTQLinearMethod",
    "ModelOptFp8LinearMethod",
    "ModelOptFp4LinearMethod",
    "ComfyUIFp4LinearMethod",
    "IPEXAWQLinearMethod",
    "IPEXGPTQLinearMethod",
    "HQQMarlinMethod",
    "QuarkLinearMethod",
]


def _uses_weight_loader_v2(quant_method: QuantizeMethodBase) -> bool:
    # Subclasses inherit their base method's parameter types and loader contract.
    return any(
        cls.__name__ in WEIGHT_LOADER_V2_SUPPORTED for cls in type(quant_method).__mro__
    )


def adjust_scalar_to_fused_array(
    param: torch.Tensor, loaded_weight: torch.Tensor, shard_id: str | int
) -> tuple[torch.Tensor, torch.Tensor]:
    """For fused modules (QKV and MLP) we have an array of length
    N that holds 1 scale for each "logical" matrix. So the param
    is an array of length N. The loaded_weight corresponds to
    one of the shards on disk. Here, we slice the param based on
    the shard_id for loading.
    """
    qkv_idxs = {"q": 0, "k": 1, "v": 2}

    if isinstance(shard_id, str):
        shard_id = qkv_idxs[shard_id]
    elif not isinstance(shard_id, int):
        raise ValueError(f"Unknown Shard Id {shard_id}")

    # AutoFP8 scales do not have a shape
    # compressed-tensors scales do have a shape
    if len(loaded_weight.shape) != 0:
        assert loaded_weight.shape[0] == 1
        loaded_weight = loaded_weight[0]

    return param[shard_id], loaded_weight


def _load_tensor_parallel_weight(
    param: Parameter,
    loaded_weight: torch.Tensor,
    tp_rank: int,
    shard_dim: int | None,
    input_sizes: list[int] | None = None,
    tp_size: int = 1,
) -> None:
    is_sharded_weight = getattr(param, "is_sharded_weight", False)
    param_data = param.data
    # Already-sharded checkpoints (e.g. bitsandbytes) must not be sliced twice.
    if shard_dim is not None and not is_sharded_weight:
        if input_sizes is not None and tp_size > 1:
            # checkpoint segments and TP input segments have different layouts;
            # packed weights and block scales store fewer entries per segment
            factor = divide(sum(input_sizes), loaded_weight.shape[shard_dim])
            sizes = [divide(size, factor) for size in input_sizes]
            shards = []
            for segment in loaded_weight.split(sizes, dim=shard_dim):
                size = divide(segment.shape[shard_dim], tp_size)
                shards.append(segment.narrow(shard_dim, tp_rank * size, size))
            loaded_weight = torch.cat(shards, dim=shard_dim)
        else:
            shard_size = param_data.shape[shard_dim]
            loaded_weight = loaded_weight.narrow(
                shard_dim, tp_rank * shard_size, shard_size
            )
    # AutoFP8 scales can be stored as scalars rather than length-one tensors.
    if len(loaded_weight.shape) == 0:
        loaded_weight = loaded_weight.reshape(1)
    assert param_data.shape == loaded_weight.shape
    param_data.copy_(loaded_weight)


class LinearMethodBase(QuantizeMethodBase):
    """Base class for different (maybe quantized) linear methods."""

    def accepts_mxfp8_input(self, layer: torch.nn.Module) -> bool:
        """Whether ``apply`` takes a prequantized ``(e4m3 input, swizzled E8M0
        block scales)`` tuple for this layer."""
        return False

    @abstractmethod
    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        """Create weights for a linear layer.
           The weights will be set as attributes of the layer.

        Args:
            layer: The layer that is using the LinearMethodBase factory.
            input_size_per_partition: Size of the weight input dim on rank X.
            output_partition_sizes: Sizes of the output dim of each logical
                weight on rank X. E.g., output_partition_sizes for QKVLinear
                is a list contains the width of Wq, Wk, Wv on rank X.
            input_size: Size of the input dim of the weight across all ranks.
            output_size: Size of the output dim of the weight across all ranks.
            params_dtype: Datatype of the parameters.
        """
        raise NotImplementedError

    @abstractmethod
    def apply(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        """Apply the weights in layer to the input tensor.
        Expects create_weights to have been called before on the layer."""
        raise NotImplementedError


def apply_unquantized_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply a plain linear projection with the runtime's reference semantics."""
    if x.device.type == "mps":
        if x.dtype == weight.dtype and (bias is None or bias.dtype == x.dtype):
            return F.linear(x, weight, bias)
        return F.linear(
            x.to(torch.float32),
            weight.to(torch.float32),
            None if bias is None else bias.to(torch.float32),
        ).to(x.dtype)

    if _USE_TLX_GEMM and bias is None and tlx_gemm.gfx1250_mm_supported(x, weight):
        return _tlx_linear(x, weight)

    if _use_flydsl_linear(x, weight, bias):
        return _flydsl_linear(x, weight, bias)

    if (
        _USE_AITER_TGEMM
        and x.dtype in (torch.bfloat16, torch.float16)
        and weight.dtype == x.dtype
        and (bias is None or bias.dtype == x.dtype)
        and x.numel() < _AITER_TGEMM_MAX_NUMEL
        and x.numel() // x.shape[-1] * weight.shape[0] < _AITER_TGEMM_MAX_NUMEL
    ):
        return tgemm.mm(x, weight, bias)

    return (
        F.linear(x, weight, bias)
        if IS_AMP_SUPPORTED or bias is None
        else F.linear(x, weight, bias.to(x.dtype))
    )


def pack_rows_into_one_buffer(params: list[torch.Tensor]) -> None:
    """Move the tensors into consecutive rows of one new buffer and leave each a
    view of its rows, so one GEMM can read them all (``rows_of_one_buffer``).
    Only the views hold the buffer: moving or offloading a layer frees it."""
    if any(isinstance(param, DTensor) for param in params):
        # FSDP-sharded: FSDP owns the shard storage and gathers it per forward
        return
    with torch.no_grad():
        packed = torch.cat([param.data for param in params])
    offset = 0
    for param in params:
        rows = param.shape[0]
        param.data = packed[offset : offset + rows]
        offset += rows


def rows_of_one_buffer(parts: list[torch.Tensor]) -> torch.Tensor | None:
    """``torch.cat(parts)`` without a copy while the parts are still consecutive
    rows of one buffer; None once a move, load or offload gave one its own."""
    if any(isinstance(part, DTensor) for part in parts):
        # FSDP-sharded parameters have no plain storage to read
        return None
    first = parts[0]
    storage = first.untyped_storage().data_ptr()
    offset = first.storage_offset()
    for part in parts:
        if (
            not part.is_contiguous()
            or part.untyped_storage().data_ptr() != storage
            or part.storage_offset() != offset
            or part.dtype != first.dtype
            or part.shape[1:] != first.shape[1:]
        ):
            return None
        offset += part.numel()
    rows = sum(part.shape[0] for part in parts)
    return first.as_strided(
        (rows, *first.shape[1:]), first.stride(), first.storage_offset()
    )


def apply_amx_packed_linear(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None = None
) -> torch.Tensor:
    output = torch.ops.sgl_kernel.weight_packed_linear(
        x.reshape(-1, x.shape[-1]).to(weight.dtype),
        weight,
        bias,
        True,  # is_vnni
    )
    return output.view(*x.shape[:-1], -1)


class UnquantizedLinearMethod(LinearMethodBase):
    """Linear method without quantization."""

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        weight = Parameter(
            torch.empty(
                sum(output_partition_sizes),
                input_size_per_partition,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        set_weight_attrs(weight, {"input_dim": 1, "output_dim": 0})
        layer.register_parameter("weight", weight)
        set_weight_attrs(weight, extra_weight_attrs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if USE_CPU_AMX:
            _amx_process_weight_after_loading(layer, ["weight"])

    def apply(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None
    ) -> torch.Tensor:
        if use_intel_amx_backend(layer):
            return apply_amx_packed_linear(x=x, weight=layer.weight, bias=bias)
        return apply_unquantized_linear(x, layer.weight, bias)


class LinearBase(torch.nn.Module):
    """Base linear layer.

    Args:
        input_size: input dimension of the linear layer.
        output_size: output dimension of the linear layer.
        skip_bias_add: If true, skip adding bias but instead return it.
        params_dtype: Data type for the parameters.
        quant_config: Quantization configure.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__()

        # Keep input parameters
        self.input_size = input_size
        self.output_size = output_size
        self.skip_bias_add = skip_bias_add
        if params_dtype is None:
            params_dtype = torch.get_default_dtype()
        self.params_dtype = params_dtype
        self.quant_config = quant_config
        self.prefix = prefix
        if quant_config is None:
            self.quant_method: QuantizeMethodBase | None = UnquantizedLinearMethod()
        else:
            self.quant_method = quant_config.get_quant_method(self, prefix=prefix)

        if self.quant_method is not None:
            wrap_method_with_debug_kernel_once(
                self.quant_method,
                "apply",
                op_name=f"diffusion.quant_method.{self.quant_method.__class__.__name__}.apply",
            )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, Parameter | None]:
        raise NotImplementedError


class ParallelLinear(LinearBase):
    def __init__(
        self,
        input_size: int,
        output_size: int,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        super().__init__(
            input_size, output_size, skip_bias_add, params_dtype, quant_config, prefix
        )

    def parallel_input(self, input: torch.Tensor) -> torch.Tensor:
        return input

    def apply_quant_method(
        self, input_: torch.Tensor, bias: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, Parameter | None]:
        bias = self.bias if not self.skip_bias_add else None
        output_bias = self.bias if self.skip_bias_add else None
        assert self.quant_method is not None
        output = self.quant_method.apply(self, input_, bias)
        return output, output_bias

    def collect_output(self, output_parallel: torch.Tensor) -> torch.Tensor:
        return output_parallel

    def forward(self, input: torch.Tensor) -> tuple[torch.Tensor, Parameter | None]:
        input_parallel = self.parallel_input(input)
        output_parallel, output_bias = self.apply_quant_method(
            input_parallel, self.bias
        )
        output = self.collect_output(output_parallel)

        return output, output_bias


class ReplicatedLinear(ParallelLinear):
    """Replicated linear layer.

    Args:
        input_size: input dimension of the linear layer.
        output_size: output dimension of the linear layer.
        bias: If true, add bias.
        skip_bias_add: If true, skip adding bias but instead return it.
        params_dtype: Data type for the parameters.
        quant_config: Quantization configure.
        prefix: The name of the layer in the state dict, including all parents
                        (e.g. model.layers.0.qkv_proj)
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = True,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config: QuantizationConfig | None = None,
        output_sizes: list[int] | None = None,
        prefix: str = "",
    ):
        super().__init__(
            input_size,
            output_size,
            skip_bias_add,
            params_dtype,
            quant_config,
            prefix=prefix,
        )

        # All the linear layer supports quant method.
        assert self.quant_method is not None
        output_partition_sizes = output_sizes or [self.output_size]
        self.quant_method.create_weights(
            self,
            self.input_size,
            output_partition_sizes,
            self.input_size,
            self.output_size,
            self.params_dtype,
            weight_loader=self.weight_loader,
        )

        if bias:
            self.bias = Parameter(
                torch.empty(
                    self.output_size,
                    dtype=self.params_dtype,
                )
            )
            set_weight_attrs(
                self.bias,
                {
                    "output_dim": 0,
                    "weight_loader": self.weight_loader,
                },
            )
        else:
            self.register_parameter("bias", None)

    def weight_loader(self, param: Parameter, loaded_weight: torch.Tensor) -> None:
        # If the weight on disk does not have a shape, give it one
        # (such scales for AutoFp8).
        if len(loaded_weight.shape) == 0:
            loaded_weight = loaded_weight.reshape(1)

        assert param.size() == loaded_weight.size(), (
            f"Tried to load weights of size {loaded_weight.size()}"
            f"to a parameter of size {param.size()}"
        )
        param.data.copy_(loaded_weight)

    def extra_repr(self) -> str:
        s = f"in_features={self.input_size}"
        s += f", output_features={self.output_size}"
        s += f", bias={self.bias is not None}"
        return s


class MergedReplicatedLinear(ReplicatedLinear):
    """Packed replicated linear layers with shard-aware weight loading.

    This is the non-tensor-parallel counterpart of
    :class:`MergedColumnParallelLinear`. It keeps independently stored logical
    projections in one physical weight so eager inference launches one GEMM.
    """

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        bias: bool = True,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ):
        self.output_sizes = output_sizes
        super().__init__(
            input_size=input_size,
            output_size=sum(output_sizes),
            bias=bias,
            skip_bias_add=skip_bias_add,
            params_dtype=params_dtype,
            quant_config=quant_config,
            output_sizes=output_sizes,
            prefix=prefix,
        )

    def weight_loader(
        self,
        param: Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: int | str | None = None,
    ) -> None:
        if loaded_shard_id is None:
            return super().weight_loader(param, loaded_weight)

        if isinstance(loaded_shard_id, str):
            try:
                loaded_shard_id = {"q": 0, "k": 1, "v": 2}[loaded_shard_id]
            except KeyError as exc:
                raise ValueError(f"Invalid merged shard id: {loaded_shard_id}") from exc
        if not 0 <= loaded_shard_id < len(self.output_sizes):
            raise ValueError(f"Invalid merged shard id: {loaded_shard_id}")
        param_data = param.data
        output_dim = getattr(param, "output_dim", None)
        if output_dim is not None:
            shard_offset = sum(self.output_sizes[:loaded_shard_id])
            shard_size = self.output_sizes[loaded_shard_id]
            param_data = param_data.narrow(output_dim, shard_offset, shard_size)
        elif getattr(param, "is_metadata", False):
            shard_size = loaded_weight.shape[0]
            param_data = param_data.narrow(0, loaded_shard_id * shard_size, shard_size)
        elif getattr(param, "needs_scalar_to_array", False):
            param_data, loaded_weight = adjust_scalar_to_fused_array(
                param_data, loaded_weight, loaded_shard_id
            )
        if tuple(param_data.shape) != tuple(loaded_weight.shape):
            raise ValueError(
                f"Tried to load merged shard of size {loaded_weight.size()} "
                f"to a parameter slice of size {param_data.size()}"
            )
        param_data.copy_(loaded_weight)


class ColumnParallelLinear(ParallelLinear):
    """Linear layer with column parallelism.

    The linear layer is defined as Y = XA + b. A is parallelized along
    its second dimension as A = [A_1, ..., A_p].

    Args:
        input_size: first dimension of matrix A.
        output_size: second dimension of matrix A.
        bias: If true, add bias.
        gather_output: If true, call all-gather on output and make Y available
                       to all GPUs, otherwise, every GPU will have its output
                       which is Y_i = XA_i
        skip_bias_add: This was added to enable performance optimizations where
                       bias can be fused with other element-wise operations. we
                       skip adding bias but instead return it.
        params_dtype: Data type for the parameters.
        quant_config: Quantization configure.
        output_sizes: list of output sizes packed into one output, like for QKV
                       the list would be size 3.
        prefix: The name of the layer in the state dict, including all parents
                        (e.g. model.layers.0.qkv_proj)
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = True,
        gather_output: bool = False,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config: QuantizationConfig | None = None,
        output_sizes: list[int] | None = None,
        prefix: str = "",
        tp_group: dist.ProcessGroup = None,
    ):
        # Divide the weight matrix along the last dimension.
        self.tp_group = tp_group or get_tp_group()
        self.tp_size = get_group_size(self.tp_group)
        self.tp_rank = get_group_rank(self.tp_group)
        self.input_size_per_partition = input_size
        self.output_size_per_partition = divide(output_size, self.tp_size)
        self.output_partition_sizes = [self.output_size_per_partition]
        # If QKV or MergedColumn, use output size of each partition.
        if hasattr(self, "output_sizes"):
            self.output_partition_sizes = [
                divide(output_size, self.tp_size) for output_size in self.output_sizes
            ]

        super().__init__(
            input_size, output_size, skip_bias_add, params_dtype, quant_config, prefix
        )

        self.gather_output = gather_output

        assert self.quant_method is not None
        self.quant_method.create_weights(
            layer=self,
            input_size_per_partition=self.input_size_per_partition,
            output_partition_sizes=self.output_partition_sizes,
            input_size=self.input_size,
            output_size=self.output_size,
            params_dtype=self.params_dtype,
            weight_loader=(
                self.weight_loader_v2
                if _uses_weight_loader_v2(self.quant_method)
                else self.weight_loader
            ),
        )
        if bias:
            self.bias = Parameter(
                torch.empty(
                    self.output_size_per_partition,
                    dtype=params_dtype,
                )
            )
            set_weight_attrs(
                self.bias,
                {
                    "output_dim": 0,
                    "weight_loader": self.weight_loader,
                },
            )
        else:
            self.register_parameter("bias", None)

    def weight_loader(self, param: Parameter, loaded_weight: torch.Tensor) -> None:
        _load_tensor_parallel_weight(
            param, loaded_weight, self.tp_rank, getattr(param, "output_dim", None)
        )

    def weight_loader_v2(self, param: Parameter, loaded_weight: torch.Tensor) -> None:
        # Special case for loading scales off disk, which often do not
        # have a shape (such as in the case of AutoFP8).
        if len(loaded_weight.shape) == 0:
            assert loaded_weight.numel() == 1
            loaded_weight = loaded_weight.reshape(1)
        param.load_column_parallel_weight(loaded_weight=loaded_weight)

    def collect_output(self, output_parallel: torch.Tensor) -> torch.Tensor:
        if self.gather_output:
            # All-gather across the partitions.
            output = tensor_model_parallel_all_gather(
                output_parallel, tp_group=self.tp_group
            )
        else:
            output = output_parallel
        return output

    def extra_repr(self) -> str:
        s = f"in_features={self.input_size}"
        s += f", output_features={self.output_size_per_partition}"
        s += f", bias={self.bias is not None}"
        s += f", tp_size={self.tp_size}"
        s += f", gather_output={self.gather_output}"
        return s


class MergedColumnParallelLinear(ColumnParallelLinear):
    """Packed linear layers with column parallelism.

    Similar to ColumnParallelLinear, but the weight matrix is concatenated
    along the output dimension. When the weight matrix is loaded, the
    different partitions are sharded separately.

    Args:
        input_size: input dimension of the linear layer.
        output_sizes: list of output dimensions of the linear layer.
        bias: If true, add bias.
        gather_output: If true, call all-gather on output and make the output
                       available to all GPUs, otherwise, every GPU will have
                       its own output.
        skip_bias_add: This was added to enable performance optimizations where
                       bias can be fused with other element-wise operations. we
                       skip adding bias but instead return it.
        params_dtype: Data type for the parameters.
        quant_config: Quantization configure.
        prefix: The name of the layer in the state dict, including all parents
                        (e.g. model.layers.0.qkv_proj)
    """

    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        bias: bool = True,
        gather_output: bool = False,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        tp_group: dist.ProcessGroup = None,
    ):
        tp_group = tp_group or get_tp_group()
        # Set output_sizes BEFORE super().__init__() so ColumnParallelLinear derives
        # per-shard output_partition_sizes.
        self.output_sizes = output_sizes
        super().__init__(
            input_size=input_size,
            output_size=sum(output_sizes),
            bias=bias,
            gather_output=gather_output,
            skip_bias_add=skip_bias_add,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=prefix,
            tp_group=tp_group,
        )
        assert all(output_size % self.tp_size == 0 for output_size in output_sizes)

    def weight_loader(
        self,
        param: Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: int | None = None,
    ) -> None:
        param_data = param.data
        output_dim = getattr(param, "output_dim", None)
        # Special case for AQLM codebooks.
        is_metadata = getattr(param, "is_metadata", False)
        # Special case for per-tensor scale to load scalar into fused array.
        needs_scalar_to_array = getattr(param, "needs_scalar_to_array", False)

        if loaded_shard_id is None:
            # Loaded weight is already fused on disk (mlp).
            # (e.g., Phi-3's gate_up_proj).
            if output_dim is None:
                if needs_scalar_to_array:
                    param_data, loaded_weight = adjust_scalar_to_fused_array(
                        param_data, loaded_weight, 0
                    )

                assert param_data.shape == loaded_weight.shape
                param_data.copy_(loaded_weight)
                return
            current_shard_offset = 0
            shard_offsets: list[tuple[int, int, int]] = []
            for i, output_size in enumerate(self.output_sizes):
                shard_offsets.append((i, current_shard_offset, output_size))
                current_shard_offset += output_size
            for shard_id, shard_offset, shard_size in shard_offsets:
                loaded_weight_shard = loaded_weight.narrow(
                    output_dim, shard_offset, shard_size
                )
                self.weight_loader(param, loaded_weight_shard, shard_id)
            return

        assert loaded_shard_id < len(self.output_sizes)
        tp_rank = self.tp_rank
        tp_size = self.tp_size
        if output_dim is not None:
            shard_offset = sum(self.output_sizes[:loaded_shard_id]) // tp_size
            shard_size = self.output_sizes[loaded_shard_id] // tp_size

            is_sharded_weight = getattr(param, "is_sharded_weight", False)
            # bitsandbytes loads the weights of the specific portion
            # no need to narrow

            param_data = param_data.narrow(output_dim, shard_offset, shard_size)
            start_idx = tp_rank * shard_size
            if not is_sharded_weight:
                loaded_weight = loaded_weight.narrow(output_dim, start_idx, shard_size)
        # Special case for AQLM codebooks.
        elif is_metadata:
            # metadata indicates fixed size concatenated along dim 0
            shard_size = loaded_weight.shape[0]
            shard_offset = loaded_shard_id * shard_size
            param_data = param_data.narrow(0, shard_offset, shard_size)

        # Special case for per-tensor scales in fused case.
        elif needs_scalar_to_array:
            param_data, loaded_weight = adjust_scalar_to_fused_array(
                param_data, loaded_weight, loaded_shard_id
            )

        else:
            ignore_warning = getattr(param, "ignore_warning", False)
            if not ignore_warning:
                logger.warning(
                    "Loading a weight without `output_dim` attribute in "
                    "MergedColumnParallelLinear, assume the weight is "
                    "the same for all partitions."
                )

        assert param_data.shape == loaded_weight.shape
        param_data.copy_(loaded_weight)

    def _load_fused_module_from_checkpoint(
        self, param: BasevLLMParameter, loaded_weight: torch.Tensor
    ) -> None:
        """
        Handle special case for models where MLP layers are already
        fused on disk. In this case, we have no shard id. This function
        determmines the shard id by splitting these layers and then calls
        the weight loader using the shard id.

        An example of a model with these fused layers:
        https://huggingface.co/microsoft/Phi-3-mini-4k-instruct
        """

        current_shard_offset = 0
        shard_offsets: list[tuple[int, int, int]] = []
        for i, output_size in enumerate(self.output_sizes):
            shard_offsets.append((i, current_shard_offset, output_size))
            current_shard_offset += output_size

        for shard_id, shard_offset, shard_size in shard_offsets:
            # Special case for Quantization.
            # If quantized, we need to adjust the offset and size to account
            # for the packing.
            if (
                isinstance(param, PackedColumnParameter | PackedvLLMParameter)
                and param.packed_dim == param.output_dim
            ):
                shard_size, shard_offset = param.adjust_shard_indexes_for_packing(
                    shard_size=shard_size, shard_offset=shard_offset
                )

            loaded_weight_shard = loaded_weight.narrow(
                param.output_dim, shard_offset, shard_size
            )
            self.weight_loader_v2(param, loaded_weight_shard, shard_id)

    def weight_loader_v2(
        self,
        param: BasevLLMParameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: int | None = None,
    ) -> None:
        if isinstance(param, BlockQuantScaleParameter):
            self._weight_loader_v2_block_quant_scale(
                param, loaded_weight, loaded_shard_id
            )
            return

        if loaded_shard_id is None:
            if isinstance(param, PerTensorScaleParameter):
                if loaded_weight.numel() == 1 and param.data.numel() > 1:
                    param.data.fill_(loaded_weight.reshape(-1)[0])
                    return
                if loaded_weight.shape == param.data.shape:
                    param.data.copy_(loaded_weight)
                    return
                param.load_merged_column_weight(loaded_weight=loaded_weight, shard_id=0)
                return
            elif type(param) in (RowvLLMParameter, BasevLLMParameter):
                param.load_merged_column_weight(loaded_weight=loaded_weight)
                return
            # TODO: @dsikka - move to parameter.py
            self._load_fused_module_from_checkpoint(param, loaded_weight)
            return

        assert loaded_shard_id < len(self.output_sizes)

        tp_size = self.tp_size

        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // tp_size
        shard_size = self.output_sizes[loaded_shard_id] // tp_size

        param.load_merged_column_weight(
            loaded_weight=loaded_weight,
            shard_id=loaded_shard_id,
            shard_offset=shard_offset,
            shard_size=shard_size,
        )

    def _weight_loader_v2_block_quant_scale(
        self,
        param: BlockQuantScaleParameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: int | None = None,
    ) -> None:
        assert self.quant_method is not None
        weight_block_size = getattr(
            self.quant_method.quant_config, "weight_block_size", None
        )
        if weight_block_size is None:
            raise ValueError(
                "MergedColumnParallelLinear block-scale loading requires "
                "quant_config.weight_block_size."
            )
        block_n, _ = weight_block_size
        output_dim = param.output_dim

        if loaded_shard_id is None:
            if param.data.shape == loaded_weight.shape:
                param.data.copy_(loaded_weight)
                return

            block_offset = 0
            for shard_id, output_size in enumerate(self.output_sizes):
                block_size = divide(output_size, block_n)
                loaded_weight_shard = loaded_weight.narrow(
                    output_dim, block_offset, block_size
                )
                self._weight_loader_v2_block_quant_scale(
                    param, loaded_weight_shard, shard_id
                )
                block_offset += block_size
            return

        assert loaded_shard_id < len(self.output_sizes)
        shard_offset = divide(sum(self.output_sizes[:loaded_shard_id]), self.tp_size)
        shard_size = divide(self.output_sizes[loaded_shard_id], self.tp_size)
        block_shard_offset = divide(shard_offset, block_n)
        block_shard_size = divide(shard_size, block_n)

        param_data = param.data.narrow(output_dim, block_shard_offset, block_shard_size)
        start_idx = self.tp_rank * block_shard_size
        loaded_weight = loaded_weight.narrow(output_dim, start_idx, block_shard_size)
        assert param_data.shape == loaded_weight.shape
        param_data.copy_(loaded_weight)


class QKVParallelLinear(ColumnParallelLinear):
    """Linear layers for the attention's QKV transformation.

    Linear layers for the linear transformation of the query, key, and value
    vectors in the attention layer. The weight matrix is concatenated along
    the output dimension. The layer is parallelized along the head dimension.
    When the number of key/value heads is smaller than the number of query
    heads (e.g., multi-query/grouped-query attention), the key/value head may
    be replicated while the query heads are partitioned.

    Args:
        hidden_size: input hidden state size of the transformer.
        head_size: size of each attention head.
        total_num_heads: total number of attention query heads.
        total_num_kv_heads: total number of attention key/value heads. If
                            None, assume total_num_kv_heads = total_num_heads.
        bias: If true, add bias.
        skip_bias_add: This was added to enable performance optimizations where
                       bias can be fused with other element-wise operations. we
                       skip adding bias but instead return it.
        params_dtype: Data type for the parameters.
        quant_config: Quantization configure.
        prefix: The name of the layer in the state dict, including all parents
                        (e.g. model.layers.0.qkv_proj)
    """

    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int | None = None,
        bias: bool = True,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        tp_group: dist.ProcessGroup = None,
    ):
        self.hidden_size = hidden_size
        self.head_size = head_size
        self.total_num_heads = total_num_heads
        if total_num_kv_heads is None:
            total_num_kv_heads = total_num_heads
        self.total_num_kv_heads = total_num_kv_heads
        # Divide the weight matrix along the last dimension.
        tp_group = tp_group or get_tp_group()
        tp_size = get_group_size(tp_group)
        self.num_heads = divide(self.total_num_heads, tp_size)
        if tp_size >= self.total_num_kv_heads:
            self.num_kv_heads = 1
            self.num_kv_head_replicas = divide(tp_size, self.total_num_kv_heads)
        else:
            self.num_kv_heads = divide(self.total_num_kv_heads, tp_size)
            self.num_kv_head_replicas = 1
        input_size = self.hidden_size
        output_size = (
            (self.num_heads + 2 * self.num_kv_heads) * tp_size * self.head_size
        )
        self.output_sizes = [
            self.num_heads * self.head_size * tp_size,  # q_proj
            self.num_kv_heads * self.head_size * tp_size,  # k_proj
            self.num_kv_heads * self.head_size * tp_size,  # v_proj
        ]

        super().__init__(
            input_size=input_size,
            output_size=output_size,
            bias=bias,
            gather_output=False,
            skip_bias_add=skip_bias_add,
            params_dtype=params_dtype,
            quant_config=quant_config,
            prefix=prefix,
            tp_group=tp_group,
        )

    def _get_shard_offset_mapping(self, loaded_shard_id: str) -> int | None:
        shard_offset_mapping = {
            "q": 0,
            "k": self.num_heads * self.head_size,
            "v": (self.num_heads + self.num_kv_heads) * self.head_size,
            "total": (self.num_heads + 2 * self.num_kv_heads) * self.head_size,
        }
        return shard_offset_mapping.get(loaded_shard_id)

    def _get_shard_size_mapping(self, loaded_shard_id: str) -> int | None:
        shard_size_mapping = {
            "q": self.num_heads * self.head_size,
            "k": self.num_kv_heads * self.head_size,
            "v": self.num_kv_heads * self.head_size,
        }
        return shard_size_mapping.get(loaded_shard_id)

    def _load_fused_module_from_checkpoint(
        self, param: BasevLLMParameter, loaded_weight: torch.Tensor
    ):
        """
        Handle special case for models where QKV layers are already
        fused on disk. In this case, we have no shard id. This function
        determmines the shard id by splitting these layers and then calls
        the weight loader using the shard id.

        An example of a model with these fused layers:
        https://huggingface.co/microsoft/Phi-3-mini-4k-instruct
        """
        shard_offsets = [
            # (shard_id, shard_offset, shard_size)
            ("q", 0, self.total_num_heads * self.head_size),
            (
                "k",
                self.total_num_heads * self.head_size,
                self.total_num_kv_heads * self.head_size,
            ),
            (
                "v",
                (self.total_num_heads + self.total_num_kv_heads) * self.head_size,
                self.total_num_kv_heads * self.head_size,
            ),
        ]

        for shard_id, shard_offset, shard_size in shard_offsets:
            # Special case for Quantization.
            # If quantized, we need to adjust the offset and size to account
            # for the packing.
            if (
                isinstance(param, PackedColumnParameter | PackedvLLMParameter)
                and param.packed_dim == param.output_dim
            ):
                shard_size, shard_offset = param.adjust_shard_indexes_for_packing(
                    shard_size=shard_size, shard_offset=shard_offset
                )

            loaded_weight_shard = loaded_weight.narrow(
                param.output_dim, shard_offset, shard_size
            )
            self.weight_loader_v2(param, loaded_weight_shard, shard_id)

    def weight_loader_v2(
        self,
        param: BasevLLMParameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: str | None = None,
    ):
        if loaded_shard_id is None:  # special case for certain models
            if isinstance(param, PerTensorScaleParameter):
                if loaded_weight.numel() == 1 and param.data.numel() > 1:
                    param.data.fill_(loaded_weight.reshape(-1)[0])
                    return
                if loaded_weight.shape == param.data.shape:
                    param.data.copy_(loaded_weight)
                    return
                param.load_qkv_weight(loaded_weight=loaded_weight, shard_id=0)
                return
            elif type(param) in (RowvLLMParameter, BasevLLMParameter):
                param.load_qkv_weight(loaded_weight=loaded_weight)
                return
            # TODO: @dsikka - move to parameter.py
            self._load_fused_module_from_checkpoint(param, loaded_weight)
            return

        assert loaded_shard_id in ["q", "k", "v"]

        shard_offset = self._get_shard_offset_mapping(loaded_shard_id)
        shard_size = self._get_shard_size_mapping(loaded_shard_id)

        param.load_qkv_weight(
            loaded_weight=loaded_weight,
            num_heads=self.num_kv_head_replicas,
            shard_id=loaded_shard_id,
            shard_offset=shard_offset,
            shard_size=shard_size,
        )

    def weight_loader(
        self,
        param: Parameter,
        loaded_weight: torch.Tensor,
        loaded_shard_id: str | None = None,
    ):
        param_data = param.data
        output_dim = getattr(param, "output_dim", None)
        # Special case for AQLM codebooks.
        is_metadata = getattr(param, "is_metadata", False)

        # Special case for per-tensor scales in fused case.
        needs_scalar_to_array = getattr(param, "needs_scalar_to_array", False)

        if loaded_shard_id is None:
            # Loaded weight is already fused on disk (qkv).
            # (e.g., Phi-3's qkv_proj).
            if output_dim is None:
                if needs_scalar_to_array:
                    param_data, loaded_weight = adjust_scalar_to_fused_array(
                        param_data, loaded_weight, 0
                    )

                assert param_data.shape == loaded_weight.shape
                param_data.copy_(loaded_weight)
                return
            shard_offsets = [
                # (shard_id, shard_offset, shard_size)
                ("q", 0, self.total_num_heads * self.head_size),
                (
                    "k",
                    self.total_num_heads * self.head_size,
                    self.total_num_kv_heads * self.head_size,
                ),
                (
                    "v",
                    (self.total_num_heads + self.total_num_kv_heads) * self.head_size,
                    self.total_num_kv_heads * self.head_size,
                ),
            ]

            for shard_id, shard_offset, shard_size in shard_offsets:
                loaded_weight_shard = loaded_weight.narrow(
                    output_dim, shard_offset, shard_size
                )
                self.weight_loader(param, loaded_weight_shard, shard_id)
            return

        tp_rank = self.tp_rank
        assert loaded_shard_id in ["q", "k", "v"]

        # If output dim is defined, use the default loading process.
        if output_dim is not None:
            if loaded_shard_id == "q":
                shard_offset = 0
                shard_size = self.num_heads * self.head_size
            elif loaded_shard_id == "k":
                shard_offset = self.num_heads * self.head_size
                shard_size = self.num_kv_heads * self.head_size
            elif loaded_shard_id == "v":
                shard_offset = (self.num_heads + self.num_kv_heads) * self.head_size
                shard_size = self.num_kv_heads * self.head_size

            is_sharded_weight = getattr(param, "is_sharded_weight", False)
            # bitsandbytes loads the weights of the specific portion
            # no need to narrow

            shard_idx = 0
            param_data = param_data.narrow(output_dim, shard_offset, shard_size)
            if loaded_shard_id == "q":
                shard_idx = tp_rank
            else:
                shard_idx = tp_rank // self.num_kv_head_replicas
            start_idx = shard_idx * shard_size

            if not is_sharded_weight:
                loaded_weight = loaded_weight.narrow(output_dim, start_idx, shard_size)

        # Special case for for AQLM codebooks.
        elif is_metadata:
            # metadata indicates fixed size concatenated along dim 0
            shard_size = loaded_weight.shape[0]
            shard_index = ["q", "k", "v"].index(loaded_shard_id)
            param_data = param_data.narrow(0, shard_index * shard_size, shard_size)
        # Special case for per-tensor scales in fused case.
        elif needs_scalar_to_array:
            param_data, loaded_weight = adjust_scalar_to_fused_array(
                param_data, loaded_weight, loaded_shard_id
            )
        else:
            ignore_warning = getattr(param, "ignore_warning", False)
            if not ignore_warning:
                logger.warning(
                    "Loading a weight without `output_dim` attribute in "
                    "QKVParallelLinear, assume the weight is the same "
                    "for all partitions."
                )

        assert param_data.shape == loaded_weight.shape
        param_data.copy_(loaded_weight)


class RowParallelLinear(ParallelLinear):
    """Linear layer with row parallelism.

    The linear layer is defined as Y = XA + b. A is parallelized along
    its first dimension and X along its second dimension as:
               -   -
              | A_1 |
              | .   |
          A = | .   |        X = [X_1, ..., X_p]
              | .   |
              | A_p |
               -   -
    Arguments:
        input_size: first dimension of matrix A.
        output_size: second dimension of matrix A.
        bias: If true, add bias. Note that bias is not parallelized.
        input_is_parallel: If true, we assume that the input is already
                           split across the GPUs and we do not split
                           again.
        skip_bias_add: This was added to enable performance optimization where
                       bias can be fused with other element-wise operations.
                       We skip adding bias but instead return it.
        params_dtype: Data type for the parameters.
        quant_config: Quantization configure.
        input_sizes: Logical input segments sharded independently before
                     concatenation. Requires input_is_parallel=True.
    """

    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = True,
        input_is_parallel: bool = True,
        skip_bias_add: bool = False,
        params_dtype: torch.dtype | None = None,
        reduce_results: bool = True,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
        tp_group: dist.ProcessGroup = None,
        input_sizes: list[int] | None = None,
    ):
        # Divide the weight matrix along the first dimension.
        self.tp_group = tp_group or get_tp_group()
        self.tp_rank = get_group_rank(self.tp_group)
        self.tp_size = get_group_size(self.tp_group)
        self.input_sizes = input_sizes
        if input_sizes is not None:
            if not input_is_parallel or sum(input_sizes) != input_size:
                raise ValueError(
                    "input_sizes must sum to input_size and use parallel inputs"
                )
            for size in input_sizes:
                divide(size, self.tp_size)
        self.input_size_per_partition = divide(input_size, self.tp_size)
        self.output_size_per_partition = output_size
        self.output_partition_sizes = [output_size]

        super().__init__(
            input_size, output_size, skip_bias_add, params_dtype, quant_config, prefix
        )

        self.input_is_parallel = input_is_parallel
        self.reduce_results = reduce_results

        assert self.quant_method is not None
        self.quant_method.create_weights(
            layer=self,
            input_size_per_partition=self.input_size_per_partition,
            output_partition_sizes=self.output_partition_sizes,
            input_size=self.input_size,
            output_size=self.output_size,
            params_dtype=self.params_dtype,
            weight_loader=(
                self.weight_loader_v2
                if _uses_weight_loader_v2(self.quant_method)
                else self.weight_loader
            ),
        )
        if not reduce_results and (bias and not skip_bias_add):
            raise ValueError(
                "When not reduce the results, adding bias to the "
                "results can lead to incorrect results"
            )

        if bias:
            self.bias = Parameter(torch.empty(self.output_size, dtype=params_dtype))
            set_weight_attrs(
                self.bias,
                {
                    "output_dim": 0,
                    "weight_loader": self.weight_loader,
                },
            )
        else:
            self.register_parameter("bias", None)

    def weight_loader(self, param: Parameter, loaded_weight: torch.Tensor):
        _load_tensor_parallel_weight(
            param,
            loaded_weight,
            self.tp_rank,
            getattr(param, "input_dim", None),
            self.input_sizes,
            self.tp_size,
        )

    def weight_loader_v2(self, param: BasevLLMParameter, loaded_weight: torch.Tensor):
        if self.input_sizes is not None and isinstance(param, RowvLLMParameter):
            _load_tensor_parallel_weight(
                param,
                loaded_weight,
                self.tp_rank,
                param.input_dim,
                self.input_sizes,
                self.tp_size,
            )
            return
        # Special case for loading scales off disk, which often do not
        # have a shape (such as in the case of AutoFP8).
        if len(loaded_weight.shape) == 0:
            assert loaded_weight.numel() == 1
            loaded_weight = loaded_weight.reshape(1)

        param.load_row_parallel_weight(loaded_weight=loaded_weight)

    def parallel_input(self, input: torch.Tensor) -> torch.Tensor:
        if self.input_is_parallel:
            input_parallel = input
        else:
            tp_rank = self.tp_rank
            splitted_input = split_tensor_along_last_dim(
                input, num_partitions=self.tp_size
            )
            input_parallel = splitted_input[tp_rank].contiguous()
        return input_parallel

    def apply_quant_method(
        self, input: torch.Tensor, bias: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, Parameter | None]:
        # Only fuse bias add into GEMM for rank 0 (this ensures that
        # bias will not get added more than once in TP>1 case)
        bias = self.bias if (not self.skip_bias_add and self.tp_rank == 0) else None
        output_bias = self.bias if self.skip_bias_add else None

        assert self.quant_method is not None
        output_parallel = self.quant_method.apply(self, input, bias=bias)
        return output_parallel, output_bias

    def collect_output(self, output_parallel: torch.Tensor) -> torch.Tensor:
        if self.reduce_results and self.tp_size > 1:
            output = tensor_model_parallel_all_reduce(
                output_parallel, tp_group=self.tp_group
            )
        else:
            output = output_parallel
        return output

    def supports_partial_into(self, input_: torch.Tensor) -> bool:
        """Whether ``partial_into`` runs the GEMM ``forward`` runs on this input."""
        bias = None if (self.tp_rank > 0 or self.skip_bias_add) else self.bias
        return (
            type(self.quant_method) is UnquantizedLinearMethod
            and current_platform.is_cuda()
            # an out= GEMM is not differentiable
            and not torch.is_grad_enabled()
            and self.input_is_parallel
            and input_.dim() >= 2
            and input_.dtype == self.weight.dtype
            and (
                bias is None or (bias.dtype == input_.dtype and input_.is_contiguous())
            )
        )

    def partial_into(self, input_: torch.Tensor, out: torch.Tensor) -> None:
        """This rank's partial sum of ``forward``, before the all-reduce, written
        into the 2D ``out``: the mm / addmm that ``F.linear`` lowers to."""
        bias = None if (self.tp_rank > 0 or self.skip_bias_add) else self.bias
        rows = input_.reshape(-1, input_.shape[-1])
        if bias is None:
            torch.mm(rows, self.weight.t(), out=out)
        else:
            torch.addmm(bias, rows, self.weight.t(), out=out)

    def extra_repr(self) -> str:
        s = f"input_features={self.input_size_per_partition}"
        s += f", output_features={self.output_size}"
        s += f", bias={self.bias is not None}"
        s += f", tp_size={self.tp_size}"
        s += f", reduce_results={self.reduce_results}"
        return s
