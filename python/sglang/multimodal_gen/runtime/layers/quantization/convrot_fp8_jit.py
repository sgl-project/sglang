# SPDX-License-Identifier: Apache-2.0
"""convrot_fp8's JIT backend: FP8 e4m3 W8A8 linear on the fused ConvRot ops.

One op takes a BF16 activation and performs the group-wise Hadamard rotation,
dynamic per-row e4m3 quantization (fp32 scale ``amax / 448``), the FP8 GEMM
and the per-row x per-column dequantization with bias add. Weights receive the
same rotation and per-output-channel quantization once, after loading a stock
BF16 checkpoint; there is no serialized checkpoint format.

The ops live in ``sglang.kernels.ops.gemm.convrot_fp8`` and are compiled for
the local GPU on first use. A missing toolchain or a failed build of either
module makes the method unavailable; there is no second backend to fall to.

After the method, one block per fused form: a predicate and the apply function
it guards, which stands in for a layer and the glue around it (shared input,
activation, norm, residual add, Z-Image q / k norm and RoPE). Each is bitwise
identical to the chain it replaces and names it in its docstring. The
shared-input, GELU-input and split-output forms exist on every compile target;
the others are built for CC 10.3 targets only, and their predicates decline
elsewhere. Model files reach the forms through ``quantization.convrot``.
"""

from __future__ import annotations

import functools
from collections.abc import Sequence

import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter

from sglang.kernels.jit.utils import parallel_compile
from sglang.kernels.jit.utils.arch import resolve_compile_arch
from sglang.kernels.ops.gemm.convrot_fp8 import (
    LAYERNORM_SCALE_GROUP_SIZE,
    LAYERNORM_SCALE_ROW_WIDTH,
    PROLOGUE_RMSNORM_ONE_PLUS_SCALE,
    PROLOGUE_RMSNORM_SCALE,
    PROLOGUE_SILU_MUL,
    PROLOGUE_SILU_MUL_FAST,
    RMSNORM_SCALE_GROUP_SIZE,
    RMSNORM_SCALE_ROW_WIDTH,
    ZIMAGE_QK_FOLD_HEAD_DIM,
    convrot_fp8_fused_linear,
    convrot_fp8_fused_linear_gated,
    convrot_fp8_fused_linear_gated_residual,
    convrot_fp8_fused_linear_residual,
    convrot_fp8_gated_prologue_supported,
    convrot_fp8_gemm_folds_residual,
    convrot_fp8_layernorm_scale_prologue_supported,
    convrot_fp8_linear_prequant,
    convrot_fp8_local_capability,
    convrot_fp8_rmsnorm_scale_prologue_supported,
    convrot_fp8_rotate_quantize_activation,
    convrot_fp8_rotate_quantize_gated,
    convrot_fp8_rotate_quantize_layernorm_scale,
    convrot_fp8_rotate_quantize_rmsnorm_scale,
    convrot_fp8_supported_capabilities,
    convrot_fp8_zimage_qk_fold_supported,
    convrot_fp8_zimage_qk_folds,
    convrot_fp8_zimage_qk_norm_rope_prequant,
    convrot_fp8_zimage_qkv_folds,
    convrot_fp8_zimage_qkv_norm_rope_prequant,
    load_convrot_fp8_gemm_module,
    load_convrot_fp8_gemm_zimage_qk_module,
    load_convrot_fp8_module,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    LinearBase,
    LinearMethodBase,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.layers.quantization.configs.convrot_fp8_config import (
    OUTPUT_WIDTH_MULTIPLE,
    ConvRotFp8Config,
)
from sglang.multimodal_gen.runtime.layers.quantization.convrot_int8_jit import (
    forward_is_plain_apply,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.environ import envs

logger = init_logger(__name__)

__all__ = [
    "ConvRotFp8JitLinearMethod",
    "OnePlusScale",
    "REFUSED_CAPABILITY_REASONS",
    "convrot_fp8_capability_reason",
    "apply_convrot_fp8_gelu_input",
    "apply_convrot_fp8_layernorm_scale_input",
    "apply_convrot_fp8_residual_gate_add",
    "apply_convrot_fp8_rmsnorm_scale_input",
    "apply_convrot_fp8_shared_input",
    "apply_convrot_fp8_shared_input_out",
    "apply_convrot_fp8_silu_mul_input",
    "apply_convrot_fp8_silu_mul_input_residual_gate_add",
    "apply_convrot_fp8_split_output",
    "apply_convrot_fp8_zimage_qk_norm_rope",
    "convrot_fp8_folds_layernorm_scale",
    "convrot_fp8_folds_residual_gate_add",
    "convrot_fp8_folds_rmsnorm_scale",
    "convrot_fp8_folds_zimage_qk_norm_rope",
    "convrot_fp8_folds_zimage_v_batch",
    "convrot_fp8_fuses_gelu_input",
    "convrot_fp8_fuses_silu_mul_input",
    "convrot_fp8_shares_input",
    "convrot_fp8_splits_output",
    "convrot_fp8_zimage_qk_fold_unavailable_reason",
    "jit_convrot_fp8_unavailable_reason",
]

# Why the ops leave a part out, shown at load time.
REFUSED_CAPABILITY_REASONS: dict[tuple[int, int], str] = {
    (9, 0): (
        "the convrot_fp8 ops carry no Hopper GEMM yet; convrot_int8 serves this GPU"
    ),
    (12, 0): (
        "the convrot_fp8 ops carry no SM120 GEMM yet; convrot_int8 serves this GPU"
    ),
    (12, 1): (
        "the convrot_fp8 ops carry no SM121 GEMM yet; convrot_int8 serves this GPU"
    ),
}


def convrot_fp8_capability_reason(capability: tuple[int, int] | None) -> str | None:
    """Why the JIT ops refuse `capability`, or None when they support it (or
    there is no CUDA capability to judge); decided without building the ops."""
    if capability is None or capability in convrot_fp8_supported_capabilities():
        return None
    major, minor = capability
    reason = REFUSED_CAPABILITY_REASONS.get(
        capability, "the convrot_fp8 ops carry no code for it"
    )
    supported = ", ".join(
        f"{a}.{b}" for a, b in sorted(convrot_fp8_supported_capabilities())
    )
    return f"CC {major}.{minor} is not supported: {reason} (supported: {supported})"


def _load_line(capability: tuple[int, int]) -> str:
    """The once-per-process load line: the GPU, the compile target of the JIT
    modules and whether that target carries the CC 10.3-only glue folds. A
    family or CC 10.0 build without them otherwise reads as a slow kernel."""
    target = resolve_compile_arch(None, "convrot_fp8")
    if (target.major, target.minor) == (10, 3):
        folds = "the CC 10.3 glue folds are built"
    else:
        folds = (
            "the CC 10.3 glue folds (SwiGLU, norm-scale, residual add, Z-Image "
            "q / k / v) are not built for this target, those sites run the "
            "per-linear ops"
        )
        if capability == (10, 3):
            folds += " (SGLANG_JIT_CUDA_ARCH_POLICY=specific builds them)"
    return (
        f"convrot_fp8: loading the JIT ops for a CC {capability[0]}.{capability[1]} "
        f"GPU, compile target sm_{target.major}{target.minor}{target.suffix} "
        f"(the first use on a machine compiles them); {folds}"
    )


@functools.cache
def jit_convrot_fp8_unavailable_reason() -> str | None:
    """Why the JIT ops cannot run here, or None when they can. Builds the rotate
    and GEMM modules on the way (once per machine), so a missing CUDA toolchain
    or a failed build is a reason here, not a failure of the first layer."""
    if not torch.cuda.is_available():
        return "no CUDA device"
    capability = convrot_fp8_local_capability()
    if capability is None:
        return "not a CUDA device"
    refusal = convrot_fp8_capability_reason(capability)
    if refusal is not None:
        return refusal
    try:
        logger.info("%s", _load_line(capability))
        parallel_compile((load_convrot_fp8_module, load_convrot_fp8_gemm_module))
    except Exception as exc:  # nvcc / ninja missing, or the build itself failed
        if envs.SGLANG_CRASH_ON_JIT_COMPILE.get():
            raise
        logger.warning("convrot_fp8: the JIT build failed: %s", exc)
        detail = str(exc).strip().splitlines()
        return (
            f"the JIT build of the convrot_fp8 ops failed "
            f"({type(exc).__name__}: {detail[0] if detail else 'no message'}; "
            "the compiler output is in the log above)"
        )
    return None


def _load_jit_kernel() -> None:
    reason = jit_convrot_fp8_unavailable_reason()
    if reason is not None:
        raise RuntimeError(f"convrot_fp8 is unavailable: {reason}")


@functools.cache
def convrot_fp8_zimage_qk_fold_unavailable_reason() -> str | None:
    """Why the Z-Image q / k fold module cannot run here, or None when it can
    or this compile target has none. Builds the module on the way, so a model
    that folds calls this while it loads and no forward compiles it."""
    if not convrot_fp8_zimage_qk_fold_supported():
        return None
    try:
        load_convrot_fp8_gemm_zimage_qk_module()
    except Exception as exc:  # nvcc / ninja missing, or the build itself failed
        if envs.SGLANG_CRASH_ON_JIT_COMPILE.get():
            raise
        logger.warning(
            "convrot_fp8: the JIT build of the Z-Image q / k fold failed: %s", exc
        )
        detail = str(exc).strip().splitlines()
        return (
            f"the JIT build of the Z-Image q / k fold failed "
            f"({type(exc).__name__}: {detail[0] if detail else 'no message'}; "
            "the compiler output is in the log above)"
        )
    return None


def _as_rows(x: torch.Tensor) -> torch.Tensor:
    # The ops take BF16 only. FP16 activations (--dit-precision fp16) are
    # cast on the way in and back on the way out; the BF16 rounding is an
    # order of magnitude below the e4m3 quantization error.
    if x.dtype == torch.float16:
        x = x.to(torch.bfloat16)
    elif x.dtype != torch.bfloat16:
        raise ValueError(f"convrot_fp8 does not support activation dtype {x.dtype}")
    return x.reshape(-1, x.shape[-1]).contiguous()


def _like_input(out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    out = out.reshape(*x.shape[:-1], out.shape[-1])
    return out if out.dtype == x.dtype else out.to(x.dtype)


class ConvRotFp8JitLinearMethod(LinearMethodBase):
    """Creates ConvRot FP8 weights at load and runs the JIT fused ops."""

    def __init__(self, quant_config: ConvRotFp8Config, *, group_size: int) -> None:
        self.quant_config = quant_config
        self.group_size = group_size
        _load_jit_kernel()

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
        # get_quant_method screened the unsharded input size and the per-shard
        # output width, so these fire only under TP > 1, where a row-parallel
        # layer splits the very dimension the rotation groups over.
        if input_size_per_partition % self.group_size:
            raise ValueError(
                f"convrot_fp8 needs input_size_per_partition "
                f"({input_size_per_partition}) divisible by group_size "
                f"{self.group_size}; leave the layer in BF16 with "
                "--quantization-ignored-layers"
            )
        if sum(output_partition_sizes) % OUTPUT_WIDTH_MULTIPLE:
            raise ValueError(
                f"convrot_fp8 needs the output size per partition "
                f"({sum(output_partition_sizes)}) to be a multiple of "
                f"{OUTPUT_WIDTH_MULTIPLE}"
            )
        # The checkpoint loads in its original dtype; the weight is quantized
        # in process_weights_after_loading.
        UnquantizedLinearMethod.create_weights(
            self,
            layer,
            input_size_per_partition,
            output_partition_sizes,
            input_size,
            output_size,
            params_dtype,
            **extra_weight_attrs,
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight = layer.weight.data
        if weight.dtype == torch.float8_e4m3fn:
            # Only this hook produces e4m3 weights here (there is no serialized
            # format), and it registers weight_scale beside them; a layer that
            # arrives as e4m3 without one came from an FP8 checkpoint and would
            # otherwise fail at its first forward.
            if "weight_scale" not in layer._parameters:
                raise ValueError(
                    "convrot_fp8 quantizes a BF16/FP16 checkpoint at load and "
                    f"has no serialized format; {layer.__class__.__name__} "
                    "arrived with float8_e4m3fn weights and no weight_scale "
                    "(an FP8-serialized checkpoint takes --quantization fp8 or "
                    "modelopt_fp8)"
                )
        else:
            # Quantization runs on CUDA; a layer staged on CPU is round-tripped
            # on its own, so an offloaded model never holds more than one BF16
            # layer on the GPU during load.
            home = weight.device
            weight_q, weight_scale = convrot_fp8_rotate_quantize_activation(
                weight.to("cuda", non_blocking=True).to(torch.bfloat16),
                self.group_size,
            )
            layer.weight = Parameter(weight_q.to(home), requires_grad=False)
            layer.register_parameter(
                "weight_scale",
                Parameter(weight_scale.to(home), requires_grad=False),
            )
            self.quant_config.note_quantized(weight.numel() * weight.element_size())
            del weight_q, weight_scale
            torch.cuda.empty_cache()
        # The ops add a BF16 bias; an FP16 pipeline loads FP16 parameters. A
        # deferred bias (skip_bias_add) never reaches the ops and keeps its dtype.
        if (
            layer.bias is not None
            and layer.bias.dtype != torch.bfloat16
            and not layer.skip_bias_add
        ):
            layer.bias = Parameter(
                layer.bias.data.to(torch.bfloat16), requires_grad=False
            )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = convrot_fp8_fused_linear(
            _as_rows(x),
            layer.weight,
            layer.weight_scale,
            bias,
            self.group_size,
        )
        return _like_input(out=out, x=x)


def _is_jit_fp8(layer: torch.nn.Module) -> bool:
    # LoRA wrappers and other non-LinearBase modules carry no quant_method.
    return isinstance(layer, LinearBase) and isinstance(
        layer.quant_method, ConvRotFp8JitLinearMethod
    )


def _project(x_q, x_scale, layers, x) -> list[torch.Tensor]:
    # [layer(x)[0] for layer in layers] from the rotated and quantized x.
    group_size = layers[0].quant_method.group_size
    outs = []
    for layer in layers:
        out = convrot_fp8_linear_prequant(
            x_q, x_scale, layer.weight, layer.weight_scale, layer.bias, group_size
        )
        outs.append(_like_input(out=out, x=x))
    return outs


def _project_into(x_q, x_scale, layers, outs) -> None:
    # _project written into one contiguous BF16 slice per layer.
    group_size = layers[0].quant_method.group_size
    for layer, out in zip(layers, outs, strict=True):
        # view() rather than reshape(): a copy here would silently drop the write.
        convrot_fp8_linear_prequant(
            x_q,
            x_scale,
            layer.weight,
            layer.weight_scale,
            layer.bias,
            group_size,
            out=out.view(-1, out.shape[-1]),
        )


def _project_parts(x_q, x_scale, layer, sizes, x) -> list[torch.Tensor]:
    # layer(x)[0].split(sizes, dim=-1) from the rotated and quantized x, each
    # part one GEMM on its rows of the weight.
    outs = []
    start = 0
    for size in sizes:
        # Contiguous views: a row range of the weight, its scales and the bias.
        rows = slice(start, start + size)
        out = convrot_fp8_linear_prequant(
            x_q,
            x_scale,
            layer.weight[rows],
            layer.weight_scale[rows],
            None if layer.bias is None else layer.bias[rows],
            layer.quant_method.group_size,
        )
        outs.append(_like_input(out=out, x=x))
        start += size
    return outs


def convrot_fp8_shares_input(layers: Sequence[torch.nn.Module]) -> bool:
    """Whether ``apply_convrot_fp8_shared_input`` reproduces ``layer(x)`` for
    every layer in ``layers``."""
    if not layers or not all(
        _is_jit_fp8(layer) and forward_is_plain_apply(layer) for layer in layers
    ):
        return False
    # One rotated input serves every layer only at one group width.
    return len({layer.quant_method.group_size for layer in layers}) == 1


def apply_convrot_fp8_shared_input(
    x: torch.Tensor, layers: Sequence[LinearBase]
) -> list[torch.Tensor]:
    """``[layer(x)[0] for layer in layers]`` with ``x`` rotated and quantized once.

    Bitwise identical to applying each layer on its own; see
    ``convrot_fp8_linear_prequant`` in ``sglang.kernels.ops.gemm.convrot_fp8``.
    """
    group_size = layers[0].quant_method.group_size
    x_q, x_scale = convrot_fp8_rotate_quantize_activation(_as_rows(x), group_size)
    return _project(x_q=x_q, x_scale=x_scale, layers=layers, x=x)


def apply_convrot_fp8_shared_input_out(
    x: torch.Tensor, layers: Sequence[LinearBase], outs: Sequence[torch.Tensor]
) -> None:
    """Writes ``layer(x)[0]`` into ``out`` for each (layer, out) pair with ``x``
    rotated and quantized once; ``out`` must be a contiguous BF16 slice shaped
    like ``layer(x)[0]``, so ``x`` must be BF16 as well (an FP16 ``x`` would
    have ``layer(x)`` return FP16; use ``apply_convrot_fp8_shared_input`` for
    it). Bitwise identical to ``apply_convrot_fp8_shared_input`` and to
    ``layer(x)``."""
    if x.dtype != torch.bfloat16:
        raise ValueError(
            "apply_convrot_fp8_shared_input_out writes BF16 outputs, so its "
            f"input must be BF16, got {x.dtype}"
        )
    group_size = layers[0].quant_method.group_size
    x_q, x_scale = convrot_fp8_rotate_quantize_activation(_as_rows(x), group_size)
    _project_into(x_q=x_q, x_scale=x_scale, layers=layers, outs=outs)


def convrot_fp8_fuses_gelu_input(layer: torch.nn.Module) -> bool:
    """Whether ``apply_convrot_fp8_gelu_input`` reproduces
    ``layer(F.gelu(x, approximate="tanh"))[0]``."""
    return _is_jit_fp8(layer) and forward_is_plain_apply(layer)


def apply_convrot_fp8_gelu_input(layer: LinearBase, x: torch.Tensor) -> torch.Tensor:
    """``layer(F.gelu(x, approximate="tanh"))[0]`` as one op, bitwise identical
    to the eager GELU followed by the layer for a BF16 ``x`` (an FP16 ``x`` is
    cast to BF16 before the GELU); see ``convrot_fp8_fused_linear`` in
    ``sglang.kernels.ops.gemm.convrot_fp8``."""
    out = convrot_fp8_fused_linear(
        _as_rows(x),
        layer.weight,
        layer.weight_scale,
        layer.bias,
        layer.quant_method.group_size,
        gelu_input=True,
    )
    return _like_input(out=out, x=x)


def convrot_fp8_folds_layernorm_scale(
    layers: Sequence[torch.nn.Module], x: torch.Tensor, scale: torch.Tensor
) -> bool:
    """Whether ``apply_convrot_fp8_layernorm_scale_input`` reproduces
    ``apply_convrot_fp8_shared_input`` on the tensor
    ``fused_layernorm_modulate(x, scale, None, eps)`` stores, bit for bit and
    without a copy.

    ``x`` is the contiguous BF16 ``[B, S, K]`` input of an affine-free
    LayerNorm over K and ``scale`` its BF16 ``[B, K]`` modulation rows (a
    strided view of a wider projection qualifies).
    """
    if not (
        convrot_fp8_shares_input(layers)
        and convrot_fp8_layernorm_scale_prologue_supported()
    ):
        return False
    return (
        layers[0].quant_method.group_size == LAYERNORM_SCALE_GROUP_SIZE
        and x.dtype is torch.bfloat16
        and scale.dtype is torch.bfloat16
        and x.is_cuda
        and x.device == scale.device
        and all(layer.weight.device == x.device for layer in layers)
        and x.dim() == 3
        and x.shape[-1] == LAYERNORM_SCALE_ROW_WIDTH
        and x.numel() > 0
        and x.is_contiguous()
        and scale.shape == (x.shape[0], x.shape[-1])
        and scale.stride(1) == 1
        # Hardware constraint: the kernel loads 32 bytes at a time.
        and x.data_ptr() % 32 == 0
        and scale.data_ptr() % 32 == 0
        and (scale.shape[0] == 1 or scale.stride(0) % 16 == 0)
    )


def apply_convrot_fp8_layernorm_scale_input(
    x: torch.Tensor,
    scale: torch.Tensor,
    eps: float,
    layers: Sequence[LinearBase],
    outs: Sequence[torch.Tensor] | None = None,
) -> list[torch.Tensor]:
    """``apply_convrot_fp8_shared_input`` on ``LayerNorm(x) * (1 + scale[:, None])``
    with that tensor computed inside the rotate kernel and never written, for
    arguments ``convrot_fp8_folds_layernorm_scale`` accepts; see
    ``convrot_fp8_rotate_quantize_layernorm_scale`` in
    ``sglang.kernels.ops.gemm.convrot_fp8``. With ``outs`` each projection is
    written into its contiguous BF16 slice instead, as
    ``apply_convrot_fp8_shared_input_out`` writes it, and ``outs`` is returned."""
    group_size = layers[0].quant_method.group_size
    x_q, x_scale = convrot_fp8_rotate_quantize_layernorm_scale(
        x=x.view(-1, x.shape[-1]), scale=scale, eps=eps, group_size=group_size
    )
    if outs is not None:
        _project_into(x_q=x_q, x_scale=x_scale, layers=layers, outs=outs)
        return list(outs)
    return _project(x_q=x_q, x_scale=x_scale, layers=layers, x=x)


def convrot_fp8_splits_output(layer: torch.nn.Module, sizes: Sequence[int]) -> bool:
    """Whether ``apply_convrot_fp8_split_output`` reproduces
    ``layer(x)[0].split(sizes, dim=-1)``."""
    if not (_is_jit_fp8(layer) and forward_is_plain_apply(layer)):
        return False
    # Only the unsharded merged weight has run through the per-part GEMMs.
    if isinstance(layer, ColumnParallelLinear) and layer.tp_size != 1:
        return False
    # Each part is a GEMM of its own, under the op's output-width rule.
    return sum(sizes) == layer.weight.shape[0] and all(
        size > 0 and size % OUTPUT_WIDTH_MULTIPLE == 0 for size in sizes
    )


def apply_convrot_fp8_split_output(
    x: torch.Tensor, layer: LinearBase, sizes: Sequence[int]
) -> list[torch.Tensor]:
    """``layer(x)[0].split(sizes, dim=-1)`` with every part a contiguous tensor
    of its own, for a layer packing several projections of ``x`` into one
    weight: ``x`` is rotated and quantized once and each part is one GEMM on
    its rows of the weight.

    Bitwise identical to the slices of ``layer(x)[0]``; see
    ``convrot_fp8_linear_prequant`` in ``sglang.kernels.ops.gemm.convrot_fp8``.
    """
    x_q, x_scale = convrot_fp8_rotate_quantize_activation(
        _as_rows(x), layer.quant_method.group_size
    )
    return _project_parts(x_q=x_q, x_scale=x_scale, layer=layer, sizes=sizes, x=x)


class OnePlusScale:
    """The factor ``1.0 + raw`` of a BF16 modulation ``raw`` [B, 1, K], not yet
    stored: a rotate that folds the norm forms it in its prologue
    (``PROLOGUE_RMSNORM_ONE_PLUS_SCALE``), any other consumer takes
    ``stored()``, which runs ``aten::add`` once."""

    __slots__ = ("raw", "_stored")

    def __init__(self, raw: torch.Tensor):
        self.raw = raw
        self._stored = None

    def stored(self) -> torch.Tensor:
        if self._stored is None:
            self._stored = 1.0 + self.raw
        return self._stored


def _rmsnorm_scale_rows(
    scale: torch.Tensor | OnePlusScale,
) -> tuple[torch.Tensor, int]:
    # ([B, K] rows for the rotate, its prologue) of a [B, 1, K] factor.
    if type(scale) is OnePlusScale:
        return scale.raw.squeeze(1), PROLOGUE_RMSNORM_ONE_PLUS_SCALE
    return scale.view(-1, scale.shape[-1]), PROLOGUE_RMSNORM_SCALE


def _rotate_quantize_rmsnorm_scale(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor | OnePlusScale,
    eps: float,
    group_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, prologue = _rmsnorm_scale_rows(scale)
    return convrot_fp8_rotate_quantize_rmsnorm_scale(
        x=x,
        weight=weight,
        scale=rows,
        eps=eps,
        group_size=group_size,
        prologue=prologue,
    )


def convrot_fp8_folds_rmsnorm_scale(
    layer: torch.nn.Module,
    sizes: Sequence[int],
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor | OnePlusScale,
) -> bool:
    """Whether ``apply_convrot_fp8_rmsnorm_scale_input`` reproduces
    ``apply_convrot_fp8_split_output`` on the tensor
    ``rmsnorm_scale(x, weight, scale, eps)`` stores, bit for bit and without a
    copy.

    ``x`` is the contiguous BF16 ``[B, S, K]`` input of Z-Image's RMSNorm over
    K, ``weight`` the norm's ``[K]`` weight and ``scale`` its contiguous
    ``[B, 1, K]`` factor, or a ``OnePlusScale`` whose raw ``[B, 1, K]`` rows
    lie at any stride that is a multiple of 16 elements: the rotate then forms
    the factor and ``aten::add`` never runs. ``sizes`` are the widths of the
    parts, as in ``convrot_fp8_splits_output``.
    """
    if not (
        convrot_fp8_splits_output(layer=layer, sizes=sizes)
        and convrot_fp8_rmsnorm_scale_prologue_supported()
    ):
        return False
    if type(scale) is OnePlusScale:
        scale = scale.raw
        # The reference adds into a fresh contiguous tensor, so the rows need
        # only the kernel's own layout (hardware constraint: 32-byte loads).
        dense_rows = (
            scale.dim() == 3 and scale.stride(2) == 1 and scale.stride(0) % 16 == 0
        )
    else:
        # Contiguous operands are also the build of the Triton kernel the
        # prologue reproduces: it specializes on strides that divide by 16.
        dense_rows = scale.is_contiguous()
    return (
        layer.quant_method.group_size == RMSNORM_SCALE_GROUP_SIZE
        and x.dtype is torch.bfloat16
        and weight.dtype is torch.bfloat16
        and scale.dtype is torch.bfloat16
        and x.is_cuda
        and x.device == weight.device == scale.device == layer.weight.device
        and x.dim() == 3
        and x.shape[-1] == RMSNORM_SCALE_ROW_WIDTH
        and x.numel() > 0
        and x.is_contiguous()
        and weight.shape == (x.shape[-1],)
        and weight.is_contiguous()
        and scale.shape == (x.shape[0], 1, x.shape[-1])
        and dense_rows
        # Hardware constraint: the kernel loads 32 bytes at a time.
        and x.data_ptr() % 32 == 0
        and weight.data_ptr() % 32 == 0
        and scale.data_ptr() % 32 == 0
    )


def apply_convrot_fp8_rmsnorm_scale_input(
    x: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor | OnePlusScale,
    eps: float,
    layer: LinearBase,
    sizes: Sequence[int],
) -> list[torch.Tensor]:
    """``apply_convrot_fp8_split_output`` on Z-Image's
    ``RMSNorm(x) * weight * scale`` with that tensor computed inside the rotate
    kernel and never written, for arguments ``convrot_fp8_folds_rmsnorm_scale``
    accepts; see ``convrot_fp8_rotate_quantize_rmsnorm_scale`` in
    ``sglang.kernels.ops.gemm.convrot_fp8``."""
    x_q, x_scale = _rotate_quantize_rmsnorm_scale(
        x=x.view(-1, x.shape[-1]),
        weight=weight,
        scale=scale,
        eps=eps,
        group_size=layer.quant_method.group_size,
    )
    return _project_parts(x_q=x_q, x_scale=x_scale, layer=layer, sizes=sizes, x=x)


def convrot_fp8_folds_zimage_qk_norm_rope(
    layer: torch.nn.Module, sizes: Sequence[int], head_dim: int, rows: int
) -> bool:
    """Whether ``apply_convrot_fp8_zimage_qk_norm_rope`` has a kernel for a
    ``layer`` packing (q, k, v) projections of widths ``sizes`` in heads of
    ``head_dim`` on ``rows`` activation rows: q and k are the two batches of
    one GEMM, so they share a width, its epilogue normalizes 128-wide heads and
    adds no bias, and it is built for a CC 10.3 target and the GEMM tile
    ``convrot_fp8_zimage_qk_folds`` names."""
    if len(sizes) != 3 or not convrot_fp8_splits_output(layer, sizes):
        return False
    q_size, k_size, _ = sizes
    return (
        q_size == k_size
        and head_dim == ZIMAGE_QK_FOLD_HEAD_DIM
        and layer.bias is None
        and convrot_fp8_zimage_qk_folds(rows, q_size, layer.weight.shape[1])
    )


def convrot_fp8_folds_zimage_v_batch(
    layer: torch.nn.Module, sizes: Sequence[int], rows: int
) -> bool:
    """Whether ``apply_convrot_fp8_zimage_qk_norm_rope`` may take ``v_batch``
    for arguments ``convrot_fp8_folds_zimage_qk_norm_rope`` accepts: v has the
    width of q and k, so it is a third batch of their GEMM, and its GEMM alone
    runs on that kernel's tile (``convrot_fp8_zimage_qkv_folds``)."""
    q_size, _, v_size = sizes
    return v_size == q_size and convrot_fp8_zimage_qkv_folds(
        rows, q_size, layer.weight.shape[1]
    )


def apply_convrot_fp8_zimage_qk_norm_rope(
    x: torch.Tensor,
    layer: LinearBase,
    sizes: Sequence[int],
    norm_weights: Sequence[torch.Tensor],
    rope: torch.Tensor,
    eps: float,
    rmsnorm_scale: tuple[torch.Tensor, torch.Tensor, float] | None = None,
    v_batch: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(q, k, v) of a ``layer`` packing the three projections of a BF16 ``x``
    [1, S, K], for arguments ``convrot_fp8_folds_zimage_qk_norm_rope`` accepts:
    ``x`` is rotated and quantized once, q and k leave one GEMM with
    ZImageRMSNorm over every 128-wide head and the interleaved RoPE applied in
    its epilogue, and v is a GEMM of its own. Each is a dense [1, S, N].

    ``norm_weights`` are the BF16 [128] weights of the q and the k norm (one
    ``eps``) and ``rope`` the complex64 [S, 64] table of cos + i sin, row s for
    token s. Bitwise identical to ``apply_convrot_fp8_split_output`` followed
    by ``zimage_qk_rmsnorm_native`` on q and on k and
    ``apply_flashinfer_rope_qk_inplace`` with the cos | sin cache of the same
    table; see ``convrot_fp8_zimage_qk_norm_rope_prequant`` in
    ``sglang.kernels.ops.gemm.convrot_fp8``.

    ``rmsnorm_scale`` = (weight, scale, eps) projects Z-Image's
    ``RMSNorm(x) * weight * scale`` instead, computed inside the rotate kernel
    as ``apply_convrot_fp8_rmsnorm_scale_input`` computes it, for arguments
    ``convrot_fp8_folds_rmsnorm_scale`` accepts as well.

    ``v_batch`` makes v the third batch of the q + k launch instead of a GEMM
    of its own, the same bits, where ``convrot_fp8_folds_zimage_v_batch``
    holds; see ``convrot_fp8_zimage_qkv_norm_rope_prequant``."""
    if x.dtype != torch.bfloat16:
        raise ValueError(
            "apply_convrot_fp8_zimage_qk_norm_rope returns BF16 q and k, so its "
            f"input must be BF16, got {x.dtype}"
        )
    q_size, k_size, v_size = sizes
    group_size = layer.quant_method.group_size
    if rmsnorm_scale is None:
        x_q, x_scale = convrot_fp8_rotate_quantize_activation(_as_rows(x), group_size)
    else:
        weight, scale, rmsnorm_eps = rmsnorm_scale
        x_q, x_scale = _rotate_quantize_rmsnorm_scale(
            x=x.view(-1, x.shape[-1]),
            weight=weight,
            scale=scale,
            eps=rmsnorm_eps,
            group_size=group_size,
        )
    if v_batch:
        # The layer's weight is the three projections in batch order.
        qkv = convrot_fp8_zimage_qkv_norm_rope_prequant(
            x_q,
            x_scale,
            layer.weight,
            layer.weight_scale,
            norm_weights[0],
            norm_weights[1],
            rope,
            eps,
        )
        return (
            _like_input(out=qkv[0], x=x),
            _like_input(out=qkv[1], x=x),
            _like_input(out=qkv[2], x=x),
        )
    # Contiguous views: a row range of the weight and of its scales.
    qk_rows = slice(0, q_size + k_size)
    qk = convrot_fp8_zimage_qk_norm_rope_prequant(
        x_q,
        x_scale,
        layer.weight[qk_rows],
        layer.weight_scale[qk_rows],
        norm_weights[0],
        norm_weights[1],
        rope,
        eps,
    )
    v_rows = slice(q_size + k_size, q_size + k_size + v_size)
    v = convrot_fp8_linear_prequant(
        x_q, x_scale, layer.weight[v_rows], layer.weight_scale[v_rows], None, group_size
    )
    return (
        _like_input(out=qk[0], x=x),
        _like_input(out=qk[1], x=x),
        _like_input(out=v, x=x),
    )


# The gated rotate kernels hold a row of at most this many elements.
_GATED_MAX_WIDTH = 16384
_SILU_MUL_CHECK_GROUP = 256
_silu_mul_prologue_exact: dict[int, bool] = {}


def _silu_mul_prologue_matches_eager(device: torch.device) -> bool:
    # Row v holds BF16 bit pattern v in one element of a zero row; the rotation
    # spreads it over the group, so the row scale and the code signs carry it.
    # up = 1 shows every normal SiLU, up = 2**100 the subnormal ones.
    bits = torch.arange(1 << 16, dtype=torch.int32, device=device).to(torch.int16)
    gate = torch.zeros(
        (1 << 16, _SILU_MUL_CHECK_GROUP), dtype=torch.bfloat16, device=device
    )
    gate.view(torch.int16)[:, 0] = bits
    for up_value in (1.0, 2.0**100):
        up = torch.full_like(gate, up_value)
        ref_q, ref_scale = convrot_fp8_rotate_quantize_activation(
            F.silu(gate) * up, _SILU_MUL_CHECK_GROUP
        )
        x_q, x_scale = convrot_fp8_rotate_quantize_gated(
            gate, up, _SILU_MUL_CHECK_GROUP, prologue=PROLOGUE_SILU_MUL
        )
        if not (
            torch.equal(x_q.view(torch.uint8), ref_q.view(torch.uint8))
            and torch.equal(x_scale.view(torch.int32), ref_scale.view(torch.int32))
        ):
            return False
    return True


def _silu_mul_prologue_is_exact(device: torch.device) -> bool:
    """Whether the kernel's rounded SiLU equals ``F.silu`` on ``device`` for
    every BF16 input. The kernel computes it with hardware approximations that
    are not specified bit for bit, so each device is checked once on all 65536
    inputs; one that fails keeps the eager chain."""
    index = torch.cuda.current_device() if device.index is None else device.index
    exact = _silu_mul_prologue_exact.get(index)
    if exact is None:
        # The check allocates, which a graph capture must not record.
        if torch.cuda.is_current_stream_capturing():
            return False
        exact = _silu_mul_prologue_matches_eager(torch.device("cuda", index))
        _silu_mul_prologue_exact[index] = exact
        if not exact:
            logger.warning(
                "convrot_fp8: the rotate kernel's SiLU differs from F.silu on "
                "cuda:%d; SwiGLU layers keep the eager SiLU-mul",
                index,
            )
    return exact


def _views_as_rows(x: torch.Tensor) -> bool:
    # x.view(-1, K) exists: every leading dimension steps over whole rows.
    return all(
        x.stride(i) == x.shape[i + 1] * x.stride(i + 1) for i in range(x.dim() - 2)
    )


def convrot_fp8_fuses_silu_mul_input(
    linear: torch.nn.Module,
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    activation_rounding: bool = True,
) -> bool:
    """Whether ``apply_convrot_fp8_silu_mul_input`` reproduces the eager SwiGLU
    in front of ``linear`` bit for bit and without a copy.

    ``gate`` and ``up`` are BF16 ``[..., K]`` of one shape: two contiguous
    tensors, or the two halves of one packed contiguous ``[..., 2K]`` tensor
    passed as views (``packed.chunk(2, dim=-1)``). ``activation_rounding``
    names the eager chain: True is ``F.silu(gate) * up`` (also
    ``silu_and_mul_with_activation_rounding`` and ``fused_silu_mul_bitexact``),
    False is ``SiluAndMul`` / ``silu_and_mul`` on the packed tensor.
    """
    if not (
        _is_jit_fp8(linear)
        and forward_is_plain_apply(linear)
        and convrot_fp8_gated_prologue_supported()
    ):
        return False
    width = linear.weight.shape[1]
    shape, strides = gate.shape, gate.stride()
    if not (
        gate.dtype is torch.bfloat16
        and up.dtype is torch.bfloat16
        and gate.is_cuda
        and gate.device == up.device == linear.weight.device
        and len(shape) >= 2
        and shape == up.shape
        and shape[-1] == width
        and width <= _GATED_MAX_WIDTH
        and gate.numel() > 0
        and strides == up.stride()
        and strides[-1] == 1
        and strides[-2] in (width, 2 * width)
        and (len(shape) == 2 or _views_as_rows(gate))
        # Hardware constraint: the kernels load 16 bytes at a time.
        and gate.data_ptr() % 16 == 0
        and up.data_ptr() % 16 == 0
    ):
        return False
    return not activation_rounding or _silu_mul_prologue_is_exact(gate.device)


def apply_convrot_fp8_silu_mul_input(
    linear: LinearBase,
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    activation_rounding: bool = True,
) -> torch.Tensor:
    """``linear(silu(gate) * up)[0]`` as one op, the SwiGLU computed inside the
    rotate kernel, for arguments ``convrot_fp8_fuses_silu_mul_input`` accepts;
    see ``convrot_fp8_fused_linear_gated`` in
    ``sglang.kernels.ops.gemm.convrot_fp8``."""
    width = gate.shape[-1]
    out = convrot_fp8_fused_linear_gated(
        gate.view(-1, width),
        up.view(-1, width),
        linear.weight,
        linear.weight_scale,
        linear.bias,
        linear.quant_method.group_size,
        prologue=PROLOGUE_SILU_MUL if activation_rounding else PROLOGUE_SILU_MUL_FAST,
    )
    return out.view(*gate.shape[:-1], out.shape[-1])


def convrot_fp8_folds_residual_gate_add(
    linear: torch.nn.Module,
    residual: torch.Tensor,
    gate: torch.Tensor,
    x: torch.Tensor | None = None,
) -> bool:
    """Whether ``apply_convrot_fp8_residual_gate_add`` reproduces
    ``residual_gate_add(residual, linear(x)[0], gate)`` bit for bit, for a BF16
    ``x`` with ``residual``'s leading shape (checked when ``x`` is given, so a
    caller can decide before ``x`` exists).

    ``residual`` is a contiguous BF16 ``[..., N]`` and ``gate`` one BF16 row
    broadcast over every token (``[1, 1, N]``), where the residual-gate kernel
    and the eager ``residual + update * gate`` round alike. Shapes whose GEMM
    tile has no residual epilogue decline, as does a compile target other than
    CC 10.3 and a traced graph.
    """
    # First: a traced graph must not see the pointer and layout checks below.
    if torch.compiler.is_compiling():
        return False
    if not (_is_jit_fp8(linear) and forward_is_plain_apply(linear)):
        return False
    width, in_width = linear.weight.shape
    if not (
        residual.dtype is torch.bfloat16
        and gate.dtype is torch.bfloat16
        and residual.is_cuda
        and residual.device == gate.device == linear.weight.device
        and residual.dim() >= 2
        and residual.shape[-1] == width
        and residual.numel() > 0
        and residual.is_contiguous()
        and 1 <= gate.dim() <= residual.dim()
        and gate.shape[-1] == width
        and gate.numel() == width
        and gate.is_contiguous()
        # Hardware constraint: the residual is a TMA source.
        and residual.data_ptr() % 16 == 0
    ):
        return False
    if x is not None and not (
        x.dtype is torch.bfloat16
        and x.shape[:-1] == residual.shape[:-1]
        and x.shape[-1] == in_width
    ):
        return False
    return convrot_fp8_gemm_folds_residual(
        residual.numel() // width, width, in_width, with_bias=linear.bias is not None
    )


def apply_convrot_fp8_residual_gate_add(
    linear: LinearBase, x: torch.Tensor, residual: torch.Tensor, gate: torch.Tensor
) -> torch.Tensor:
    """``residual_gate_add(residual, linear(x)[0], gate)`` as one op, the gated
    add in the GEMM epilogue, for arguments
    ``convrot_fp8_folds_residual_gate_add`` accepts with ``x``; see
    ``convrot_fp8_fused_linear_residual`` in ``sglang.kernels.ops.gemm.convrot_fp8``."""
    width = residual.shape[-1]
    out = convrot_fp8_fused_linear_residual(
        _as_rows(x),
        linear.weight,
        linear.weight_scale,
        linear.bias,
        linear.quant_method.group_size,
        residual.view(-1, width),
        gate.view(width),
    )
    return out.view(residual.shape)


def apply_convrot_fp8_silu_mul_input_residual_gate_add(
    linear: LinearBase,
    gate: torch.Tensor,
    up: torch.Tensor,
    residual: torch.Tensor,
    residual_gate: torch.Tensor,
    *,
    activation_rounding: bool = True,
) -> torch.Tensor:
    """``residual_gate_add(residual, linear(silu(gate) * up)[0], residual_gate)``
    as one op: the SwiGLU inside the rotate kernel and the gated add in the
    GEMM epilogue, for arguments ``convrot_fp8_fuses_silu_mul_input`` accepts
    and ``convrot_fp8_folds_residual_gate_add`` accepts with ``gate`` as its
    ``x``; see ``convrot_fp8_fused_linear_gated_residual`` in
    ``sglang.kernels.ops.gemm.convrot_fp8``."""
    in_width, width = gate.shape[-1], residual.shape[-1]
    out = convrot_fp8_fused_linear_gated_residual(
        gate.view(-1, in_width),
        up.view(-1, in_width),
        linear.weight,
        linear.weight_scale,
        linear.bias,
        linear.quant_method.group_size,
        residual.view(-1, width),
        residual_gate.view(width),
        prologue=PROLOGUE_SILU_MUL if activation_rounding else PROLOGUE_SILU_MUL_FAST,
    )
    return out.view(residual.shape)
