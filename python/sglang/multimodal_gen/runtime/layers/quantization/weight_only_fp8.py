# SPDX-License-Identifier: Apache-2.0

import logging

import torch
import torch.nn as nn
import torch.nn.functional as F

import sglang.multimodal_gen.envs as envs
from sglang.multimodal_gen.runtime.distributed import (
    divide,
    get_tp_group,
    split_tensor_along_last_dim,
    tensor_model_parallel_all_gather,
    tensor_model_parallel_all_reduce,
)
from sglang.multimodal_gen.runtime.layers.utils import get_group_rank, get_group_size
from sglang.multimodal_gen.runtime.platforms.aiter import USE_AITER_GFX95
from sglang.multimodal_gen.runtime.utils.weight_attrs import set_weight_attrs

FP8_WEIGHT_DTYPE = torch.float8_e4m3fn
W8A8_FP8_GEMM_ENV = "SGLANG_DIFFUSION_ENABLE_W8A8_FP8_GEMM"

logger = logging.getLogger(__name__)
_w8a8_fp8_gemm_warning_logged = False


def _can_apply_fused_w8a8_fp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    compute_dtype: torch.dtype,
) -> bool:
    return (
        x.device.type == "cuda"
        and weight.device.type == "cuda"
        and weight_scale.device.type == "cuda"
        and not x.is_meta
        and not weight.is_meta
        and not weight_scale.is_meta
        and compute_dtype in (torch.float16, torch.bfloat16)
    )


def dequantize_rowwise_fp8_weight(
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    dtype: torch.dtype,
) -> torch.Tensor:
    if weight.ndim != 2:
        raise ValueError(f"FP8 linear weight must be 2-D, got shape {weight.shape}")
    if weight_scale.ndim != 1 or weight_scale.shape[0] != weight.shape[0]:
        raise ValueError(
            "FP8 row-wise scale must have shape (out_features,), "
            f"got weight={tuple(weight.shape)} scale={tuple(weight_scale.shape)}"
        )
    return weight.to(dtype) * weight_scale.to(dtype).unsqueeze(1)


def _apply_srt_w8a8_fp8_linear(*args, **kwargs) -> torch.Tensor:
    from sglang.srt.layers.quantization.fp8_utils import apply_fp8_linear

    return apply_fp8_linear(*args, **kwargs)


def _can_apply_rocm_rowwise_w8a8(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """gfx950 runs OCP e4m3 GEMMs with per-row and per-column scales in
    hipBLASLt's epilogue; srt's ROCm path rescales in separate FP32 kernels."""
    return (
        USE_AITER_GFX95
        and x.dtype == torch.bfloat16  # hipBLASLt rowwise output
        and x.dim() >= 2
        and x.numel() > 0
        and weight.shape[1] % 16 == 0
        and weight.shape[0] % 16 == 0
    )


def _apply_rocm_rowwise_w8a8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
) -> torch.Tensor:
    """Dynamic per-token FP8 activations times per-channel FP8 weights."""
    import aiter

    rows = x.reshape(-1, x.shape[-1]).contiguous()
    x_fp8 = torch.empty_like(rows, dtype=FP8_WEIGHT_DTYPE)
    x_scale = torch.empty(rows.shape[0], 1, device=x.device, dtype=torch.float32)
    aiter.dynamic_per_token_scaled_quant(x_fp8, rows, x_scale)
    out = torch._scaled_mm(
        x_fp8,
        weight.t(),
        scale_a=x_scale,
        scale_b=weight_scale.to(torch.float32).view(1, -1),
        bias=bias,
        out_dtype=x.dtype,
    )
    return out.view(*x.shape[:-1], weight.shape[0])


def _is_cutlass_fp8_supported() -> bool:
    from sglang.srt.layers.quantization.fp8_utils import cutlass_fp8_supported

    return cutlass_fp8_supported()


def _apply_weight_only_fp8_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    compute_dtype: torch.dtype,
    enable_fused_w8a8: bool,
) -> torch.Tensor:
    if weight.dtype != FP8_WEIGHT_DTYPE:
        # The weight was dequantized to the compute dtype once on its first
        # device-resident forward (see _maybe_promote_fp8_weight).
        bias = bias.to(weight.dtype) if bias is not None else None
        return F.linear(x.to(weight.dtype), weight, bias)
    x = x.to(compute_dtype)
    bias = bias.to(compute_dtype) if bias is not None else None
    if enable_fused_w8a8 and _can_apply_fused_w8a8_fp8_linear(
        x, weight, weight_scale, compute_dtype
    ):
        try:
            if _can_apply_rocm_rowwise_w8a8(x, weight):
                output = _apply_rocm_rowwise_w8a8_linear(x, weight, weight_scale, bias)
                _log_w8a8_fp8_gemm_warning_once()
                return output
            # The fused kernel uses W8A8 compute; fallback keeps BF16/FP16
            # activations after dequantizing the FP8 weights.
            output = _apply_srt_w8a8_fp8_linear(
                input=x,
                weight=weight.t(),
                weight_scale=weight_scale,
                input_scale=None,
                bias=bias,
                cutlass_fp8_supported=_is_cutlass_fp8_supported(),
            )
            _log_w8a8_fp8_gemm_warning_once()
            return output
        except (ImportError, NotImplementedError):
            pass

    dequant_weight = dequantize_rowwise_fp8_weight(weight, weight_scale, compute_dtype)
    return F.linear(x, dequant_weight, bias)


def w8a8_shared_input_gemm(
    linears: list[nn.Module], x: torch.Tensor
) -> torch.Tensor | None:
    """Quantize once and project into consecutive output rows on gfx950."""
    if not USE_AITER_GFX95 or not linears or torch.compiler.is_compiling():
        return None

    from sglang.multimodal_gen.runtime.layers.linear import (
        pack_rows_into_one_buffer,
        rows_of_one_buffer,
    )

    for linear in linears:
        if not (
            isinstance(linear, WeightOnlyFP8Linear)
            or (
                isinstance(linear, WeightOnlyFP8ColumnParallelLinear)
                and not linear.gather_output
            )
        ):
            return None
        if (
            not linear.enable_fused_w8a8
            or linear.bias is not None
            or linear.weight.dtype != FP8_WEIGHT_DTYPE
            or (linear.compute_dtype or x.dtype) != x.dtype
            or getattr(linear.weight, "_sglang_layerwise_offloaded", False)
            or not _can_apply_fused_w8a8_fp8_linear(
                x, linear.weight, linear.weight_scale, x.dtype
            )
            or not _can_apply_rocm_rowwise_w8a8(x, linear.weight)
        ):
            return None

    def packed_rows(params):
        # A reload can separate previously packed parameters.
        rows = rows_of_one_buffer(params)
        if rows is None:
            pack_rows_into_one_buffer(params)
            rows = rows_of_one_buffer(params)
        return rows

    weight = packed_rows([linear.weight for linear in linears])
    scale = packed_rows([linear.weight_scale for linear in linears])
    try:
        output = _apply_rocm_rowwise_w8a8_linear(x, weight, scale, None)
    except (ImportError, NotImplementedError):
        return None
    _log_w8a8_fp8_gemm_warning_once()
    return output


class WeightOnlyFP8Linear(nn.Module):
    """Storage-only e4m3 FP8 linear with row-wise weight scales."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        compute_dtype: torch.dtype | None = None,
        enable_fused_w8a8: bool | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.compute_dtype = compute_dtype
        self.enable_fused_w8a8 = _resolve_enable_fused_w8a8(enable_fused_w8a8)
        self._fp8_dequant_decided = False
        self.weight = nn.Parameter(
            torch.empty(out_features, in_features, dtype=FP8_WEIGHT_DTYPE),
            requires_grad=False,
        )
        self.weight_scale = nn.Parameter(
            torch.empty(out_features, dtype=torch.float32),
            requires_grad=False,
        )
        set_weight_attrs(self.weight_scale, {"missing_param_init": "error"})
        if bias:
            self.bias = nn.Parameter(
                torch.empty(
                    out_features, dtype=compute_dtype or torch.get_default_dtype()
                ),
                requires_grad=False,
            )
        else:
            self.register_parameter("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._fp8_dequant_decided:
            _maybe_promote_fp8_weight(self, x_dtype=x.dtype)
        compute_dtype = self.compute_dtype or x.dtype
        return _apply_weight_only_fp8_linear(
            x,
            self.weight,
            self.weight_scale,
            self.bias,
            compute_dtype,
            self.enable_fused_w8a8,
        )


class WeightOnlyFP8ColumnParallelLinear(nn.Module):
    """Column-parallel storage-only e4m3 FP8 linear."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        compute_dtype: torch.dtype | None = None,
        gather_output: bool = True,
        tp_group=None,
        enable_fused_w8a8: bool | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.compute_dtype = compute_dtype
        self.gather_output = gather_output
        self.enable_fused_w8a8 = _resolve_enable_fused_w8a8(enable_fused_w8a8)
        self.tp_group = tp_group or get_tp_group()
        self.tp_size = get_group_size(self.tp_group)
        self.tp_rank = get_group_rank(self.tp_group)
        self.out_features_per_partition = divide(out_features, self.tp_size)
        self._fp8_dequant_decided = False
        self.weight = nn.Parameter(
            torch.empty(
                self.out_features_per_partition,
                in_features,
                dtype=FP8_WEIGHT_DTYPE,
            ),
            requires_grad=False,
        )
        set_weight_attrs(
            self.weight,
            {
                "output_dim": 0,
                "weight_loader": self.weight_loader,
            },
        )
        self.weight_scale = nn.Parameter(
            torch.empty(self.out_features_per_partition, dtype=torch.float32),
            requires_grad=False,
        )
        set_weight_attrs(
            self.weight_scale,
            {
                "missing_param_init": "error",
                "output_dim": 0,
                "weight_loader": self.weight_loader,
            },
        )
        if bias:
            self.bias = nn.Parameter(
                torch.empty(
                    self.out_features_per_partition,
                    dtype=compute_dtype or torch.get_default_dtype(),
                ),
                requires_grad=False,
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

    def weight_loader(
        self, param: torch.nn.Parameter, loaded_weight: torch.Tensor
    ) -> None:
        output_dim = getattr(param, "output_dim", None)
        loaded_weight = _slice_partitioned_tensor(
            loaded_weight,
            param.data.shape,
            partition_dim=output_dim,
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            layer_name=type(self).__name__,
        )
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self._fp8_dequant_decided:
            _maybe_promote_fp8_weight(self, x_dtype=x.dtype)
        compute_dtype = self.compute_dtype or x.dtype
        output_parallel = _apply_weight_only_fp8_linear(
            x,
            self.weight,
            self.weight_scale,
            self.bias,
            compute_dtype,
            self.enable_fused_w8a8,
        )
        if self.gather_output:
            return tensor_model_parallel_all_gather(
                output_parallel, tp_group=self.tp_group
            )
        return output_parallel


class WeightOnlyFP8MergedColumnParallelLinear(WeightOnlyFP8ColumnParallelLinear):
    """Column-parallel storage-only FP8 packed linear."""

    def __init__(
        self,
        in_features: int,
        output_sizes: list[int],
        bias: bool = True,
        compute_dtype: torch.dtype | None = None,
        gather_output: bool = False,
        tp_group=None,
        enable_fused_w8a8: bool | None = None,
    ) -> None:
        self.output_sizes = output_sizes
        super().__init__(
            in_features,
            sum(output_sizes),
            bias=bias,
            compute_dtype=compute_dtype,
            gather_output=gather_output,
            tp_group=tp_group,
            enable_fused_w8a8=enable_fused_w8a8,
        )
        assert all(output_size % self.tp_size == 0 for output_size in output_sizes)

    def weight_loader(
        self, param: torch.nn.Parameter, loaded_weight: torch.Tensor
    ) -> None:
        output_dim = getattr(param, "output_dim", None)
        loaded_weight = _slice_merged_tensor(
            loaded_weight,
            param.data.shape,
            partition_dim=output_dim,
            output_sizes=self.output_sizes,
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            layer_name=type(self).__name__,
        )
        param.data.copy_(loaded_weight)


class WeightOnlyFP8RowParallelLinear(nn.Module):
    """Row-parallel storage-only e4m3 FP8 linear."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        compute_dtype: torch.dtype | None = None,
        input_is_parallel: bool = True,
        reduce_results: bool = True,
        tp_group=None,
        enable_fused_w8a8: bool | None = None,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.compute_dtype = compute_dtype
        self.input_is_parallel = input_is_parallel
        self.reduce_results = reduce_results
        self.enable_fused_w8a8 = _resolve_enable_fused_w8a8(enable_fused_w8a8)
        self.tp_group = tp_group or get_tp_group()
        self.tp_size = get_group_size(self.tp_group)
        self.tp_rank = get_group_rank(self.tp_group)
        self.in_features_per_partition = divide(in_features, self.tp_size)
        self._fp8_dequant_decided = False
        self.weight = nn.Parameter(
            torch.empty(
                out_features,
                self.in_features_per_partition,
                dtype=FP8_WEIGHT_DTYPE,
            ),
            requires_grad=False,
        )
        set_weight_attrs(
            self.weight,
            {
                "input_dim": 1,
                "weight_loader": self.weight_loader,
            },
        )
        self.weight_scale = nn.Parameter(
            torch.empty(out_features, dtype=torch.float32),
            requires_grad=False,
        )
        set_weight_attrs(
            self.weight_scale,
            {
                "missing_param_init": "error",
                "weight_loader": self.weight_loader,
            },
        )
        if bias:
            self.bias = nn.Parameter(
                torch.empty(
                    out_features, dtype=compute_dtype or torch.get_default_dtype()
                ),
                requires_grad=False,
            )
            set_weight_attrs(self.bias, {"weight_loader": self.weight_loader})
        else:
            self.register_parameter("bias", None)

    def weight_loader(
        self, param: torch.nn.Parameter, loaded_weight: torch.Tensor
    ) -> None:
        input_dim = getattr(param, "input_dim", None)
        loaded_weight = _slice_partitioned_tensor(
            loaded_weight,
            param.data.shape,
            partition_dim=input_dim,
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            layer_name=type(self).__name__,
        )
        param.data.copy_(loaded_weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_is_parallel:
            input_parallel = x
        else:
            input_parallel = split_tensor_along_last_dim(
                x, num_partitions=self.tp_size
            )[self.tp_rank].contiguous()

        if not self._fp8_dequant_decided:
            _maybe_promote_fp8_weight(self, x_dtype=x.dtype)
        compute_dtype = self.compute_dtype or x.dtype
        bias = None if self.tp_rank > 0 else self.bias
        output_parallel = _apply_weight_only_fp8_linear(
            input_parallel,
            self.weight,
            self.weight_scale,
            bias,
            compute_dtype,
            self.enable_fused_w8a8,
        )
        if self.reduce_results and self.tp_size > 1:
            return tensor_model_parallel_all_reduce(
                output_parallel, tp_group=self.tp_group
            )
        return output_parallel


def _resolve_enable_fused_w8a8(value: bool | None) -> bool:
    if value is not None:
        return value
    return envs.SGLANG_DIFFUSION_ENABLE_W8A8_FP8_GEMM


def _log_w8a8_fp8_gemm_warning_once() -> None:
    global _w8a8_fp8_gemm_warning_logged
    if _w8a8_fp8_gemm_warning_logged:
        return
    logger.warning(
        "%s=1 enables W8A8 FP8 GEMM for weight-only FP8 linears; activations "
        "are dynamically quantized to FP8 and outputs may differ from the "
        "official weight-only FP8 path.",
        W8A8_FP8_GEMM_ENV,
    )
    _w8a8_fp8_gemm_warning_logged = True


# Free-memory headroom to preserve when caching dequantized weights; the
# activation workspace and NCCL buffers still grow after the first forward.
_DEQUANT_CACHE_RESERVE_BYTES = 4 << 30
_dequant_cache_logged = False
_dequant_low_memory_logged = False
_dequant_offload_logged = False


def _maybe_promote_fp8_weight(module: nn.Module, x_dtype: torch.dtype) -> None:
    """Dequantize the FP8 weight once, on the first device-resident forward.

    Every later forward then runs a plain compute-dtype GEMM instead of
    re-materializing the full weight matrix per call; outputs are
    bit-identical because the same dequantized values feed the same GEMM.
    The weight stays FP8-resident (per-forward dequant) when the flag is off,
    under the W8A8 GEMM path, for layerwise-offloaded parameters managed by
    LayerwiseOffloadManager, or when free device memory is low; the decision
    is remembered per module. Runs on host weights leave the decision open so
    CPU-offloaded modules decide once they land on the device.
    """
    global _dequant_cache_logged, _dequant_low_memory_logged, _dequant_offload_logged
    weight = module.weight
    if weight.dtype != FP8_WEIGHT_DTYPE:
        module._fp8_dequant_decided = True
        return
    if getattr(weight, "_sglang_layerwise_offloaded", False):
        # Host-backed parameters are owned by LayerwiseOffloadManager; replacing
        # module.weight would detach them from the manager's cached targets.
        module._fp8_dequant_decided = True
        if (
            not _dequant_offload_logged
            and envs.SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE
            and not module.enable_fused_w8a8
        ):
            logger.info(
                "Keeping layerwise-offloaded weight-only FP8 linear weights "
                "FP8-resident; they dequantize on every forward."
            )
            _dequant_offload_logged = True
        return
    if weight.device.type != "cuda":
        return
    if torch.cuda.is_current_stream_capturing():
        # Never allocate inside a CUDA graph capture; retry on an eager call.
        return
    module._fp8_dequant_decided = True
    if not envs.SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE:
        return
    if module.enable_fused_w8a8:
        # The W8A8 GEMM path consumes the FP8 weight directly.
        return
    dtype = module.compute_dtype or x_dtype
    if dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return
    needed_bytes = weight.numel() * dtype.itemsize
    free_bytes, _ = torch.cuda.mem_get_info(weight.device)
    if free_bytes < needed_bytes + _DEQUANT_CACHE_RESERVE_BYTES:
        if not _dequant_low_memory_logged:
            logger.warning(
                "Keeping weight-only FP8 linear weights FP8-resident (low "
                "free device memory); they dequantize on every forward."
            )
            _dequant_low_memory_logged = True
        return
    # Server warmup commonly runs under inference_mode. A cached inference
    # tensor has no version counter, so Dynamo cannot later guard it.
    with torch.inference_mode(False), torch.no_grad():
        dequant = dequantize_rowwise_fp8_weight(weight, module.weight_scale, dtype)
    module.weight = nn.Parameter(dequant, requires_grad=False)
    if not _dequant_cache_logged:
        logger.info(
            "Dequantizing weight-only FP8 linear weights once at first use "
            "(bit-identical outputs; set "
            "SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE=0 to keep weights "
            "FP8-resident)."
        )
        _dequant_cache_logged = True


_WEIGHT_ONLY_FP8_LINEARS = (
    WeightOnlyFP8Linear,
    WeightOnlyFP8ColumnParallelLinear,
    WeightOnlyFP8RowParallelLinear,
)


def _normalize_loaded_shape(
    loaded_shape: torch.Size, *, allow_scalar: bool
) -> tuple[int, ...]:
    if allow_scalar and len(loaded_shape) == 0:
        return (1,)
    return tuple(loaded_shape)


def _expected_full_shape(
    local_shape: torch.Size,
    *,
    partition_dim: int | None,
    full_dim_size: int | None,
) -> tuple[int, ...] | None:
    if partition_dim is None or full_dim_size is None:
        return None
    full_shape = list(local_shape)
    full_shape[partition_dim] = full_dim_size
    return tuple(full_shape)


def _slice_partitioned_tensor(
    loaded_weight: torch.Tensor,
    local_shape: torch.Size,
    *,
    partition_dim: int | None,
    tp_rank: int,
    tp_size: int,
    layer_name: str,
) -> torch.Tensor:
    if len(loaded_weight.shape) == 0:
        loaded_weight = loaded_weight.reshape(1)
    if loaded_weight.shape == local_shape:
        return loaded_weight
    full_size = (
        local_shape[partition_dim] * tp_size
        if partition_dim is not None and tp_size > 1
        else None
    )
    expected_full = _expected_full_shape(
        local_shape, partition_dim=partition_dim, full_dim_size=full_size
    )
    if expected_full is not None and tuple(loaded_weight.shape) == expected_full:
        shard_size = local_shape[partition_dim]
        return loaded_weight.narrow(partition_dim, tp_rank * shard_size, shard_size)
    raise ValueError(
        f"Incompatible shape for {layer_name}: "
        f"local={tuple(local_shape)}, loaded={tuple(loaded_weight.shape)}, "
        f"tp_size={tp_size}"
    )


def _slice_merged_tensor(
    loaded_weight: torch.Tensor,
    local_shape: torch.Size,
    *,
    partition_dim: int | None,
    output_sizes: list[int],
    tp_rank: int,
    tp_size: int,
    layer_name: str,
) -> torch.Tensor:
    if len(loaded_weight.shape) == 0:
        loaded_weight = loaded_weight.reshape(1)
    if loaded_weight.shape == local_shape:
        return loaded_weight
    full_size = sum(output_sizes) if partition_dim is not None and tp_size > 1 else None
    expected_full = _expected_full_shape(
        local_shape, partition_dim=partition_dim, full_dim_size=full_size
    )
    if expected_full is not None and tuple(loaded_weight.shape) == expected_full:
        shards = []
        current_offset = 0
        for output_size in output_sizes:
            loaded_shard = loaded_weight.narrow(
                partition_dim, current_offset, output_size
            )
            shard_size = output_size // tp_size
            loaded_shard = loaded_shard.narrow(
                partition_dim, tp_rank * shard_size, shard_size
            )
            shards.append(loaded_shard)
            current_offset += output_size
        return torch.cat(shards, dim=partition_dim)
    raise ValueError(
        f"Incompatible shape for {layer_name}: "
        f"local={tuple(local_shape)}, loaded={tuple(loaded_weight.shape)}, "
        f"tp_size={tp_size}"
    )


def is_weight_only_fp8_linear(module: nn.Module) -> bool:
    """Return whether ``module`` is one of the weight-only FP8 linear layers."""
    return isinstance(module, _WEIGHT_ONLY_FP8_LINEARS)


def is_promoted_fp8_linear(module: nn.Module) -> bool:
    """Return whether a weight-only FP8 linear currently caches a dequantized weight."""
    return (
        isinstance(module, _WEIGHT_ONLY_FP8_LINEARS)
        and module.weight.dtype != FP8_WEIGHT_DTYPE
    )


def requires_paired_fp8_weight_update(module: nn.Module) -> bool:
    """Return whether scale-only updates must be rejected for this FP8 linear.

    Uses the fleet-wide dequant-cache configuration in addition to local
    promotion state so TP ranks agree on rejection even when free VRAM differs
    across GPUs.
    """
    return is_promoted_fp8_linear(module) or (
        isinstance(module, _WEIGHT_ONLY_FP8_LINEARS)
        and envs.SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE
        and not module.enable_fused_w8a8
    )


def _fp8_partition_spec(
    module: nn.Module, kind: str
) -> tuple[int | None, int | None, bool]:
    """Return ``(partition_dim, full_dim_size, allow_scalar)`` for a parameter kind."""
    if isinstance(module, WeightOnlyFP8MergedColumnParallelLinear):
        if module.tp_size > 1:
            return 0, sum(module.output_sizes), True
        return None, None, True
    if isinstance(module, WeightOnlyFP8ColumnParallelLinear):
        if module.tp_size > 1:
            return 0, module.out_features, True
        return None, None, True
    if isinstance(module, WeightOnlyFP8RowParallelLinear):
        if kind == "weight" and module.tp_size > 1:
            return 1, module.in_features, True
        return None, None, True
    return None, None, False


def _fp8_param_for_kind(module: nn.Module, kind: str) -> nn.Parameter:
    if kind == "weight":
        return module.weight
    if kind == "weight_scale":
        return module.weight_scale
    if kind == "bias" and module.bias is not None:
        return module.bias
    raise ValueError(f"Unsupported weight-only FP8 parameter kind: {kind!r}")


def validate_loaded_fp8_tensor(
    module: nn.Module,
    kind: str,
    loaded_weight: torch.Tensor,
    local_shape: torch.Size | None = None,
) -> None:
    """Validate dtype and local-or-full shape for a weight-only FP8 update without allocating."""
    param = _fp8_param_for_kind(module, kind)
    expected_dtype = FP8_WEIGHT_DTYPE if kind == "weight" else param.dtype
    if not loaded_weight.dtype.is_floating_point:
        raise ValueError(
            f"Cannot update {type(module).__name__}.{kind} ({expected_dtype}) "
            f"from a {loaded_weight.dtype} tensor"
        )
    if local_shape is None:
        local_shape = param.shape
    partition_dim, full_dim_size, allow_scalar = _fp8_partition_spec(module, kind)
    loaded_shape = _normalize_loaded_shape(
        loaded_weight.shape, allow_scalar=allow_scalar
    )
    if loaded_shape == tuple(local_shape):
        return
    expected_full = _expected_full_shape(
        local_shape, partition_dim=partition_dim, full_dim_size=full_dim_size
    )
    if expected_full is not None and loaded_shape == expected_full:
        return
    raise ValueError(
        f"Incompatible shape for {type(module).__name__}.{kind}: "
        f"local={tuple(local_shape)}, loaded={tuple(loaded_weight.shape)}"
    )


def slice_loaded_fp8_tensor(
    module: nn.Module,
    kind: str,
    loaded_weight: torch.Tensor,
    local_shape: torch.Size | None = None,
) -> torch.Tensor:
    """Return the rank-local slice of a weight-only FP8 tensor without double-narrowing."""
    param = _fp8_param_for_kind(module, kind)
    if local_shape is None:
        local_shape = param.shape
    if isinstance(module, WeightOnlyFP8MergedColumnParallelLinear):
        return _slice_merged_tensor(
            loaded_weight,
            local_shape,
            partition_dim=0,
            output_sizes=module.output_sizes,
            tp_rank=module.tp_rank,
            tp_size=module.tp_size,
            layer_name=type(module).__name__,
        )
    if isinstance(module, WeightOnlyFP8ColumnParallelLinear):
        return _slice_partitioned_tensor(
            loaded_weight,
            local_shape,
            partition_dim=0,
            tp_rank=module.tp_rank,
            tp_size=module.tp_size,
            layer_name=type(module).__name__,
        )
    if isinstance(module, WeightOnlyFP8RowParallelLinear):
        return _slice_partitioned_tensor(
            loaded_weight,
            local_shape,
            partition_dim=1 if kind == "weight" else None,
            tp_rank=module.tp_rank,
            tp_size=module.tp_size,
            layer_name=type(module).__name__,
        )
    if loaded_weight.shape == local_shape:
        return loaded_weight
    raise ValueError(
        f"Incompatible shape for {type(module).__name__}.{kind}: "
        f"local={tuple(local_shape)}, loaded={tuple(loaded_weight.shape)}"
    )


def update_promoted_fp8_weight_in_place(
    module: nn.Module,
    loaded_weight: torch.Tensor,
    *,
    scale: torch.Tensor | None = None,
) -> None:
    """Rebuild a promoted weight-only FP8 linear's compute-dtype weight in place.

    Preserves ``module.weight`` and its storage address (keeping captured CUDA
    graphs valid) while bounding temporary memory to a single projection.
    ``module.weight_scale`` (or ``scale`` when passed) must hold the target
    rank-local scales.
    """
    local_weight = slice_loaded_fp8_tensor(
        module, "weight", loaded_weight, module.weight.shape
    )
    local_fp8 = local_weight.to(device=module.weight.device, dtype=FP8_WEIGHT_DTYPE)
    scale_src = module.weight_scale.data if scale is None else scale
    scale_cast = scale_src.to(device=module.weight.device, dtype=module.weight.dtype)
    # copy_ + mul_ matches dequantize_rowwise_fp8_weight without allocating a second matrix
    module.weight.data.copy_(local_fp8)
    module.weight.data.mul_(scale_cast.unsqueeze(1))
