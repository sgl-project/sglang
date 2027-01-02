from __future__ import annotations

import collections
import contextlib
import logging
import os
import threading
import time
from enum import Enum
from typing import TYPE_CHECKING, Callable, Iterable, List, Mapping, Optional, Sequence

logger = logging.getLogger(__name__)

import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter

from sglang.kernels.fused_op import BaseFusedOp
from sglang.kernels.ops.gemm.sm120_pdl_gemv import sm120_pdl_gemv, use_sm120_pdl_gemv
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.amx_utils import (
    CPUQuantMethod,
    _amx_process_weight_after_loading,
)
from sglang.srt.layers.moe import (
    MoeRunner,
    MoeRunnerBackend,
    MoeRunnerConfig,
    get_moe_a2a_backend,
    get_moe_runner_backend,
)
from sglang.srt.layers.moe.host_backed_experts import allocate_host_backed_weight
from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
from sglang.srt.layers.moe.utils import (
    is_moe_runner_backend_explicit,
    route_dropped_experts_to_local,
    xpu_moe_ld_padding_elems,
)
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    LinearMethodBase,
    QuantizeMethodBase,
)
from sglang.srt.layers.utils import copy_or_rebind_param
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)
from sglang.srt.runtime_context import (
    get_exec,
    get_lora,
    get_platform,
    get_spec,
)
from sglang.srt.utils import (
    cpu_has_amx_support,
    is_cpu,
    is_cuda,
    is_gfx95_supported,
    is_gfx115_supported,
    is_gfx1250_supported,
    is_hip,
    is_mlu,
    is_npu,
    is_sail,
    is_xpu,
    use_intel_amx_backend,
)
from sglang.srt.utils.aiter import use_aiter
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        DispatchOutput,
        StandardDispatchOutput,
    )

from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
    NPUUnquantMoEMethod,
)

_is_cpu_amx_available = cpu_has_amx_support()
_is_cuda = is_cuda()
_is_hip = is_hip()
_is_cpu = is_cpu()
_is_npu = is_npu()
_is_mlu = is_mlu()
_use_aiter = use_aiter()
_is_gfx95 = _is_hip and is_gfx95_supported()
_is_gfx115 = _is_hip and is_gfx115_supported()
_is_gfx1250 = is_gfx1250_supported()
# AITER picks the GEMM kernel, tile and split-K by the number of tokens, so
# initialize_bf16_gemm_config sets this on gfx95 in deterministic mode and
# unquantized layers then skip AITER.
_skip_aiter_unquant = False


def aiter_unquantized_moe_preshuffle_enabled(runner_backend=None) -> bool:
    if not _use_aiter or _skip_aiter_unquant:
        return False
    if runner_backend is None:
        runner_backend = get_moe_runner_backend()
    return runner_backend.is_auto() or runner_backend.is_aiter()


# Only the row-major small-M GEMM has a gfx1250 tuning table.
_rowmajor_ok = _is_gfx95 or _is_gfx1250

if _use_aiter:
    from aiter.ops.shuffle import shuffle_weight
    from aiter.ops.triton.gemm_a16w16 import gemm_a16w16 as _aiter_triton_a16w16
    from aiter.tuned_gemm import tgemm

    from sglang.srt.layers.quantization.unquant_hip import (
        a16w16_into,
        prefer_hipblaslt,
    )

_use_tlx_gemm = _is_gfx95 and envs.SGLANG_USE_TLX_GEMM.get()
if _use_tlx_gemm:
    from sglang.kernels.ops.gemm import tlx as tlx_gemm

if _rowmajor_ok:
    from sglang.kernels.ops.gemm.bf16_tiled_small_m_gemm import (
        flydsl_gemm,
        flydsl_gemm_applies,
        prepare_tiled_weight,
        rowmajor_gemm,
        rowmajor_gemm_applies,
        tiled_gemm,
        tiled_gemm_applies,
    )
    from sglang.kernels.ops.gemm.fp8w_small_m_gemm import (
        quantize_weight as quantize_fp8w_weight,
    )

# gfx1250 (Muse Spark TP8): at verify widths of 129..512 rows hipBLASLt beats the untuned
# default of aiter's tgemm on QKV [2304, 8192], attention O [8192, 1024], DFlash draft QKV
# [1280, 8192], conv [2048, 8192], gate/up [7168, 8192] and down [8192, 3584].
# At 128 rows tgemm is as fast or faster.
_GFX1250_HIPBLASLT_WEIGHTS = frozenset(
    {(2304, 8192), (8192, 1024), (1280, 8192), (2048, 8192), (7168, 8192), (8192, 3584)}
)
_GFX1250_HIPBLASLT_ROWS = range(129, 513)

_aiter_gemm_a16w16 = None
_aiter_gemm_a16w16_checked = False


def _get_aiter_gemm_a16w16():
    global _aiter_gemm_a16w16, _aiter_gemm_a16w16_checked
    if not _aiter_gemm_a16w16_checked:
        _aiter_gemm_a16w16_checked = True
        try:
            from aiter.ops.triton.gemm.basic.gemm_a16w16 import gemm_a16w16_ as _fn

            _aiter_gemm_a16w16 = _fn
        except Exception:
            _aiter_gemm_a16w16 = None
    return _aiter_gemm_a16w16


# gfx1250 BF16 GEMMs with the hipBLASLt / rocBLAS solution torch TunableOp picked for them, a row only where it beat
# the default heuristic: the SP prefill shard widths (QKV+gate, O, unpooler) and the _GFX1250_HIPBLASLT_ROWS widths
# (QKV+gate, conv). Tuning stays off: the file is only read, the same on every rank.
_GFX1250_TUNABLEOP_CSV = os.path.normpath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "rocm_muse_spark",
        "configs",
        "gfx1250_gemm_tunableop.csv",
    )
)
_GFX1250_TUNABLEOP_ENV = (
    "PYTORCH_TUNABLEOP_ENABLED",
    "PYTORCH_TUNABLEOP_TUNING",
    "PYTORCH_TUNABLEOP_FILENAME",
)
_TUNABLEOP_DEFAULT_FILENAME = "tunableop_results.csv"
# Decided on first use: True = the bundled table is loaded and used, False = the caller manages TunableOp.
_GFX1250_TUNABLEOP_OWNED = None


def _gfx1250_tunableop_owned(tunable) -> bool:
    """Load the bundled table once, unless the caller set TunableOp up itself (environment or Python API), whose
    filename, enable and tuning settings then stay untouched."""
    global _GFX1250_TUNABLEOP_OWNED
    if _GFX1250_TUNABLEOP_OWNED is None:
        # torch reports its default filename with or without the device ordinal inserted.
        default_names = (
            "",
            _TUNABLEOP_DEFAULT_FILENAME,
            f"tunableop_results{torch.cuda.current_device()}.csv",
        )
        caller_managed = (
            any(key in os.environ for key in _GFX1250_TUNABLEOP_ENV)
            or tunable.is_enabled()
            or tunable.get_filename() not in default_names
        )
        if not caller_managed:
            tunable.set_filename(_GFX1250_TUNABLEOP_CSV, insert_device_ordinal=False)
            tunable.read_file(_GFX1250_TUNABLEOP_CSV)
        _GFX1250_TUNABLEOP_OWNED = not caller_managed
    return _GFX1250_TUNABLEOP_OWNED


@contextlib.contextmanager
def gfx1250_tuned_gemms():
    """TunableOp lookups (no tuning) in _GFX1250_TUNABLEOP_CSV for the GEMMs launched inside; the enable and tuning
    flags are restored on exit, exceptions included."""
    tunable = torch.cuda.tunable
    if not _gfx1250_tunableop_owned(tunable):
        yield
        return
    enabled, tuning = tunable.is_enabled(), tunable.tuning_is_enabled()
    tunable.tuning_enable(False)
    tunable.enable(True)
    try:
        yield
    finally:
        tunable.enable(enabled)
        tunable.tuning_enable(tuning)


# gfx1250 weights (N, K) -> ((rows, config), ...) served by aiter's Gluon a16w16 with an explicit config (BF16
# operands, FP32 accumulation, BF16 out): the attention O projection at 65..256 and 337..384 rows.
_GLUON_O_WIDE = (
    '{"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 128, "NUM_BUFFERS": 4, "num_warps": 4, '
    '"kernel_type": "compute_bound", "waves_per_eu": 0}'
)
_GFX1250_GLUON_A16W16 = {
    (8192, 1024): (
        (range(65, 129), _GLUON_O_WIDE),
        (
            range(129, 193),
            '{"BLOCK_M": 64, "BLOCK_N": 256, "BLOCK_K": 64, "NUM_BUFFERS": 4, "num_warps": 4, '
            '"kernel_type": "compute_bound", "waves_per_eu": 0}',
        ),
        (
            range(193, 257),
            '{"BLOCK_M": 128, "BLOCK_N": 128, "BLOCK_K": 64, "NUM_BUFFERS": 4, "num_warps": 8, '
            '"kernel_type": "compute_bound", "waves_per_eu": 1}',
        ),
        (range(337, 385), _GLUON_O_WIDE),
    ),
}

# Route supported decode shapes that are absent from the tuned table.
_A16W16_TRITON_MAX_K = 2048
_A16W16_TRITON_MAX_M = 64
_A16W16_TRITON_NARROW_K = 512
_A16W16_TRITON_NARROW_K_MAX_M = 512

# Unquantized GEMM shapes a model opts into on gfx950 before its weights load
# (the ROCm Muse Spark model registers its attention O projection and its DFlash
# draft's MLP; see register_gfx950_unquantized_gemm_shapes):
# * weight shapes (N, K) whose 17..64-row GEMMs run from a tile-contiguous copy
#   made in process_weights_after_loading;
# * weight shapes (N, K) whose tuned 17..128-row GEMMs read the stored weight
#   through the same split-K kernel (row-major, no copy);
# * weight shapes (N, K) that also keep a per-channel FP8 copy for the FP8 small-M
#   GEMM a model calls itself with pre-quantized activations (SGLANG_ROCM_MUSE_DENSE_FP8);
# * exact (M, N, K) GEMMs routed to the aiter Triton a16w16 kernel (wide K, where
#   the tuned table's pick for the padded M is slower).
_gfx950_tiled_weight_shapes: set = set()
_gfx950_rowmajor_weight_shapes: set = set()
_gfx950_fp8w_weight_shapes: set = set()
_gfx950_triton_a16w16_shapes: set = set()


def register_gfx950_unquantized_gemm_shapes(
    *, tiled_weights=(), rowmajor_weights=(), fp8_weights=(), triton_a16w16=()
) -> None:
    """Opt (N, K) weight shapes into the tiled or row-major small-M GEMM and exact
    (M, N, K) shapes into the aiter Triton a16w16 GEMM for every unquantized linear
    layer loaded afterwards in this process. No effect off gfx950."""
    _gfx950_tiled_weight_shapes.update(tuple(s) for s in tiled_weights)
    _gfx950_rowmajor_weight_shapes.update(tuple(s) for s in rowmajor_weights)
    _gfx950_fp8w_weight_shapes.update(tuple(s) for s in fp8_weights)
    _gfx950_triton_a16w16_shapes.update(tuple(s) for s in triton_a16w16)


def _prefer_triton_a16w16(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Return whether the Triton BF16 path supports this decode shape."""
    if x.dim() != 2 or weight.dim() != 2:
        return False
    k = weight.shape[1]
    max_m = (
        _A16W16_TRITON_NARROW_K_MAX_M
        if k <= _A16W16_TRITON_NARROW_K
        else _A16W16_TRITON_MAX_M
    )
    return (
        x.is_cuda
        and weight.is_cuda
        and x.device == weight.device
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.shape[1] == k
        and (
            (0 < k <= _A16W16_TRITON_MAX_K and 0 < x.shape[0] <= max_m)
            or (x.shape[0], weight.shape[0], k) in _gfx950_triton_a16w16_shapes
        )
        and weight.shape[0] > 0
        and x.is_contiguous()
        and weight.is_contiguous()
    )


class Bf16GemmBackend(Enum):
    AUTO = "auto"
    CUTEDSL = "cutedsl"
    GEMV = "gemv"
    TORCH = "torch"

    def is_auto(self) -> bool:
        return self == Bf16GemmBackend.AUTO

    def is_cutedsl(self) -> bool:
        return self == Bf16GemmBackend.CUTEDSL

    def is_gemv(self) -> bool:
        return self == Bf16GemmBackend.GEMV


_BF16_GEMM_BACKEND: Optional[Bf16GemmBackend] = None
_cutedsl_bf16_gemm = None
_use_cutedsl_bf16_gemm = None
_hopper_bf16_gemv = None
_use_hopper_bf16_gemv = None
_hopper_bf16_tiny_gemv = None
_use_hopper_bf16_tiny_gemv = None
_sm12x_bf16_gemv = None
_use_sm12x_bf16_gemv = None
_b12x_bf16_gemv = None
# One request's rows while a Qwen model is served on SM120 (0 otherwise): the
# SM120 single-request kernels (PDL GEMV, NVFP4 MoE) take up to this many rows.
_sm120_qwen_request_rows = 0
_splitk_tactic = None
_run_splitk_dense = None
_direct_default_tactic = None
_prefer_direct = None
_run_direct_dense = None
_warp_splitk_tactic = None
_run_warp_splitk_dense = None
_enable_bf16_splitk_gemm = False
_mm_bf16 = None
_flashinfer_autotuner = None
# CuTe DSL tactics lose to the hand tables and TGV/cuBLAS at M = 24/32.
_BF16_LOW_M_AUTOTUNE_MAX_M = 16
# FlashInfer's cute-dsl mm_bf16 raises, rather than falling back, unless K % CTA_K == 0.
_CUTE_DSL_BF16_CTA_K = 128

# GB300 TP16 tactics measured under CUDA graph replay with PDL and cold weights.
# Unlisted shapes, including M=64, retain the existing TGV/cuBLAS path.
_BF16_SPLITK_TUNED_TACTICS = {
    (1, 256, 8192): (64, 8, 4, 11),
    (2, 256, 8192): (64, 8, 4, 11),
    (4, 256, 8192): (64, 8, 4, 11),
    (8, 256, 8192): (64, 8, 4, 11),
    (16, 256, 8192): (64, 8, 4, 10),
    (24, 256, 8192): (64, 8, 4, 11),
    (32, 256, 8192): (64, 8, 4, 12),
    (1, 512, 8192): (64, 8, 4, 11),
    (2, 512, 8192): (64, 8, 4, 12),
    (4, 512, 8192): (64, 8, 4, 10),
    (8, 512, 8192): (64, 8, 4, 12),
    (12, 512, 8192): (64, 8, 4, 12),
    (16, 512, 8192): (64, 8, 4, 12),
    (24, 512, 8192): (64, 8, 4, 12),
    (32, 512, 8192): (64, 16, 4, 9),
    (24, 2304, 8192): (64, 32, 2, 9),
    (32, 2304, 8192): (64, 32, 2, 9),
    (1, 2560, 8192): (64, 8, 2, 10),
    (2, 2560, 8192): (64, 8, 2, 10),
    (4, 2560, 8192): (64, 8, 2, 10),
    (8, 2560, 8192): (64, 8, 2, 10),
    (16, 2560, 8192): (64, 16, 2, 11),
    (24, 2560, 8192): (64, 32, 2, 9),
    (32, 2560, 8192): (64, 32, 2, 9),
    # MuseSpark TP8 unpooler slice; only swept M are listed.
    (4, 1024, 4096): (64, 8, 4, 12),
    (8, 1024, 4096): (64, 8, 4, 12),
    (12, 1024, 4096): (64, 16, 4, 8),
    (16, 1024, 4096): (64, 16, 4, 8),
    # MuseSpark TP4 qkvg and pooler/unpooler slices on GB300, same method;
    # only swept M are listed; other M were not tuned and stay on TGV/cuBLAS.
    (24, 4608, 8192): (64, 32, 2, 9),
    (32, 4608, 8192): (64, 32, 2, 9),
    (1, 1024, 8192): (64, 16, 4, 10),
    (2, 1024, 8192): (64, 16, 4, 10),
    (4, 1024, 8192): (64, 16, 4, 10),
    (8, 1024, 8192): (64, 16, 4, 10),
    (12, 1024, 8192): (64, 16, 4, 10),
    (16, 1024, 8192): (64, 16, 4, 10),
    (24, 1024, 8192): (64, 16, 4, 10),
    (32, 1024, 8192): (64, 16, 4, 10),
    # Qwen4-Exp TP4 decode shapes, measured on B300 (sm103) under CUDA graph replay;
    # unlisted (m, n, k) keep the CuTe DSL/cuBLAS path.
    (1, 320, 2560): (64, 8, 4, 11),
    (1, 512, 2560): (64, 8, 4, 11),
    (1, 640, 2560): (64, 8, 4, 10),
    (1, 2560, 1536): (64, 8, 2, 6),
    (1, 2560, 2560): (64, 8, 2, 6),
    (1, 3584, 2560): (64, 8, 2, 6),
    (1, 4096, 2560): (64, 8, 2, 6),
    (1, 4120, 2560): (64, 8, 2, 6),
    (2, 320, 2560): (64, 8, 4, 10),
    (2, 512, 2560): (64, 8, 4, 11),
    (2, 640, 2560): (64, 8, 4, 11),
    (2, 2560, 1536): (64, 8, 2, 6),
    (2, 2560, 2560): (64, 8, 2, 6),
    (2, 3584, 2560): (64, 8, 2, 6),
    (2, 4096, 2560): (64, 8, 2, 6),
    (2, 4120, 2560): (64, 8, 2, 6),
    (3, 320, 2560): (64, 8, 4, 10),
    (3, 512, 2560): (64, 8, 4, 10),
    (3, 640, 2560): (64, 8, 4, 10),
    (3, 2560, 1536): (64, 8, 2, 6),
    (3, 2560, 2560): (64, 8, 2, 6),
    (3, 3584, 2560): (64, 8, 2, 6),
    (3, 4096, 2560): (64, 8, 2, 6),
    (3, 4120, 2560): (64, 8, 2, 6),
    (4, 320, 2560): (64, 8, 4, 12),
    (4, 512, 2560): (64, 8, 4, 10),
    (4, 640, 2560): (64, 8, 4, 11),
    (4, 2560, 1536): (64, 8, 2, 6),
    (4, 2560, 2560): (64, 8, 2, 6),
    (4, 3584, 2560): (64, 8, 2, 6),
    (4, 4096, 2560): (64, 8, 2, 6),
    (4, 4120, 2560): (64, 8, 2, 6),
    (8, 320, 2560): (64, 8, 4, 11),
    (8, 512, 2560): (64, 8, 4, 10),
    (8, 640, 2560): (64, 8, 4, 11),
    (8, 2560, 1536): (64, 8, 2, 10),
    (8, 2560, 2560): (64, 8, 2, 6),
    (8, 3584, 2560): (64, 8, 2, 6),
    (8, 4096, 2560): (64, 8, 2, 6),
    (8, 4120, 2560): (64, 8, 2, 6),
    # GB300: DFLASH draft candidate head (202048-vocab org shard), TP8.
    (7, 25256, 8192): (64, 8, 1, 12),
}

# FlashInfer warp split-K (output_tile, token_tile, k_tile, stages, b_loader_warps),
# MuseSpark TP4/TP8 on GB300 of the per-M best.
# Takes precedence over _BF16_SPLITK_TUNED_TACTICS.
_BF16_WARP_SPLITK_TUNED_TACTICS = {
    # TP4 qkvg, o_proj and unpooler slice.
    (1, 4608, 8192): (32, 8, 256, 10, 2),
    (2, 4608, 8192): (32, 8, 256, 10, 2),
    (4, 4608, 8192): (32, 8, 256, 10, 2),
    (8, 4608, 8192): (32, 8, 256, 10, 2),
    (12, 4608, 8192): (32, 16, 256, 9, 2),
    (16, 4608, 8192): (32, 16, 256, 9, 2),
    (1, 8192, 2048): (16, 8, 256, 4, 2),
    (2, 8192, 2048): (16, 8, 256, 4, 2),
    (4, 8192, 2048): (16, 8, 256, 4, 2),
    (8, 8192, 2048): (16, 8, 256, 4, 2),
    (12, 8192, 2048): (32, 16, 256, 4, 2),
    (16, 8192, 2048): (32, 16, 256, 4, 2),
    (1, 2048, 4096): (16, 8, 256, 15, 2),
    (2, 2048, 4096): (16, 8, 256, 15, 2),
    (4, 2048, 4096): (16, 8, 256, 15, 2),
    (8, 2048, 4096): (16, 8, 256, 15, 2),
    (12, 2048, 4096): (16, 16, 256, 12, 2),
    (16, 2048, 4096): (16, 16, 256, 12, 2),
    (24, 2048, 4096): (32, 16, 256, 9, 2),
    (32, 2048, 4096): (32, 16, 256, 9, 2),
    # TP8 qkvg, o_proj and unpooler slice.
    (1, 2304, 8192): (16, 8, 256, 16, 2),
    (2, 2304, 8192): (16, 8, 256, 16, 2),
    (4, 2304, 8192): (16, 8, 256, 16, 2),
    (8, 2304, 8192): (16, 8, 256, 16, 2),
    (12, 2304, 8192): (16, 16, 256, 13, 2),
    (16, 2304, 8192): (16, 16, 256, 13, 2),
    (1, 8192, 1024): (32, 8, 128, 8, 2),
    (2, 8192, 1024): (32, 8, 128, 8, 2),
    (4, 8192, 1024): (32, 8, 128, 8, 2),
    (8, 8192, 1024): (32, 8, 128, 8, 2),
    (12, 8192, 1024): (32, 16, 256, 4, 2),
    (16, 8192, 1024): (32, 16, 256, 4, 2),
    (1, 1024, 4096): (16, 8, 256, 16, 2),
    (2, 1024, 4096): (16, 8, 256, 16, 2),
    (24, 1024, 4096): (16, 16, 256, 10, 2),
    (32, 1024, 4096): (16, 16, 256, 10, 2),
    # GB300, measured on the DFLASH draft of Muse Spark
    (8, 2048, 8192): (16, 8, 256, 16, 2),
    (16, 2048, 8192): (16, 16, 256, 13, 2),
    (24, 2048, 8192): (16, 32, 256, 9, 2),
    (32, 2048, 8192): (32, 16, 256, 8, 2),
    # hidden 8192 / intermediate 28672 / 64q8kv heads (also Llama-3-70B-class) at TP4:
    # gate_up, down, qkv; the qkv rows replace the split-K tactics above.
    # Then the TP4 candidate head (202048-vocab org shard).
    (8, 14336, 8192): (16, 8, 128, 12, 2),
    (16, 14336, 8192): (32, 16, 256, 9, 2),
    (8, 8192, 7168): (32, 8, 128, 10, 1),
    (16, 8192, 7168): (32, 16, 256, 4, 2),
    (8, 2560, 8192): (32, 8, 256, 11, 1),
    (16, 2560, 8192): (32, 16, 256, 9, 1),
    (7, 50512, 8192): (16, 8, 256, 9, 2),
    (14, 50512, 8192): (16, 16, 256, 4, 2),
    # Same model shapes at TP8: gate_up, down, qkv.
    (8, 7168, 8192): (16, 8, 256, 6, 2),
    (16, 7168, 8192): (16, 16, 256, 4, 2),
    (8, 8192, 3584): (32, 8, 256, 5, 2),
    (16, 8192, 3584): (32, 16, 128, 8, 1),
    (8, 1280, 8192): (16, 8, 256, 11, 2),
    (16, 1280, 8192): (16, 16, 256, 13, 2),
    (24, 1280, 8192): (32, 8, 256, 9, 2),
    (32, 1280, 8192): (32, 16, 256, 9, 2),
}

# GLM-5 TP4 decode on SM107 (Vera Rubin NVL72), added to the active table on SM107 only;
# FlashInfer's default tactics, each faster than TGV/cuBLAS/fused_a per call with PDL.
_BF16_SM107_WARP_SPLITK_TUNED_TACTICS = {
    # o_proj.
    (1, 6144, 4096): (32, 8, 256, 11, 2),
    (4, 6144, 4096): (32, 8, 256, 11, 2),
    (5, 6144, 4096): (32, 8, 256, 11, 2),
    (20, 6144, 4096): (32, 32, 256, 6, 2),
    # fused_qkv_a.
    (1, 2624, 6144): (16, 8, 256, 16, 2),
    (4, 2624, 6144): (16, 8, 256, 16, 2),
    (5, 2624, 6144): (16, 8, 256, 16, 2),
    (20, 2624, 6144): (16, 32, 256, 9, 2),
    # Indexer wk and weights_proj.
    (5, 160, 6144): (16, 8, 256, 16, 2),
    # Shared expert gate_up and down.
    (1, 1024, 6144): (16, 8, 256, 16, 2),
    (4, 1024, 6144): (16, 8, 256, 16, 2),
    (5, 1024, 6144): (16, 8, 256, 16, 2),
    (20, 1024, 6144): (16, 16, 256, 13, 2),
    (1, 6144, 512): (32, 8, 128, 4, 1),
    (4, 6144, 512): (32, 8, 128, 4, 1),
    (5, 6144, 512): (32, 8, 128, 4, 1),
}
# fused_qkv_a keys that leave the fused_a JIT (M <= 16) for warp split-K on SM107.
_BF16_SM107_FUSED_A_SPLITK_KEYS = frozenset(
    {(1, 2624, 6144), (4, 2624, 6144), (5, 2624, 6144)}
)
_use_sm107_splitk_tactics = False
# The warp split-K table in use; rebound by initialize_bf16_gemm_config.
_active_warp_splitk_tactics = _BF16_WARP_SPLITK_TUNED_TACTICS
_BF16_SM107_REGISTERED_CLUSTER_TACTICS: dict[
    tuple[int, int, int], tuple[int, int, int, int]
] = {}
_BF16_SM107_REGISTERED_WARP_TACTICS: dict[
    tuple[int, int, int], tuple[int, int, int, int, int]
] = {}


def register_sm107_bf16_splitk_tactics(
    *,
    cluster: Mapping[tuple[int, int, int], tuple[int, int, int, int]],
    warp: Mapping[tuple[int, int, int], tuple[int, int, int, int, int]],
) -> None:
    _BF16_SM107_REGISTERED_CLUSTER_TACTICS.update(cluster)
    _BF16_SM107_REGISTERED_WARP_TACTICS.update(warp)
    if _use_sm107_splitk_tactics:
        _active_warp_splitk_tactics.update(warp)


def use_bf16_splitk_gemm(m: int, n: int, k: int) -> bool:
    key = (m, n, k)
    return (
        key in _BF16_SPLITK_TUNED_TACTICS
        or key in _active_warp_splitk_tactics
        or (_use_sm107_splitk_tactics and key in _BF16_SM107_REGISTERED_CLUSTER_TACTICS)
    )


def prefer_bf16_splitk_over_fused_a(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        _use_sm107_splitk_tactics
        and (x.shape[0], *weight.shape) in _BF16_SM107_FUSED_A_SPLITK_KEYS
    )


def precompile_splitk_tactics(
    keys: Optional[Iterable[tuple[int, int, int]]] = None,
) -> bool:
    """JIT-compile every tuned tactic (or only ``keys``) through the real dispatch,
    so CUDA graph capture never hits a cold kernel."""
    if not _enable_bf16_splitk_gemm:
        return False
    if keys is None:
        keys = {
            **_BF16_SPLITK_TUNED_TACTICS,
            **_active_warp_splitk_tactics,
            **(
                _BF16_SM107_REGISTERED_CLUSTER_TACTICS
                if _use_sm107_splitk_tactics
                else {}
            ),
        }
    device = torch.cuda.current_device()
    for m, n, k in keys:
        x = torch.zeros(m, k, dtype=torch.bfloat16, device=device)
        weight = torch.zeros(n, k, dtype=torch.bfloat16, device=device)
        out = torch.empty(m, n, dtype=torch.bfloat16, device=device)
        _bf16_splitk_gemm_out(x, weight, None, out)
    torch.cuda.synchronize()
    return True


def precompile_sm107_splitk_tactics() -> bool:
    return _use_sm107_splitk_tactics and precompile_splitk_tactics(
        keys=_BF16_SM107_WARP_SPLITK_TUNED_TACTICS
    )


def initialize_bf16_gemm_config(model_architectures: Sequence[str] = ()) -> None:
    global _BF16_GEMM_BACKEND
    global _cutedsl_bf16_gemm, _use_cutedsl_bf16_gemm
    global _splitk_tactic
    global _run_splitk_dense
    global _direct_default_tactic
    global _prefer_direct
    global _run_direct_dense
    global _warp_splitk_tactic, _run_warp_splitk_dense
    global _enable_bf16_splitk_gemm, _use_sm107_splitk_tactics
    global _active_warp_splitk_tactics
    global _mm_bf16, _flashinfer_autotuner
    global _skip_aiter_unquant
    global _sm12x_bf16_gemv, _use_sm12x_bf16_gemv, _b12x_bf16_gemv
    global _sm120_qwen_request_rows

    _skip_aiter_unquant = (
        _is_gfx95 and get_exec().deterministic.enable_deterministic_inference
    )

    backend_str = get_exec().kernel.bf16_gemm_backend
    if backend_str == "auto" and get_platform().is_sm100:
        backend_str = (
            "torch"
            if get_exec().deterministic.enable_deterministic_inference
            else "cutedsl"
        )

    backend = Bf16GemmBackend(backend_str)

    if backend.is_gemv():
        if torch.cuda.get_device_capability()[0] not in (9, 12):
            raise ValueError("--bf16-gemm-backend gemv requires SM90 (Hopper) or SM12x")

        global _hopper_bf16_gemv, _use_hopper_bf16_gemv
        global _hopper_bf16_tiny_gemv, _use_hopper_bf16_tiny_gemv
        from sglang.kernels.ops.gemm.hopper_bf16_gemv import (
            hopper_bf16_gemv,
            use_hopper_bf16_gemv,
        )

        _hopper_bf16_gemv = hopper_bf16_gemv
        _use_hopper_bf16_gemv = use_hopper_bf16_gemv

        if get_platform().is_sm90:
            from sglang.kernels.ops.gemm.hopper_bf16_tiny_gemv import (
                hopper_bf16_tiny_gemv,
                use_hopper_bf16_tiny_gemv,
            )

            _hopper_bf16_tiny_gemv = hopper_bf16_tiny_gemv
            _use_hopper_bf16_tiny_gemv = use_hopper_bf16_tiny_gemv
    elif backend.is_cutedsl():
        if get_exec().deterministic.enable_deterministic_inference:
            raise ValueError(
                "--bf16-gemm-backend cutedsl is batch-size dependent and cannot "
                "be combined with --enable-deterministic-inference"
            )
        if not get_platform().is_sm100:
            raise ValueError(
                f"--bf16-gemm-backend {backend.value} requires SM100/SM103 (Blackwell)"
            )

        from sglang.kernels.ops.gemm.cutedsl_bf16_gemm import (
            cutedsl_bf16_gemm,
            use_cutedsl_bf16_gemm,
        )

        _cutedsl_bf16_gemm = cutedsl_bf16_gemm
        _use_cutedsl_bf16_gemm = use_cutedsl_bf16_gemm

    _enable_bf16_splitk_gemm = False
    _use_sm107_splitk_tactics = False
    _active_warp_splitk_tactics = _BF16_WARP_SPLITK_TUNED_TACTICS
    _mm_bf16 = None
    if backend.is_cutedsl():
        from flashinfer.gemm.kernels.dense_bf16_gemm_direct import (
            default_tactic,
            prefer_direct_bf16_gemm_sm100,
            run_direct_dense,
        )
        from flashinfer.gemm.kernels.dense_bf16_gemm_sm100_splitk import (
            SplitKTactic,
            run_splitk_dense,
        )
        from flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk import (
            WarpSplitKTactic,
            run_warp_splitk_dense,
        )

        _splitk_tactic = SplitKTactic
        _run_splitk_dense = run_splitk_dense
        _direct_default_tactic = default_tactic
        _prefer_direct = prefer_direct_bf16_gemm_sm100
        _run_direct_dense = run_direct_dense
        _warp_splitk_tactic = WarpSplitKTactic
        _run_warp_splitk_dense = run_warp_splitk_dense
        _enable_bf16_splitk_gemm = True
        if get_platform().device_sm == 107:
            _active_warp_splitk_tactics = {
                **_BF16_WARP_SPLITK_TUNED_TACTICS,
                **_BF16_SM107_WARP_SPLITK_TUNED_TACTICS,
                **_BF16_SM107_REGISTERED_WARP_TACTICS,
            }
            _use_sm107_splitk_tactics = True
        elif not get_exec().kernel.disable_flashinfer_autotune:
            from flashinfer.autotuner import AutoTuner
            from flashinfer.gemm import mm_bf16

            _mm_bf16 = mm_bf16
            _flashinfer_autotuner = AutoTuner.get()

    _sm12x_bf16_gemv = _use_sm12x_bf16_gemv = _b12x_bf16_gemv = None
    if (
        backend.is_auto()
        and get_platform().is_sm120
        and not get_exec().deterministic.enable_deterministic_inference
    ):
        from sglang.kernels.ops.gemm.sm12x_bf16_gemv import (
            b12x_bf16_gemv,
            sm12x_bf16_gemv,
            use_sm12x_bf16_gemv,
        )

        _sm12x_bf16_gemv = sm12x_bf16_gemv
        _use_sm12x_bf16_gemv = use_sm12x_bf16_gemv
        _b12x_bf16_gemv = b12x_bf16_gemv

    # Qwen models on SM120: one request's rows are one decode token, or its
    # speculative verify tokens.
    _sm120_qwen_request_rows = 0
    if (
        backend.is_auto()
        and get_platform().is_sm120
        and not get_exec().deterministic.enable_deterministic_inference
        and any(arch.startswith("Qwen") for arch in model_architectures)
    ):
        _sm120_qwen_request_rows = get_spec().speculative_num_draft_tokens or 1

    _BF16_GEMM_BACKEND = backend


def _bf16_gemm_dispatch_fake(
    x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def _use_bf16_tiny_gemv(
    x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]
) -> bool:
    return (
        _use_hopper_bf16_tiny_gemv is not None
        and bias is None
        and x.is_cuda
        and x.dtype == weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
        and _use_hopper_bf16_tiny_gemv(
            x.numel() // x.shape[-1], weight.shape[0], weight.shape[1]
        )
    )


def _bf16_splitk_gemm_out(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    out: torch.Tensor,
) -> torch.Tensor:
    m, n, k = x_2d.shape[0], weight.shape[0], weight.shape[1]
    key = (m, n, k)
    if _use_sm107_splitk_tactics:
        sm107_cluster = _BF16_SM107_REGISTERED_CLUSTER_TACTICS.get(key)
        if sm107_cluster is not None:
            _run_splitk_dense(
                x_2d,
                weight.T,
                bias,
                out,
                True,
                _splitk_tactic(*sm107_cluster),
            )
            return out
    warp_tactic = _active_warp_splitk_tactics.get(key)
    if warp_tactic is not None:
        _run_warp_splitk_dense(
            x_2d, weight.T, out, True, _warp_splitk_tactic(*warp_tactic), bias
        )
    elif bias is None and _prefer_direct(m, n, k):
        tactic = _direct_default_tactic(m, n, k)
        _run_direct_dense(x_2d, weight.T, out, True, tactic)
    else:
        tactic = _splitk_tactic(*_BF16_SPLITK_TUNED_TACTICS[key])
        _run_splitk_dense(
            x_2d,
            weight.T,
            bias,
            out,
            True,
            tactic,
        )
    return out


def _bf16_splitk_gemm(
    x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]
) -> torch.Tensor:
    x_2d = x.view(-1, x.shape[-1])
    out = torch.empty((x_2d.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
    _bf16_splitk_gemm_out(x_2d, weight, bias, out)
    return out.view(*x.shape[:-1], weight.shape[0])


def _bf16_low_m_autotune(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    out: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Use autotuned low-M kernels for CUDA graphs, avoiding eager dispatch overhead.

    Under FlashInfer autotune, every other eligible call profiles M <= 16 bias-free.
    """
    if _mm_bf16 is None:
        return None
    m = x.numel() // x.shape[-1]
    taken = (
        bias is None
        and 0 < m <= _BF16_LOW_M_AUTOTUNE_MAX_M
        and (
            torch.compiler.is_compiling()
            or get_is_capture_mode()
            or is_in_prefill_graph_scope()
            or (x.is_cuda and torch.cuda.is_current_stream_capturing())
        )
    )
    if not (taken or (m > 0 and _flashinfer_autotuner.is_tuning_mode)):
        return None
    if not (
        x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
        and weight.shape[1] % _CUTE_DSL_BF16_CTA_K == 0
        and not weight.requires_grad
    ):
        return None
    output = _mm_bf16(
        x.view(-1, x.shape[-1])[:_BF16_LOW_M_AUTOTUNE_MAX_M],
        weight.T,
        None,
        pdl=True,
        out=out if taken else None,
        backend="cute-dsl",
    )
    return output.view(*x.shape[:-1], weight.shape[0]) if taken else None


def _bf16_gemm_dispatch_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    addend: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    output = _bf16_low_m_autotune(x, weight, bias)
    if output is not None:
        return output if addend is None else output.add_(addend)
    m = x.numel() // x.shape[-1]
    if _sm120_pdl_gemv_eligible(x, weight, bias, rows=m):
        output = sm120_pdl_gemv(x, weight)
    elif _enable_bf16_splitk_gemm and use_bf16_splitk_gemm(
        m, weight.shape[0], weight.shape[1]
    ):
        output = _bf16_splitk_gemm(x, weight, bias)
    elif _use_bf16_tiny_gemv(x, weight, bias):
        output = _hopper_bf16_tiny_gemv(x.view(-1, x.shape[-1]), weight).view(
            *x.shape[:-1], -1
        )
    elif (
        _use_hopper_bf16_gemv is not None
        and bias is None
        and _use_hopper_bf16_gemv(m, weight.shape[0], weight.shape[1])
        # The GEMV reads x and weight with 16-byte vector loads;
        # other layouts take the cuBLAS routes below.
        and x.is_contiguous()
        and weight.is_contiguous()
        and x.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
    ):
        output = _hopper_bf16_gemv(x.view(-1, x.shape[-1]), weight).view(
            *x.shape[:-1], -1
        )
    elif (
        _use_cutedsl_bf16_gemm is not None
        and _use_cutedsl_bf16_gemm(m, weight.shape[0], weight.shape[1])
        and x.is_contiguous()
        and weight.is_contiguous()
    ):
        output = _cutedsl_bf16_gemm(x.view(-1, x.shape[-1]), weight, bias).view(
            *x.shape[:-1], -1
        )
    elif addend is not None:
        # cuBLAS folds the addend in through the GEMM beta input;
        # a bias would need a third operand, so callers must exclude it.
        assert bias is None
        return torch.addmm(addend, x, weight.t(), out=addend)
    else:
        return F.linear(x, weight, bias)

    if addend is not None:
        output.add_(addend)
    return output


@register_custom_op(fake_impl=_bf16_gemm_dispatch_fake)
def bf16_gemm_dispatch(
    x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]
) -> torch.Tensor:
    return _bf16_gemm_dispatch_impl(x, weight, bias)


def warmup_bf16_gemms(model: torch.nn.Module, max_m: int) -> None:
    from sglang.srt.layers.linear import LinearBase

    weights = {}
    for module in model.modules():
        if not isinstance(module, LinearBase) or not isinstance(
            module.quant_method, UnquantizedLinearMethod
        ):
            continue
        w = module.weight
        if w.dim() == 2 and w.dtype == torch.bfloat16:
            weights.setdefault((tuple(w.shape), w.stride()), w)
    ms = set()
    p = 1
    while p <= max_m:
        # cuBLASLt picks kernels per M, including by M alignment.
        ms.update((p, p + 1, p * 3 // 2, p * 3 // 2 + 7))
        p *= 2
    ms = sorted(m for m in ms if m <= max_m)
    tic = time.perf_counter()
    with torch.inference_mode():
        for w in weights.values():
            n, k = w.shape
            x = torch.zeros((max_m, k), dtype=torch.bfloat16, device=w.device)
            for m in ms:
                _bf16_gemm_dispatch_impl(x[:m], w, None)
                _bf16_gemm_dispatch_impl(
                    x[:m],
                    w,
                    None,
                    addend=torch.zeros((m, n), dtype=w.dtype, device=w.device),
                )
            del x
        torch.cuda.synchronize()
    torch.cuda.empty_cache()
    logger.info(
        f"bf16 GEMM warmup: {len(weights)} weight shapes x {len(ms)} M values "
        f"(max {max_m}) in {time.perf_counter() - tic:.1f}s"
    )


def _can_accumulate_into_addend(
    *,
    weight: torch.Tensor,
    x: torch.Tensor,
    addend: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> bool:
    if not _is_cuda or torch.compiler.is_compiling():
        return False
    # Batch-invariant mode overrides aten::mm and aten::addmm,
    # but not aten::addmm.out, so deterministic inference keeps a separate add.
    if is_batch_invariant_mode_enabled():
        return False
    # x.is_cuda also keeps the CPU AMX route in apply().
    if bias is not None or x.ndim != 2 or not x.is_cuda:
        return False
    if x.dtype != torch.bfloat16 or weight.dtype != torch.bfloat16:
        return False
    return (
        addend.dtype == torch.bfloat16
        and addend.is_contiguous()
        and addend.shape == (x.shape[0], weight.shape[0])
        and not (x.requires_grad or addend.requires_grad or weight.requires_grad)
    )


def _sm12x_bf16_gemv_eligible(
    x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor] = None
) -> bool:
    return (
        _sm12x_bf16_gemv is not None
        and not torch.compiler.is_compiling()
        and not is_batch_invariant_mode_enabled()
        and not (x.requires_grad or weight.requires_grad)
        and (bias is None or not bias.requires_grad)
        and _use_sm12x_bf16_gemv(x, weight, bias)
    )


def sm120_qwen_request_rows() -> int:
    """One request's rows while a Qwen model is served on SM120, else 0."""
    return _sm120_qwen_request_rows


def _sm120_pdl_gemv_eligible(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    layer: Optional[torch.nn.Module] = None,
    *,
    rows: Optional[int] = None,
) -> bool:
    if _sm120_qwen_request_rows == 0:
        return False
    if rows is None:
        rows = x.numel() // x.shape[-1]
    # MoE routers stay on the GEMM: the GEMV's rounding can change expert choice.
    return (
        rows <= _sm120_qwen_request_rows
        and not getattr(layer, "is_moe_router", False)
        and not torch.compiler.is_compiling()
        and not is_batch_invariant_mode_enabled()
        and not (x.requires_grad or weight.requires_grad)
        and use_sm120_pdl_gemv(x, weight, bias)
    )


def _sm12x_bf16_gemv_writes(
    out: torch.Tensor, x: torch.Tensor, weight: torch.Tensor, dtype: torch.dtype
) -> bool:
    # The GEMV stores row m at out + m * out.stride(0); rows must not overlap.
    return (
        out.dtype == dtype
        and out.device == x.device
        and out.stride(-1) == 1
        and (out.shape[0] <= 1 or out.stride(0) >= weight.shape[0])
    )


def sm12x_fp32_lm_head_applies(
    x: torch.Tensor, weight: torch.Tensor, out: Optional[torch.Tensor]
) -> bool:
    return _sm12x_bf16_gemv_eligible(x, weight) and (
        out is None or _sm12x_bf16_gemv_writes(out, x, weight, torch.float32)
    )


def sm12x_fp32_lm_head(
    x: torch.Tensor, weight: torch.Tensor, out: Optional[torch.Tensor]
) -> torch.Tensor:
    """FP32 logits of a BF16 LM head for sm12x_fp32_lm_head_applies operands."""
    if x.numel() != x.shape[-1]:
        return _sm12x_bf16_gemv(x, weight, out_dtype=torch.float32, out=out)
    # One row: b12x's SIMT GEMV errs 4.1e-7 vs 7.4e-7 for cuBLAS and 1.2e-5 for
    # the Triton GEMV (2304 -> 201024, FP64 reference), at the same 608 us on RTX
    # PRO 6000; at 2-16 rows the Triton GEMV's error equals cuBLAS's.
    if out is None:
        out = x.new_empty((1, weight.shape[0]), dtype=torch.float32)
    _b12x_bf16_gemv(x=x.reshape(1, -1), weight=weight, out=out)
    return out.view(*x.shape[:-1], weight.shape[0])


def sm12x_bf16_lm_head_applies(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return _sm12x_bf16_gemv_eligible(x, weight)


def sm12x_bf16_lm_head(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return _sm12x_bf16_gemv(x, weight)


def bf16_gemm_needs_autotune() -> bool:
    return _mm_bf16 is not None


def get_bf16_gemm_backend() -> Bf16GemmBackend:
    global _BF16_GEMM_BACKEND
    if _BF16_GEMM_BACKEND is None:
        _BF16_GEMM_BACKEND = Bf16GemmBackend.AUTO
    return _BF16_GEMM_BACKEND


# On gfx115x a weight row stride that is a multiple of 2 KiB puts the rows a skinny GEMM
# reads together on the same L2/MALL channel; one 128 B cache line of pad spreads them.
# Same rule as vLLM's cache_aliasing_pad_elems; measured on gfx1151.
_GFX115_ALIASING_ROW_BYTES = 2048
_GFX115_ROW_PAD_BYTES = 128
# Only 16-bit weights were measured; fp32 (e.g. MoE router gates) is left alone.
_GFX115_PADDED_DTYPES = (torch.bfloat16, torch.float16)
# First load logs at INFO; weight updates (e.g. every RL sync) log at DEBUG.
_gfx115_padding_logged = False


def _gfx115_row_pad_elems(*, k: int, itemsize: int) -> int:
    if (k * itemsize) % _GFX115_ALIASING_ROW_BYTES != 0:
        return 0
    return _GFX115_ROW_PAD_BYTES // itemsize


def maybe_pad_weight_for_gfx115(weight: torch.Tensor) -> torch.Tensor:
    """Return ``weight`` as a same-shape view with a non-aliasing row stride on gfx115x.

    K is the tensor's own dim 1, so a tensor-parallel row shard is judged by its
    slice, not the full checkpoint K. Non-contiguous weights, including ones
    already padded, come back unchanged, which keeps a reload from padding twice.
    """
    if not _is_gfx115:
        return weight
    if weight.dim() != 2 or not weight.is_contiguous():
        return weight
    if weight.dtype not in _GFX115_PADDED_DTYPES:
        return weight
    pad = _gfx115_row_pad_elems(k=weight.shape[1], itemsize=weight.element_size())
    if pad == 0:
        return weight
    return F.pad(weight, (0, pad))[:, :-pad]


def finalize_gfx115_weight_padding(model: torch.nn.Module) -> None:
    """Pad unquantized lm_head weights and log which linear and head shapes were padded.

    Runs on the whole model because a tied head is often the input embedding module
    itself (``lm_head = model.embed_tokens``), which its quant method cannot tell
    apart from an untied input embedding; only the model's module names show it.
    Also runs after every weight update; already-padded weights are skipped, so
    storage pointers stay stable for CUDA graphs.
    """
    if not _is_gfx115:
        return
    for head in _unquantized_lm_heads(model):
        head.weight.data = maybe_pad_weight_for_gfx115(head.weight.data)
    _log_gfx115_padding(model)


def _unquantized_lm_heads(model: torch.nn.Module):
    # Imported here to avoid an import cycle; vocab_parallel_embedding imports this module.
    from sglang.srt.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )

    seen = set()
    # Heads named otherwise (e.g. embed_out) are not found; that costs speed only.
    for name, module in model.named_modules(remove_duplicate=False):
        is_head = isinstance(module, ParallelLMHead) or (
            isinstance(module, VocabParallelEmbedding)
            and name.rsplit(".", 1)[-1] == "lm_head"
        )
        if (
            is_head
            and isinstance(module.quant_method, UnquantizedEmbeddingMethod)
            and id(module) not in seen
        ):
            seen.add(id(module))
            yield module


def _log_gfx115_padding(model: torch.nn.Module) -> None:
    # Imported here to avoid an import cycle through sglang.srt.layers.quantization.
    from sglang.srt.layers.linear import LinearBase

    padded, skipped = collections.Counter(), collections.Counter()
    weights = [
        m.weight
        for m in model.modules()
        if isinstance(m, LinearBase)
        and isinstance(m.quant_method, UnquantizedLinearMethod)
    ] + [head.weight for head in _unquantized_lm_heads(model)]
    for weight in weights:
        is_padded = weight.dim() == 2 and weight.stride(0) > weight.shape[1]
        (padded if is_padded else skipped)[tuple(weight.shape)] += 1
    global _gfx115_padding_logged
    log = logger.debug if _gfx115_padding_logged else logger.info
    _gfx115_padding_logged = True
    log("gfx115x weight padding: padded %s; skipped %s", dict(padded), dict(skipped))


class _UnquantizedWeightMixin:
    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: List[int],
        input_size: int,
        output_size: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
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


class UnquantizedEmbeddingMethod(_UnquantizedWeightMixin, QuantizeMethodBase):
    """Unquantized method for embeddings."""

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return F.linear(x, layer.weight, bias)

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_, layer.weight)


class UnquantizedLinearMethod(_UnquantizedWeightMixin, LinearMethodBase):
    """Linear method without quantization."""

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if _is_cpu and _is_cpu_amx_available:
            _amx_process_weight_after_loading(layer, ["weight"])
        else:
            layer.weight.data = maybe_pad_weight_for_gfx115(layer.weight.data)
        # gfx950 only: the tiled launches are tuned there.
        if (
            _is_gfx95
            and _gfx950_tiled_weight_shapes
            and type(layer.weight.data) is torch.Tensor
            and tuple(layer.weight.shape) in _gfx950_tiled_weight_shapes
        ):
            # Remade on every weight load, from the loaded values.
            layer.small_m_tiled_weight = prepare_tiled_weight(layer.weight.data)
        layer.small_m_rowmajor = (
            _rowmajor_ok
            and type(layer.weight.data) is torch.Tensor
            and tuple(layer.weight.shape) in _gfx950_rowmajor_weight_shapes
        )
        # FP8 copy (+ per-channel scales) beside the BF16 weight; remade on every weight load.
        layer.small_m_fp8_weight = (
            quantize_fp8w_weight(layer.weight.data)
            if _is_gfx95
            and envs.SGLANG_ROCM_MUSE_DENSE_FP8.get()
            and type(layer.weight.data) is torch.Tensor
            and tuple(layer.weight.shape) in _gfx950_fp8w_weight_shapes
            else None
        )

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # _skip_aiter_unquant marks deterministic mode; the TLX plan also varies with M.
        if (
            _use_tlx_gemm
            and bias is None
            and not _skip_aiter_unquant
            and type(layer.weight.data) is torch.Tensor
            and tlx_gemm.mm_supported(x, layer.weight)
        ):
            return tlx_gemm.linear(x, layer.weight)
        if (
            _use_aiter
            and _is_gfx1250
            and not _skip_aiter_unquant
            and not is_batch_invariant_mode_enabled()
            and type(layer.weight.data) is torch.Tensor
        ):
            gluon = _GFX1250_GLUON_A16W16.get(tuple(layer.weight.shape))
            if (
                gluon is not None
                and bias is None
                and x.is_cuda
                and x.dim() == 2
                and x.dtype == layer.weight.dtype == torch.bfloat16
            ):
                config = next((c for rows, c in gluon if x.shape[0] in rows), None)
                if config is not None:
                    fn = _get_aiter_gemm_a16w16()
                    if fn is not None:
                        return fn(
                            x,
                            layer.weight,
                            dtype=x.dtype,
                            config=config,
                            backend="gluon",
                        )
        if (
            getattr(layer, "small_m_rowmajor", False)
            and bias is None
            and rowmajor_gemm_applies(x, layer.weight)
        ):
            return rowmajor_gemm(x, layer.weight)
        tiled = getattr(layer, "small_m_tiled_weight", None)
        if tiled is not None and bias is None and tiled_gemm_applies(x, tiled):
            return tiled_gemm(x, tiled, *layer.weight.shape)
        if use_intel_amx_backend(layer):
            x_shapes = x.shape
            if len(x_shapes) == 3:
                x = x.view(-1, x.shape[-1])
            output = torch.ops.sgl_kernel.weight_packed_linear(
                x,
                layer.weight,
                bias,
                True,  # is_vnni
            )
            if len(x_shapes) == 3:
                output = output.view(x_shapes[0], x_shapes[1], -1)
            return output

        elif (
            _use_aiter
            and x.is_cuda
            and not _skip_aiter_unquant
            and type(layer.weight.data) is torch.Tensor
            # AITER GEMMs only take GPU tensors; CPU inputs use F.linear below.
            and x.is_cuda
        ):
            # Per-layer opt-out of AITER GEMM dispatch.
            if getattr(layer, "skip_aiter_gemm", False):
                return F.linear(x, layer.weight, bias)
            if x.dim() == 2 and prefer_hipblaslt(x.shape[0], *layer.weight.shape):
                return F.linear(x, layer.weight, bias)
            if (
                _rowmajor_ok
                and _is_gfx1250
                and bias is None
                and flydsl_gemm_applies(x, layer.weight, x.dtype)
            ):
                return flydsl_gemm(x, layer.weight)
            if _rowmajor_ok and _prefer_triton_a16w16(x, layer.weight):
                return _aiter_triton_a16w16(x, layer.weight, bias, dtype=x.dtype)
            if (
                _is_gfx1250
                and x.dim() == 2
                and x.shape[0] in _GFX1250_HIPBLASLT_ROWS
                and tuple(layer.weight.shape) in _GFX1250_HIPBLASLT_WEIGHTS
            ):
                with gfx1250_tuned_gemms():
                    return F.linear(x, layer.weight, bias)
            return tgemm.mm(x, layer.weight, bias, otype=x.dtype)

        elif (
            (get_bf16_gemm_backend().is_cutedsl() or get_bf16_gemm_backend().is_gemv())
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and layer.weight.dtype == torch.bfloat16
            and (bias is None or bias.dtype == torch.bfloat16)
            and not layer.weight.requires_grad
            and (bias is None or not bias.requires_grad)
        ):
            if torch.compiler.is_compiling():
                # The m-dependent kernel heuristic would guard on the symbolic
                # token dim under Dynamo and recompile per shape bucket; the
                # opaque op resolves it at runtime with concrete shapes,
                # keeping the per-shape kernel choice.
                return bf16_gemm_dispatch(x, layer.weight, bias)
            return _bf16_gemm_dispatch_impl(x, layer.weight, bias)

        # SM12x auto path; hopper_bf16_gemv is the opt-in gemv backend's 1-row kernel.
        if _sm120_pdl_gemv_eligible(x, layer.weight, bias, layer):
            return sm120_pdl_gemv(x, layer.weight)
        if _sm12x_bf16_gemv_eligible(x, layer.weight, bias):
            return _sm12x_bf16_gemv(x, layer.weight, bias)
        if bias is not None:
            # RowParallelLinear holds its bias on TP rank 0 only, and FlashInfer
            # syncs each tuning call across TP ranks.
            _bf16_low_m_autotune(x, layer.weight, bias)
        return F.linear(x, layer.weight, bias)

    def apply_with_addend(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        addend: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run an inference-only BF16 linear and add ``addend`` to the result.

        Only the cuBLAS route accumulates through the GEMM beta input,
        returning ``addend`` itself; the other routes add separately,
        leaving it untouched. Callers must treat it as consumed either way.
        """
        if _can_accumulate_into_addend(
            weight=layer.weight, x=x, addend=addend, bias=bias
        ):
            return _bf16_gemm_dispatch_impl(x, layer.weight, bias, addend=addend)
        return self.apply(layer, x, bias).add_(addend)

    def apply_into(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        output: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Run an inference-only BF16 linear into caller-owned storage."""
        if (
            x.ndim == 2
            and output.dtype == torch.bfloat16
            and output.is_contiguous()
            and output.shape == (x.shape[0], layer.weight.shape[0])
            and _bf16_low_m_autotune(x, layer.weight, bias, out=output) is not None
        ):
            return output
        if (
            _enable_bf16_splitk_gemm
            and bias is None
            and x.is_cuda
            and x.ndim == 2
            and x.dtype == torch.bfloat16
            and layer.weight.dtype == torch.bfloat16
            and output.dtype == torch.bfloat16
            and output.is_contiguous()
            and output.shape == (x.shape[0], layer.weight.shape[0])
            and not layer.weight.requires_grad
            and use_bf16_splitk_gemm(
                x.shape[0], layer.weight.shape[0], layer.weight.shape[1]
            )
        ):
            return _bf16_splitk_gemm_out(x, layer.weight, None, output)
        if (
            get_bf16_gemm_backend().is_cutedsl()
            and x.is_cuda
            and x.ndim == 2
            and x.dtype == torch.bfloat16
            and layer.weight.dtype == torch.bfloat16
            and output.dtype == torch.bfloat16
            and output.is_contiguous()
            and output.shape == (x.shape[0], layer.weight.shape[0])
            and (bias is None or bias.dtype == torch.bfloat16)
            and not layer.weight.requires_grad
            and (bias is None or not bias.requires_grad)
            and _use_cutedsl_bf16_gemm(
                x.shape[0], layer.weight.shape[0], layer.weight.shape[1]
            )
        ):
            from sglang.kernels.ops.gemm.cutedsl_bf16_gemm import (
                cutedsl_bf16_gemm_out,
            )

            return cutedsl_bf16_gemm_out(x, layer.weight, output, bias)

        if x.ndim != 2:
            raise ValueError("caller-owned linear output currently requires a 2D input")
        if output.shape != (x.shape[0], layer.weight.shape[0]):
            raise ValueError(
                f"linear output has shape {output.shape}, expected "
                f"{(x.shape[0], layer.weight.shape[0])}"
            )
        if _use_aiter and bias is None and a16w16_into(x, layer.weight, output):
            return output
        if _sm120_pdl_gemv_eligible(
            x, layer.weight, layer=layer
        ) and _sm12x_bf16_gemv_writes(output, x, layer.weight, torch.bfloat16):
            sm120_pdl_gemv(x, layer.weight, out=output)
        elif _sm12x_bf16_gemv_eligible(x, layer.weight) and _sm12x_bf16_gemv_writes(
            output, x, layer.weight, torch.bfloat16
        ):
            _sm12x_bf16_gemv(x, layer.weight, out=output)
        else:
            torch.mm(x, layer.weight.t(), out=output)
        if bias is not None:
            output.add_(bias)
        return output


def _use_xpu_moe_ld_padding() -> bool:
    """Whether MoE expert weights should get a padded row stride for XPU.

    is_xpu() only tells us an XPU exists on this machine, not that the weights
    being created land on it -- this can be true while serving on CPU/CUDA.
    create_weights takes no device argument and allocates under the model
    loader's ambient device context, so check that context too: padding a
    non-XPU weight would make it non-contiguous for no benefit, and other
    backends' MoE kernels expect contiguous expert tensors.

    The Triton path stores B transposed and does not read a row stride, so it
    is excluded even on XPU (--moe-runner-backend triton).
    """
    return (
        is_xpu()
        and not get_moe_runner_backend().is_triton()
        and torch.get_default_device().type == "xpu"
    )


def _empty_xpu_moe_expert_weight(
    num_experts: int,
    n_dim: int,
    k_dim: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Allocate an [E, N, K] XPU expert weight, over-allocating K when padding
    its row stride would avoid L3 set aliasing.

    Some K dims (3072, 7168 in bf16) put every weight row in the same handful
    of L3 sets, which throttles the grouped GEMM's B loads. Over-allocating K
    and returning a narrowed view keeps the logical [E, N, K] shape (so the
    weight loader is unchanged) while giving the rows a non-aliasing stride.
    The Xe20 grouped GEMM reads B's row stride from the tensor, so the padding
    is transparent to it.

    Callers must have checked _use_xpu_moe_ld_padding() first. K dims that are
    already well distributed get no padding and allocate normally.
    """
    pad = xpu_moe_ld_padding_elems(k_dim, dtype.itemsize)
    if pad == 0:
        return torch.empty(num_experts, n_dim, k_dim, dtype=dtype)
    # The view is non-contiguous; only the K slice is ever read or written.
    return torch.empty(num_experts, n_dim, k_dim + pad, dtype=dtype)[:, :, :k_dim]


# The two fused expert weights that the flashinfer TRT-LLM BF16 path rewrites
# into block layout, and the tile geometry it rewrites them with.
_FUSED_EXPERT_WEIGHT_NAMES = ("w13_weight", "w2_weight")
_TRTLLM_BF16_EPILOGUE_TILE_M = 128
_TRTLLM_BF16_BLOCK_K = 128


def _fused_expert_weight_name(weight_name: str) -> Optional[str]:
    """Map a checkpoint-side weight name to the fused expert parameter it loads."""
    for param_name in _FUSED_EXPERT_WEIGHT_NAMES:
        if weight_name.endswith(f".experts.{param_name}"):
            return param_name
    return None


class UnquantizedFusedMoEMethod(FusedMoEMethodBase, BaseFusedOp):
    """MoE method without quantization."""

    def __init__(
        self,
        use_flashinfer_trtllm_moe: bool = False,
        use_deep_gemm: bool = False,
    ):
        super().__init__()
        # The configured MoE runner of the layer this method is built for.
        self._configured_runner_backend = get_moe_runner_backend()
        self.use_flashinfer_cutlass = (
            self._configured_runner_backend.is_flashinfer_cutlass()
        )
        self.with_bias = False
        self.use_flashinfer_trtllm_moe = use_flashinfer_trtllm_moe
        self.use_deep_gemm = use_deep_gemm
        if _use_aiter and _skip_aiter_unquant and get_moe_runner_backend().is_aiter():
            raise ValueError(
                "--moe-runner-backend aiter is batch-size dependent and cannot be "
                "combined with --enable-deterministic-inference on gfx95"
            )
        self._cache_permute_indices = dict({})
        self.runner: Optional[MoeRunner] = None
        self._aiter_runner: Optional[MoeRunner] = None
        # Set by process_weights_after_loading when w13 rows are permuted to
        # interleave gate/up for the fused swiglu up-GEMM epilogue.
        self.w13_swiglu_interleaved = False
        self.use_flashinfer_batch_invariant = False
        self._w13_bi_interleaved = False
        self._w13_bi_pending_post_load = False
        self._w13_bi_lock = threading.Lock()

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        with_bias: bool = False,
        **extra_weight_attrs,
    ):
        self.with_bias = with_bias

        config = layer.moe_runner_config
        bias_dtype = torch.float32
        if _is_mlu and not self._configured_runner_backend.is_triton():
            # Defer the import until TopK and the MoE package are initialized.
            from sglang.srt.layers.moe.moe_runner.mlu import MLURunnerCore

            reason = MLURunnerCore.unsupported_reason(config)
            if reason is None:
                # TMO group_gemm requires the bias and output to have the same dtype.
                config.runner_backend = MoeRunnerBackend.MLU
                bias_dtype = params_dtype
            elif self._configured_runner_backend.is_mlu():
                raise NotImplementedError(reason)

        # XPU only: the sgl-kernel-xpu grouped GEMM honours the weights' row
        # stride, so it can be padded to dodge L3 set aliasing on unlucky K
        # dims. Every other device allocates plainly, exactly as before.
        pad_ld_for_xpu = _use_xpu_moe_ld_padding()

        # Fused gate_up_proj (column parallel)
        w13_up_dim = (
            2 * intermediate_size_per_partition
            if layer.moe_runner_config.is_gated
            else intermediate_size_per_partition
        )
        w13_weight_n, w13_weight_k = (w13_up_dim, hidden_size)
        if getattr(layer, "_has_host_backed_weights", False):
            w13_weight_data = allocate_host_backed_weight(
                layer,
                "w13_weight",
                (num_experts, w13_weight_n, w13_weight_k),
                dtype=params_dtype,
            )
        elif pad_ld_for_xpu:
            w13_weight_data = _empty_xpu_moe_expert_weight(
                num_experts, w13_weight_n, w13_weight_k, params_dtype
            )
        else:
            w13_weight_data = torch.empty(
                num_experts, w13_weight_n, w13_weight_k, dtype=params_dtype
            )
        w13_weight = torch.nn.Parameter(w13_weight_data, requires_grad=False)
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        if self.with_bias:
            w13_weight_bias = torch.nn.Parameter(
                torch.empty(num_experts, w13_up_dim, dtype=bias_dtype),
                requires_grad=False,
            )
            layer.register_parameter("w13_weight_bias", w13_weight_bias)
            set_weight_attrs(w13_weight_bias, extra_weight_attrs)

        # down_proj (row parallel)
        w2_weight_n, w2_weight_k = (
            hidden_size,
            intermediate_size_per_partition,
        )
        if getattr(layer, "_has_host_backed_weights", False):
            w2_weight_data = allocate_host_backed_weight(
                layer,
                "w2_weight",
                (num_experts, w2_weight_n, w2_weight_k),
                dtype=params_dtype,
            )
        elif pad_ld_for_xpu:
            w2_weight_data = _empty_xpu_moe_expert_weight(
                num_experts, w2_weight_n, w2_weight_k, params_dtype
            )
        else:
            w2_weight_data = torch.empty(
                num_experts, w2_weight_n, w2_weight_k, dtype=params_dtype
            )
        w2_weight = torch.nn.Parameter(w2_weight_data, requires_grad=False)
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        if self.with_bias:
            w2_weight_bias = torch.nn.Parameter(
                torch.empty(num_experts, hidden_size, dtype=bias_dtype),
                requires_grad=False,
            )
            layer.register_parameter("w2_weight_bias", w2_weight_bias)
            set_weight_attrs(w2_weight_bias, extra_weight_attrs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if (
            aiter_unquantized_moe_preshuffle_enabled()
            and self._aiter_ck_moe_supported(layer)
            and not layer._skip_aiter_moe_shuffle
        ):
            copy_or_rebind_param(
                layer, "w13_weight", shuffle_weight(layer.w13_weight.data, (16, 16))
            )
            # copy_or_rebind_param copies the shuffled data into the existing
            # Parameter, which drops the is_shuffled marker set by shuffle_weight.
            # aiter.fused_moe uses it to select the preshuffled MoE kernels.
            layer.w13_weight.is_shuffled = True
            torch.cuda.empty_cache()
            copy_or_rebind_param(
                layer, "w2_weight", shuffle_weight(layer.w2_weight.data, (16, 16))
            )
            layer.w2_weight.is_shuffled = True
            torch.cuda.empty_cache()

        # Pack weight for get better performance on CPU
        if _is_cpu and _is_cpu_amx_available:
            _amx_process_weight_after_loading(layer, ["w13_weight", "w2_weight"])
            if hasattr(layer, "w13_weight_bias"):
                layer.w13_weight_bias = Parameter(
                    layer.w13_weight_bias.float(), requires_grad=False
                )
            if hasattr(layer, "w2_weight_bias"):
                layer.w2_weight_bias = Parameter(
                    layer.w2_weight_bias.float(), requires_grad=False
                )

        if (
            self.use_deep_gemm
            and layer.w13_weight.dtype == torch.bfloat16
            and (get_moe_a2a_backend().is_deepep() or get_moe_a2a_backend().is_pplx())
            and not _is_npu
            and not _is_hip
            and hasattr(layer, "dispatcher")
        ):
            layer.dispatcher.set_quant_config({"dispatcher_output_dtype": "bf16"})

        if get_moe_a2a_backend().is_mori() and hasattr(layer, "dispatcher"):
            # Resolve MORI dtype overrides and build the EPv2 op before KV cache sizing.
            layer.dispatcher.set_quant_config({"weight_dtype": layer.w13_weight.dtype})

        if self.use_flashinfer_cutlass:
            from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
                materialize_swiglu_params_for_cutlass,
            )

            layer._cutlass_swiglu_params = materialize_swiglu_params_for_cutlass(
                layer.moe_runner_config,
                int(layer.num_local_experts),
                layer.w13_weight.device,
            )

        self._maybe_apply_flashinfer_trtllm_bf16_block_layout(layer)
        if self.use_flashinfer_trtllm_moe:
            config = layer.moe_runner_config
            swiglu_limit = config.swiglu_limit
            if (
                swiglu_limit is not None
                and config.activation == "silu"
                and config.is_gated
                and not hasattr(layer, "_flashinfer_trtllm_gemm1_clamp_limit")
            ):
                clamp_limit = layer.w13_weight.new_full(
                    (layer.num_local_experts,), swiglu_limit, dtype=torch.float32
                )
                # Keep the configured limit when resetting weights for validation.
                clamp_limit._skip_weight_check = True
                # Memory saver restores buffers in place for CUDA graph replay.
                layer.register_buffer(
                    "_flashinfer_trtllm_gemm1_clamp_limit",
                    clamp_limit,
                    persistent=False,
                )

        if _is_npu:
            # The kernels set the dispatcher output dtype themselves -- they are
            # the ones that know what their gmms expect. NPUUnquantMoEMethod
            # already sets bf16 here, and hardcoding it a second time would
            # clobber a subclass that attached a quantized kernel instead.
            layer.w13_kernel.process_weights_after_loading(layer, "w13")
            layer.w2_kernel.process_weights_after_loading(layer, "w2")

        if self.use_flashinfer_batch_invariant and layer.moe_runner_config.is_gated:
            with self._w13_bi_lock:
                if not self._w13_bi_interleaved:
                    from sglang.srt.layers.moe.moe_runner.flashinfer_batch_invariant import (
                        interleave_w13_gate_up_inplace,
                    )

                    interleave_w13_gate_up_inplace(layer.w13_weight.data)
                    self._w13_bi_interleaved = True
                self._w13_bi_pending_post_load = False

        self._maybe_interleave_w13_for_fused_swiglu(layer)
        from sglang.srt.layers.moe.gluon_backend import prepare_gluon_moe_weights

        prepare_gluon_moe_weights(layer)
        return

    def _maybe_interleave_w13_for_fused_swiglu(self, layer: torch.nn.Module) -> None:
        """Permute W13 rows so the triton up-GEMM epilogue can apply the SwiGLU.

        Interleaving puts both operands of ``silu(gate) * up`` in adjacent
        columns of one output tile, so the epilogue can apply the activation
        in-register and store half width -- removing ``intermediate_cache1``
        and the activation launch per MoE layer. Value-neutral: each output
        column is an independent dot product.

        The gate stays conservative because only the fused epilogue understands
        the permuted layout -- every consumer reading W13 or the pre-activation
        buffer in halves layout is excluded here rather than trapped later
        (notably LoRA, whose gate_up delta targets the buffer this eliminates).
        """
        if not envs.SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED.get():
            return

        moe_runner_config = layer.moe_runner_config
        runner_backend = self.get_moe_runner_backend(layer)
        if not (
            _is_cuda
            and runner_backend is not None
            and runner_backend.is_triton()
            and get_moe_a2a_backend().is_none()
            and not self.with_bias
            and layer.w13_weight.dtype == torch.bfloat16
            and moe_runner_config.activation == "silu"
            and moe_runner_config.is_gated
            and moe_runner_config.gemm1_alpha is None
            and moe_runner_config.gemm1_clamp_limit is None
            and moe_runner_config.swiglu_limit is None
            and not moe_runner_config.apply_router_weight_on_input
            # The LoRA MoE hooks read and write the full-width pre-activation
            # buffer in halves layout; both assumptions break here.
            and not get_lora().enable_lora
            and not get_lora().lora_paths
            # EPLB rearranges experts by copying checkpoint-layout weights in.
            and not get_exec().moe.enable_eplb
        ):
            return

        w13 = layer.w13_weight.data
        inter = w13.shape[1] // 2
        idx = torch.empty(w13.shape[1], dtype=torch.long, device=w13.device)
        idx[0::2] = torch.arange(0, inter, device=w13.device)
        idx[1::2] = torch.arange(inter, 2 * inter, device=w13.device)
        # Per-expert, to cap the gather temporary at one expert's slice.
        for e in range(w13.shape[0]):
            w13[e] = w13[e][idx]
        self.w13_swiglu_interleaved = True
        logger.info_once(
            "Interleaved w13 gate/up: the SwiGLU is applied by the MoE up-GEMM epilogue."
        )

    def _maybe_apply_flashinfer_trtllm_bf16_block_layout(
        self, layer: torch.nn.Module
    ) -> None:
        """Pack canonical BF16 expert weights; already-blocked weights stay intact."""
        if not self.use_flashinfer_trtllm_moe:
            return

        # Colocated offloading can release the cached GPU indices' backing memory.
        self._cache_permute_indices.clear()
        for name, param in (
            ("w13_weight", layer.w13_weight),
            ("w2_weight", layer.w2_weight),
        ):
            if tuple(param.data.shape) == self._canonical_expert_weight_shape(
                layer, name
            ):
                self._apply_trtllm_bf16_block_layout(layer, param, name)

    def _trtllm_bf16_row_permutation(
        self, layer: torch.nn.Module, param_name: str, expert_tile: torch.Tensor
    ) -> torch.Tensor:
        """flashinfer's row permutation for one expert tile, viewed as uint8."""
        from flashinfer.fused_moe.core import (
            _maybe_get_cached_w3_w1_permute_indices,
            get_w2_permute_indices_with_cache,
        )

        if param_name == "w13_weight":
            # w1 and w3 have been swapped, so we don't need do that here
            return _maybe_get_cached_w3_w1_permute_indices(
                self._cache_permute_indices,
                expert_tile,
                _TRTLLM_BF16_EPILOGUE_TILE_M,
                is_gated_act_gemm=layer.moe_runner_config.is_gated,
            )
        return get_w2_permute_indices_with_cache(
            self._cache_permute_indices,
            expert_tile,
            _TRTLLM_BF16_EPILOGUE_TILE_M,
        )

    def _apply_trtllm_bf16_block_layout(
        self, layer: torch.nn.Module, param: torch.nn.Parameter, param_name: str
    ) -> None:
        """Canonical -> block layout, in place, for one fused expert weight."""
        from flashinfer.fused_moe.core import convert_to_block_layout

        canonical_expert_shape = param.data[0].shape
        blocked_expert_shape = None
        for i in range(layer.num_local_experts):
            permute_indices = self._trtllm_bf16_row_permutation(
                layer, param_name, param.data[i].view(torch.uint8)
            )
            tile = (
                param.data[i]
                .clone()
                .view(torch.uint8)[permute_indices.to(param.data.device)]
                .contiguous()
            )
            tile = convert_to_block_layout(tile, _TRTLLM_BF16_BLOCK_K)
            blocked_expert_shape = tile.view(torch.bfloat16).shape
            param.data[i] = (
                tile.view(torch.bfloat16).contiguous().reshape(canonical_expert_shape)
            )

        param.data = param.data.reshape(layer.num_local_experts, *blocked_expert_shape)

    def _restore_trtllm_bf16_canonical_layout(
        self, layer: torch.nn.Module, param: torch.nn.Parameter, param_name: str
    ) -> None:
        """Undo the block/row permutations in place, preserving untouched experts."""
        canonical_shape = self._canonical_expert_weight_shape(layer, param_name)
        blocked_expert_shape = tuple(param.data[0].shape)
        param.data = param.data.reshape(canonical_shape)

        inverse_indices = None
        for i in range(layer.num_local_experts):
            blocked = param.data[i].reshape(blocked_expert_shape).view(torch.uint8)
            rows = blocked.shape[1]
            tile = blocked.permute(1, 0, 2).contiguous().reshape(rows, -1)
            if inverse_indices is None:
                # Keyed on tile shape, identical for every expert: invert once.
                permute_indices = self._trtllm_bf16_row_permutation(
                    layer, param_name, tile
                ).to(tile.device)
                # argsort only inverts a bijection. It is one today; fail loudly
                # rather than silently scrambling rows if that ever changes.
                if not torch.equal(
                    permute_indices.sort().values,
                    torch.arange(permute_indices.numel(), device=tile.device),
                ):
                    raise RuntimeError(
                        f"flashinfer TRT-LLM row permutation for {param_name} is "
                        "not a bijection, so the block layout cannot be undone "
                        "for a weight update."
                    )
                inverse_indices = torch.argsort(permute_indices)
            param.data[i] = (
                tile[inverse_indices]
                .contiguous()
                .view(torch.bfloat16)
                .reshape(canonical_shape[1:])
            )

    def _canonical_expert_weight_shape(
        self, layer: torch.nn.Module, param_name: str
    ) -> Optional[tuple]:
        """The shape ``create_weights`` allocated for a fused expert weight."""
        if param_name == "w13_weight":
            w13_rows = (
                2 * layer.intermediate_size_per_partition
                if layer.moe_runner_config.is_gated
                else layer.intermediate_size_per_partition
            )
            return (layer.num_local_experts, w13_rows, layer.hidden_size)
        if param_name == "w2_weight":
            return (
                layer.num_local_experts,
                layer.hidden_size,
                layer.intermediate_size_per_partition,
            )
        return None

    def restore_weights_before_loading(self, layer: torch.nn.Module) -> None:
        """Restore canonical destinations for loader-free P2P/RDMA refits."""
        if self.use_flashinfer_batch_invariant and layer.moe_runner_config.is_gated:
            with self._w13_bi_lock:
                if self._w13_bi_interleaved:
                    from sglang.srt.layers.moe.moe_runner.flashinfer_batch_invariant import (
                        restore_w13_gate_up_inplace,
                    )

                    restore_w13_gate_up_inplace(layer.w13_weight.data)
                    self._w13_bi_interleaved = False
                self._w13_bi_pending_post_load = True

        if not self.use_flashinfer_trtllm_moe:
            return

        self._cache_permute_indices.clear()
        for name, param in (
            ("w13_weight", layer.w13_weight),
            ("w2_weight", layer.w2_weight),
        ):
            if tuple(param.data.shape) != self._canonical_expert_weight_shape(
                layer, name
            ):
                self._restore_trtllm_bf16_canonical_layout(layer, param, name)

    def maybe_restore_flashinfer_bi_w13_for_load(
        self,
        layer: torch.nn.Module,
        param: torch.nn.Parameter,
    ) -> None:
        """Restore ``[gate; up]`` row order before a weight load writes ``w13_weight``."""
        if (
            not self.use_flashinfer_batch_invariant
            or not layer.moe_runner_config.is_gated
            or param is not layer.w13_weight
        ):
            return
        with self._w13_bi_lock:
            if self._w13_bi_interleaved:
                from sglang.srt.layers.moe.moe_runner.flashinfer_batch_invariant import (
                    restore_w13_gate_up_inplace,
                )

                restore_w13_gate_up_inplace(layer.w13_weight.data)
                self._w13_bi_interleaved = False
            self._w13_bi_pending_post_load = True

    def maybe_restore_flashinfer_trtllm_bf16_weight_shape_for_load(
        self,
        layer: torch.nn.Module,
        param: torch.nn.Parameter,
        weight_name: str,
    ) -> None:
        """Restore checkpoint layout for both routed and non-routed TRT-LLM backends."""
        if not self.use_flashinfer_trtllm_moe:
            return

        param_name = _fused_expert_weight_name(weight_name)
        if param_name is None:
            return

        expected_shape = self._canonical_expert_weight_shape(layer, param_name)
        if tuple(param.data.shape) == expected_shape:
            return

        expected_numel = expected_shape[0] * expected_shape[1] * expected_shape[2]
        if param.data.numel() != expected_numel:
            raise RuntimeError(
                f"Cannot restore flashinfer TRT-LLM BF16 MoE weight shape for {weight_name}: "
                f"current shape={tuple(param.data.shape)}, expected shape={expected_shape}."
            )

        self._cache_permute_indices.clear()
        self._restore_trtllm_bf16_canonical_layout(layer, param, param_name)

    def _aiter_ck_moe_unsupported_reason(self, layer) -> Optional[str]:
        # aiter's only gfx1250 MoE kernel takes MXFP4 weights with gate/up interleaved.
        if is_gfx1250_supported():
            return "aiter has no bf16 fused-MoE kernel on gfx1250"

        # aiter CK fused-MoE requires intermediate_size_per_partition to be 128-aligned
        # (GemmSpec=Default; otherwise CK raises "not support this GEMM problem").
        if layer.intermediate_size_per_partition % 128 != 0:
            return (
                "intermediate_size_per_partition="
                f"{layer.intermediate_size_per_partition} is not 128-aligned"
            )

        if not is_gfx95_supported():
            return None

        cfg = layer.moe_runner_config
        wants_swiglu_oai = (
            cfg.gemm1_alpha is not None or cfg.gemm1_clamp_limit is not None
        )
        if wants_swiglu_oai:
            return (
                f"activation={cfg.activation} with gemm1_alpha={cfg.gemm1_alpha} / "
                f"gemm1_clamp_limit={cfg.gemm1_clamp_limit} (SwiGLU-OAI) is not "
                "implemented by the aiter CK bf16 fused-MoE kernels"
            )
        return None

    def _aiter_ck_moe_supported(self, layer) -> bool:
        return self._aiter_ck_moe_unsupported_reason(layer) is None

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        use_sail_deepgemm_for_a2a = False
        use_sail_deepgemm_for_auto = False
        if is_sail() and deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM:
            from sglang.srt.hardware_backend.sail.moe.deepgemm_moe import (
                select_unquantized_deepgemm_routes,
            )

            use_sail_deepgemm_for_a2a, use_sail_deepgemm_for_auto = (
                select_unquantized_deepgemm_routes(
                    moe_runner_config,
                    with_bias=self.with_bias,
                    explicit_deepgemm=self.use_deep_gemm,
                    runner_backend=get_moe_runner_backend(),
                    a2a_backend=get_moe_a2a_backend(),
                    warn=logger.warning_once,
                )
            )
        if _is_mlu:
            # TopK folds routed scaling into the weights for both MLU runners.
            self.fuse_routed_scaling_factor_in_topk = True
            moe_runner_config.routed_scaling_factor = None

        if use_sail_deepgemm_for_a2a:
            backend = MoeRunnerBackend.DEEP_GEMM
        elif self.use_flashinfer_trtllm_moe:
            backend = (
                MoeRunnerBackend.FLASHINFER_TRTLLM_ROUTED
                if get_moe_runner_backend().is_flashinfer_trtllm_routed()
                else MoeRunnerBackend.FLASHINFER_TRTLLM
            )
        elif self.use_flashinfer_cutlass:
            import sglang.srt.layers.moe.moe_runner.flashinfer_cutlass  # noqa: F401

            backend = MoeRunnerBackend.FLASHINFER_CUTLASS
        elif get_moe_runner_backend().is_flashinfer_batch_invariant():
            from sglang.srt.layers.moe.moe_runner.flashinfer_batch_invariant import (
                DIRECT_WEIGHT_UPDATE_ERROR,
                flashinfer_bi_bf16_layer_unsupported_reason,
            )

            reason = flashinfer_bi_bf16_layer_unsupported_reason(
                moe_runner_config=moe_runner_config,
                with_bias=self.with_bias,
                device=layer.w13_weight.device,
            )
            if reason is None:
                self.use_flashinfer_batch_invariant = True
                if moe_runner_config.is_gated:
                    layer._direct_weight_update_error = DIRECT_WEIGHT_UPDATE_ERROR
                backend = MoeRunnerBackend.FLASHINFER_BATCH_INVARIANT
            elif is_moe_runner_backend_explicit(
                MoeRunnerBackend.FLASHINFER_BATCH_INVARIANT
            ):
                raise ValueError(
                    "--moe-runner-backend flashinfer_batch_invariant cannot serve "
                    f"this MoE layer: {reason}"
                )
            else:
                logger.warning_once(
                    f"FlashInfer batch-invariant MoE does not support this layer "
                    f"({reason}); falling back to the triton MoE runner."
                )
                backend = MoeRunnerBackend.TRITON
        elif self.use_deep_gemm:
            backend = MoeRunnerBackend.DEEP_GEMM
        elif _is_npu:
            layer.w13_kernel = NPUUnquantMoEMethod()
            layer.w2_kernel = NPUUnquantMoEMethod()
            moe_runner_config.layer = layer
            backend = MoeRunnerBackend.ASCEND
        elif use_sail_deepgemm_for_auto and get_moe_runner_backend().is_auto():
            backend = MoeRunnerBackend.DEEP_GEMM
        elif moe_runner_config.runner_backend is MoeRunnerBackend.MLU:
            backend = MoeRunnerBackend.MLU
        else:
            backend = MoeRunnerBackend.TRITON
        self.runner = MoeRunner(backend, moe_runner_config)

        # aiter CK fused-MoE only supports some shapes / activations; else use triton.
        self._aiter_runner: Optional[MoeRunner] = None
        if (
            _use_aiter
            and not _skip_aiter_unquant
            and (
                get_moe_runner_backend().is_auto()
                or get_moe_runner_backend().is_aiter()
            )
            and get_moe_a2a_backend().supports_aiter()
        ):
            reason = self._aiter_ck_moe_unsupported_reason(layer)
            if reason is None:
                self._aiter_runner = MoeRunner(
                    MoeRunnerBackend.AITER, moe_runner_config
                )
            elif get_moe_runner_backend().is_aiter():
                raise ValueError(
                    f"moe_runner_backend=aiter is not supported: {reason}; "
                    "use --moe-runner-backend triton."
                )
            else:
                logger.warning_once(
                    f"aiter CK fused-MoE does not support this layer: {reason}; "
                    "using triton MoE runner."
                )

    def get_moe_runner_backend(self, layer):
        runner = self._aiter_runner if self._aiter_runner is not None else self.runner
        return runner.runner_backend if runner is not None else None

    @property
    def load_up_proj_weight_first(self) -> bool:
        # FlashInfer CUTLASS kernel assumes [Up, Gate] Proj as W13
        return self.use_flashinfer_cutlass

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        return self.forward(
            layer=layer,
            dispatch_output=dispatch_output,
        )

    # forward_native is aliased to forward_cpu at the end of the class body
    # (pre-existing behavior); under torch.compile the dedicated
    # fused_moe_forward_native is installed instead via this hook.
    def _torch_compile_forward(self, num_tokens: int) -> Optional[Callable]:
        # torch.compile on this layer only pays off at bs=1; keep the
        # optimized dispatch otherwise. flashinfer_batch_invariant stores w13
        # in 8-row interleaved layout and must keep its batch-invariant runner
        # at bs=1 too.
        if num_tokens == 1 and not self.use_flashinfer_batch_invariant:
            # Keep Triton for layers the native path cannot represent, such as
            # ungated SiLU or input weighting. It also ignores biases and EP routes.
            if _is_mlu and (
                self.runner.runner_backend.is_triton()
                or self.moe_runner_config.moe_ep_size > 1
                or self.with_bias
            ):
                return None

            from sglang.srt.layers.moe.fused_moe_native import (
                fused_moe_forward_native,
            )

            return fused_moe_forward_native
        return None

    def forward_cuda(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        x = dispatch_output.hidden_states

        backend = self.runner.runner_backend
        if backend.is_deep_gemm():
            w13_weight = layer.w13_weight
            w2_weight = layer.w2_weight
            from sglang.srt.layers.moe.moe_runner.deep_gemm import DeepGemmMoeQuantInfo

            # Only use_fp8=False when SGLANG_DEEPEP_BF16_DISPATCH is true,
            # otherwise use_fp8=True for FP8 dispatch path
            use_fp8 = not envs.SGLANG_DEEPEP_BF16_DISPATCH.get()
            quant_info = DeepGemmMoeQuantInfo(
                w13_weight=w13_weight,
                w2_weight=w2_weight,
                use_fp8=use_fp8,
            )
            return self.runner.run(dispatch_output, quant_info)
        elif self.use_flashinfer_cutlass:
            from sglang.srt.layers.moe.moe_runner.flashinfer_cutlass import (
                FlashInferCutlassMoeQuantInfo,
            )

            swiglu_alpha, swiglu_beta, swiglu_limit = layer._cutlass_swiglu_params
            quant_info = FlashInferCutlassMoeQuantInfo(
                quant_type="bf16",
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                output_dtype=x.dtype,
                swiglu_alpha=swiglu_alpha,
                swiglu_beta=swiglu_beta,
                swiglu_limit=swiglu_limit,
                apply_routed_scaling_factor=not layer.should_fuse_routed_scaling_factor_in_topk,
            )
            return self.runner.run(dispatch_output, quant_info)
        elif self.use_flashinfer_trtllm_moe:
            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                FlashInferTrtllmBf16MoeQuantInfo,
            )

            quant_info = FlashInferTrtllmBf16MoeQuantInfo(
                gemm1_weights=layer.w13_weight,
                gemm2_weights=layer.w2_weight,
                global_num_experts=layer.num_experts,
                local_expert_offset=layer.moe_ep_rank * layer.num_local_experts,
                gemm1_clamp_limit=getattr(
                    layer, "_flashinfer_trtllm_gemm1_clamp_limit", None
                ),
            )
            return self.runner.run(dispatch_output, quant_info)
        elif self.use_flashinfer_batch_invariant:
            if self._w13_bi_pending_post_load:
                raise RuntimeError(
                    "flashinfer_batch_invariant gated W13 weights are in canonical "
                    "[gate; up] order after a weight write; call end_weight_update() "
                    "or process_weights_after_loading() before running forward."
                )
            from sglang.srt.layers.moe.moe_runner.flashinfer_batch_invariant import (
                FlashInferBatchInvariantMoeQuantInfo,
            )

            quant_info = FlashInferBatchInvariantMoeQuantInfo(
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
            )
            return self.runner.run(dispatch_output, quant_info)
        else:
            if self._aiter_runner is not None:
                from sglang.srt.layers.moe.moe_runner.aiter import (
                    AiterMoeQuantInfo,
                    aiter_swiglu_oai_limit,
                )

                quant_info = AiterMoeQuantInfo(
                    w13_weight=layer.w13_weight,
                    w2_weight=layer.w2_weight,
                    expert_mask=layer.dispatcher.expert_mask_gpu,
                    swiglu_limit=aiter_swiglu_oai_limit(self.moe_runner_config) or 0.0,
                )
                return self._aiter_runner.run(dispatch_output, quant_info)

            quant_info = TritonMoeQuantInfo(
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                b13=getattr(layer, "w13_weight_bias", None),
                b2=getattr(layer, "w2_weight_bias", None),
                fuse_swiglu_interleaved=self.w13_swiglu_interleaved,
            )
            return self.runner.run(dispatch_output, quant_info)

    def forward_cpu(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output

        moe_runner_config = self.moe_runner_config

        if use_intel_amx_backend(layer):
            from sglang.srt.layers.moe.topk import apply_topk_weights_cpu

            topk_weights, topk_ids, _ = topk_output
            x, topk_weights = apply_topk_weights_cpu(
                moe_runner_config.apply_router_weight_on_input, topk_weights, x
            )
            output = torch.ops.sgl_kernel.fused_experts_cpu(
                x,
                layer.w13_weight,
                layer.w2_weight,
                topk_weights,
                topk_ids,
                False,  # inplace # See [Note] inplace should be False in fused_experts.
                CPUQuantMethod.UNQUANT,
                None,  # w1_scale
                None,  # w2_scale
                None,  # w1_zp
                None,  # w2_zp
                None,  # block_size
                getattr(layer, "w13_weight_bias", None),
                getattr(layer, "w2_weight_bias", None),
                layer.moe_runner_config.gemm1_alpha,
                (
                    layer.moe_runner_config.gemm1_clamp_limit
                    if layer.moe_runner_config.gemm1_clamp_limit is not None
                    else moe_runner_config.swiglu_limit
                ),
                True,  # is_vnni
                moe_runner_config.activation,  # activation
            )
            return StandardCombineInput(hidden_states=output)
        else:
            from sglang.srt.layers.moe.fused_moe_native import moe_forward_native

            output = moe_forward_native(
                layer,
                x,
                topk_output,
                moe_runner_config,
            )
            return StandardCombineInput(hidden_states=output)

    def get_triton_quant_info(self, layer: torch.nn.Module) -> TritonMoeQuantInfo:
        return TritonMoeQuantInfo(
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
            b13=getattr(layer, "w13_weight_bias", None),
            b2=getattr(layer, "w2_weight_bias", None),
            fuse_swiglu_interleaved=self.w13_swiglu_interleaved,
        )

    def forward_xpu(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output

        moe_runner_config = self.moe_runner_config
        assert moe_runner_config.activation in [
            "silu",
            "gelu",
            "gelu_tanh",  # Gemma 4 MoE (gelu_pytorch_tanh), e.g. DiffusionGemma.
            "relu2",  # Nemotron-H (NemotronHForCausalLM) uses squared-ReLU.
        ], f"activation = {moe_runner_config.activation} is not supported."

        backend = self.runner.runner_backend
        if not self._configured_runner_backend.is_triton():
            # sgl-kernel-xpu path
            from sgl_kernel import fused_experts

            # sgl-kernel-xpu's "gelu" is the tanh approximation (fused epilogue and
            # gelu_tanh_and_mul alike) and the kernel has no separate "gelu_tanh" name.
            kernel_activation = (
                "gelu"
                if moe_runner_config.activation == "gelu_tanh"
                else moe_runner_config.activation
            )

            topk_weights, topk_ids, _ = topk_output
            if moe_runner_config.apply_router_weight_on_input:
                x = x * topk_weights.to(x.dtype)
                topk_weights = torch.ones_like(topk_weights)
            # after the reset to 1, so dropped slots still end at weight 0
            topk_weights, topk_ids = route_dropped_experts_to_local(
                topk_weights=topk_weights,
                topk_ids=topk_ids,
                moe_runner_config=moe_runner_config,
            )
            output = fused_experts(
                x,
                layer.w13_weight,
                layer.w2_weight,
                topk_weights,
                topk_ids,
                b1=getattr(layer, "w13_weight_bias", None),
                b2=getattr(layer, "w2_weight_bias", None),
                activation=kernel_activation,
                routed_scaling_factor=moe_runner_config.routed_scaling_factor,
                gemm1_alpha=moe_runner_config.gemm1_alpha,
                gemm1_limit=moe_runner_config.gemm1_clamp_limit,
                swiglu_limit=moe_runner_config.swiglu_limit,
            )
            return StandardCombineInput(hidden_states=output)
        else:
            assert backend.is_triton()
            assert moe_runner_config.activation == "silu", (
                f"activation = {moe_runner_config.activation} is not supported \
            for Triton PATH, please drop --moe-runner-backend triton to use \
            the sgl-kernel-xpu path, which supports more activations."
            )

            quant_info = self.get_triton_quant_info(layer)
            return self.runner.run(dispatch_output, quant_info)

    def forward_npu(
        self,
        layer: torch.nn.Module,
        dispatch_output: DispatchOutput,
    ) -> CombineInput:

        return self.runner.run(dispatch_output, layer)

    def forward_tpu(self, *args, **kwargs) -> CombineInput:
        raise NotImplementedError("The TPU backend currently does not support MoE.")

    def forward_musa(self, *args, **kwargs) -> CombineInput:
        return self.forward_cuda(*args, **kwargs)

    def forward_mlu(
        self,
        layer: torch.nn.Module,
        dispatch_output: DispatchOutput,
    ) -> CombineInput:
        if self.runner.runner_backend.is_triton():
            return self.runner.run(
                dispatch_output=dispatch_output,
                quant_info=self.get_triton_quant_info(layer),
            )

        # MLU adapters import TopK, which also reaches this module during startup.
        from sglang.srt.layers.moe.moe_runner.mlu import MLUMoeQuantInfo, run_mlu_moe

        quant_info = MLUMoeQuantInfo(
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
            w13_weight_bias=getattr(layer, "w13_weight_bias", None),
            w2_weight_bias=getattr(layer, "w2_weight_bias", None),
        )
        return run_mlu_moe(
            runner=self.runner, dispatch_output=dispatch_output, quant_info=quant_info
        )

    forward_native = forward_cpu
