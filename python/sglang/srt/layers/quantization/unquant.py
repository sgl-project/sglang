from __future__ import annotations

import collections
import functools
import logging
from enum import Enum
from typing import TYPE_CHECKING, Callable, List, NamedTuple, Optional

logger = logging.getLogger(__name__)

import torch
import torch.nn.functional as F
from torch.nn.parameter import Parameter

from sglang.kernels.fused_op import BaseFusedOp
from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.environ import envs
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
from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo
from sglang.srt.layers.moe.utils import xpu_moe_ld_padding_elems
from sglang.srt.layers.quantization.base_config import (
    FusedMoEMethodBase,
    LinearMethodBase,
    QuantizeMethodBase,
)
from sglang.srt.layers.utils import copy_or_rebind_param
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.runtime_context import (
    get_exec,
    get_lora,
    get_platform,
)
from sglang.srt.utils import (
    cpu_has_amx_support,
    get_bool_env_var,
    get_device_core_count,
    is_cpu,
    is_cuda,
    is_gfx95_supported,
    is_gfx115_supported,
    is_hip,
    is_npu,
    is_xpu,
    use_intel_amx_backend,
)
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
_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and _is_hip
_is_gfx95 = _is_hip and is_gfx95_supported()
_is_gfx115 = _is_hip and is_gfx115_supported()
# AITER picks the GEMM kernel, tile and split-K by the number of tokens, so
# initialize_bf16_gemm_config sets this on gfx95 in deterministic mode and
# unquantized layers then skip AITER.
_skip_aiter_unquant = False

if _use_aiter:
    from aiter.ops.shuffle import shuffle_weight
    from aiter.ops.triton.gemm_a16w16 import gemm_a16w16 as _aiter_triton_a16w16
    from aiter.tuned_gemm import tgemm

# Route supported decode shapes that are absent from the tuned table.
_A16W16_TRITON_MAX_K = 2048
_A16W16_TRITON_MAX_M = 64
_A16W16_TRITON_NARROW_K = 512
_A16W16_TRITON_NARROW_K_MAX_M = 512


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
        and 0 < k <= _A16W16_TRITON_MAX_K
        and 0 < x.shape[0] <= max_m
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
_warp_splitk_tactic = None
_run_warp_splitk_dense = None
_mm_bf16 = None
_flashinfer_autotuner = None
_BF16_LOW_M_AUTOTUNE_MAX_M = 32

# GLM-5 TP4 decode on SM107 (Vera Rubin NVL72), the low-M path on SM107 instead of autotune;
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
_enable_bf16_splitk_heuristic = False
_enable_bf16_splitk_wide_m = False
_heuristic_warp_splitk_default_tactic = None
_run_heuristic_warp_splitk = None
_run_tgv_splitk = None
_run_tgv_splitk_partials = None


def use_bf16_splitk_gemm(m: int, n: int, k: int) -> bool:
    return (
        _use_sm107_splitk_tactics and (m, n, k) in _BF16_SM107_WARP_SPLITK_TUNED_TACTICS
    )


def prefer_bf16_splitk_over_fused_a(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Whether fused_qkv_a skips the fused_a JIT (M <= 16) for a split-K route:
    an SM107 tuned key, else the split-K heuristic."""
    if (
        _use_sm107_splitk_tactics
        and (x.shape[0], *weight.shape) in _BF16_SM107_FUSED_A_SPLITK_KEYS
    ):
        return True
    return isinstance(x, torch.Tensor) and (
        _bf16_splitk_heuristic_route_for(x, weight, None) is not None
    )


# SGLANG_ENABLE_BF16_SPLITK_GEMM_HEURISTIC: GLM-5.2 projections at attention TP 1,
# (N, K) -> M ranges where the routes below beat the image's route on VR (sm107)
# under CUDA-graph replay with cold weights; other (N, K, M) keep their route, and
# (M, N, K) in _BF16_SM107_WARP_SPLITK_TUNED_TACTICS keep that table's tactic.
_BF16_SPLITK_HEURISTIC_M_RANGES = {
    (2624, 6144): ((1, 128),),  # fused_qkv_a
    (6144, 16384): ((1, 128),),  # o_proj
    (6144, 12288): ((1, 128),),  # dense MLP down
    (4096, 2048): ((1, 32),),  # indexer wq_b
    (24576, 6144): ((33, 64), (128, 128)),  # dense MLP gate_up
}
_BF16_SPLITK_HEURISTIC_MAX_M = 128
# SGLANG_BF16_SPLITK_GEMM_WIDE_M: o_proj and dense MLP down above 128 rows, TGV with a
# 192-row token tile (tactic 29 = (64, 192, 5)), measured 25.3 / 20.5 us vs cuBLAS 34.2 / 28.0 at M 132.
_BF16_SPLITK_WIDE_M_RANGES = {
    (6144, 16384): ((129, 176),),  # o_proj
    (6144, 12288): ((129, 176),),  # dense MLP down
}
_BF16_SPLITK_WIDE_MAX_M = 176
_TGV_WIDE_LADDER = ((128, ((192, 29),)),)
# dense_bf16_gemm_warp_splitk serves M <= 32.
_BF16_WARP_SPLITK_MAX_M = 32
# TGV 2-CTA tactics by rows per CTA pair, as (cta_n, tactic id) with cta_n >= M:
# 23 = (64, 64, 9), 24 = (64, 128, 7), 27 = (128, 64, 5), 28 = (128, 128, 4).
_TGV_SPLITK_LADDER = (
    (128, ((64, 23), (128, 24))),
    (256, ((64, 27), (128, 28))),
)
_TGV_SPLIT_K_CHOICES = (8, 6, 4, 3, 2)
# Arbitrary; shorter K slices cannot hide the TGV pipeline fill.
_TGV_MIN_K_SLICE = 1024
# (N, K, kernel) already logged; one line each per process.
_bf16_splitk_heuristic_logged: set = set()


class Bf16SplitKRoute(NamedTuple):
    kernel: str  # "warp" or "tgv"
    tactic: object  # WarpSplitKTactic for "warp", a TGV tactic id for "tgv"
    split_k: int


def bf16_splitk_heuristic_route(
    m: int, n: int, k: int, num_sms: int, wide_m: bool = False
) -> Optional[Bf16SplitKRoute]:
    """For a listed (N, K) and M: warp split-K up to M = 32; above, TGV with one
    token tile covering M and K split over its batch axis while the grid fits
    one wave; else None."""
    wide = m > _BF16_SPLITK_HEURISTIC_MAX_M
    if wide and not wide_m:
        return None
    if not 1 <= m <= _BF16_SPLITK_WIDE_MAX_M or n % 16 or k % 256:
        return None
    m_ranges = (
        _BF16_SPLITK_WIDE_M_RANGES if wide else _BF16_SPLITK_HEURISTIC_M_RANGES
    ).get((n, k), ())
    if not any(m_lo <= m <= m_hi for m_lo, m_hi in m_ranges):
        return None
    if m <= _BF16_WARP_SPLITK_MAX_M:
        return Bf16SplitKRoute(kernel="warp", tactic=None, split_k=1)
    for pair_rows, tactics in _TGV_WIDE_LADDER if wide else _TGV_SPLITK_LADDER:
        ctas = 2 * -(n // -pair_rows)
        if ctas > num_sms:
            continue
        tactic = next(tactic for cta_n, tactic in tactics if cta_n >= m)
        split_k = next(
            (
                split_k
                for split_k in _TGV_SPLIT_K_CHOICES
                if (k // 128) % split_k == 0
                and k // split_k >= _TGV_MIN_K_SLICE
                and ctas * split_k <= num_sms
            ),
            1,
        )
        return Bf16SplitKRoute(kernel="tgv", tactic=tactic, split_k=split_k)
    return None


@functools.cache
def _resolve_bf16_splitk_heuristic_route(
    m: int, n: int, k: int
) -> Optional[Bf16SplitKRoute]:
    route = bf16_splitk_heuristic_route(
        m=m,
        n=n,
        k=k,
        num_sms=get_device_core_count(torch.cuda.current_device()),
        wide_m=_enable_bf16_splitk_wide_m,
    )
    if route is not None and route.kernel == "warp":
        try:
            route = route._replace(
                tactic=_heuristic_warp_splitk_default_tactic(m, n, k)
            )
        except ValueError:
            route = None
    if (
        route is not None
        and (n, k, route.kernel, route.tactic) not in _bf16_splitk_heuristic_logged
    ):
        _bf16_splitk_heuristic_logged.add((n, k, route.kernel, route.tactic))
        logger.info(f"BF16 split-K heuristic: M={m} N={n} K={k} -> {route}")
    return route


def _bf16_splitk_heuristic_route_for(
    x: torch.Tensor, weight: torch.Tensor, bias: Optional[torch.Tensor]
) -> Optional[Bf16SplitKRoute]:
    if not _enable_bf16_splitk_heuristic or bias is not None:
        return None
    # Both kernels read packed rows through 32-byte-aligned TMA/cp.async views.
    if not (x.is_contiguous() and weight.is_contiguous()):
        return None
    if x.data_ptr() % 32 or weight.data_ptr() % 32:
        return None
    m = x.numel() // x.shape[-1]
    return _resolve_bf16_splitk_heuristic_route(m, weight.shape[0], weight.shape[1])


def _bf16_splitk_heuristic_gemm(
    x: torch.Tensor, weight: torch.Tensor, route: Bf16SplitKRoute
) -> torch.Tensor:
    x_2d = x.view(-1, x.shape[-1])
    out = torch.empty((x_2d.shape[0], weight.shape[0]), dtype=x.dtype, device=x.device)
    if route.kernel == "warp":
        _run_heuristic_warp_splitk(
            a=x_2d, b=weight.T, out=out, pdl=True, tactic=route.tactic
        )
    else:
        _run_tgv_splitk(x_2d, weight, out, tactic=route.tactic, split_k=route.split_k)
    return out.view(*x.shape[:-1], weight.shape[0])


def bf16_linear_splitk_partials(
    layer: torch.nn.Module, x: torch.Tensor
) -> Optional[torch.Tensor]:
    """The FP32 partials [split_k, M, N] whose in-order sum is this BF16 linear's
    output, when its forward would take the TGV split-K heuristic route with
    split_k > 1; else None. The caller owns the sum."""
    weight = layer.weight
    if not (
        isinstance(layer.quant_method, UnquantizedLinearMethod)
        and layer.bias is None
        and not use_intel_amx_backend(layer)
        and not _use_aiter
        and (get_bf16_gemm_backend().is_cutedsl() or get_bf16_gemm_backend().is_gemv())
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and not weight.requires_grad
        and not torch.compiler.is_compiling()
    ):
        return None
    # The routes _bf16_gemm_dispatch_impl tries first: the low-M autotune serves
    # M <= 32 only, below any TGV route; the SM107 tuned table wins its keys.
    m, n, k = x.numel() // x.shape[-1], weight.shape[0], weight.shape[1]
    if use_bf16_splitk_gemm(m, n, k):
        return None
    route = _bf16_splitk_heuristic_route_for(x, weight, None)
    if route is None or route.kernel != "tgv" or route.split_k == 1:
        return None
    return _run_tgv_splitk_partials(
        x.view(m, k), weight, tactic=route.tactic, split_k=route.split_k
    )


def _init_bf16_splitk_heuristic() -> None:
    global _enable_bf16_splitk_heuristic, _enable_bf16_splitk_wide_m
    global _heuristic_warp_splitk_default_tactic, _run_heuristic_warp_splitk
    global _run_tgv_splitk, _run_tgv_splitk_partials

    from sglang.kernels.ops.gemm.cutedsl_bf16_gemm import (
        tgv_splitk_bf16_gemm_out,
        tgv_splitk_bf16_gemm_partials,
    )
    from sglang.kernels.ops.gemm.dense_bf16_gemm_warp_splitk import (
        default_tactic,
        run_warp_splitk_dense,
    )

    _heuristic_warp_splitk_default_tactic = default_tactic
    _run_heuristic_warp_splitk = run_warp_splitk_dense
    _run_tgv_splitk = tgv_splitk_bf16_gemm_out
    _run_tgv_splitk_partials = tgv_splitk_bf16_gemm_partials
    _enable_bf16_splitk_heuristic = True
    _enable_bf16_splitk_wide_m = envs.SGLANG_BF16_SPLITK_GEMM_WIDE_M.get()
    if _enable_bf16_splitk_wide_m:
        logger.info(
            f"BF16 split-K WIDE_M on: {_BF16_SPLITK_WIDE_M_RANGES} -> TGV tactic 29 split 2"
        )
    logger.info(
        "BF16 split-K heuristic enabled for (N, K) -> M ranges "
        f"{_BF16_SPLITK_HEURISTIC_M_RANGES}"
        + (", after the SM107 tuned tactics" if _use_sm107_splitk_tactics else "")
    )


def precompile_sm107_splitk_tactics() -> bool:
    """JIT-compile every SM107 tactic through the real dispatch,
    so CUDA graph capture never hits a cold kernel."""
    if not _use_sm107_splitk_tactics:
        return False
    device = torch.cuda.current_device()
    for m, n, k in _BF16_SM107_WARP_SPLITK_TUNED_TACTICS:
        x = torch.zeros(m, k, dtype=torch.bfloat16, device=device)
        weight = torch.zeros(n, k, dtype=torch.bfloat16, device=device)
        out = torch.empty(m, n, dtype=torch.bfloat16, device=device)
        _bf16_splitk_gemm_out(x, weight, None, out)
    torch.cuda.synchronize()
    return True


def initialize_bf16_gemm_config() -> None:
    global _BF16_GEMM_BACKEND
    global _cutedsl_bf16_gemm, _use_cutedsl_bf16_gemm
    global _warp_splitk_tactic, _run_warp_splitk_dense, _use_sm107_splitk_tactics
    global _enable_bf16_splitk_heuristic
    global _mm_bf16, _flashinfer_autotuner
    global _skip_aiter_unquant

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

    _use_sm107_splitk_tactics = False
    _mm_bf16 = None
    if backend.is_cutedsl() and get_platform().device_sm == 107:
        from flashinfer.gemm.kernels.dense_bf16_gemm_warp_splitk import (
            WarpSplitKTactic,
            run_warp_splitk_dense,
        )

        _warp_splitk_tactic = WarpSplitKTactic
        _run_warp_splitk_dense = run_warp_splitk_dense
        _use_sm107_splitk_tactics = True
    elif backend.is_cutedsl() and not get_exec().kernel.disable_flashinfer_autotune:
        from flashinfer.autotuner import AutoTuner
        from flashinfer.gemm import mm_bf16

        _mm_bf16 = mm_bf16
        _flashinfer_autotuner = AutoTuner

    _enable_bf16_splitk_heuristic = False
    if backend.is_cutedsl() and envs.SGLANG_ENABLE_BF16_SPLITK_GEMM_HEURISTIC.get():
        _init_bf16_splitk_heuristic()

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
    tactic = _warp_splitk_tactic(*_BF16_SM107_WARP_SPLITK_TUNED_TACTICS[(m, n, k)])
    _run_warp_splitk_dense(x_2d, weight.T, out, True, tactic, bias)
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
    """Run M <= 32 through FlashInfer's autotuned low-M kernels; None if not taken.

    Inside FlashInfer autotune, a larger M profiles the M <= 32 buckets instead.
    """
    if not (
        _mm_bf16 is not None
        and (bias is None or bias.dtype == torch.bfloat16)
        and x.is_cuda
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
        and not weight.requires_grad
    ):
        return None
    x_2d = x.view(-1, x.shape[-1])
    m = x_2d.shape[0]
    if 0 < m <= _BF16_LOW_M_AUTOTUNE_MAX_M:
        output = _mm_bf16(x_2d, weight.T, bias, pdl=True, out=out, backend="auto")
        return output.view(*x.shape[:-1], weight.shape[0])
    if m > _BF16_LOW_M_AUTOTUNE_MAX_M and _flashinfer_autotuner.get().is_tuning_mode:
        _mm_bf16(
            x_2d[:_BF16_LOW_M_AUTOTUNE_MAX_M],
            weight.T,
            bias,
            pdl=True,
            backend="auto",
        )
    return None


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
    if use_bf16_splitk_gemm(m, weight.shape[0], weight.shape[1]):
        output = _bf16_splitk_gemm(x, weight, bias)
    elif (
        splitk_route := _bf16_splitk_heuristic_route_for(x, weight, bias)
    ) is not None:
        output = _bf16_splitk_heuristic_gemm(x, weight, splitk_route)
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
    elif _use_cutedsl_bf16_gemm is not None and _use_cutedsl_bf16_gemm(
        m, weight.shape[0], weight.shape[1]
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


def bf16_gemm_needs_autotune() -> bool:
    return get_bf16_gemm_backend().is_cutedsl() and get_platform().device_sm != 107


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


class UnquantizedEmbeddingMethod(QuantizeMethodBase):
    """Unquantized method for embeddings."""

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
        """Create weights for embedding layer."""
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

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return F.linear(x, layer.weight, bias)

    def embedding(self, layer: torch.nn.Module, input_: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_, layer.weight)


class UnquantizedLinearMethod(LinearMethodBase):
    """Linear method without quantization."""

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

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if _is_cpu and _is_cpu_amx_available:
            _amx_process_weight_after_loading(layer, ["weight"])
        else:
            layer.weight.data = maybe_pad_weight_for_gfx115(layer.weight.data)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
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
            and not _skip_aiter_unquant
            and type(layer.weight.data) is torch.Tensor
        ):
            if _is_gfx95 and _prefer_triton_a16w16(x, layer.weight):
                return _aiter_triton_a16w16(x, layer.weight, bias, dtype=x.dtype)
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
            bias is None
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
        torch.mm(x, layer.weight.t(), out=output)
        if bias is not None:
            output.add_(bias)
        return output


def _use_xpu_moe_ld_padding(use_triton_kernels: bool) -> bool:
    """Whether MoE expert weights should get a padded row stride for XPU.

    is_xpu() only tells us an XPU exists on this machine, not that the weights
    being created land on it -- this can be true while serving on CPU/CUDA.
    create_weights takes no device argument and allocates under the model
    loader's ambient device context, so check that context too: padding a
    non-XPU weight would make it non-contiguous for no benefit, and other
    backends' MoE kernels expect contiguous expert tensors.

    The Triton path stores B transposed and does not read a row stride, so it
    is excluded even on XPU (either via --moe-runner-backend triton or the
    triton_kernels build).
    """
    return (
        is_xpu()
        and not get_moe_runner_backend().is_triton()
        and torch.get_default_device().type == "xpu"
        and not use_triton_kernels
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
        use_triton_kernels: bool = False,
        use_flashinfer_trtllm_moe: bool = False,
        use_deep_gemm: bool = False,
    ):
        super().__init__()
        self.use_flashinfer_cutlass = get_moe_runner_backend().is_flashinfer_cutlass()
        self.use_triton_kernels = use_triton_kernels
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

        # XPU only: the sgl-kernel-xpu grouped GEMM honours the weights' row
        # stride, so it can be padded to dodge L3 set aliasing on unlucky K
        # dims. Every other device allocates plainly, exactly as before.
        pad_ld_for_xpu = _use_xpu_moe_ld_padding(self.use_triton_kernels)

        # Fused gate_up_proj (column parallel)
        w13_up_dim = (
            2 * intermediate_size_per_partition
            if layer.moe_runner_config.is_gated
            else intermediate_size_per_partition
        )
        w13_weight_n, w13_weight_k = (w13_up_dim, hidden_size)
        if self.use_triton_kernels:
            w13_weight_n, w13_weight_k = w13_weight_k, w13_weight_n
        if pad_ld_for_xpu:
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
                torch.empty(num_experts, w13_up_dim, dtype=torch.float32),
                requires_grad=False,
            )
            layer.register_parameter("w13_weight_bias", w13_weight_bias)
            set_weight_attrs(w13_weight_bias, extra_weight_attrs)

        # down_proj (row parallel)
        w2_weight_n, w2_weight_k = (
            hidden_size,
            intermediate_size_per_partition,
        )
        if self.use_triton_kernels:
            w2_weight_n, w2_weight_k = w2_weight_k, w2_weight_n
        if pad_ld_for_xpu:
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
                torch.empty(num_experts, hidden_size, dtype=torch.float32),
                requires_grad=False,
            )
            layer.register_parameter("w2_weight_bias", w2_weight_bias)
            set_weight_attrs(w2_weight_bias, extra_weight_attrs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        _should_use_aiter_moe = (
            _use_aiter
            and not _skip_aiter_unquant
            and (
                get_moe_runner_backend().is_auto()
                or get_moe_runner_backend().is_aiter()
            )
            and self._aiter_ck_moe_supported(layer)
            and not layer._skip_aiter_moe_shuffle
        )
        if _should_use_aiter_moe:
            copy_or_rebind_param(
                layer, "w13_weight", shuffle_weight(layer.w13_weight.data, (16, 16))
            )
            torch.cuda.empty_cache()
            copy_or_rebind_param(
                layer, "w2_weight", shuffle_weight(layer.w2_weight.data, (16, 16))
            )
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

        if self.use_flashinfer_trtllm_moe:
            # SGLANG_NEXTN_MOE_FP8: the draft layer's FP8 copy, from the canonical weights
            from sglang.srt.layers.moe import nextn_moe_fp8

            nextn_moe_fp8.maybe_build(layer)
        self._maybe_apply_flashinfer_trtllm_bf16_block_layout(layer)

        if _is_npu:
            # The kernels set the dispatcher output dtype themselves -- they are
            # the ones that know what their gmms expect. NPUUnquantMoEMethod
            # already sets bf16 here, and hardcoding it a second time would
            # clobber a subclass that attached a quantized kernel instead.
            layer.w13_kernel.process_weights_after_loading(layer, "w13")
            layer.w2_kernel.process_weights_after_loading(layer, "w2")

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
        if self.use_flashinfer_trtllm_moe:
            backend = (
                MoeRunnerBackend.FLASHINFER_TRTLLM_ROUTED
                if get_moe_runner_backend().is_flashinfer_trtllm_routed()
                else MoeRunnerBackend.FLASHINFER_TRTLLM
            )
        elif self.use_flashinfer_cutlass:
            import sglang.srt.layers.moe.moe_runner.flashinfer_cutlass  # noqa: F401

            backend = MoeRunnerBackend.FLASHINFER_CUTLASS
        elif self.use_deep_gemm:
            backend = MoeRunnerBackend.DEEP_GEMM
        elif self.use_triton_kernels:
            backend = MoeRunnerBackend.TRITON_KERNELS
        elif _is_npu:
            layer.w13_kernel = NPUUnquantMoEMethod()
            layer.w2_kernel = NPUUnquantMoEMethod()
            moe_runner_config.layer = layer
            backend = MoeRunnerBackend.ASCEND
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
        # optimized dispatch otherwise.
        if num_tokens == 1:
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
        if backend.is_triton_kernels():
            from sglang.srt.layers.moe.moe_runner.triton_kernels import (
                TritonKernelsQuantInfo,
            )

            quant_info = TritonKernelsQuantInfo(
                w13_weight=layer.w13_weight,
                w2_weight=layer.w2_weight,
                w13_bias=getattr(layer, "w13_weight_bias", None),
                w2_bias=getattr(layer, "w2_weight_bias", None),
            )
            return self.runner.run(dispatch_output, quant_info)
        elif self.runner.runner_backend.is_deep_gemm():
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
            from sglang.srt.layers.moe import nextn_moe_fp8
            from sglang.srt.layers.moe.moe_runner.flashinfer_trtllm import (
                FlashInferTrtllmBf16MoeQuantInfo,
            )

            # SGLANG_NEXTN_MOE_FP8: the draft layer's FP8 copy, when built
            out = nextn_moe_fp8.run(layer, self.runner, dispatch_output)
            if out is not None:
                return out
            quant_info = FlashInferTrtllmBf16MoeQuantInfo(
                gemm1_weights=layer.w13_weight,
                gemm2_weights=layer.w2_weight,
                global_num_experts=layer.num_experts,
                local_expert_offset=layer.moe_ep_rank * layer.num_local_experts,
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
                layer.moe_runner_config.gemm1_clamp_limit,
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
            "relu2",  # Nemotron-H (NemotronHForCausalLM) uses squared-ReLU.
        ], f"activation = {moe_runner_config.activation} is not supported."

        backend = self.runner.runner_backend
        if not get_moe_runner_backend().is_triton():
            # sgl-kernel-xpu path
            from sgl_kernel import fused_experts

            topk_weights, topk_ids, _ = topk_output
            if moe_runner_config.apply_router_weight_on_input:
                x = x * topk_weights.to(x.dtype)
                topk_weights = torch.ones_like(topk_weights)
            output = fused_experts(
                x,
                layer.w13_weight,
                layer.w2_weight,
                topk_weights,
                topk_ids,
                b1=getattr(layer, "w13_weight_bias", None),
                b2=getattr(layer, "w2_weight_bias", None),
                activation=moe_runner_config.activation,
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

    forward_native = forward_cpu
