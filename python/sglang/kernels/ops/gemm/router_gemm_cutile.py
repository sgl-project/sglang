# SPDX-License-Identifier: Apache-2.0

import functools
import inspect
import tempfile
import warnings
from typing import Optional

import torch

try:
    import cuda.tile as ct
    from cuda.tile._bytecode.version import BytecodeVersion
    from cuda.tile._compile import _get_max_supported_bytecode_version

    _PDL_MIN_VERSION = BytecodeVersion.V_13_4
except Exception:
    ct = None


@functools.cache
def _cutile_bytecode_version() -> Optional[int]:
    if ct is None:
        return None
    try:
        # cuTile runs tileiras on empty modules. If all fail it warns and
        # returns 13.1, which would otherwise look like a working compiler.
        with tempfile.TemporaryDirectory() as temp_dir, warnings.catch_warnings():
            warnings.simplefilter("error")
            return _get_max_supported_bytecode_version(temp_dir)
    except Exception:
        return None


@functools.cache
def _cutile_supports_pdl() -> bool:
    if (
        ct is None
        or not hasattr(ct, "grid_dependency_control_wait")
        or not hasattr(ct, "grid_dependency_control_launch_dependents")
    ):
        return False
    version = _cutile_bytecode_version()
    if version is None or version < _PDL_MIN_VERSION:
        return False
    try:
        launch_params = inspect.signature(ct.launch).parameters
    except (TypeError, ValueError):
        return False
    if "programmatic_dependent_launch" not in launch_params:
        return False

    from sglang.kernels.jit.utils import is_arch_support_pdl

    return is_arch_support_pdl()


def is_cutile_router_available(device: Optional[torch.device] = None) -> bool:
    if ct is None or torch.version.cuda is None or not torch.cuda.is_available():
        return False
    if device is not None and device.type != "cuda":
        return False
    with torch.cuda.device(device):
        return _cutile_available_on_device(torch.cuda.current_device())


@functools.cache
def _cutile_available_on_device(device_index: int) -> bool:
    if torch.cuda.get_device_capability(device_index)[0] not in (9, 10):
        return False
    # Hopper support first shipped in CUDA Toolkit 13.3.
    version = _cutile_bytecode_version()
    if version is None or (
        _is_hopper(device_index) and version < BytecodeVersion.V_13_3
    ):
        return False
    _cutile_supports_pdl()
    return True


if ct is not None:

    @ct.kernel(num_ctas=1)
    def _router_gemm_bf16x3_kernel(
        X,
        W,
        Y,
        BM: ct.Constant[int],
        BN: ct.Constant[int],
        BK: ct.Constant[int],
        SPLIT_K: ct.Constant[int],
        EXPERT_MAJOR: ct.Constant[bool],
        PDL: ct.Constant[bool],
    ):
        col, row, part = ct.bid(0), ct.bid(1), ct.bid(2)
        if PDL:
            ct.grid_dependency_control_launch_dependents()
            ct.grid_dependency_control_wait()
        k_tiles = ct.cdiv(X.shape[1], BK)
        steps = ct.cdiv(k_tiles, SPLIT_K)
        start = ct.minimum(part * steps, k_tiles)
        if EXPERT_MAJOR:
            total = ct.full((4 * BN, BM), 0, ct.float32)
        else:
            # cuTile launch arguments cannot overlap, so slice the residuals here.
            WR = W.slice(axis=0, start=1, stop=3)
            total = ct.full((BM, BN), 0, ct.float32)
            residual = ct.full((BM, 2 * BN), 0, ct.float32)
        for k in range(start, ct.minimum(start + steps, k_tiles)):
            x = ct.load(
                X,
                (row, k),
                (BM, BK),
                padding_mode=ct.PaddingMode.ZERO,
                latency=4 if EXPERT_MAJOR or BK == 128 else 8,
            )
            if EXPERT_MAJOR:
                # Pad the three weight planes to a power of two for the MMA.
                w = ct.load(
                    W,
                    (0, col, k),
                    (4, BN, BK),
                    padding_mode=ct.PaddingMode.ZERO,
                    latency=4,
                )
                local = ct.mma(
                    ct.reshape(w, (4 * BN, BK)),
                    ct.transpose(x),
                    ct.full((4 * BN, BM), 0, ct.float32),
                )
            else:
                w0 = ct.load(
                    W,
                    (0, col, k),
                    (1, BN, BK),
                    padding_mode=ct.PaddingMode.ZERO,
                    latency=4 if BK == 128 else 8,
                )
                wr = ct.load(
                    WR,
                    (0, col, k),
                    (2, BN, BK),
                    padding_mode=ct.PaddingMode.ZERO,
                    latency=4 if BK == 128 else 8,
                )
                local = ct.mma(
                    x,
                    ct.transpose(ct.reshape(w0, (BN, BK))),
                    ct.full((BM, BN), 0, ct.float32),
                )
                residual = ct.mma(
                    x, ct.transpose(ct.reshape(wr, (2 * BN, BK))), residual
                )
            total = ct.add(total, local, rounding_mode=ct.RoundingMode.RN)
        if EXPERT_MAJOR:
            main = ct.extract(total, (0, 0), (BN, BM))
            mid = ct.extract(total, (1, 0), (BN, BM))
            low = ct.extract(total, (2, 0), (BN, BM))
            value = ct.transpose(
                ct.add(
                    main,
                    ct.add(mid, low, rounding_mode=ct.RoundingMode.RN),
                    rounding_mode=ct.RoundingMode.RN,
                )
            )
        else:
            correction = ct.sum(
                ct.reshape(residual, (BM, 2, BN)),
                axis=1,
                rounding_mode=ct.RoundingMode.RN,
            )
            value = ct.add(total, correction, rounding_mode=ct.RoundingMode.RN)
        ct.store(
            Y,
            (part, row, col),
            ct.reshape(value, (1, BM, BN)),
            allow_tma=not (BM == 256 and SPLIT_K > 1),
        )

    @ct.kernel
    def _split_k_reduce_kernel(
        P, Y, SPLIT_K: ct.Constant[int], PDL: ct.Constant[bool] = False
    ):
        if PDL:
            ct.grid_dependency_control_wait()
        if SPLIT_K == 2:
            values = ct.load(
                P,
                (0, ct.bid(0)),
                (SPLIT_K, 1024),
                padding_mode=ct.PaddingMode.ZERO,
                allow_tma=False,
            )
            total = ct.sum(values, axis=0, rounding_mode=ct.RoundingMode.RN)
        else:
            total = ct.full((1024,), 0, ct.float32)
            for part in range(SPLIT_K):
                value = ct.load(
                    P,
                    (part, ct.bid(0)),
                    (1, 1024),
                    padding_mode=ct.PaddingMode.ZERO,
                    allow_tma=False,
                )
                total = ct.add(
                    total, ct.reshape(value, (1024,)), rounding_mode=ct.RoundingMode.RN
                )
        ct.store(Y, (ct.bid(0),), total, allow_tma=False)

    _GEMM_KERNELS = {
        1: _router_gemm_bf16x3_kernel,
        2: _router_gemm_bf16x3_kernel.replace_hints(num_ctas=2),
    }

_BLACKWELL_CONFIGS = (
    (64, (32, 16, 256, 4, 1)),
    (128, (64, 32, 256, 4, 1)),
    (512, (128, 64, 256, 8, 1)),
    (1024, (128, 64, 128, 4, 1)),
    (2048, (128, 64, 128, 2, 1)),
    (4096, (256, 128, 256, 2, 2)),
)
_HOPPER_CONFIGS = (
    (256, (64, 64, 128, 8, 1)),
    (512, (64, 64, 128, 4, 1)),
    (1024, (64, 64, 128, 2, 1)),
)


@functools.cache
def _is_hopper(device_index: int) -> bool:
    return torch.cuda.get_device_capability(device_index)[0] == 9


def _select_launch_config(m: int, device_index: int) -> tuple:
    if m > 128 and _is_hopper(device_index):
        configs, fallback = _HOPPER_CONFIGS, (64, 64, 128, 1, 1)
    else:
        configs, fallback = _BLACKWELL_CONFIGS, (256, 128, 256, 1, 2)
    return next((config for limit, config in configs if m <= limit), fallback)


def router_gemm_bf16x3_cutile(x: torch.Tensor, parts: torch.Tensor) -> torch.Tensor:
    """Multiply BF16 [M, K] by prepared BF16 [3N, K], producing FP32 [M, N]."""
    if not (
        x.is_cuda and x.ndim == 2 and x.dtype == torch.bfloat16 and x.is_contiguous()
    ):
        raise ValueError("x must be a contiguous CUDA BF16 [M, K] tensor")
    if not (
        parts.is_cuda
        and parts.ndim == 2
        and parts.dtype == torch.bfloat16
        and parts.is_contiguous()
        and parts.device == x.device
        and parts.shape[0] % 3 == 0
        and parts.shape[1] == x.shape[1]
    ):
        raise ValueError("parts must be contiguous BF16 [3N, K] on x's CUDA device")

    m, k = x.shape
    n = parts.shape[0] // 3
    if m == 0 or n == 0:
        return torch.empty((m, n), device=x.device, dtype=torch.float32)
    if k == 0:
        return torch.zeros((m, n), device=x.device, dtype=torch.float32)
    if ct is None:
        raise RuntimeError("cuTile router GEMM requires cuda.tile")
    if max(m * n, n * k) >= 2**31:
        raise ValueError("cuTile router weight and output planes must fit int32")

    bm, bn, bk, splits, ctas = _select_launch_config(m, x.get_device())
    pdl = bk == 128 and splits == 4 and _cutile_supports_pdl()
    launch_kwargs = {"programmatic_dependent_launch": True} if pdl else {}
    out = torch.empty((m, n), device=x.device, dtype=torch.float32)
    partial = (
        torch.empty((splits, m, n), device=x.device, dtype=torch.float32)
        if splits > 1
        else out.unsqueeze(0)
    )
    with torch.cuda.device(x.device):
        stream = torch.cuda.current_stream(x.device)
        ct.launch(
            stream,
            (ct.cdiv(n, bn), ct.cdiv(m, bm), splits),
            _GEMM_KERNELS[ctas],
            (
                x,
                parts.view(3, n, k),
                partial,
                bm,
                bn,
                bk,
                splits,
                m <= 64,
                pdl,
            ),
            **launch_kwargs,
        )
        if splits > 1:
            ct.launch(
                stream,
                (ct.cdiv(out.numel(), 1024),),
                _split_k_reduce_kernel,
                (partial.view(splits, -1), out.view(-1), splits, pdl),
                **launch_kwargs,
            )
    return out
