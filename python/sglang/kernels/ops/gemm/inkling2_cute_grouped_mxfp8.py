# Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: BSD-3-Clause

"""SM100 CuTeDSL persistent grouped MXFP8 GEMM for Inkling2 routed MoE experts."""

import functools
from typing import Tuple

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_compact_tensor

from sglang.kernels.jit.cute_aot_cache import get_jit_cache
from sglang.kernels.ops.gemm import inkling2_cute_grouped_nvfp4
from sglang.kernels.ops.gemm.inkling2_cute_grouped_nvfp4 import (
    Sm100BlockScaledPersistentDenseGemmKernel,
)


def _resolve_max_active_clusters(
    cluster_shape_mn: Tuple[int, int],
    device: int | None = None,
) -> int:
    cluster_size = cluster_shape_mn[0] * cluster_shape_mn[1]
    current = torch.cuda.current_device()
    dev = current if device is None else device
    if cluster_size == 1:
        return torch.cuda.get_device_properties(dev).multi_processor_count
    from sglang.kernels.jit.utils.occupancy import get_max_active_clusters

    if dev != current:
        with torch.cuda.device(dev):
            return get_max_active_clusters(cluster_size, 1)
    return get_max_active_clusters(cluster_size, 1)


class _RoutedSwapMxfp8Gemm:
    def __init__(
        self,
        experts: int,
        n: int,
        k: int,
        sm_version: str,
        token_tile: int = 128,
        max_active_clusters: int | None = None,
    ):
        if token_tile not in (32, 64, 128):
            raise ValueError("token_tile must be 32, 64, or 128")
        self.experts, self.n, self.k = experts, n, k
        use_2cta = token_tile >= 64 and n >= 256 and n % 256 == 0
        mma_tiler_mn = (256 if use_2cta else 128, token_tile)
        cluster_shape_mn = (2, 1) if use_2cta else (1, 1)
        self.gemm = Sm100BlockScaledPersistentDenseGemmKernel(
            sf_vec_size=32,
            mma_tiler_mn=mma_tiler_mn,
            cluster_shape_mn=cluster_shape_mn,
            sm_version=sm_version,
        )
        self.max_active_clusters = (
            _resolve_max_active_clusters(cluster_shape_mn)
            if max_active_clusters is None
            else max_active_clusters
        )

    @cute.jit
    def __call__(
        self,
        weight: cute.Tensor,
        weight_scales: cute.Tensor,
        x: cute.Tensor,
        x_scales: cute.Tensor,
        out: cute.Tensor,
        counts: cute.Tensor,
        offsets: cute.Tensor,
        schedule: cute.Tensor,
        stream: cuda.CUstream,
    ):
        rows = x.shape[0]
        a = cute.make_tensor(
            cute.recast_ptr(weight.iterator, dtype=cutlass.Float8E4M3FN),
            cute.make_ordered_layout((self.n, self.k, self.experts), order=(1, 0, 2)),
        )
        b = cute.make_tensor(
            cute.recast_ptr(x.iterator, dtype=cutlass.Float8E4M3FN),
            cute.make_ordered_layout((rows, self.k, 1), order=(1, 0, 2)),
        )
        sfa = cute.make_tensor(
            cute.recast_ptr(weight_scales.iterator, dtype=cutlass.Float8E8M0FNU),
            cute.make_layout(1),
        )
        sfb = cute.make_tensor(
            cute.recast_ptr(x_scales.iterator, dtype=cutlass.Float8E8M0FNU),
            cute.make_layout((x_scales.shape[0], self.k, 1)),
        )
        c = cute.make_tensor(
            out.iterator,
            cute.make_ordered_layout((self.n, rows, 1), order=(0, 1, 2)),
        )
        self.gemm(
            a,
            b,
            sfa,
            sfb,
            c,
            counts,
            offsets,
            schedule,
            self.max_active_clusters,
            stream,
        )


@functools.lru_cache(maxsize=None)
def _get_grouped_mxfp8_aot_cache():
    return get_jit_cache(
        "inkling2_cute_grouped_mxfp8",
        source_paths=(__file__, inkling2_cute_grouped_nvfp4.__file__),
        enable_tvm_ffi=True,
    )


@functools.cache
def _compile_mxfp8(experts: int, n: int, k: int, token_tile: int = 128):
    device = torch.cuda.current_device()
    major, minor = torch.cuda.get_device_capability(device)
    use_2cta = token_tile >= 64 and n >= 256 and n % 256 == 0
    max_active_clusters = _resolve_max_active_clusters(
        (2, 1) if use_2cta else (1, 1), device
    )
    aot_cache = _get_grouped_mxfp8_aot_cache()
    disk_key = (experts, n, k, token_tile, major, minor, max_active_clusters)
    if disk_key in aot_cache:
        return aot_cache[disk_key]
    rows, scale_rows, out_rows = cute.sym_int64(), cute.sym_int64(), cute.sym_int64()
    blocks = cute.sym_int64()

    def fake(dtype, shape, align=16):
        return make_fake_compact_tensor(
            dtype,
            shape,
            stride_order=tuple(reversed(range(len(shape)))),
            assumed_align=align,
        )

    compiled = cute.compile(
        _RoutedSwapMxfp8Gemm(
            experts,
            n,
            k,
            f"sm_{major}{minor}",
            token_tile,
            max_active_clusters=max_active_clusters,
        ),
        fake(cutlass.Uint8, (experts, n, k)),
        fake(cutlass.Uint8, (experts * ((n + 127) // 128 * 128) * (k // 32),)),
        fake(cutlass.Uint8, (rows, k)),
        fake(cutlass.Uint8, (scale_rows, k // 32)),
        fake(cutlass.BFloat16, (out_rows, n)),
        fake(cutlass.Int32, (experts,), 4),
        fake(cutlass.Int32, (experts + 1,), 4),
        fake(cutlass.Int32, (blocks,), 4),
        cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
        options="--enable-tvm-ffi",
    )
    aot_cache[disk_key] = compiled
    return compiled


def routed_swap_mxfp8_matmul(
    values,
    x_scales,
    weight,
    scales,
    counts,
    offsets,
    schedule,
    out,
    *,
    max_expert_rows=None,
):
    """out[r] = values[r] @ weight[e].T in bfloat16 for the routed MXFP8 rows r
    of each local expert e (offsets[e] <= r < offsets[e] + counts[e]). values
    are float8_e4m3fn, x_scales are CUTLASS 128x4 swizzled UE8M0 bytes, scales
    what swizzle_blockscale returns, and schedule is route_metadata's 128-row
    block schedule. Other rows of out are left unset.

    max_expert_rows, when supplied, must be an upper bound on counts[e] for
    every local expert e. This precondition is not checked on the device;
    understating the bound can leave output rows unset or use incorrect scales.
    """
    experts, n, k = weight.shape
    scale_rows = (values.shape[0] + 127 * experts + 127) // 128 * 128
    if max_expert_rows is not None and 0 < max_expert_rows <= 32:
        token_tile = 32
    elif max_expert_rows is not None and 32 < max_expert_rows <= 64:
        token_tile = 64
    else:
        token_tile = 128
    _compile_mxfp8(experts, n, k, token_tile)(
        weight.view(torch.uint8),
        scales.view(torch.uint8).view(-1),
        values.view(torch.uint8),
        x_scales.view(torch.uint8)[: scale_rows * (k // 32)].view(scale_rows, k // 32),
        out,
        counts,
        offsets,
        schedule,
    )
