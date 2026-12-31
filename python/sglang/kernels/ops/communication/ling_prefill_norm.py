# SPDX-License-Identifier: Apache-2.0
"""TP8 NVLS reduction, residual update and multicast RMSNorm for Ling."""

import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
    _blockwise_barrier,
)


@cache_once
def _module():
    return load_jit(
        "ling_prefill_norm",
        cuda_files=["communication/ling_prefill_norm.cuh"],
        cuda_wrappers=[("run", "ling_prefill::run")],
        extra_cuda_cflags=["-O3", "--ftz=false"],
    )


@triton.jit
def _fence(signals, RANK: tl.constexpr):
    _blockwise_barrier(signals, RANK, 8, sem="acq_rel")


def ling_prefill_norm(local, weight, rs_hdl, ag_hdl, rank, rows, eps):
    _fence[(1,)](rs_hdl.signal_pad_ptrs_dev, rank, num_warps=1)
    _module().run(
        local,
        weight,
        rs_hdl.multicast_ptr,
        ag_hdl.multicast_ptr,
        rank * local.shape[0],
        rows,
        eps,
    )
    _fence[(1,)](ag_hdl.signal_pad_ptrs_dev, rank, num_warps=1)
