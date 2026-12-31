"""One mHC sublayer boundary in one launch on gfx950 (mhc_post_pre_norm.hip): hc_post of a
sublayer output, then hc_pre of the streams it wrote and the RMSNorm of the next sublayer
input, which mhc.py runs as three launches.

Covers hc_mult 4, hidden size 4096 and bf16 rows; hc_fn is read in bf16. The streams are
bitwise hc_post's. The read differs from hc_pre's in fp32 summation order, which follows
the batch size, and in the sinkhorn, which leaves hc_eps out of its repeated
normalizations (about 1e-6 in h_res). Equal rows of a batch get equal results.

The RMSNorm takes the square sum of its input from the Gram matrix of the streams. Where
they cancel to less than about 1 % of their size, its factor is less accurate than
hc_pre's; a sum that rounding leaves below zero counts as zero.
"""

import ctypes
import logging
import os
import subprocess
from typing import Dict, Optional, Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once
from sglang.kernels.jit.utils.hipcc import HipKernel, build_gfx950_module

logger = logging.getLogger(__name__)

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "mhc_post_pre_norm.hip")
MAX_ROWS = 65536  # the kernel's byte offsets into the streams are signed 32-bit
# (sets of 4 rows, workgroups) of a team -> waves of a workgroup. The workgroups of a team
# wait for each other, so a batch takes the first shape that fits on the GPU at once.
_SHAPES = {(1, 16): 5, (1, 8): 9, (1, 4): 9, (1, 3): 9, (1, 2): 9, (2, 3): 8, (1, 1): 8}
_MAX_WORKGROUPS = 248  # of 256 CUs; the rest stay free for other streams


class _Args(ctypes.Structure):
    _fields_ = [
        ("tensors", ctypes.c_void_p * 13),
        ("sizes", ctypes.c_int32 * 3),
        ("scalars", ctypes.c_float * 4),
    ]


assert ctypes.sizeof(_Args) == 136  # sizeof(Args) in mhc_post_pre_norm.hip


@cache_once
def _kernels() -> Optional[Dict[Tuple[int, int], HipKernel]]:
    try:
        module = build_gfx950_module(_SRC, "sglang_mhc_post_pre_norm_")
        return {(s, g): HipKernel(module, f"boundary_s{s}_g{g}") for s, g in _SHAPES}
    except subprocess.CalledProcessError as e:
        logger.warning("mhc_post_pre_norm (gfx950) disabled: %s\n%s", e, e.stderr)
    except (OSError, RuntimeError) as e:
        logger.warning("mhc_post_pre_norm (gfx950) disabled: %s", e)
    return None


def supported(*, hc_mult: int, hidden_size: int, dtype: torch.dtype) -> bool:
    """Whether the kernel serves a model of these sizes on this GPU, if load() succeeds."""
    hip = current_arch().hip
    return (
        hip is not None
        and hip.gcn_arch == "gfx950"
        and (hc_mult, hidden_size, dtype) == (4, 4096, torch.bfloat16)
    )


def load() -> bool:
    """Compile and load the kernel on the first call; False if that failed."""
    return _kernels() is not None


def pack_hc_fn(hc_fn: torch.Tensor) -> torch.Tensor:
    """hc_fn [24, 4 * 4096] in the bf16 layout the kernel reads."""
    # [dot / 8, dot / 4 % 2, dot % 4, stream, block of 64 columns, column / 4 % 16, column % 4]
    # -> a lane loads 4 columns of 2 of its dots at a time
    return (
        hc_fn.to(torch.bfloat16)
        .view(3, 2, 4, 4, 64, 16, 4)
        .permute(4, 3, 0, 5, 2, 1, 6)
        .reshape(64, 4, 3, 64, 8)
    )


def mhc_post_pre_norm(
    x: torch.Tensor,
    residual: torch.Tensor,
    h_post: torch.Tensor,
    h_res: torch.Tensor,
    hc_fn_packed: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    out_norm_weight: torch.Tensor,
    *,
    rms_eps: float,
    hc_eps: float,
    sinkhorn_iters: int,
    post_mult_value: float,
    out_norm_eps: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """hc_post(x, residual, h_post, h_res), then hc_pre of the streams it wrote, with
    pack_hc_fn's hc_fn_packed for hc_fn and the out norm fused. Returns the normalized
    layer input, the streams, and the h_res and h_post of that read.

    x [M, 4096] and residual [M, 4 * 4096] bf16, h_post [M, 4] and h_res [M, 16] fp32,
    hc_scale [3] and hc_base [24] fp32, out_norm_weight [4096] bf16, all contiguous;
    0 < M <= MAX_ROWS.
    """
    assert x.is_contiguous() and residual.is_contiguous()
    num_rows = x.shape[0]
    for (sets, parts), waves in _SHAPES.items():
        teams = -(-num_rows // (4 * sets))
        # Workgroup i runs on XCD i % 8, and the workgroups of a team are `padded` apart.
        padded = -(-teams // 8) * 8
        if parts == 1 or (teams * parts <= _MAX_WORKGROUPS and padded * parts <= 256):
            break
    box_bytes = 0
    if parts > 1:
        teams = padded
        box_bytes = teams * parts * sets * 1024  # BOX in mhc_post_pre_norm.hip
    outputs = [torch.empty_like(t) for t in (residual, x, h_post, h_res)]
    box = torch.empty(box_bytes, dtype=torch.uint8, device=x.device)
    weights = (hc_fn_packed, hc_scale, hc_base, out_norm_weight)
    args = _Args(  # in the order of Args in mhc_post_pre_norm.hip
        tuple(
            t.data_ptr() for t in (x, residual, h_post, h_res, *weights, *outputs, box)
        ),
        (num_rows, teams, sinkhorn_iters),
        (rms_eps, hc_eps, out_norm_eps, post_mult_value),
    )
    stream = torch.cuda.current_stream().cuda_stream
    _kernels()[sets, parts].launch(teams * parts, args, stream, block=64 * waves)
    streams, layer_input, next_h_post, next_h_res = outputs
    return layer_input, streams, next_h_res, next_h_post
