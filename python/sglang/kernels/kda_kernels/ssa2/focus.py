# SPDX-License-Identifier: Apache-2.0
"""Q128/K128 focusEven compensation for the unselected video partition."""

from typing import NamedTuple

import torch

from .focus_kernels import run
from .layout import check_ids, check_qkv


class _Shape(NamedTuple):
    n: int
    nb: int
    bp: int
    tail: int
    keep: int
    ns: int
    sp: int


def _shape(n_video, keep):
    if type(n_video) is not int or n_video < 1:
        raise ValueError("n_video must be a positive integer")
    nb = (n_video + 127) // 128
    if not 0 <= keep <= nb:
        raise ValueError("keep must be in [0, ceil(n_video/128)]")
    # Sample the same fraction as 1024 of 1771.5 KV128 parents at 720p/10s.
    # The grid is injective, so keep+1
    # guarantees a nonempty posterior for every nonempty complement.
    ns = min(nb, max(keep + 1, (nb * 2048 + 3543 // 2) // 3543))
    return _Shape(
        n_video,
        nb,
        (nb + 127) // 128 * 128,
        n_video - (nb - 1) * 128,
        keep,
        ns,
        (ns + 31) // 32 * 32,
    )


@torch.inference_mode()
def compensate(q, k, v, ids, n_video):
    """Return contiguous video-only BF16 [N,H,128] and natural-log FP32 [H,N].

    Q, K and V are CUDA BF16 in the router's NHD order. Extra rows after
    n_video and padding between rows are ignored. Each contiguous int32
    ids[h,b] lists strictly increasing, valid selected K128 block indices.
    The caller guarantees ID values to avoid host synchronization.
    """
    check_qkv(q, k, n_video, v)
    check_ids(ids, q, n_video)
    cfg = _shape(n_video, ids.shape[-1])
    if cfg.keep == cfg.nb:
        return (
            q.new_zeros((n_video, q.shape[1], 128)),
            q.new_full((q.shape[1], n_video), -float("inf"), dtype=torch.float32),
        )
    with torch.cuda.device(q.device), torch.autocast("cuda", enabled=False):
        return run(q, k, v, ids, cfg)
