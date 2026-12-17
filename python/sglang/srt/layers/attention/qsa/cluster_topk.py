"""QSA decode block top-k through TensorRT-LLM's cluster top-k + expansion kernel
(kernels/ops/trtllm_cute/qsa_topk_expand_cluster.py); only its block output is used.
Selects the same top-k block set as fast_topk.

TOPK1 (`SGLANG_TOPK1_FAST=1`, q38_ab key): rows <= 12 take qsa_topk_fast instead, one launch with two cluster
barriers and no token output; the same ids in the same columns (ties to the higher block, -1 padded)."""
import logging
import os

import torch

from sglang.kernels.ops.trtllm_cute import qsa_topk_expand_cluster as _kernel

# Rows of at most this many blocks take a launch compiled for a view this wide; longer rows the
# full-width one. Each launch skips the other class on the device, so there is no host sync.
_SPLIT_WIDTH = 32768
_TOPK1 = os.environ.get("SGLANG_TOPK1_FAST", "0") == "1"
#: QSA8 build bits for the SBI kernel (q38_ab key): 2 = BX bulk cluster exchange, 4 = NW one-warp narrows.
_TOPK1_OPT = int(os.environ.get("SGLANG_TOPK1_OPT", "0") or 0)
_TOPK1_LOGGED: set = set()
logger = logging.getLogger(__name__)


def _topk1(logits, lens, k):
    from sglang.kernels.ops.trtllm_cute import qsa_topk_fast as _fast

    if not _fast.supports(logits, k):
        return None
    n = lens if lens.dtype == torch.int32 else lens.to(torch.int32)
    out = torch.empty(logits.shape[0], k, dtype=torch.int32, device=logits.device)
    _fast.launch(logits, n, out, opt=_TOPK1_OPT)
    key = (tuple(logits.shape), _TOPK1_OPT)
    if key not in _TOPK1_LOGGED:
        _TOPK1_LOGGED.add(key)
        logger.info("TOPK1 fast top-k engaged rows=%d width=%d opt=%d", logits.shape[0], logits.shape[1], _TOPK1_OPT)
    return out


def block_topk(logits, lens, k, ratio=4):
    """[rows, k] int32 block indices, or None when the shape is outside the kernel's range."""
    if _TOPK1:
        out = _topk1(logits, lens, k)
        if out is not None:
            return out
    if (
        logits.dtype != torch.float32
        or logits.stride(1) != 1
        or not _kernel.supports(logits, _kernel.PAIR_MAX_ROWS)
    ):
        return None
    n = lens if lens.dtype == torch.int32 else lens.to(torch.int32)
    # The token output is discarded, so its positions and lengths need no kernels of their own.
    out = torch.empty(logits.shape[0], k, dtype=torch.int32, device=logits.device)
    sel = torch.empty(logits.shape[0], k * ratio + ratio - 1, dtype=torch.int32, device=logits.device)
    if logits.shape[1] > _SPLIT_WIDTH:
        _kernel.launch(logits[:, :_SPLIT_WIDTH], n, n, n, out, ratio, k * ratio, out=sel, cls=1, lim=_SPLIT_WIDTH)
        _kernel.launch(logits, n, n, n, out, ratio, k * ratio, out=sel, cls=2, lim=_SPLIT_WIDTH)
    else:
        _kernel.launch(logits, n, n, n, out, ratio, k * ratio, out=sel)
    return out
