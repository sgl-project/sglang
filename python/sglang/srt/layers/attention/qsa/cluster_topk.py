"""QSA decode block top-k through TensorRT-LLM's cluster top-k + expansion kernel
(kernels/ops/trtllm_cute/qsa_topk_expand_cluster.py); only its block output is used.
Selects the same top-k block set as fast_topk.

On Rubin TEP, rows <= 12 take qsa_topk_fast instead, one launch with two cluster barriers and no token output;
the same ids in the same columns (ties to the higher block, -1 padded)."""
import logging

import torch

from sglang.kernels.ops.trtllm_cute import qsa_topk_expand_cluster as _kernel
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import is_sm107_tep

# Rows of at most this many blocks take a launch compiled for a view this wide; longer rows the
# full-width one. Each launch skips the other class on the device, so there is no host sync.
_SPLIT_WIDTH = 32768
#: qsa_topk_fast build bits: 2 = bulk cluster exchange, 4 = one-warp narrows.
_TOPK1_OPT = 2
#: SGLANG_SBI1R (Rubin TEP default): the SBI kernel with the one-round selection (qsa_topk_sbi1r); same ids.
_SBI1R = envs.SGLANG_SBI1R.get()
_SBI1R_LOGGED: set = set()
logger = logging.getLogger(__name__)


def _topk1(logits, lens, k):
    from sglang.kernels.ops.trtllm_cute import qsa_topk_fast as _fast

    if not _fast.supports(logits, k):
        return None
    n = lens if lens.dtype == torch.int32 else lens.to(torch.int32)
    out = torch.empty(logits.shape[0], k, dtype=torch.int32, device=logits.device)
    if _SBI1R:
        from sglang.kernels.ops.trtllm_cute import qsa_topk_sbi1r

        qsa_topk_sbi1r.launch(logits, n, out)
        tag = (logits.shape, torch.cuda.is_current_stream_capturing())
        if tag not in _SBI1R_LOGGED:
            _SBI1R_LOGGED.add(tag)
            logger.info("SGLANG_SBI1R_ENGAGED rows=%d width=%d k=%d capturing=%d", logits.shape[0], logits.shape[1], k,
                        int(tag[1]))
    else:
        _fast.launch(logits, n, out, opt=_TOPK1_OPT)
    return out


def block_topk(logits, lens, k, ratio=4):
    """[rows, k] int32 block indices, or None when the shape is outside the kernel's range."""
    if is_sm107_tep():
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
