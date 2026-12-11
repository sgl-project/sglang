"""L38: decode top-k through TRT's qsa_topk_expand_cluster (block selection only; its token output is discarded).
Returns None when the shape is outside the kernel's range, so the caller falls back to fast_topk."""
import os, sys, torch
from sglang.kernels.ops.trtllm_cute import qsa_topk_expand_cluster_decode as T
ON = os.environ.get("SGLANG_Q38_QSA_TRT_DECODE_TOPK", "0") == "1"
# Rows of at most SPLIT blocks go to a kernel compiled for a SPLIT-wide view (4 register slots at 32768); longer rows to the full-width one.
# Each launch skips the other class on the device (row_ends), so there is no host sync. 0 = one full-width launch.
SPLIT = int(os.environ.get("SGLANG_Q38_QSA_TRT_DECODE_TOPK_SPLIT", "32768"))
_seen = set()
def topk(logits, lens, k, ratio=4):
    if logits.dtype != torch.float32 or logits.stride(1) != 1 or not T.supports(logits, T.PAIR_MAX_ROWS):
        if ("skip", tuple(logits.shape[1:])) not in _seen:
            _seen.add(("skip", tuple(logits.shape[1:]))); print(f"L38 TRT topk skipped shape={tuple(logits.shape)} dtype={logits.dtype}", file=sys.stderr, flush=True)
        return None
    n = lens if lens.dtype == torch.int32 else lens.to(torch.int32)
    pos = seq = n  # only feed the token output, which is discarded: no extra elementwise kernels
    out = torch.empty(logits.shape[0], k, dtype=torch.int32, device=logits.device)
    sel = torch.empty(logits.shape[0], k * ratio + ratio - 1, dtype=torch.int32, device=logits.device)
    if SPLIT and logits.shape[1] > SPLIT:
        T.launch(logits[:, :SPLIT], n, pos, seq, out, ratio, k * ratio, out=sel, cls=1, lim=SPLIT)
        T.launch(logits, n, pos, seq, out, ratio, k * ratio, out=sel, cls=2, lim=SPLIT)
    else:
        T.launch(logits, n, pos, seq, out, ratio, k * ratio, out=sel)
    if logits.shape[1] not in _seen:
        _seen.add(logits.shape[1]); print(f"L38 TRT topk engaged rows={logits.shape[0]} width={logits.shape[1]}", file=sys.stderr, flush=True)
    return out
