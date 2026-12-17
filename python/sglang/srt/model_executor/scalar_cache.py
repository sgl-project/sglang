"""L44 SCALARCACHE (SGLANG_Q38_SPEC_SCALAR_CACHE=1): ForwardBatch's DP token-count tensors and
GLOBAL num_token_non_padded scalar come from a cache keyed by value, so a repeated shape
does no pinned allocation and no HtoD. Cached tensors are never freed (no allocator reuse,
so no record_stream) and are read-only: the in-place writers call unshare() first."""

import logging
import os

import torch

ENABLED = os.environ.get("SGLANG_Q38_SPEC_SCALAR_CACHE", "") == "1"
_MAX = 4096
_counts = {}
_ntnp = {}
_seen = set()
hits = {"counts": 0, "ntnp": 0}
logger = logging.getLogger(__name__)


def _engaged(kind, rows):
    if (kind, rows) not in _seen:
        _seen.add((kind, rows))
        logger.info("Spec scalar cache in use: kind=%s rows=%s", kind, rows)


def _h2d(values, dtype, device):
    from sglang.srt.utils.common import is_pin_memory_available

    return torch.tensor(
        values, dtype=dtype, pin_memory=is_pin_memory_available(device)
    ).to(device, non_blocking=True)


def get_counts(device, gnt, gntlp, rows):
    """(global_num_tokens_gpu, global_num_tokens_for_logprob_gpu), int64, or None when
    the cache is full (caller takes the uncached path)."""
    key = (str(device), tuple(gnt), tuple(gntlp))
    hit = _counts.get(key)
    if hit is not None:
        hits["counts"] += 1
    else:
        if len(_counts) >= _MAX:
            return None
        hit = (_h2d(list(gnt), torch.int64, device), _h2d(list(gntlp), torch.int64, device))
        _counts[key] = hit
    _engaged("counts", rows)
    return hit


def get_ntnp(device, num_tokens, rows):
    key = (str(device), int(num_tokens))
    t = _ntnp.get(key)
    if t is not None:
        hits["ntnp"] += 1
    else:
        t = _h2d(num_tokens, torch.int32, device)
        if len(_ntnp) < _MAX:
            _ntnp[key] = t
    _engaged("ntnp", rows)
    return t


def unshare(fb):
    """Give fb private copies before an in-place write (eager MLP-sync padding,
    frozen-KV MTP draft)."""
    for name in (
        "global_num_tokens_gpu",
        "global_num_tokens_for_logprob_gpu",
        "global_num_token_non_padded",
    ):
        t = getattr(fb, name, None)
        if t is not None:
            setattr(fb, name, t.clone())
