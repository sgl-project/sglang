"""Decode DSA top-k: the GVR selector, then the page map for the selected positions only."""
import logging
import threading

import torch

from sglang.kernels.ops.attention.dsa.gvr_vendor import (
    gvr_topk_decode_self_sampling_host as gvr,
)
from sglang.kernels.ops.attention.dsa.gvr_page_map import page_map

# Each stream owns its slab; graphs and outputs never borrow another stream's
# scratch. Strong references keep the allocator from recycling graph pointers.
_workspaces = {}
_workspace_lock = threading.Lock()
_logger = logging.getLogger(__name__)
_logged = False
# One deferred callable (forward_mla's verify q-prep fork), run right before the GVR launch
# so its side-stream work overlaps GVR; run_deferred() is the caller's fallback.
_deferred = None


def defer_until_topk(fn):
    global _deferred
    assert _deferred is None, "a deferred q-prep fork is already pending"
    _deferred = fn


def run_deferred():
    global _deferred
    fn, _deferred = _deferred, None
    if fn is not None:
        fn()


def _workspace(logits):
    key = (logits.device.index, torch.cuda.current_stream(logits.device).cuda_stream)
    cached = _workspaces.get(key)
    if cached is not None:
        return cached
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError("GVR stream workspace must be warmed before capture")
    with _workspace_lock:
        if key not in _workspaces:
            _workspaces[key] = torch.zeros(
                gvr.workspace_bytes(), dtype=torch.uint8, device=logits.device
            )
    return _workspaces[key]


def gvr_decode_topk(logits, lengths, page_table, cache_lengths, next_n=8):
    global _logged
    run_deferred()
    rows = logits.shape[0]
    raw = logits.new_empty((rows, 2048), dtype=torch.int32)
    output = torch.empty_like(raw)
    gvr.run_varlen(
        logits, None, cache_lengths, raw, next_n=next_n, compress_ratio=1,
        max_seq_len=logits.shape[1], workspace=_workspace(logits),
    )
    page_map(raw, page_table, lengths, output, block=256, page=64)
    if not _logged:
        _logger.info(
            "DSA_GVR_DECODE_TOPK_ENQUEUED rows=%s cols=%s next_n=%s k=2048 page=64",
            rows, logits.shape[1], next_n,
        )
        _logged = True
    return output
