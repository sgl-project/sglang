"""Builders producing the minimal ForwardBatch shapes used by device tests."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode


def make_extend_batch(
    *,
    req_ids,
    seq_lens,
    prefixes,
    extends,
    out_cache_loc,
    device="npu",
) -> SimpleNamespace:
    """Build a ragged/padded EXTEND batch on device plus CPU length metadata."""
    return SimpleNamespace(
        batch_size=len(req_ids),
        forward_mode=ForwardMode.EXTEND,
        req_pool_indices=torch.tensor(req_ids, dtype=torch.int32, device=device),
        req_pool_indices_cpu=torch.tensor(req_ids, dtype=torch.int32),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=device),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
        extend_seq_lens=torch.tensor(extends, dtype=torch.int32, device=device),
        extend_prefix_lens=torch.tensor(prefixes, dtype=torch.int32, device=device),
        extend_seq_lens_cpu=list(extends),
        extend_prefix_lens_cpu=list(prefixes),
        out_cache_loc=torch.tensor(out_cache_loc, dtype=torch.int64, device=device),
        attn_cp_metadata=None,
        spec_info=None,
    )


def make_decode_batch(
    *,
    req_ids,
    seq_lens,
    positions,
    out_cache_loc=None,
    width: int = 1,
    device="npu",
) -> SimpleNamespace:
    """Build a decode or chain-MTP target-verify batch."""
    tokens = len(req_ids) * width
    if out_cache_loc is None:
        out_cache_loc = [-1] * tokens
    forward_mode = ForwardMode.DECODE if width == 1 else ForwardMode.TARGET_VERIFY
    return SimpleNamespace(
        batch_size=len(req_ids),
        forward_mode=forward_mode,
        req_pool_indices=torch.tensor(req_ids, dtype=torch.int32, device=device),
        req_pool_indices_cpu=torch.tensor(req_ids, dtype=torch.int32),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=device),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
        positions=torch.tensor(positions, dtype=torch.int64, device=device),
        out_cache_loc=torch.tensor(out_cache_loc, dtype=torch.int64, device=device),
        spec_info=None if width == 1 else SimpleNamespace(num_tokens_per_req=width),
    )
