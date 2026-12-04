"""Batch-owned Engram state at eager DeepSeek-V4 virtual-stage boundaries."""

from __future__ import annotations


def stage_hash_ids(stage_id, hasher, input_ids, batch, tensors):
    """Hash and commit Engram history once per batch, at the first stage."""
    if hasher is None:
        return None
    if stage_id == 0:
        return hasher(input_ids, batch)
    hashes = tensors.get("vpp_engram_hash_ids")
    if hashes is None:
        raise ValueError("An Engram VPP handoff requires this batch's hash ids")
    return hashes
