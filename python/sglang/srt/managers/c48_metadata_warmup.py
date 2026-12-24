"""Precompile C48 metadata-only shapes before readiness on ROCm.

Use scratch tensors with the server's dtypes. Never touch model state or RNG.
Validate the scratch outputs to catch incompatible kernels at startup.
"""
import torch


def warm_c48_metadata(device):
    from sglang.kernels.ops.attention.linear.kda_replayssm_spec_decode import (
        _kda_replayssm_clear_pending_kernel,
        _kda_replayssm_take_pending_kernel,
    )
    from sglang.kernels.ops.speculative.dflash import _prepare_dflash_mamba_commit

    interval = 1 << 21
    maximum = 48
    # A four-token commit straddles the tracking boundary after token two.
    prefix = torch.full((maximum,), interval - 2, dtype=torch.int64, device=device)
    commit = torch.full((maximum,), 4, dtype=torch.int32, device=device)
    results = torch.full((2, maximum, maximum), -2, dtype=torch.int64, device=device)
    tracked = torch.full_like(results[0], -2)
    for size in range(1, maximum + 1):
        row = size - 1
        for track in (False, True):
            _prepare_dflash_mamba_commit(
                prefix[:size],
                commit[:size],
                results[int(track), row, :size],
                tracked[row, :size],
                interval if track else 1,
                track,
            )
    mask = torch.ones((maximum, maximum), dtype=torch.bool, device=device).tril()
    expect = torch.where(mask, 3, -2)
    if not torch.equal(results, expect.expand_as(results)) or not torch.equal(
        tracked, torch.where(mask, 1, -2)
    ):
        raise RuntimeError("C48 warmup DFlash commit metadata mismatch")

    # B is runtime in the pending kernels. Exercise scalar 1, a nonmultiple
    # of 16 and a multiple of 16, plus both common slot-index dtypes.
    for dtype in (torch.int32, torch.int64):
        for size in (1, 7, 16):
            slots = torch.arange(size, dtype=dtype, device=device)
            pending = torch.full((size,), 3, dtype=torch.int32, device=device)
            taken = torch.full_like(pending, -1)
            _kda_replayssm_take_pending_kernel[(1,)](
                slots, pending, taken, size, 1, NULL_BLOCK_ID=-1, BLOCK=64
            )
            if torch.count_nonzero(pending).item() or not torch.all(taken == 3).item():
                raise RuntimeError("C48 warmup KDA pending metadata mismatch")
            _kda_replayssm_clear_pending_kernel[(1,)](
                slots, taken, size, 1, NULL_BLOCK_ID=-1, BLOCK=64
            )
            if torch.count_nonzero(taken).item():
                raise RuntimeError("C48 warmup KDA clear failed")
