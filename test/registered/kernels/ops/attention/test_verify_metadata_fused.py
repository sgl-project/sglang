"""verify_metadata (the Triton backend's target-verify indptrs in one launch)
against the arange, cumsum and minimum launches it replaces."""

import sys

import pytest
import torch

from sglang.kernels.ops.attention.verify_metadata_fused import verify_metadata
from sglang.test.ci.ci_register import register_amd_ci

# backend-specific: TritonAttnBackend takes the kernel on ROCm only
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

SENTINEL = -7


def _buffers(batch: int):
    """qo, kv, mask and window indptrs (int32) and window offsets (int64), each
    longer than the kernel may write."""
    indptrs = [
        torch.full((batch + 2,), SENTINEL, dtype=torch.int32, device="cuda")
        for _ in range(4)
    ]
    return indptrs + [
        torch.full((batch + 1,), SENTINEL, dtype=torch.int64, device="cuda")
    ]


@pytest.mark.parametrize("seq_dtype", [torch.int32, torch.int64])
# 65 and 100 need more than the kernel's smallest block
@pytest.mark.parametrize("batch", [1, 2, 6, 24, 64, 65, 100])
# None: no window rail; 2048 is below and 200000 above every sequence length
@pytest.mark.parametrize("window", [None, 2048, 200000])
def test_metadata_matches_arange_and_cumsums(seq_dtype, batch, window):
    rows = 6
    gen = torch.Generator(device="cuda").manual_seed(batch)
    seq_lens = torch.randint(
        100, 130000, (batch,), dtype=seq_dtype, device="cuda", generator=gen
    )

    qo, kv, mask, win, win_offsets = _buffers(batch)
    qo[: batch + 1] = torch.arange(
        0, (1 + batch) * rows, step=rows, dtype=torch.int32, device="cuda"
    )
    kv[1 : batch + 1] = torch.cumsum(seq_lens, 0)
    mask[1 : batch + 1] = torch.cumsum(rows * (seq_lens + rows), 0)
    win_lens = win_start = None
    if window is not None:
        win_lens = torch.minimum(seq_lens, torch.tensor(window, device="cuda"))
        win[1 : batch + 1] = torch.cumsum(win_lens, 0)
        win_start = seq_lens - win_lens
        win_offsets[:batch] = win_start

    qo2, kv2, mask2, win2, win_offsets2 = _buffers(batch)
    win_lens2, win_start2 = verify_metadata(
        seq_lens,
        rows,
        qo2[: batch + 1],
        kv2[: batch + 1],
        mask2[: batch + 1],
        window,
        win2 if window is not None else None,
        win_offsets2 if window is not None else None,
    )
    # whole buffers: element 0 of kv / mask / window and everything past the batch
    # stay as allocated
    for name, expected, actual in (
        ("qo_indptr", qo, qo2),
        ("kv_indptr", kv, kv2),
        ("mask_indptr", mask, mask2),
        ("window_indptr", win, win2),
        ("window_offsets", win_offsets, win_offsets2),
    ):
        assert torch.equal(expected, actual), name
    if window is None:
        assert win_lens2 is None and win_start2 is None
    else:
        assert win_lens2.dtype == seq_dtype and win_start2.dtype == seq_dtype
        assert torch.equal(win_lens, win_lens2)
        assert torch.equal(win_start, win_start2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
