import pytest
import torch

from sglang.kernels.ops.attention.target_verify_metadata import (
    TARGET_VERIFY_METADATA_MAX_REQS,
    _target_verify_metadata_kernel,
    target_verify_metadata,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")

MAX_BS = 16
SENTINEL = -7


def _buffers(qo_dtype):
    def buf(dtype):
        return torch.full((MAX_BS + 1,), SENTINEL, dtype=dtype, device="cuda")

    return {
        "qo_indptr": buf(qo_dtype),
        "kv_indptr": buf(torch.int32),
        "mask_indptr": buf(torch.int64),
        "window_kv_indptr": buf(torch.int32),
        "window_kv_lens": buf(torch.int32),
        "window_kv_start": buf(torch.int32),
    }


def _reference(seq_lens, rows, window, floors, out):
    """The torch ops the launch replaces, as the backend runs them."""
    bs = seq_lens.numel()
    out["qo_indptr"][: bs + 1] = torch.arange(
        0, (1 + bs) * rows, step=rows, dtype=torch.int32, device="cuda"
    )
    out["kv_indptr"][1 : bs + 1] = torch.cumsum(seq_lens, dim=0)
    out["mask_indptr"][1 : bs + 1] = torch.cumsum(rows * (seq_lens + rows), dim=0)
    if window is None:
        return
    lens = torch.minimum(seq_lens, torch.tensor(window))
    if floors is not None:
        padded = torch.nn.functional.pad(floors, (0, bs - floors.numel()))
        lens = torch.minimum(lens, seq_lens - padded)
    out["window_kv_indptr"][1 : bs + 1] = torch.cumsum(lens, dim=0)
    out["window_kv_lens"][:bs] = lens
    out["window_kv_start"][:bs] = seq_lens - lens


def _check(seq_lens, rows, window, floors, qo_dtype=torch.int64):
    ref, got = _buffers(qo_dtype), _buffers(qo_dtype)
    _reference(seq_lens, rows, window, floors, ref)
    rail = {}
    if window is not None:
        rail = dict(
            window=window,
            floors=floors,
            window_kv_indptr=got["window_kv_indptr"],
            window_kv_lens=got["window_kv_lens"],
            window_kv_start=got["window_kv_start"],
        )
    target_verify_metadata(
        seq_lens=seq_lens,
        rows=rows,
        qo_indptr=got["qo_indptr"],
        kv_indptr=got["kv_indptr"],
        mask_indptr=got["mask_indptr"],
        **rail,
    )
    for name in ref:
        assert torch.equal(ref[name], got[name]), (name, ref[name], got[name])


def _lens(bs, window, gen):
    picks = [1, 5, window - 1, window, window + 1, 180_000, 262_143]
    out = [
        picks[int(torch.randint(len(picks), (1,), generator=gen))] for _ in range(bs)
    ]
    return torch.tensor(out, dtype=torch.int64, device="cuda")


@pytest.mark.parametrize("bs", range(1, TARGET_VERIFY_METADATA_MAX_REQS + 1))
@pytest.mark.parametrize("window", [None, 512, 8192])
@pytest.mark.parametrize("floors", ["none", "short", "full"])
@pytest.mark.parametrize("qo_dtype", [torch.int32, torch.int64])
def test_matches_torch_ops(bs, window, floors, qo_dtype):
    gen = torch.Generator().manual_seed(bs * 1000 + (window or 0))
    for rows in (1, 6, 7):
        seq_lens = _lens(bs, window or 512, gen)
        if floors == "none" or window is None:
            fl = None
        else:
            n = bs if floors == "full" else max(bs - 1, 1)
            hi = seq_lens[:n].cpu()
            fl = (torch.rand(n, generator=gen) * hi).to(torch.int64).cuda()
        _check(seq_lens, rows, window, fl, qo_dtype)


def test_graph_padded_rows():
    # A padded graph batch: the padded rows have length 1 and no floor.
    seq_lens = torch.tensor([9000, 300, 1, 1], dtype=torch.int64, device="cuda")
    floors = torch.tensor([1000, 0], dtype=torch.int64, device="cuda")
    _check(seq_lens, 7, 8192, floors)
    _check(seq_lens, 7, 512, None)


def test_one_build_for_every_batch():
    def builds():
        return len(
            _target_verify_metadata_kernel.device_caches[torch.cuda.current_device()][0]
        )

    gen = torch.Generator().manual_seed(1)
    _check(_lens(3, 8192, gen), 7, 8192, None)
    before = builds()
    for bs in range(1, TARGET_VERIFY_METADATA_MAX_REQS + 1):
        seq_lens = _lens(bs, 8192, gen)
        floors = torch.zeros(bs, dtype=torch.int64, device="cuda")
        _check(seq_lens, 7, 8192, None)
        _check(seq_lens, 6, 512, floors)
        # a misaligned view of the lengths
        wide = torch.cat([seq_lens.new_ones(1), seq_lens])
        _check(wide[1:], 7, 8192, floors[: max(bs - 1, 1)])
    assert builds() == before
