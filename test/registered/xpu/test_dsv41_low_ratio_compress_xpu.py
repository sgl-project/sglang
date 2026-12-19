"""XPU fused DeepSeek-V4.1 low-ratio compressor: the Triton pair pooling, state
update and RMSNorm must match _low_ratio_compress_torch's torch ops."""

import sys

import pytest
import torch

from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_xpu_ci

register_xpu_ci(est_time=10, suite="stage-b-test-1-gpu-xpu")

pytestmark = pytest.mark.skipif(not is_xpu(), reason="XPU required")

DEVICE = "xpu"
D = 512
EPS = 1e-6


def _clear_row(buf, row):
    buf[row, :D] = 0
    buf[row, D:] = float("-inf")


def _reference_norm(x, weight):
    dtype = x.dtype
    x = x.float()
    x = x * torch.rsqrt(x.square().mean(-1, keepdim=True) + EPS)
    return (weight * x).to(dtype)


def _reference_c2(kv, score, req, pos, pad, out_loc, buf, weight, ring):
    """_low_ratio_pair_partners + pool_pairs + finish, on a flat state buffer."""
    n = pos.shape[0]

    def loc(r, p):
        return (r * ring + p % ring).masked_fill_(p < 0, -1)

    carried = buf[loc(req, (pos - 1).masked_fill(pad, -1))]
    in_batch = torch.zeros_like(pad)
    in_batch[1:] = (
        (req[1:] == req[:-1]) & (pos[1:] == pos[:-1] + 1) & ~pad[1:] & ~pad[:-1]
    )
    p_kv = torch.where(in_batch[:, None], torch.roll(kv, 1, 0), carried[:, :D])
    p_score = torch.where(in_batch[:, None], torch.roll(score, 1, 0), carried[:, D:])
    keep = ~pad
    if n > ring:
        keep[:-ring] &= (req[:-ring] != req[ring:]) | pad[ring:]
    buf[loc(req, pos.masked_fill(~keep, -1))] = torch.cat([kv, score], dim=-1)
    _clear_row(buf, -1)
    weights = torch.stack([p_score, score], 1).softmax(dim=1)
    pooled = (torch.stack([p_kv, kv], 1) * weights).sum(1)
    latent = _reference_norm(pooled.to(torch.bfloat16), weight)
    group_pos = torch.where(pos % 2 == 1, pos - 1, pos)
    slots = torch.where(out_loc >= 0, out_loc, torch.zeros_like(out_loc))
    return latent, group_pos, slots


def _ar(n):
    return torch.arange(n, device=DEVICE)


def _single_request(n, start):
    req = torch.full((n,), 3, dtype=torch.int64, device=DEVICE)
    return req, _ar(n) + start, torch.zeros(n, dtype=torch.bool, device=DEVICE)


def _mixed_extend():
    lens, starts = [5, 1, 130, 2, 77], [0, 9, 64, 3, 1000]
    req = [torch.full((l,), i, dtype=torch.int64) for i, l in enumerate(lens)]
    pos = [torch.arange(s, s + l) for s, l in zip(starts, lens)]
    req = torch.cat(req + [torch.zeros(6, dtype=torch.int64)]).to(DEVICE)
    pos = torch.cat(pos + [torch.zeros(6, dtype=torch.int64)]).to(DEVICE)
    pad = torch.zeros(pos.shape[0], dtype=torch.bool, device=DEVICE)
    pad[-6:] = True
    return req, pos, pad


def _decode():
    req = _ar(22) % 20
    pos = torch.randint(1, 5000, (22,), device=DEVICE)
    pad = torch.zeros(22, dtype=torch.bool, device=DEVICE)
    pad[-2:] = True  # padded graph rows
    return req, pos, pad


def _verify():
    req = _ar(160) // 8
    pos = torch.randint(0, 3000, (20,), device=DEVICE).repeat_interleave(8)
    return req, pos + _ar(160) % 8, torch.zeros(160, dtype=torch.bool, device=DEVICE)


@pytest.mark.parametrize(
    "case,ring",
    [
        ("prefill_from_zero", 2),
        ("chunk_odd_start", 2),
        ("mixed_extend_with_pad", 2),
        ("decode", 2),
        ("decode", 16),
        ("verify", 16),
    ],
)
def test_c2_pool_norm_matches_torch(case, ring):
    from sglang.kernels.ops.attention.dsv4.low_ratio_compress_xpu import (
        low_ratio_c2_pool_norm,
    )

    torch.manual_seed(0)
    req, pos, pad = {
        "prefill_from_zero": lambda: _single_request(4096, 0),
        "chunk_odd_start": lambda: _single_request(1001, 777),
        "mixed_extend_with_pad": _mixed_extend,
        "decode": _decode,
        "verify": _verify,
    }[case]()
    n = pos.shape[0]
    kv = torch.randn(n, D, device=DEVICE) * 2
    score = torch.randn(n, D, device=DEVICE) * 3
    weight = torch.rand(D, device=DEVICE) + 0.5
    out_loc = torch.where(pos % 2 == 1, _ar(n), -1).to(torch.int32)
    num_req = int(req.max()) + 1
    state = torch.randn(num_req * ring + 1, 2 * D, device=DEVICE)
    _clear_row(state, -1)
    ref_state = state.clone()

    ref = _reference_c2(kv, score, req, pos, pad, out_loc, ref_state, weight, ring)
    latent, group_pos, slots = low_ratio_c2_pool_norm(
        kv, score, req, pos, pad, out_loc, state, weight, EPS, ring_size=ring
    )

    torch.testing.assert_close(group_pos, ref[1], rtol=0, atol=0)
    torch.testing.assert_close(slots, ref[2], rtol=0, atol=0)
    torch.testing.assert_close(state, ref_state, rtol=0, atol=0)
    # Exp and division round differently from torch's softmax: at most one bf16 ulp.
    torch.testing.assert_close(latent.float(), ref[0].float(), rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_compress_finish_matches_torch(dtype):
    from sglang.kernels.ops.attention.dsv4.low_ratio_compress_xpu import (
        compress_finish,
    )

    torch.manual_seed(0)
    x = torch.randn(333, D, device=DEVICE).to(dtype)
    weight = torch.rand(D, device=DEVICE) + 0.5
    ref = _reference_norm(x.to(torch.bfloat16), weight)
    torch.testing.assert_close(
        compress_finish(x, weight, EPS).float(), ref.float(), rtol=1e-2, atol=1e-2
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
