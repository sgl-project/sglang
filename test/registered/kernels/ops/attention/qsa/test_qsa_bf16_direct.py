# SPDX-License-Identifier: Apache-2.0
"""Multi-request BF16 QSA target verification on SM120."""

import sys

import pytest
import torch

from sglang.kernels.ops.attention.qsa_bf16_verify import qsa_bf16_verify
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability() == (12, 0)),
    reason="SM120 required",
)

D, HQ, HKV, WIDTH = 256, 16, 2, 4


def _inputs(prefixes):
    gen = torch.Generator(device="cuda").manual_seed(60661)
    batch = len(prefixes)
    rows = batch * WIDTH
    capacity = max(prefixes) + WIDTH
    slots = batch * capacity + 1

    def rand(*shape):
        return torch.randn(*shape, generator=gen, device="cuda").bfloat16()

    # Request IDs, physical slots and block order all differ from row order.
    table = torch.randperm(slots - 1, device="cuda", generator=gen)
    table = (table + 1).int().view(batch, capacity)
    req = torch.arange(batch - 1, -1, -1, device="cuda").repeat_interleave(WIDTH)
    start = torch.tensor(prefixes, device="cuda").repeat_interleave(WIDTH)
    pos = start + torch.arange(rows, device="cuda") % WIDTH
    loc = table[req, pos].long()
    full = (pos + 1) // 4
    blocks = (full[:, None] - 1 - torch.arange(512, device="cuda")).clamp_min(-1)
    k, v = rand(2, slots, HKV, D).unbind()
    nk, nv = rand(rows, 2, HKV, D).unbind(1)
    q = rand(rows, HQ, D)
    pos = pos.int()
    return q, k, v, nk, nv, loc, table, req.int(), blocks.int(), pos + 1, pos, D**-0.5


def _expected(args):
    q, k, v, nk, nv, loc, table, req, blocks, lens, pos, scale = args
    k, v = k.clone(), v.clone()
    active = loc != 0
    k[loc[active]] = nk[active]
    v[loc[active]] = nv[active]
    ref = torch.zeros_like(q, dtype=torch.float32)
    offsets = torch.arange(4, device=q.device)
    # Expand logical positions independently of the kernel's compressed layout.
    rows = zip(active.tolist(), lens.tolist(), pos.tolist())
    for i, (live, length, end) in enumerate(rows):
        if not live:
            continue
        n = min(length, end + 1)
        ids = blocks[i, : n // 4].long()
        ids = ids[(ids >= 0) & (ids < n // 4)]
        prefix = (ids[:, None] * 4 + offsets).flatten()
        tail = torch.arange(n - n % 4, n, device=q.device)
        slots = table[req[i].long(), torch.cat((prefix, tail))].long()
        if not slots.numel():
            continue
        keys, values = k[slots].float(), v[slots].float()
        # Keep score and value reductions in FP32 regardless of TF32 settings.
        query = q[i].float().view(HKV, HQ // HKV, D)
        scores = (query[None] * keys[:, :, None]).sum(-1) * scale
        probs = scores.softmax(0)
        ref[i] = (probs[..., None] * values[:, :, None]).sum(0).view(HQ, D)
    return ref, k, v


def _check(args, out, expected):
    q, k, v = args[:3]
    ref, expected_k, expected_v = expected
    assert out.shape == q.shape and out.dtype == q.dtype and out.device == q.device
    assert torch.isfinite(out).all() and torch.isfinite(ref).all()
    error = (out.float() - ref).abs().amax((1, 2))
    assert (error <= 6e-3 * ref.abs().amax((1, 2))).all(), error
    for actual, wanted in ((k, expected_k), (v, expected_v)):
        assert torch.equal(actual.view(torch.int16), wanted.view(torch.int16))


@pytest.mark.parametrize(
    "prefixes",
    [
        (1, 3),
        (2047, 2052),  # Full 512-block budget plus a tail and a sparse window.
        (299, 262, 102, 93, 28, 149, 256, 478),
        (31, 63, 64, 65) * 8,
    ],
)
@torch.inference_mode()
def test_verify_new_kv(prefixes):
    args = _inputs(prefixes)
    expected = _expected(args)
    out = qsa_bf16_verify(*args)
    _check(args, out, expected)


@torch.inference_mode()
def test_verify_cancellation():
    args = _inputs((1, 2))
    q, k, v, nk, nv, _, table, req = args[:8]
    # The root mixes one old token and one new token with nearly equal
    # probabilities. Rounding both weights to BF16 would erase the signal.
    q.fill_(1)
    for tensor in (k, v, nk, nv):
        tensor.zero_()
    k[:, :, 1] = 2048
    nk[:, :, 1] = 2048
    v[table[req[0].long(), 0].long(), :, 0] = -1
    nk[0, :, 0] = 2**-6
    nv[0, :, 0] = 1
    expected = _expected(args)
    assert 0 < expected[0][0, 0, 0] < 0.001
    _check(args, qsa_bf16_verify(*args), expected)


@torch.inference_mode()
def test_verify_replay():
    args = _inputs((7, 11))
    q, k, v, nk, nv, loc, _, _, blocks, _, _, _ = args
    saved_k, saved_v, saved_loc = k.clone(), v.clone(), loc.clone()
    qsa_bf16_verify(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = qsa_bf16_verify(*args)

    # Reuse the same graph with a masked block and an inactive request, then
    # reactivate it. Reset the cache so warm-up writes cannot hide stale reads.
    for pad in (True, False):
        k.copy_(saved_k)
        v.copy_(saved_v)
        loc.copy_(saved_loc)
        if pad:
            loc[WIDTH:].zero_()
        blocks[0, 0] = -1 if pad else 1
        nk.neg_()
        nv.add_(1)
        expected = _expected(args)
        graph.replay()
        _check(args, out, expected)


@torch.inference_mode()
def test_verify_rejects_unsupported_inputs(monkeypatch):
    args = _inputs((3, 5))
    q, k, v = args[:3]
    before = k.clone(), v.clone()
    assert qsa_bf16_verify(q.half(), *args[1:]) is None
    assert qsa_bf16_verify(*args[:8], args[8][:, :-1], *args[9:]) is None
    monkeypatch.setattr(torch, "are_deterministic_algorithms_enabled", lambda: True)
    assert qsa_bf16_verify(*args) is None
    assert torch.equal(before[0], k) and torch.equal(before[1], v)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
