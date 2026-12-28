# SPDX-License-Identifier: Apache-2.0
import pytest
import torch

from sglang.multimodal_gen.runtime.models.dits.magi2_npu import (
    _grid_batches,
    apply_sinks,
    grid_attention,
    grouped_experts,
    sink_attention,
)
from sglang.multimodal_gen.runtime.models.dits.magi2_parallel import (
    head_range,
    pack_heads,
    unpack_heads,
)
from sglang.multimodal_gen.runtime.models.dits.magi2_refiner import (
    Magi2BlockGrid,
    build_mask_mod,
)


@pytest.mark.parametrize("size", [1, 4, 8])
def test_expert_transport(size):
    x = torch.arange(5 * 12 * 3).reshape(5, 12, 3)
    wire = pack_heads(x, size)
    for rank in range(size):
        start, stop = head_range(12, size, rank)
        torch.testing.assert_close(wire[:, rank, : stop - start], x[:, start:stop])
        wire[:, rank, stop - start :] = -1
    torch.testing.assert_close(unpack_heads(wire, 12), x.flatten(1))


@pytest.mark.parametrize("tail,pad", [(0, 0), (0, 5), (3, 7)])
def test_grid_batches(tail, pad):
    grid = Magi2BlockGrid((5, 7, 9), (2, 2, 2), (1, 0, 1), tail, pad)
    row = torch.arange(grid.seq_len)
    mask = build_mask_mod(grid=grid, device=torch.device("cpu"))
    expected = mask(None, None, row[:, None], row[None, :])
    actual = torch.zeros_like(expected)
    offset = 0
    for spans, qb, kb in _grid_batches(grid):
        keys = torch.cat([row[a:b] for a, b in spans])
        for i in range(len(qb) - 1):
            ids = keys[kb[i] : kb[i + 1]]
            assert ids.unique().numel() == ids.numel()
            actual[offset + qb[i] : offset + qb[i + 1], ids] = True
        offset += qb[-1]
    assert offset == grid.seq_len
    torch.testing.assert_close(actual, expected)


def test_sink_denominator():
    scores = torch.randn(3, 11, 11)
    sinks = torch.tensor([-50.0, 2.0, 50.0])
    v = torch.randn(3, 11, 16)
    plain = (scores.softmax(-1) @ v).transpose(0, 1)
    actual = apply_sinks(plain, scores.logsumexp(-1), sinks)
    logits = torch.cat([scores, sinks[:, None, None].expand(-1, 11, 1)], -1)
    expected = (logits.softmax(-1)[..., :-1] @ v).transpose(0, 1)
    torch.testing.assert_close(actual, expected)


@pytest.mark.skipif(
    not hasattr(torch, "npu") or not torch.npu.is_available(), reason="requires Ascend"
)
def test_ascend_preview():
    from sglang.multimodal_gen.runtime.models.dits.magi2_layers import (
        swiglu7_interleaved,
    )

    def rand(*shape):
        return torch.randn(*shape, device="npu", dtype=torch.bfloat16)

    q, k, v = (rand(131, 3, 128) for _ in range(3))
    sinks = torch.tensor([1.0, 5.0, 8.0], device="npu")
    cu = torch.tensor([0, 128, 131], dtype=torch.int32, device="npu")
    actual = sink_attention(q, k, v, cu, 128**-0.5, sinks)
    for span in (slice(128), slice(128, None)):
        a, b, c = (t[span].cpu().float().transpose(0, 1) for t in (q, k, v))
        scores = a @ b.transpose(-1, -2) / 128**0.5
        logits = torch.cat(
            [scores, sinks.cpu()[:, None, None].expand(-1, a.size(1), 1)], -1
        )
        expected = logits.softmax(-1)[..., :-1] @ c
        torch.testing.assert_close(
            actual[span].cpu().float(), expected.transpose(0, 1), atol=0.02, rtol=0.02
        )

    x = rand(129, 128)
    ids = torch.randint(0, 8, (129, 2), device="npu")
    weights = torch.rand(129, 2, device="npu")
    w13, w2 = rand(8, 256, 128) / 12, rand(8, 128, 128) / 12
    actual = grouped_experts(x, ids, weights, w13, w2)
    projected = w13.cpu()[ids.cpu()] @ x.cpu()[:, None, :, None]
    activated = swiglu7_interleaved(projected.squeeze(-1))
    down = w2.cpu()[ids.cpu()] @ activated.unsqueeze(-1)
    expected = (down.squeeze(-1).float() * weights.cpu()[..., None]).sum(1)
    torch.testing.assert_close(actual.cpu().float(), expected, atol=0.04, rtol=0.04)


@pytest.mark.skipif(
    not hasattr(torch, "npu") or not torch.npu.is_available(), reason="requires Ascend"
)
def test_ascend_refiner_gqa():
    grid = Magi2BlockGrid((5, 7, 9), (2, 2, 2), (1, 0, 1), 3, 7)
    q, k, v = (
        torch.randn(grid.seq_len, heads, 128, device="npu", dtype=torch.bfloat16)
        for heads in (4, 1, 1)
    )
    actual = grid_attention(q, k, v, grid, 128**-0.5)
    row = torch.arange(grid.seq_len)
    mask = build_mask_mod(grid=grid, device=torch.device("cpu"))
    keep = mask(None, None, row[:, None], row[None, :])
    a, b, c = (t.cpu().float().transpose(0, 1) for t in (q, k, v))
    scores = a @ b.transpose(-1, -2) / 128**0.5
    expected = scores.masked_fill(~keep, -torch.inf).softmax(-1) @ c
    torch.testing.assert_close(
        actual.cpu().float(), expected.transpose(0, 1), atol=0.02, rtol=0.02
    )
