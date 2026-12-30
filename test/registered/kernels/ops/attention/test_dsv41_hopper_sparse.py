import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="extra-b", runner_config="8-gpu-h200")


def _cache(page):
    codes = torch.randn(16, page, 448, device="cuda").to(torch.float8_e4m3fn)
    rope = torch.randn(16, page, 64, device="cuda", dtype=torch.bfloat16)
    packed = torch.empty(16, page * 584, dtype=torch.uint8, device="cuda")
    values = packed[:, : page * 576].view(16, page, 576)
    values[..., :448] = codes.view(torch.uint8)
    values[..., 448:] = rope.view(torch.uint8)
    scales = packed[:, page * 576 :].view(16, page, 8)
    scales.random_(125, 129)
    gain = torch.exp2(scales[..., :7].float() - 127).repeat_interleave(64, -1)
    keys = torch.cat((codes.float() * gain, rope.float()), dim=-1)
    return packed.view(16, page, 584), keys.flatten(0, 1)


@pytest.mark.parametrize(
    "rows,window,width", [(5, 192, 0), (6, 128, 0), (6, 128, 512), (24, 128, 0)]
)
def test_hopper_sparse_replay(rows, window, width):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("requires Hopper")
    from sglang.kernels.ops.attention.dsv4.hopper_sparse_mla import (
        HopperSparseRoPE,
        sparse_mla,
    )

    torch.manual_seed(19)
    q = torch.randn(rows, 64, 512, device="cuda", dtype=torch.bfloat16)[:, :16]
    sink = torch.randn(16, device="cuda")
    pos = torch.arange(rows, device="cuda")
    phase = torch.randn(rows, 32, device="cuda")
    freq = torch.polar(torch.ones_like(phase), phase)
    table = torch.view_as_real(freq).flatten(1)
    cache, keys = _cache(256)
    extra, other = _cache(64)
    idx = torch.randint(len(keys), (rows, window), dtype=torch.int32, device="cuda")
    cmp = torch.randint(len(other), (rows, width), dtype=torch.int32, device="cuda")
    lens = torch.full((rows,), window, dtype=torch.int32, device="cuda")
    lengths = torch.full_like(lens, width)
    out = torch.empty_like(q, memory_format=torch.contiguous_format)
    ref = torch.empty_like(out)

    def run(dest, fuse):
        sparse_mla(
            q,
            cache,
            idx,
            lens,
            extra if width else None,
            cmp if width else None,
            lengths if width else None,
            sink,
            512**-0.5,
            pos,
            table,
            dest,
            fuse=fuse,
        )

    def dispatch(cache_arg):
        rope = HopperSparseRoPE(pos, freq)
        result = rope.try_forward(
            q[:, None],
            cache_arg,
            idx[:, None],
            lens,
            extra.unsqueeze(2) if width else None,
            cmp[:, None] if width else None,
            lengths if width else None,
            sink,
            512**-0.5,
            fuse=True,
        )
        assert rope.applied == (result is not None)
        return result

    assert dispatch(cache[:, :, None, :528]) is None
    run(out, True)
    torch.testing.assert_close(dispatch(cache.unsqueeze(2)), out, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(out, True)
    for _ in range(8):
        q.normal_()
        lens.random_(1, window + 1)
        lengths.random_(0, width + 1)
        lens[0] = lengths[0] = 0
        lens[-1], lengths[-1] = window, width
        out.fill_(torch.nan)
        graph.replay()
        run(ref, False)
        torch.testing.assert_close(out, ref, rtol=0, atol=0)
        k = torch.cat((keys[idx], other[cmp]), dim=1)
        valid = torch.cat(
            (
                torch.arange(window, device="cuda") < lens[:, None],
                torch.arange(width, device="cuda") < lengths[:, None],
            ),
            dim=1,
        )
        scores = (q.float() @ k.transpose(1, 2)) * 512**-0.5
        scores.masked_fill_(~valid[:, None], -torch.inf)
        weights = torch.cat(
            (scores, sink[None, :, None].expand(rows, -1, 1)), dim=-1
        ).softmax(-1)
        expected = (weights[..., :-1] @ k).bfloat16()
        pairs = torch.view_as_complex(
            expected[..., -64:].float().reshape(rows, 16, 32, 2)
        )
        expected[..., -64:] = torch.view_as_real(pairs * freq[:, None].conj()).flatten(
            -2
        )
        torch.testing.assert_close(out, expected, atol=0.02, rtol=0.02)
