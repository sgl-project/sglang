"""Regression tests for automatic strided KDA preparation, including state writes."""

import sys
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.attention.fla import kda
from sglang.kernels.ops.attention.fla.kda_qkv_pack import (
    kda_qkv_pack,
    supports_kda_qkv_pack,
)
from sglang.kernels.ops.attention.fla.l2norm import l2norm_fwd
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=180, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(
    torch.version.cuda is None or not torch.cuda.is_available(), reason="CUDA required"
)


@pytest.mark.parametrize("length", [1, 65, 4237, 32768])
@pytest.mark.parametrize("contiguous_v", [False, True])
def test_strided_pack_bit_parity_and_graph(length, contiguous_v):
    torch.manual_seed(45)
    x = torch.randn((1, length, 6144), device="cuda", dtype=torch.bfloat16)
    q, k, v = [z.unflatten(-1, (16, 128)) for z in x.chunk(3, dim=-1)]
    if contiguous_v:
        v = v.contiguous()

    def reference():
        return l2norm_fwd(q.contiguous()), l2norm_fwd(k.contiguous()), v.contiguous()

    actual = kda_qkv_pack(q, k, v)
    for a, b in zip(actual, reference()):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    # Holding the output V must not keep the newly allocated Q/K planes live.
    assert (
        actual[2].untyped_storage().data_ptr() != actual[0].untyped_storage().data_ptr()
    )
    assert (
        actual[2].untyped_storage().data_ptr() != actual[1].untyped_storage().data_ptr()
    )
    if v.is_contiguous():
        assert actual[2].data_ptr() == v.data_ptr()
    else:
        assert actual[2].untyped_storage().nbytes() == v.numel() * v.element_size()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        replay = kda_qkv_pack(q, k, v)
    graph.replay()
    previous = [a.clone() for a in replay]
    # Scaling by a positive constant may leave normalized Q/K unchanged.
    q.neg_()
    k.neg_()
    v.neg_()
    graph.replay()
    for a, b, old in zip(replay, reference(), previous):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
        assert not torch.equal(a, old)


@pytest.mark.parametrize(
    "lengths,dim", [([65], 128), ([65, 67], 128), ([4237], 128), ([65], 64)]
)
@pytest.mark.parametrize("contiguous_v", [False, True])
def test_complete_kda_state_and_track_parity(lengths, dim, contiguous_v):
    torch.manual_seed(46)
    total = sum(lengths)
    mixed = (
        torch.randn((1, total, 3 * 16 * dim), device="cuda", dtype=torch.bfloat16) * 0.1
    )
    q, k, v = [z.unflatten(-1, (16, dim)) for z in mixed.chunk(3, dim=-1)]
    if contiguous_v:
        v = v.contiguous()
    gate = -torch.rand((1, total, 16, dim), device="cuda", dtype=torch.float32) * 0.02
    beta = torch.randn((1, total, 16), device="cuda", dtype=torch.float32)
    cu = torch.tensor(
        [0] + list(__import__("itertools").accumulate(lengths)),
        device="cuda",
        dtype=torch.int64,
    )
    pool = (
        torch.randn((4, 2, 16, dim, dim), device="cuda", dtype=torch.bfloat16) * 0.001
    )
    indices = torch.tensor([3, 1][: len(lengths)], device="cuda", dtype=torch.int64)
    # Chunk 1 starts after each sequence's first 64 tokens.
    snapshots = torch.ones(len(lengths), device="cuda", dtype=torch.int32)

    def run(normalize_in_kernel):
        state = pool.clone()[:, 0]
        track = torch.full(
            (len(lengths), 16, dim, dim),
            float("nan"),
            device="cuda",
            dtype=torch.float32,
        )
        # Each run needs its own V because contiguous inputs are overwritten.
        value = v.clone() if contiguous_v else v
        query, key = q, k
        if not normalize_in_kernel:
            query = l2norm_fwd(q.contiguous())
            key = l2norm_fwd(k.contiguous())
        module = "sglang.kernels.ops.attention.fla.kda_qkv_pack"
        with (
            patch(
                f"{module}.supports_kda_qkv_pack", wraps=supports_kda_qkv_pack
            ) as check,
            patch(f"{module}.kda_qkv_pack", wraps=kda_qkv_pack) as pack,
        ):
            output = kda.chunk_kda(
                query,
                key,
                value,
                gate,
                beta,
                initial_state=state,
                initial_state_indices=indices,
                use_qk_l2norm_in_kernel=normalize_in_kernel,
                cu_seqlens=cu,
                beta_is_raw=True,
                track_state=track,
                track_chunk_idx=snapshots,
            )
        assert check.call_count == int(normalize_in_kernel)
        if normalize_in_kernel and dim == 128:
            pack.assert_called_once()
        else:
            pack.assert_not_called()
        if contiguous_v:
            assert output.data_ptr() == value.data_ptr()
            assert not torch.equal(value, v)
        assert torch.isfinite(track).all(), "Missing or non-finite KDA checkpoint"
        return output, state, track

    before = run(False)
    after = run(True)
    for a, b in zip(after, before):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_large_qkv_token_stride():
    # Keep one head but preserve the 64-head convolution stride. The final
    # token crosses the signed 32-bit element offset with ~4 GiB of storage.
    stride = 3 * 64 * 128
    length = (2**31 - 1) // stride + 2
    x = torch.empty_strided(
        (1, length, 384),
        (length * stride, stride, 1),
        device="cuda",
        dtype=torch.bfloat16,
    )
    x.normal_()
    q, k, v = [z.unsqueeze(2) for z in x.chunk(3, dim=-1)]
    assert (length - 1) * q.stride(1) >= 2**31
    assert supports_kda_qkv_pack(q, k, v)
    actual = kda_qkv_pack(q, k, v)
    expected = l2norm_fwd(q.contiguous()), l2norm_fwd(k.contiguous()), v.contiguous()
    for a, b in zip(actual, expected):
        torch.testing.assert_close(a, b, atol=0, rtol=0)


def test_unsupported_layout_guard():
    cpu = torch.zeros((1, 1, 16, 128), dtype=torch.bfloat16)
    assert not supports_kda_qkv_pack(cpu, cpu, cpu)
    x = torch.zeros((1, 1, 16, 64), device="cuda", dtype=torch.bfloat16)
    assert not supports_kda_qkv_pack(x, x, x)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
