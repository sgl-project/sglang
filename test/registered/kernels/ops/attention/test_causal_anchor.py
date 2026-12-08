"""FA3 clean-anchor correctness, paging, padding and CUDA graph replay."""

import sys

import pytest
import torch

from sglang.kernels.ops.attention.causal_anchor import flash_attn_with_causal_anchor
from sglang.kernels.ops.attention.flash_attention import flash_attn_with_kvcache
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=40, stage="base-b-kernel-unit", runner_config="1-gpu-large")
pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 9,
    reason="FA3 requires Hopper",
)


def reference(kwargs, block_size):
    """Direct training mask, independent of the two-call FA3 construction."""
    q, keys, values = kwargs["q"], kwargs["k_cache"], kwargs["v_cache"]
    result = torch.zeros_like(q)
    for row, length in enumerate(kwargs["cache_seqlens"].tolist()):
        if length == 0:
            continue
        table = kwargs["page_table"][row].long()
        k = keys[table].flatten(0, 1)[:length].repeat_interleave(4, 1)
        v = values[table].flatten(0, 1)[:length].repeat_interleave(4, 1)
        offset = torch.arange(block_size, device=q.device)[:, None]
        key = torch.arange(length, device=q.device)[None, :]
        anchor = length - block_size
        context = (key < anchor) & (anchor + offset - key <= kwargs["window_size"][0])
        block = (key >= anchor) & ((offset > 0) | (key <= anchor + offset))
        query = q[row * block_size : (row + 1) * block_size].float()
        scores = torch.einsum("qhd,khd->hqk", query, k.float()) * 128**-0.5
        probabilities = scores.masked_fill(
            ~(context | block)[None], -torch.inf
        ).softmax(-1)
        result[row * block_size : (row + 1) * block_size] = torch.einsum(
            "hqk,khd->qhd", probabilities, v.float()
        )
    return result


def make_inputs(page_size, batch):
    torch.manual_seed(31)
    block = 16
    contexts = [0, 1, 17, 128, 8191, 8192, 8210, 55][:batch]
    pages = (max(contexts) + block + page_size - 1) // page_size
    lengths = torch.tensor(
        [n + block for n in contexts], device="cuda", dtype=torch.int32
    )
    if batch > 1:
        lengths[0] = 0  # Padded request in a captured graph.
    return dict(
        q=torch.randn(batch * block, 32, 128, device="cuda", dtype=torch.bfloat16),
        k_cache=torch.randn(
            batch * pages, page_size, 8, 128, device="cuda", dtype=torch.bfloat16
        ),
        v_cache=torch.randn(
            batch * pages, page_size, 8, 128, device="cuda", dtype=torch.bfloat16
        ),
        page_table=torch.randperm(batch * pages, device="cuda")
        .view(batch, pages)
        .to(torch.int32),
        cache_seqlens=lengths,
        cu_seqlens_q=torch.arange(batch + 1, device="cuda", dtype=torch.int32) * block,
        max_seqlen_q=block,
        softmax_scale=128**-0.5,
        causal=False,
        window_size=(8191, 8191),
        num_splits=0,
        out=None,
    )


@pytest.mark.parametrize("page_size", [1, 16])
@pytest.mark.parametrize("batch", [1, 8])
def test_fa3_matches_training_mask(page_size, batch):
    kwargs = make_inputs(page_size, batch)
    expected = reference(kwargs, 16)
    raw = flash_attn_with_kvcache(**kwargs)
    actual = flash_attn_with_causal_anchor(
        flash_attn_with_kvcache, block_size=16, **kwargs
    )
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(
        actual.view(batch, 16, 32, 128)[:, 1:],
        raw.view(batch, 16, 32, 128)[:, 1:],
        rtol=0,
        atol=0,
    )


def test_fa3_graph_replay_refreshes_anchor_metadata():
    kwargs = make_inputs(16, 8)
    for _ in range(3):
        flash_attn_with_causal_anchor(flash_attn_with_kvcache, block_size=16, **kwargs)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = flash_attn_with_causal_anchor(
            flash_attn_with_kvcache, block_size=16, **kwargs
        )
    for lengths in (
        [0, 17, 33, 64, 100, 200, 300, 16],
        [16, 0, 22, 128, 8207, 8208, 8226, 71],
    ):
        kwargs["q"].normal_()
        kwargs["cache_seqlens"].copy_(
            torch.tensor(lengths, device="cuda", dtype=torch.int32)
        )
        graph.replay()
        torch.testing.assert_close(
            captured, reference(kwargs, 16), rtol=2e-2, atol=2e-2
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
