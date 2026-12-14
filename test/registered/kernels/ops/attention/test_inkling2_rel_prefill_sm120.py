"""Inkling-2 global prefill on SM120 with shuffled paged KV."""

import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability() != (12, 0),
    reason="Requires NVIDIA SM120",
)


@pytest.mark.parametrize(
    "queries,lengths",
    [
        ([128], [128]),
        ([128], [262144]),
        ([512], [262656]),
        ([1025], [1025]),
        ([4096], [4096]),
        ([8192], [16385]),
        ([129, 17, 256, 3841], [1023, 1024, 1025, 11201]),
    ],
)
def test_split_rel_prefill(queries, lengths):
    from sglang.kernels.ops.attention.flash_attention_v4_sm120 import (
        flash_attn_with_kvcache,
    )
    from sglang.kernels.ops.attention.inkling2_rel_prefill_sm120 import (
        split_rel_prefill,
    )

    g = torch.Generator(device="cuda").manual_seed(42)

    def rand(*shape):
        return torch.randn(*shape, generator=g, device="cuda", dtype=torch.bfloat16)

    tokens = sum(queries)
    pages = (max(lengths) + 127) // 128
    count = pages * len(queries)
    q = rand(tokens, 24, 128)
    k, v = rand(count, 128, 8, 128), rand(count, 128, 8, 128)
    bias = rand(tokens, 24, 1024)
    # Amplify the last biased position to expose an off-by-one split.
    bias[..., -1] = 8
    common = dict(
        q=q,
        k_cache=k,
        v_cache=v,
        rel_bias=bias,
        page_table=torch.randperm(
            count, device="cuda", generator=g, dtype=torch.int32
        ).view(-1, pages),
        cache_seqlens=torch.tensor(lengths, device="cuda", dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, *queries], device="cuda").cumsum(
            0, dtype=torch.int32
        ),
        max_seqlen_q=max(queries),
        softmax_scale=128**-0.5,
    )

    def check(actual, merged):
        ref, lse, *_ = flash_attn_with_kvcache(
            **common,
            causal=True,
            pack_gqa=False,
            num_splits=1,
            return_softmax_lse=True,
            out=torch.empty_like(q, dtype=torch.float32),
        )
        torch.testing.assert_close(merged, lse.T, rtol=0, atol=2e-5)
        # FA4 rounds softmax probabilities to BF16 before the PV product.
        rel_l2 = torch.linalg.vector_norm(actual - ref) / torch.linalg.vector_norm(ref)
        assert rel_l2 < 0.005

    out, lse = split_rel_prefill(**common)
    check(out, lse)
    if lengths == [262144]:
        # Independently reconstruct the final row of head 0 in logical KV order.
        # This also checks the bias orientation and the GQA mapping for head 0.
        order = common["page_table"][0].long()
        keys = k[:, :, 0].index_select(0, order).flatten(0, 1).float()
        values = v[:, :, 0].index_select(0, order).flatten(0, 1).float()
        logits = (keys @ q[-1, 0].float()) * common["softmax_scale"]
        logits[-1024:] += bias[-1, 0].flip(0).float()
        expected = logits.softmax(0) @ values
        torch.testing.assert_close(lse[-1, 0], logits.logsumexp(0), rtol=0, atol=2e-5)
        assert (out[-1, 0] - expected).norm() < 0.005 * expected.norm()

    if len(queries) > 1:
        # Replay with new device-side lengths and physical pages. The third
        # sequence loses its entire far segment, the first two acquire one.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = split_rel_prefill(**common)
        common["cache_seqlens"].copy_(
            torch.tensor([4097, 2048, 256, 8192], device="cuda", dtype=torch.int32)
        )
        table = common["page_table"]
        table.copy_(table.flip(1))
        graph.replay()
        check(*captured)


def test_first_far_key():
    """The final query has one far key and one boosted last-near key."""
    from sglang.kernels.ops.attention.inkling2_rel_prefill_sm120 import (
        split_rel_prefill,
    )

    opts = dict(device="cuda", dtype=torch.bfloat16)
    q = torch.zeros(1025, 24, 128, **opts)
    k = torch.zeros(9, 128, 8, 128, **opts)
    v = torch.zeros_like(k)
    v[0, 0, :, 0] = 1
    v[0, 1, :, 1] = 1
    bias = torch.zeros(1025, 24, 1024, **opts)
    bias[..., -1] = 8
    out, lse = split_rel_prefill(
        q,
        k,
        v,
        bias,
        page_table=torch.arange(9, device="cuda", dtype=torch.int32)[None],
        cache_seqlens=torch.tensor([1025], device="cuda", dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 1025], device="cuda", dtype=torch.int32),
        max_seqlen_q=1025,
        softmax_scale=128**-0.5,
    )
    # With QK = 0 the unnormalized weights at distances 1024 and 1023
    # are exactly 1 and exp(8). The other 1023 visible keys have weight 1.
    weights = torch.tensor([0.0, 8.0], device="cuda").exp()
    denom = 1024 + weights[1]
    torch.testing.assert_close(lse[-1], denom.log().expand(24))
    torch.testing.assert_close(out[-1, :, :2], (weights / denom).expand(24, 2))
