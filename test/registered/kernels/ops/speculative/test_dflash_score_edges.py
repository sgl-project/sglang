import pytest
import torch

from sglang.kernels.ops.speculative.dflash import (
    score_edges_triton,
    score_edges_triton_applies,
)
from sglang.srt.models.dflash import _score_edges
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.mark.parametrize("batch", [0, 1, 3])
@pytest.mark.parametrize("unary_dtype", [torch.float32, torch.bfloat16])
def test_matches_compiled_reference(batch, unary_dtype):
    # The DFlash2 selector: 8-token blocks (7 slots), top-16 candidates, rank-256 codebooks. The kernel keeps the
    # reference's rounding points (BF16 product, FP32-accumulated contraction rounded to BF16, then the unary add), so
    # it matches the torch.compile'd _score_edges bit for bit.
    vocab, rank, top_k, slots = 4099, 256, 16, 7
    gen = torch.Generator(device="cuda").manual_seed(batch * 10 + 1)
    kw = dict(
        predecessor_table=(
            torch.randn(vocab, rank, device="cuda", generator=gen) * 0.1
        ).bfloat16(),
        successor_table=(
            torch.randn(vocab, rank, device="cuda", generator=gen) * 0.1
        ).bfloat16(),
        candidate_ids=torch.randint(
            0, vocab, (batch, slots, top_k), device="cuda", generator=gen
        ),
        unary_logits=torch.randn(batch, slots, top_k, device="cuda", generator=gen).to(
            unary_dtype
        ),
        hidden=torch.randn(batch, slots, rank, device="cuda", generator=gen).bfloat16(),
        anchor_token_ids=torch.randint(
            0, vocab, (batch,), device="cuda", generator=gen
        ),
        top_k=top_k,
    )
    assert score_edges_triton_applies(
        kw["predecessor_table"], kw["candidate_ids"], kw["hidden"], top_k
    )
    out = score_edges_triton(**kw)
    assert out.shape == (batch, slots, top_k, top_k)
    if batch == 0:
        return
    torch.testing.assert_close(out, _score_edges(**kw), rtol=0, atol=0)
