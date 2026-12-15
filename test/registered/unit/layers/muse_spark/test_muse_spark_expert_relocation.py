"""Muse Spark BF16 experts on the TRT-LLM kernel: relocated expert storage and
expert windows must give bit-identical outputs to the experts they stand for."""

import pytest
import torch

from sglang.srt.layers.muse_spark import muse_spark_bf16_moe as bf16_moe
from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import (
    MuseSpark1xBf16Experts,
    TrtllmExpertWindow,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="4-gpu-b200")

E, LOCAL, H, I, TOP_K, T = 16, 8, 4096, 4096, 8, 96

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not bf16_moe._trtllm_bf16_moe_supported(torch.device("cuda")),
    reason="needs the SM10x TRT-LLM BF16 MoE kernel",
)


def _weights(n, seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    w13 = torch.randn(n, 2 * I, H, generator=g, device="cuda") * H**-0.5
    w2 = torch.randn(n, H, I, generator=g, device="cuda") * I**-0.5
    return w13.bfloat16(), w2.bfloat16()


def _experts(offset, w13, w2):
    with torch.device("cuda"):
        experts = MuseSpark1xBf16Experts(
            num_experts=E,
            num_local_experts=w13.shape[0],
            local_expert_offset=offset,
            expert_hidden_size=H,
            intermediate_size=I,
            top_k=TOP_K,
        ).to(torch.bfloat16)
    experts.gate_up_proj.data.copy_(w13)
    experts.down_proj.data.copy_(w2)
    experts.prepare_trtllm_weights(None)
    assert experts.use_trtllm
    return experts


def _inputs(seed):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(T, H, generator=g, device="cuda").bfloat16()
    ids = torch.rand(T, E, generator=g, device="cuda").argsort(1)[:, :TOP_K]
    scores = torch.rand(T, TOP_K, generator=g, device="cuda")
    return x, (scores / scores.sum(1, keepdim=True)), ids.int()


@pytest.fixture(scope="module")
def modules():
    (a13, a2), (b13, b2) = _weights(LOCAL, 0), _weights(LOCAL, 1)
    wide = _experts(0, torch.cat([a13, b13]), torch.cat([a2, b2]))
    return _experts(0, a13, a2), _experts(LOCAL, b13, b2), wide


def test_relocation_keeps_outputs(modules):
    own, _, _ = modules
    x, scores, ids = _inputs(2)
    ref = own.forward(x, scores, ids, None)
    stacks = {
        name: torch.zeros((LOCAL + 2, *p.shape[1:]), dtype=p.dtype, device=p.device)
        for name, p in (
            ("gate_up_proj", own.gate_up_proj),
            ("down_proj", own.down_proj),
        )
    }
    own.relocate_local_experts(stacks)
    for name, stack in stacks.items():
        assert getattr(own, name).data_ptr() == stack.data_ptr()
        assert not stack[LOCAL:].any()
    assert torch.equal(own.forward(x, scores, ids, None), ref)


@pytest.mark.parametrize("target", ["own", "peer", "wide"])
def test_window_matches_the_experts_it_holds(modules, target):
    own, peer, wide = modules
    expected = {"own": own, "peer": peer, "wide": wide}[target]
    window = TrtllmExpertWindow(
        gate_up_proj=expected.gate_up_proj,
        down_proj=expected.down_proj,
        local_expert_offset=expected.local_expert_offset,
        num_local_experts=expected.num_local_experts,
    )
    x, scores, ids = _inputs(3)
    assert torch.equal(
        own.forward(x, scores, ids, None, window=window),
        expected.forward(x, scores, ids, None),
    )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
