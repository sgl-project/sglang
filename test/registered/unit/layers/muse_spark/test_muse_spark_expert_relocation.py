"""Muse Spark BF16 experts on the TRT-LLM kernel: blocks of experts shuffled
separately, stacked into one window, must match the experts shuffled together."""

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


def test_separately_shuffled_blocks_stack_into_one_window():
    (a13, a2), (b13, b2) = _weights(LOCAL, 0), _weights(LOCAL, 1)
    own, peer = _experts(0, a13, a2), _experts(LOCAL, b13, b2)
    wide = _experts(0, torch.cat([a13, b13]), torch.cat([a2, b2]))
    window = TrtllmExpertWindow(
        gate_up_proj=torch.cat([own.gate_up_proj, peer.gate_up_proj]),
        down_proj=torch.cat([own.down_proj, peer.down_proj]),
        local_expert_offset=0,
        num_local_experts=E,
    )
    x, scores, ids = _inputs(3)
    assert torch.equal(
        own.forward(x, scores, ids, None, window=window),
        wide.forward(x, scores, ids, None),
    )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
