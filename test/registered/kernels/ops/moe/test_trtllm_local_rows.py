import gc
import sys

import pytest
import torch

from sglang.kernels.ops.moe.trtllm_local_rows import trtllm_fp8_block_scale_local_rows
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.trtllm_local_rows import make_fp8_moe_inputs

register_cuda_ci(est_time=750, stage="nightly", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)),
    reason="TRTLLM local-row MoE requires SM100 or SM103",
)


@pytest.mark.parametrize("pdl", [False, True])
@pytest.mark.parametrize(
    "rows,offset,routing,controls,hidden,intermediate",
    [
        (16, 0, "unpacked", False, 512, 256),
        (1023, 224, "unpacked", False, 512, 256),
        (1024, 0, "unpacked", False, 6144, 2048),
        (1025, 224, "packed", False, 512, 256),
        (2048, 0, "empty", False, 512, 256),
        (2048, 224, "single", True, 512, 256),
        (2048, 224, "logits", True, 512, 256),
        (8192, 224, "unpacked", False, 6144, 2048),
    ],
)
def test_local_rows_preserves_native_output(
    rows, offset, routing, controls, hidden, intermediate, pdl
):
    """Changing the traversal must preserve EP padding and live graph routing."""
    from flashinfer import autotune
    from flashinfer.fused_moe import (
        trtllm_fp8_block_scale_moe,
        trtllm_fp8_block_scale_routed_moe,
    )
    from flashinfer.fused_moe.core import (
        RoutingMethodType,
        get_trtllm_moe_sm100_module,
    )

    kwargs = make_fp8_moe_inputs(rows, hidden, intermediate, offset)
    kwargs["enable_pdl"] = pdl
    ids, weights = kwargs["topk_ids"]
    outside = 0 if offset else 224
    if routing == "empty":
        ids.copy_(torch.arange(outside, outside + 8, device="cuda"))
    elif routing == "single":
        ids.copy_(torch.arange(outside, outside + 8, device="cuda"))
        ids[:, 0] = offset
    if routing == "packed":
        kwargs["topk_ids"] = (ids << 16) | (
            weights.bfloat16().view(torch.int16).int() & 0xFFFF
        )
    if routing == "logits":
        kwargs.pop("topk_ids")
        kwargs.update(
            routing_logits=torch.randn(rows, 256, device="cuda"),
            routing_bias=torch.randn(256, device="cuda"),
            routing_method_type=RoutingMethodType.DeepSeekV3,
            n_group=8,
            topk_group=4,
        )
    if controls:
        for name, lower, upper in (
            ("gemm1_alpha", 0.8, 1.7),
            ("gemm1_beta", -0.2, 0.2),
            ("gemm1_clamp_limit", 0.005, 0.05),
        ):
            kwargs[name] = torch.linspace(lower, upper, 32, device="cuda")

    reference = (
        trtllm_fp8_block_scale_moe
        if routing == "logits"
        else trtllm_fp8_block_scale_routed_moe
    )
    expected = torch.empty_like(kwargs["output"])
    with (
        torch.inference_mode(),
        autotune(tune_mode=False, skip_ops={"flashinfer::trtllm_fp8_block_scale_moe"}),
    ):
        original_module = get_trtllm_moe_sm100_module()
        for _ in range(2):
            reference(**dict(kwargs, output=expected))
            trtllm_fp8_block_scale_local_rows(**kwargs)
        assert torch.isfinite(expected).all()
        assert torch.equal(
            expected.view(torch.int16), kwargs["output"].view(torch.int16)
        )
        if routing == "empty":
            assert torch.count_nonzero(expected) == 0
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            trtllm_fp8_block_scale_local_rows(**kwargs)
        for _ in range(2):
            kwargs["hidden_states"].copy_(
                (kwargs["hidden_states"].float() * 0.75 + 1).to(torch.float8_e4m3fn)
            )
            kwargs["hidden_states_scale"].mul_(0.875)
            if routing == "logits":
                kwargs["routing_logits"].neg_()
            elif routing == "packed":
                packed = kwargs["topk_ids"]
                packed.copy_((((packed >> 16) + 17) % 256 << 16) | (packed & 0xFFFF))
            else:
                ids.copy_((ids + 17) % 256)
                weights.copy_(weights.roll(1, dims=1))
            reference(**dict(kwargs, output=expected))
            graph.replay()
            torch.cuda.synchronize()
            assert torch.isfinite(expected).all()
            assert torch.equal(
                expected.view(torch.int16), kwargs["output"].view(torch.int16)
            )
        assert get_trtllm_moe_sm100_module() is original_module
    del graph, expected, kwargs
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
