"""Qwen4 PPU decode MoE scope and shared-gate model wiring."""

from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from sglang.srt.runtime_context import get_context, get_disagg
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def runtime_context():
    with get_context().override_server_args(model_path="dummy"):
        yield


@pytest.mark.parametrize(
    "model_type,ppu,mega,draft,role,expected",
    [
        ("qwen4_exp_text", True, True, False, "decode", True),
        ("qwen3_5_moe_text", True, True, False, "decode", False),
        ("qwen2_moe", True, True, False, "decode", False),
        (None, True, True, False, "decode", False),
        ("qwen4_exp_text", False, True, False, "decode", False),
        ("qwen4_exp_text", True, False, False, "decode", False),
        ("qwen4_exp_text", True, True, True, "decode", False),
        ("qwen4_exp_text", True, True, False, "prefill", False),
        ("qwen4_exp_text", True, True, False, "null", False),
    ],
)
def test_qwen4_decode_moe_scope(model_type, ppu, mega, draft, role, expected):
    from sglang.srt.models import qwen2_moe as q

    with (
        patch.object(q, "is_sail", return_value=ppu),
        get_disagg().override(disaggregation_mode=role),
    ):
        assert (
            q._use_ppu_decode_moe_optimizations(
                NS(model_type=model_type), is_nextn=draft, use_mega_moe=mega
            )
            is expected
        )


@pytest.mark.parametrize("mode", ["DECODE", "TARGET_VERIFY", "EXTEND"])
@pytest.mark.parametrize("has_shared", [False, True])
@pytest.mark.parametrize("rows", [0, 4])
def test_mega_moe_model_forward_applies_shared_gate_once(mode, has_shared, rows):
    """Gate deferral must neither duplicate nor omit the model's shared output."""
    from sglang.srt.layers.moe import mega_moe as mega
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.models import qwen2_moe as q

    torch.manual_seed(17)
    block = q.Qwen2MoeSparseMoeBlock.__new__(q.Qwen2MoeSparseMoeBlock)
    torch.nn.Module.__init__(block)
    block.shared_expert = (
        torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16) if has_shared else None
    )
    block.shared_expert_gate = torch.nn.Linear(4, 1, bias=False, dtype=torch.bfloat16)
    block.experts = NS()
    block.enable_shared_expert_fusion = False
    block._mega_hidden_size, block._mega_intermediate_size, block._mega_top_k = 4, 4, 1
    block.gate = lambda x: (x, None)
    block.topk = lambda x, logits: StandardTopKOutput(
        torch.ones(x.shape[0], 1), torch.zeros(x.shape[0], 1, dtype=torch.int64), logits
    )
    hidden = torch.randn(rows, 4, dtype=torch.bfloat16)
    batch = NS(forward_mode=getattr(ForwardMode, mode))

    def routed(experts, x, *args, **kwargs):
        return x * 0.5 + 1

    with (
        patch.object(mega, "is_mega_moe_experts_ready", return_value=True),
        patch.object(mega, "run_mega_routed_experts", side_effect=routed),
        patch.object(q, "use_intel_amx_backend", return_value=False),
        patch.object(q, "_is_hip", False),
        patch.object(q, "_is_npu", False),
    ):
        block._decode_shared_gate_fusion = False
        reference = block._forward_mega_moe(hidden, batch)
        block._decode_shared_gate_fusion = True
        actual = block._forward_mega_moe(hidden, batch)
        expected = routed(None, hidden)
        if has_shared:
            expected += torch.sigmoid(
                block.shared_expert_gate(hidden)
            ) * block.shared_expert(hidden)
    torch.testing.assert_close(reference, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
