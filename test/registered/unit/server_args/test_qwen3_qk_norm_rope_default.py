"""Qwen3's Hopper default respects explicit choices and model eligibility."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.arg_groups.model_overrides import qwen3
from sglang.srt.arg_groups.overrides import collect_model_override_declarations
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    "hopper,model_type,dtype,explicit,expected",
    [
        (True, "qwen3", torch.bfloat16, None, True),
        (False, "qwen3", torch.bfloat16, None, False),
        (True, "qwen3", torch.float16, None, False),
        (True, "qwen3", torch.float32, None, False),
        (True, "qwen3_vl", torch.bfloat16, None, False),
        (True, "qwen3", torch.bfloat16, False, False),
        (True, "qwen3", torch.bfloat16, True, False),
    ],
)
def test_hopper_default(hopper, model_type, dtype, explicit, expected):
    args = SimpleNamespace(enable_fused_qk_norm_rope=explicit)
    config = SimpleNamespace(model_type=model_type)
    with (
        override_platform(is_sm90=hopper),
        patch.object(
            qwen3, "model_config_of", return_value=SimpleNamespace(dtype=dtype)
        ),
    ):
        declarations = collect_model_override_declarations(
            "Qwen3ForCausalLM", args, config
        )
    values = [declaration for _, declaration in declarations]
    assert values == ([{"enable_fused_qk_norm_rope": True}] if expected else [])
    assert args.enable_fused_qk_norm_rope is explicit


def test_other_architectures_do_not_claim_qwen3_default():
    args = SimpleNamespace(enable_fused_qk_norm_rope=None)
    config = SimpleNamespace(model_type="qwen3")
    with override_platform(is_sm90=True):
        assert (
            collect_model_override_declarations("OtherForCausalLM", args, config) == []
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
