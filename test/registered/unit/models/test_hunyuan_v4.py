import sys

import pytest
import torch
from torch import nn

from sglang.srt.configs.hy_v4 import HYV4Config
from sglang.srt.models import hunyuan_v4
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_cpu_ci(est_time=9, stage="nightly", runner_config="cpu-intel-ut")


class TupleLinear(nn.Module):
    def __init__(self, input_size, output_size, dtype):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(output_size, input_size, dtype=dtype), requires_grad=False
        )

    def forward(self, inputs):
        return nn.functional.linear(inputs, self.weight), None


def test_attention_gate_non_bf16_model_fallback_parity():
    torch.manual_seed(0)
    attention = hunyuan_v4.HYV4Attention.__new__(hunyuan_v4.HYV4Attention)
    nn.Module.__init__(attention)
    attention.linear_gate = TupleLinear(8, 256, torch.float32)
    attention.local_gate_width = 256
    attention._gate_backend = "eager"
    attention._gate_fallback_backend = "eager"
    hidden_states = torch.randn(3, 8)
    attn_out = torch.randn(3, 256)

    gate = attention.prepare_attention_output_gate(hidden_states)
    actual = attention.apply_attention_output_gate(attn_out, gate)
    expected = attn_out * torch.sigmoid(
        nn.functional.linear(hidden_states, attention.linear_gate.weight)
    )

    torch.testing.assert_close(actual, expected)


def test_pipeline_parallelism_disables_hyv4_input_scattering():
    from sglang.srt.arg_groups.parallel_hook import _boundary_parallelism_overrides
    from sglang.srt.server_args import ServerArgs

    args = ServerArgs(
        model_path="dummy", pp_size=2, enable_attn_tp_input_scattered=True
    )
    for arch in ("HYV4ForCausalLM", "HYV4VLForConditionalGeneration"):
        assert _boundary_parallelism_overrides(args, "hunyuan_v4", arch) == {
            "enable_attn_tp_input_scattered": False
        }


def test_nextn_checkpoint_head_and_indexer_layout():
    from sglang.srt.models.hunyuan_v4_nextn import _check_single_mtp_head_weight

    suffix = "self_attn.indexer.wq_b.weight"
    name = f"model.mtp_layers.0.{suffix}"
    _check_single_mtp_head_weight(name, 2)
    for prefix in ("model.mtp_layers.1", "model.layers.2"):
        with pytest.raises(ValueError, match="single draft head"):
            _check_single_mtp_head_weight(f"{prefix}.{suffix}", 2)

    config = HYV4Config(index_n_heads=2, index_head_dim=4, qk_rope_head_dim=2)
    permute = hunyuan_v4.permute_hyv4_indexer_weight
    weight = permute(name, torch.arange(8).view(8, 1), config)
    assert weight.flatten().tolist() == [2, 3, 0, 1, 6, 7, 4, 5]
    scales = torch.tensor([2.0, 3.0])
    assert permute(name + "_scale", scales, config) is scales
    with pytest.raises(ValueError, match="align with index_head_dim"):
        permute(name + "_scale", torch.ones(4), config)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
