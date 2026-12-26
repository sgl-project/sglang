"""CPU regression for the output buffer used by the FlashInfer FP4 MoE finalizer."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.moe.moe_runner import flashinfer_trtllm
from sglang.srt.models.deepseek_v2 import DeepseekV2DecoderLayer, DeepseekV2MoE
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def run_moe(candidate, residual):
    batch = SimpleNamespace()
    residual_batch.start(batch)

    def prepare_ffn(hidden_states, forward_batch):
        forward_batch.residual_stream.write(residual)
        return torch.zeros_like(candidate)

    def finalize(hidden_states, *args):
        output = flashinfer_trtllm._get_fp4_moe_output_buffer(
            *hidden_states.shape,
            hidden_states.dtype,
            hidden_states.device,
            symmetric=False,
        )
        return output.fill_(-1)

    layer = Mock()
    layer.self_attn.defer_cp_decode_attn_tp = False
    layer.self_attn.maybe_use_decode_attn_tp.return_value = nullcontext()
    layer.ffn_boundary.prepare.side_effect = prepare_ffn
    layer.ffn_boundary.exit.return_value = nullcontext(
        SimpleNamespace(finish=lambda x: x)
    )
    layer.mlp = Mock(spec=DeepseekV2MoE, side_effect=finalize)
    layer.mlp.experts = SimpleNamespace(
        moe_runner_config=SimpleNamespace(inplace=False)
    )
    with patch.object(
        flashinfer_trtllm, "get_parallel", return_value=SimpleNamespace(tp_group=None)
    ):
        output, _ = DeepseekV2DecoderLayer.forward(
            layer,
            positions=None,
            hidden_states=candidate,
            forward_batch=batch,
            zero_allocator=None,
        )
    return output


class TestMoEOutputBuffer(unittest.TestCase):
    def test_overlapping_view_preserves_residual(self):
        storage = torch.arange(12, dtype=torch.float32).reshape(3, 4)
        candidate, residual = storage[1:], storage[:-1]
        before = residual.clone()

        output = run_moe(candidate, residual)

        self.assertTrue(torch.equal(output, torch.full_like(candidate, -1)))
        self.assertTrue(torch.equal(residual, before))

    def test_independent_buffer_is_reused(self):
        residual = torch.arange(8, dtype=torch.float32).reshape(2, 4)
        candidate = residual.clone()
        before = residual.clone()

        self.assertIs(run_moe(candidate, residual), candidate)
        self.assertTrue(torch.equal(residual, before))


if __name__ == "__main__":
    unittest.main()
