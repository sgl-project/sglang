"""CPU tests for ROCm Muse Spark pipeline checkpoint and graph boundaries."""

import unittest

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.model_executor.runner_utils.buffers import allocate_pp_proxy_tensors
from sglang.srt.rocm_muse_spark.pipeline import (
    PipelineStage,
    pack_proxy,
    unpack_captures,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestMusePipeline(CustomTestCase):
    def test_checkpoint_ownership(self):
        # Uneven partition, including a two-digit layer and a numbered expert.
        for replicate in (False, True):
            stages = [
                PipelineStage(11, i, 3, replicate_embedding=replicate) for i in range(3)
            ]
            owners = {
                "model.language_model.embed_tokens.weight": (
                    [0, 2] if replicate else [0]
                ),
                "model.language_model.norm.weight": [2],
                "lm_head.weight": [2],
            }
            for layer, rank in enumerate([0] * 3 + [1] * 4 + [2] * 4):
                prefix = f"model.language_model.layers.{layer}."
                owners[prefix + "self_attn.q_proj.weight"] = [rank]
                owners[prefix + "mlp.experts.7.gate_proj.weight_scale"] = [rank]
            for name, expected in owners.items():
                with self.subTest(name=name, replicate=replicate):
                    self.assertEqual(
                        [
                            i
                            for i, stage in enumerate(stages)
                            if not stage.skips_weight(name)
                        ],
                        expected,
                    )

    def test_proxy_graph_round_trip(self):
        # A BF16 copy loses the low bits before the next stage's FP32 pre-norm.
        stream = torch.tensor([[1.001, -2.003]], dtype=torch.float32)
        captures = [torch.full_like(stream, i, dtype=torch.bfloat16) for i in (1, 2)]
        sent = pack_proxy(stream, captures).tensors
        stage = PipelineStage(6, 1, 3, replicate_embedding=False)
        buffers = allocate_pp_proxy_tensors(
            max_num_tokens=4,
            max_hidden_tokens=4,
            hidden_size=2,
            dtype=torch.bfloat16,
            pp_proxy_dtypes=stage.incoming_dtypes(torch.float32, [0, 1, 3, 5]),
        )
        self.assertEqual(
            list(sent), ["hidden_states", "aux_hidden_000", "aux_hidden_001"]
        )
        self.assertEqual(list(buffers), list(sent))
        for name, tensor in sent.items():
            buffers[name][:1].copy_(tensor)
        torch.testing.assert_close(buffers["hidden_states"][:1], stream, atol=0, rtol=0)
        received = unpack_captures(dict(reversed(list(buffers.items()))))
        torch.testing.assert_close([x[:1] for x in received], captures)


if __name__ == "__main__":
    unittest.main()
