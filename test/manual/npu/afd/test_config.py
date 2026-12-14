"""CPU-only tests of protocols and placement. No torchrun or model needed."""

import json
import unittest
from dataclasses import asdict, replace
from types import SimpleNamespace

from sglang.srt.hardware_backend.npu.afd.config import (
    AFDConfig,
    Shape,
    validate_attention,
)


class TestAFD(unittest.TestCase):
    def setUp(self):
        self.cfg = AFDConfig(8, 8, "127.0.0.1:29555")
        self.model = SimpleNamespace(
            model_type="deepseek_v4",
            hidden_act="silu",
            hidden_size=4096,
            moe_intermediate_size=2048,
            n_routed_experts=256,
            num_experts_per_tok=6,
            num_hidden_layers=43,
            swiglu_limit=10,
        )
        self.shape = Shape.from_model(self.model, self.cfg)

    def test_pd_ranks(self):
        decode = replace(self.cfg, offset=4)
        self.assertEqual([decode.source_rank(i, 4) for i in range(4)], [4, 5, 6, 7])
        self.assertEqual(self.cfg.signature(self.shape), decode.signature(self.shape))
        with self.assertRaises(ValueError):
            decode.source_rank(0, 8)

    def test_contract(self):
        for updated in (
            {"max_tokens": 128},
            {"model_id": "different"},
            {"draft_layers": 3},
        ):
            self.assertNotEqual(
                self.cfg.signature(self.shape),
                replace(self.cfg, **updated).signature(self.shape),
            )
        self.assertEqual(self.shape.layer_key(42), "layers.42")
        self.assertEqual(self.shape.layer_key(45), "mtp.2")
        with self.assertRaises(ValueError):
            Shape.from_model(self.model, replace(self.cfg, ffn=3))

    def test_invalid_modes(self):
        for updated in (
            {"graph": True},
            {"attention": 0},
            {"address": "bad"},
            {"elastic_dir": "/tmp/shared"},
            {"max_tokens": 0},
        ):
            with self.assertRaises(ValueError):
                replace(self.cfg, **updated)

    def test_server(self):
        args = SimpleNamespace(
            afd_config=json.dumps(asdict(self.cfg)),
            device="npu",
            tp_size=4,
            quantization="modelslim",
            moe_a2a_backend="none",
            disable_shared_experts_fusion=True,
            enable_eplb=False,
            pp_size=1,
            attn_cp_size=1,
        )
        validate_attention(args, self.model)
        for option in (
            {"device": "cuda"},
            {"tp_size": 16},
            {"enable_eplb": True},
            {"disable_shared_experts_fusion": False},
            {"moe_a2a_backend": "ascend_ops"},
        ):
            with self.assertRaises(ValueError):
                validate_attention(SimpleNamespace(**(vars(args) | option)), self.model)


if __name__ == "__main__":
    unittest.main()
