"""Unit tests for FusedMoE batched expert weight loading & Qwen3MoE regex routing."""

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.moe.fused_moe_triton.layer import (
    FusedMoE,
    FusedMoeWeightScaleSupported,
)
from sglang.srt.layers.quantization.unquant import UnquantizedFusedMoEMethod
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.models.qwen3_moe import Qwen3MoeForCausalLM

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_mock_fused_moe(
    *,
    num_experts: int = 8,
    ep_rank: int = 0,
    num_local: int = 4,
    moe_tp_size: int = 1,
    moe_tp_rank: int = 0,
    hidden_size: int = 256,
    intermediate_size: int = 256,
    dtype: torch.dtype = torch.bfloat16,
    switch_w13: bool = False,
) -> FusedMoE:
    layer = FusedMoE.__new__(FusedMoE)
    torch.nn.Module.__init__(layer)
    layer.moe_tp_size = moe_tp_size
    layer.moe_tp_rank = moe_tp_rank
    layer.use_presharded_weights = False
    layer.use_flashinfer_trtllm_moe = False
    layer.use_flashinfer_mxfp4_moe = False
    layer._mega_moe_w4a4 = False
    layer.scheme = None
    layer.uses_expert_location = False
    layer._has_fused_shared = False
    layer._expert_storage_rank = ep_rank
    layer._num_local_routed = num_local
    layer._num_global_routed = num_experts
    layer.moe_runner_config = SimpleNamespace(is_gated=True)

    quant_method = UnquantizedFusedMoEMethod()
    quant_method.load_up_proj_weight_first = switch_w13
    layer.quant_method = quant_method
    layer.quant_config = (
        SimpleNamespace(get_name=lambda: "fp8")
        if dtype == torch.float8_e4m3fn
        else None
    )

    inter_part = intermediate_size // moe_tp_size
    w13 = torch.nn.Parameter(
        torch.zeros((num_local, 2 * inter_part, hidden_size), dtype=dtype),
        requires_grad=False,
    )
    w2 = torch.nn.Parameter(
        torch.zeros((num_local, hidden_size, inter_part), dtype=dtype),
        requires_grad=False,
    )
    layer.register_parameter("w13_weight", w13)
    layer.register_parameter("w2_weight", w2)

    if dtype == torch.float8_e4m3fn:
        block = 128
        w13_s = torch.nn.Parameter(
            torch.zeros(
                (num_local, (2 * inter_part) // block, hidden_size // block),
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        w2_s = torch.nn.Parameter(
            torch.zeros(
                (num_local, hidden_size // block, inter_part // block),
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        set_weight_attrs(
            w13_s, {"quant_method": FusedMoeWeightScaleSupported.BLOCK.value}
        )
        set_weight_attrs(
            w2_s, {"quant_method": FusedMoeWeightScaleSupported.BLOCK.value}
        )
        layer.register_parameter("w13_weight_scale_inv", w13_s)
        layer.register_parameter("w2_weight_scale_inv", w2_s)

    return layer


class TestBatchedExpertWeightLoader(CustomTestCase):
    def test_qwen3_moe_expert_regex_fastpath(self):
        cases = [
            (
                "model.layers.17.mlp.experts.93.gate_proj.weight",
                ("model.layers.17.mlp.experts", "17", "93", "gate_proj", "weight"),
            ),
            (
                "model.layers.0.mlp.experts.12.up_proj.weight_scale_inv",
                (
                    "model.layers.0.mlp.experts",
                    "0",
                    "12",
                    "up_proj",
                    "weight_scale_inv",
                ),
            ),
            (
                "model.layers.47.mlp.experts.127.down_proj.weight",
                ("model.layers.47.mlp.experts", "47", "127", "down_proj", "weight"),
            ),
        ]
        for name, expected in cases:
            m = Qwen3MoeForCausalLM._EXPERT_WEIGHT_RE.match(name)
            self.assertIsNotNone(m)
            self.assertEqual(m.groups(), expected)

        self.assertIsNone(
            Qwen3MoeForCausalLM._EXPERT_WEIGHT_RE.match("model.layers.0.mlp.gate.weight")
        )

    def test_batched_loader_matches_sequential_bf16_and_fp8(self):
        gen = torch.Generator(device="cpu").manual_seed(7)
        for dtype, moe_tp_size, moe_tp_rank, switch_w13 in (
            (torch.bfloat16, 1, 0, False),
            (torch.bfloat16, 2, 1, True),
            (torch.float8_e4m3fn, 1, 0, False),
            (torch.float8_e4m3fn, 2, 1, False),
        ):
            ref = _make_mock_fused_moe(
                moe_tp_size=moe_tp_size,
                moe_tp_rank=moe_tp_rank,
                dtype=dtype,
                switch_w13=switch_w13,
            )
            cand = _make_mock_fused_moe(
                moe_tp_size=moe_tp_size,
                moe_tp_rank=moe_tp_rank,
                dtype=dtype,
                switch_w13=switch_w13,
            )
            loads_ref = []
            loads_cand = []
            for eid in range(8):
                for proj, param_key, shard_id, shape in (
                    ("gate_proj", "w13_weight", "w1", (256, 256)),
                    ("up_proj", "w13_weight", "w3", (256, 256)),
                    ("down_proj", "w2_weight", "w2", (256, 256)),
                ):
                    w = (torch.randn(shape, generator=gen) * 0.2).to(dtype)
                    wn = f"model.layers.0.mlp.experts.{eid}.{proj}.weight"
                    loads_ref.append(
                        (getattr(ref, param_key), w, wn, shard_id, eid)
                    )
                    loads_cand.append(
                        (getattr(cand, param_key), w, wn, shard_id, eid)
                    )
                    if dtype == torch.float8_e4m3fn:
                        s = torch.rand((2, 2), generator=gen, dtype=torch.float32) + 0.1
                        sn = f"model.layers.0.mlp.experts.{eid}.{proj}.weight_scale_inv"
                        sk = f"{param_key}_scale_inv"
                        loads_ref.append((getattr(ref, sk), s, sn, shard_id, eid))
                        loads_cand.append((getattr(cand, sk), s, sn, shard_id, eid))

            for item in loads_ref:
                ref.weight_loader(*item)
            cand.weight_loader_batched(loads_cand, flush_batch_size=8)

            self.assertTrue(
                torch.equal(
                    ref.w13_weight.view(torch.uint8),
                    cand.w13_weight.view(torch.uint8),
                )
            )
            self.assertTrue(
                torch.equal(
                    ref.w2_weight.view(torch.uint8),
                    cand.w2_weight.view(torch.uint8),
                )
            )
            if dtype == torch.float8_e4m3fn:
                self.assertTrue(
                    torch.equal(ref.w13_weight_scale_inv, cand.w13_weight_scale_inv)
                )
                self.assertTrue(
                    torch.equal(ref.w2_weight_scale_inv, cand.w2_weight_scale_inv)
                )

    def test_apply_packed_expert_weights_bulk_copy(self):
        layer = _make_mock_fused_moe(num_local=4, dtype=torch.float8_e4m3fn)
        w13_p = (torch.randn((2, 512, 256)) * 0.2).to(torch.float8_e4m3fn)
        w2_p = (torch.randn((2, 256, 256)) * 0.2).to(torch.float8_e4m3fn)
        w13_s = torch.rand((2, 4, 2), dtype=torch.float32)
        w2_s = torch.rand((2, 2, 2), dtype=torch.float32)

        layer.apply_packed_expert_weights(
            w13_p,
            w2_p,
            local_start=1,
            w13_scale_inv=w13_s,
            w2_scale_inv=w2_s,
        )
        self.assertTrue(
            torch.equal(
                layer.w13_weight[1:3].view(torch.uint8),
                w13_p.view(torch.uint8),
            )
        )
        self.assertTrue(
            torch.equal(
                layer.w2_weight[1:3].view(torch.uint8),
                w2_p.view(torch.uint8),
            )
        )
        self.assertTrue(torch.equal(layer.w13_weight_scale_inv[1:3], w13_s))
        self.assertTrue(torch.equal(layer.w2_weight_scale_inv[1:3], w2_s))


if __name__ == "__main__":
    unittest.main()
