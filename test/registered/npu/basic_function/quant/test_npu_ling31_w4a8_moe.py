import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.srt.hardware_backend.npu.moe.activation import (
    NPUSwigluDeepEPKernel,
    NPUSwigluQuant,
)
from sglang.srt.layers.linear import LinearBase
from sglang.srt.layers.moe.fused_moe_triton import FusedMoE
from sglang.srt.layers.moe.moe_runner.ascend import AscendQuantInfo
from sglang.srt.layers.quantization.modelslim.modelslim import (
    ModelSlimConfig,
    ModelSlimFusedMoEMethod,
)
from sglang.srt.layers.quantization.modelslim.schemes.modelslim_w4a8_int8_moe import (
    ModelSlimW4A8Int8MoE,
)
from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=300, suite="full-test-1-npu-a3", nightly=False)


def _pack_int4_lo_hi(w_signed: torch.Tensor) -> torch.Tensor:
    """Pack signed int4 tensor [2*R, C] into int8 [R, C] (lo/hi nibbles)."""
    assert w_signed.shape[0] % 2 == 0
    w_pairs = w_signed.to(torch.int16).reshape(-1, 2, w_signed.shape[1])
    lo = w_pairs[:, 0, :] & 0x0F
    hi = w_pairs[:, 1, :] & 0x0F
    return (lo | (hi << 4)).to(torch.uint8).view(torch.int8)


def _unpack_int4_lo_hi(w_i8: torch.Tensor) -> torch.Tensor:
    """Unpack int8 [R, C] (lo/hi signed int4 nibbles) into float32 [2*R, C]."""
    u = w_i8.to(torch.uint8)
    lo = (u & 0x0F).to(torch.int8)
    lo = torch.where(lo >= 8, lo - 16, lo)
    hi = ((u >> 4) & 0x0F).to(torch.int8)
    hi = torch.where(hi >= 8, hi - 16, hi)
    return torch.stack([lo, hi], dim=1).reshape(-1, w_i8.shape[1]).float()


def _ref_clamp_after_silu_quant(x: torch.Tensor, limit: float):
    gate, up = x.float().chunk(2, dim=-1)
    vals = F.silu(gate).clamp(max=limit) * up.clamp(min=-limit, max=limit)
    scale = (vals.abs().amax(-1) / 127.0).clamp_min(1e-30)
    q = torch.floor(vals / scale.unsqueeze(-1) + 0.5).clamp(-128, 127).to(torch.int8)
    return q, scale


def _build_synthetic_ling31_modelslim_config() -> ModelSlimConfig:
    qd = {
        "version": "1.0.0",
        "model_quant_type": "FLOAT",
        "group_size": 0,
        "metadata": {},
        "optional": {},
        "lm_head.weight": "FLOAT",
        "model.layers.0.attention.q_proj.weight": "FLOAT",
        "model.layers.0.attention.fused_qkvbfg_proj.weight": "FLOAT",
        "model.layers.0.mlp.gate_proj.weight": "FLOAT",
        "model.layers.0.mlp.up_proj.weight": "FLOAT",
        "model.layers.0.mlp.down_proj.weight": "FLOAT",
        "model.layers.7.attention.fused_qkv_a_proj_with_mqa.weight": "FLOAT",
        "model.layers.7.attention.o_proj.weight": "FLOAT",
        "model.layers.7.mlp.shared_experts.gate_proj.weight": "FLOAT",
        "model.layers.7.mlp.shared_experts.up_proj.weight": "FLOAT",
        "model.layers.7.mlp.shared_experts.down_proj.weight": "FLOAT",
    }
    for lid in (4, 10, 65, 71):
        for proj in ("gate_proj", "up_proj", "down_proj"):
            for suffix in ("weight", "weight_scale", "weight_offset", "scale_bias"):
                qd[f"model.layers.{lid}.mlp.experts.0.{proj}.{suffix}"] = "W4A8_DYNAMIC"
    for proj in ("gate_proj", "up_proj", "down_proj"):
        qd[f"model.layers.99.mlp.experts.0.{proj}.weight"] = "FLOAT"
    qd["hf_config"] = SimpleNamespace(
        model_type="bailing_hybrid",
        num_hidden_layers=72,
        first_k_dense_replace=4,
        num_experts=1,
    )
    return ModelSlimConfig.from_config(qd)


@unittest.skipUnless(is_npu(), "Requires Ascend NPU")
class TestNPULing31W4A8MoE(CustomTestCase):
    """Testcase: Verify ModelSlim W4A8_DYNAMIC config resolution (including
    BailingMoE-v3 prefixes without ``.mlp``), clamp-after-SiLU quantization
    isolation, and synthetic W4A8 MoE chain alignment.

    [Test Category] Basic Function
    [Test Target] Eco-Tech/Ling-3.1-flash-w4a8
    """

    def test_modelslim_config_resolution(self):
        mc = _build_synthetic_ling31_modelslim_config()

        class _DummyLinear(LinearBase):
            def __init__(self, output_sizes=None):
                torch.nn.Module.__init__(self)
                self.output_sizes = output_sizes

            def forward(self, x):
                return x

        for pfx, out_sz in [
            ("model.layers.0.attention.q_proj", None),
            ("model.layers.0.attention.fused_qkvbfg_proj", [8192] * 5),
            ("model.layers.0.gate_up_proj", [1280, 1280]),
            ("model.layers.0.down_proj", None),
            ("model.layers.7.attention.fused_qkv_a_proj_with_mqa", [1536, 576]),
            ("model.layers.7.attention.o_proj", None),
            ("model.layers.7.shared_experts.gate_up_proj", [1280, 1280]),
            ("model.layers.7.shared_experts.down_proj", None),
            ("model.layers.7.mlp.shared_experts.gate_up_proj", [1280, 1280]),
            ("lm_head", None),
        ]:
            dl = _DummyLinear(out_sz)
            m = mc.get_quant_method(dl, pfx)
            self.assertIsInstance(m, UnquantizedLinearMethod, msg=pfx)

        dummy_moe = object.__new__(FusedMoE)
        torch.nn.Module.__init__(dummy_moe)
        for lid in (4, 10, 65, 71):
            for pfx in (
                f"model.layers.{lid}.experts",
                f"model.layers.{lid}.mlp.experts",
            ):
                m = mc.get_quant_method(dummy_moe, pfx)
                self.assertIsInstance(m, ModelSlimFusedMoEMethod, msg=pfx)
                self.assertIsInstance(dummy_moe.w13_scheme, ModelSlimW4A8Int8MoE)
                self.assertIsInstance(dummy_moe.w2_scheme, ModelSlimW4A8Int8MoE)
                self.assertTrue(dummy_moe.w13_scheme.is_per_channel_weight)
                self.assertTrue(dummy_moe.w2_scheme.is_per_channel_weight)

        self.assertTrue(mc._is_moe_layer_skipped("model.layers.99.experts"))

    def test_clamp_after_silu_quant_and_determinism(self):
        torch.manual_seed(0)
        limit = 10.0
        # Include extreme positive/negative values to clearly differentiate
        # clamp-after-SiLU from clamp-before-SiLU and unclamped SiLU.
        x = torch.randn(6, 256, dtype=torch.bfloat16, device="npu:0") * 8.0
        x[0, 0] = 25.0
        x[0, 128] = 1.0
        x[1, 0] = -25.0
        q_ref, s_ref = _ref_clamp_after_silu_quant(x.cpu(), limit)

        act_normal = NPUSwigluQuant(clamp_limit=limit)
        outs = [act_normal._apply_activation(x) for _ in range(5)]
        for q, s in outs:
            self.assertTrue(torch.equal(outs[0][0], q))
            self.assertTrue(torch.equal(outs[0][1], s))
        self.assertTrue(torch.equal(outs[0][0].cpu(), q_ref))
        self.assertLess((outs[0][1].cpu() - s_ref).abs().max().item(), 1e-5)

        # Confirm clamp-after-SiLU differs from clamp-before-SiLU on extreme inputs.
        act_before = NPUSwigluQuant(swiglu_limit=limit)
        q_before, s_before = act_before._apply_activation(x)
        self.assertFalse(
            torch.equal(outs[0][0].cpu(), q_before.cpu())
            and torch.allclose(outs[0][1].cpu(), s_before.cpu(), atol=1e-6)
        )

        # Passing only ``limit`` must leave other models (e.g. Step-3.5) untouched.
        act_other = NPUSwigluDeepEPKernel(need_quant=True, limit=limit)
        self.assertIsNone(act_other._clamp_after_silu_limit)

        act_deepep = NPUSwigluDeepEPKernel(
            need_quant=True, clamp_after_silu_limit=limit
        )
        gl = torch.tensor([4, 2], dtype=torch.int64, device="npu:0")
        outs_dp = [
            act_deepep._apply_activation(x, group_list=gl, group_list_type=1)
            for _ in range(5)
        ]
        for q, s in outs_dp:
            self.assertTrue(torch.equal(outs_dp[0][0], q))
            self.assertTrue(torch.equal(outs_dp[0][1], s))
        self.assertTrue(torch.equal(outs_dp[0][0].cpu(), q_ref))
        self.assertLess((outs_dp[0][1].cpu() - s_ref).abs().max().item(), 1e-5)

    def test_synthetic_w4a8_expert_clamped_chain_alignment(self):
        import torch_npu

        torch_npu.npu.set_option({"ALLOW_INTERNAL_FORMAT": "enable"})
        torch.manual_seed(0)
        hidden_size = 128
        inter_size = 64

        wg_s4 = torch.randint(-8, 8, (inter_size, hidden_size), dtype=torch.int8)
        wu_s4 = torch.randint(-8, 8, (inter_size, hidden_size), dtype=torch.int8)
        wd_s4 = torch.randint(-8, 8, (hidden_size, inter_size), dtype=torch.int8)

        wg_p = _pack_int4_lo_hi(wg_s4)
        wu_p = _pack_int4_lo_hi(wu_s4)
        wd_p = _pack_int4_lo_hi(wd_s4)

        wg_s = torch.rand(inter_size, 1, dtype=torch.float32) * 0.02 + 0.005
        wu_s = torch.rand(inter_size, 1, dtype=torch.float32) * 0.02 + 0.005
        wd_s = torch.rand(hidden_size, 1, dtype=torch.float32) * 0.02 + 0.005

        class _Dummy(torch.nn.Module):
            pass

        layer = _Dummy()
        layer.moe_tp_size = 1
        layer.moe_tp_rank = 0
        w13_s = ModelSlimW4A8Int8MoE({}, "w13", group_size=0, tp_size=1)
        w2_s = ModelSlimW4A8Int8MoE({}, "w2", group_size=0, tp_size=1)
        w13_s.create_weights(layer, 1, hidden_size, inter_size)
        w2_s.create_weights(layer, 1, hidden_size, inter_size)

        layer.w13_weight.data[0, : inter_size // 2].copy_(wg_p)
        layer.w13_weight.data[0, inter_size // 2 :].copy_(wu_p)
        layer.w13_weight_scale.data[0, :inter_size].copy_(wg_s)
        layer.w13_weight_scale.data[0, inter_size:].copy_(wu_s)
        # ModelSlim W4A8_DYNAMIC scale_bias compensates aclnnGroupedMatmulV5's
        # -8 activation shift.
        wg_sb = 8.0 * wg_s4.float().sum(dim=-1, keepdim=True) * wg_s
        wu_sb = 8.0 * wu_s4.float().sum(dim=-1, keepdim=True) * wu_s
        wd_sb = 8.0 * wd_s4.float().sum(dim=-1, keepdim=True) * wd_s
        layer.w13_scale_bias.data[0, :inter_size].copy_(wg_sb)
        layer.w13_scale_bias.data[0, inter_size:].copy_(wu_sb)
        layer.w2_weight.data[0].copy_(wd_p)
        layer.w2_weight_scale.data[0].copy_(wd_s)
        layer.w2_scale_bias.data.zero_()
        layer.w2_scale_bias.data[0, :, :1].copy_(wd_sb)
        layer = layer.to("npu:0")
        w13_s.process_weights_after_loading(layer)
        w2_s.process_weights_after_loading(layer)

        qi = AscendQuantInfo(
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
            w13_weight_scale=layer.w13_weight_scale,
            w2_weight_scale=layer.w2_weight_scale,
            w13_scale_bias=layer.w13_scale_bias,
            w2_scale_bias=layer.w2_scale_bias,
        )
        act = NPUSwigluQuant(clamp_limit=10.0)
        x = torch.randn(4, hidden_size, dtype=torch.bfloat16, device="npu:0") * 0.5
        et = torch.tensor([4], dtype=torch.int64, device="npu:0")

        outs = []
        for _ in range(5):
            h = w13_s.kernel.apply(
                qi, x, et, None, torch.bfloat16, "w13", group_list_type=1
            )
            hq, ps = act._apply_activation(h)
            y = w2_s.kernel.apply(
                qi, hq, et, ps, torch.bfloat16, "w2", group_list_type=1
            )
            torch.npu.synchronize()
            outs.append(y.clone())

        self.assertFalse(torch.isnan(outs[0]).any().item())
        for o in outs[1:]:
            self.assertTrue(torch.equal(outs[0], o))

        # Verify w13 and w2 individually against FP32 unpacked reference.
        xq0, pts0 = w13_s.kernel.hidden_states_quantizer(x)
        h_ref_g = (xq0.float().cpu() @ _unpack_int4_lo_hi(wg_p).T) * (
            wg_s.squeeze(-1).float().unsqueeze(0) * pts0.float().cpu().unsqueeze(-1)
        )
        h_npu = w13_s.kernel.apply(
            qi, x, et, None, torch.bfloat16, "w13", group_list_type=1
        )
        torch.npu.synchronize()
        cos_w13 = F.cosine_similarity(
            h_npu.float().cpu()[:, :inter_size].flatten().unsqueeze(0),
            h_ref_g.flatten().unsqueeze(0),
        ).item()
        self.assertGreater(cos_w13, 0.999, msg=f"w13 cos={cos_w13}")

        hq0, ps0 = act._apply_activation(h_npu)
        y2_ref = (hq0.float().cpu() @ _unpack_int4_lo_hi(wd_p).T) * (
            wd_s.squeeze(-1).float().unsqueeze(0) * ps0.float().cpu().unsqueeze(-1)
        )
        cos_w2 = F.cosine_similarity(
            outs[0].float().cpu().flatten().unsqueeze(0),
            y2_ref.flatten().unsqueeze(0),
        ).item()
        self.assertGreater(cos_w2, 0.999, msg=f"w2 cos={cos_w2}")


if __name__ == "__main__":
    unittest.main()
