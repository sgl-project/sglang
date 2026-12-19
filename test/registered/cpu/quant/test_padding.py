import copy
import unittest

import sgl_kernel  # noqa: F401
import torch

from sglang.srt.hardware_backend.cpu.quantization.gptq_kernels import (
    GPTQIntelAMXMoEKernel,
    _normalize_moe_int4_for_amx,
)
from sglang.srt.layers.amx_utils import CPUQuantMethod
from sglang.srt.utils import cpu_has_amx_support
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import torch_naive_fused_moe

register_cpu_ci(est_time=8, suite="extra-test-cpu-intel")


def _make_layer_nemotron_like(
    *,
    e=128,
    k=2688,
    n_w13=1856,
    n_w2=2688,
    g_w13=42,
    g_w2=14,
    group_size=64,
    dtype=torch.bfloat16,
):
    class Layer(torch.nn.Module):
        pass

    layer = Layer()

    # GPTQ checkpoint-like raw tensors (pre-pack)
    layer.w13_qweight = torch.nn.Parameter(
        torch.randint(0, 2**31 - 1, (e, k // 8, n_w13), dtype=torch.int32),
        requires_grad=False,
    )
    layer.w13_qzeros = torch.nn.Parameter(
        torch.randint(0, 2**31 - 1, (e, g_w13, n_w13 // 8), dtype=torch.int32),
        requires_grad=False,
    )
    layer.w13_scales = torch.nn.Parameter(
        (torch.rand(e, g_w13, n_w13, dtype=torch.float32) * 1e-2 + 1e-4).to(dtype),
        requires_grad=False,
    )

    # Intentional mismatch from Nemotron INT4 case:
    # K from qweight = 928, but K from scales/qzeros = 896
    layer.w2_qweight = torch.nn.Parameter(
        torch.randint(0, 2**31 - 1, (e, 116, n_w2), dtype=torch.int32),
        requires_grad=False,
    )
    layer.w2_qzeros = torch.nn.Parameter(
        torch.randint(0, 2**31 - 1, (e, g_w2, n_w2 // 8), dtype=torch.int32),
        requires_grad=False,
    )
    layer.w2_scales = torch.nn.Parameter(
        (torch.rand(e, g_w2, n_w2, dtype=torch.float32) * 1e-2 + 1e-4).to(dtype),
        requires_grad=False,
    )

    layer.w13_g_idx = torch.nn.Parameter(
        torch.arange(k, dtype=torch.int32)
        .div(group_size, rounding_mode="floor")
        .repeat(e, 1),
        requires_grad=False,
    )
    layer.w2_g_idx = torch.nn.Parameter(
        torch.arange(116 * 8, dtype=torch.int32)
        .div(group_size, rounding_mode="floor")
        .repeat(e, 1),
        requires_grad=False,
    )

    return layer


def _unpack_gptq_qweight_3d(qweight: torch.Tensor) -> torch.Tensor:
    # [E, K/8, N] int32 -> [E, K, N] int8 (0..15)
    shifts = (
        torch.arange(8, device=qweight.device, dtype=torch.int32).view(1, 1, 8, 1) * 4
    )
    unpacked = ((qweight.unsqueeze(2) >> shifts) & 0xF).to(torch.int8)
    e, k_div8, _, n = unpacked.shape
    return unpacked.reshape(e, k_div8 * 8, n)


def _unpack_gptq_qzeros_3d(qzeros: torch.Tensor) -> torch.Tensor:
    # [E, G, N/8] int32 -> [E, G, N] int8 (1..16)
    shifts = (
        torch.arange(8, device=qzeros.device, dtype=torch.int32).view(1, 1, 1, 8) * 4
    )
    unpacked = ((qzeros.unsqueeze(-1) >> shifts) & 0xF).to(torch.int8)
    e, g, n_div8, _ = unpacked.shape
    return unpacked.reshape(e, g, n_div8 * 8) + 1


def _dequantize_gptq_moe_weight(
    qweight: torch.Tensor,
    qzeros: torch.Tensor,
    scales: torch.Tensor,
    g_idx: torch.Tensor,
) -> torch.Tensor:
    # return dense [E, N, K]
    uq_w = _unpack_gptq_qweight_3d(qweight)
    uq_z = _unpack_gptq_qzeros_3d(qzeros)

    out = []
    for e in range(uq_w.size(0)):
        idx = g_idx[e].to(torch.long).clamp_(0, scales[e].size(0) - 1)
        s = scales[e].index_select(0, idx)
        z = uq_z[e].index_select(0, idx).to(s.dtype)
        w = (uq_w[e].to(s.dtype) - z) * s
        out.append(w.transpose(0, 1).contiguous())
    return torch.stack(out, dim=0)


@unittest.skipUnless(
    cpu_has_amx_support(),
    "padding/packing test requires Intel AMX backend",
)
class TestPaddingThenPacking(unittest.TestCase):
    def test_nemotron_padding_then_packing_matches_fallback_reference(self):
        torch.manual_seed(7)

        # Build two copies from Nemotron-like problematic shapes.
        layer_raw = _make_layer_nemotron_like()
        layer_pack = copy.deepcopy(layer_raw)

        # Fallback reference path (the prior implementation logic):
        # normalize shape contract first, then dequantized native result.
        _normalize_moe_int4_for_amx(layer_raw, group_size=64)
        w13_ref = _dequantize_gptq_moe_weight(
            layer_raw.w13_qweight,
            layer_raw.w13_qzeros,
            layer_raw.w13_scales,
            layer_raw.w13_g_idx,
        )
        w2_ref = _dequantize_gptq_moe_weight(
            layer_raw.w2_qweight,
            layer_raw.w2_qzeros,
            layer_raw.w2_scales,
            layer_raw.w2_g_idx,
        )

        # New path under test: normalize + AMX prepack in process_weights_after_loading.
        # GPTQIntelAMXMoEKernel also reads ``is_sym``. Keep it False here: the
        # reference dequantizes with the random qzeros above, while
        # is_sym=True would make the AMX pack force zero point 8.
        quant_cfg = type(
            "QCfg", (), {"group_size": 64, "is_sym": False, "weight_bits": 4}
        )()
        kernel = GPTQIntelAMXMoEKernel(quant_cfg)
        kernel.process_weights_after_loading(layer_pack)

        # Input/routing
        m = 2
        k = w13_ref.size(2)
        e = w13_ref.size(0)
        topk = 6
        a = torch.randn(m, k, dtype=torch.bfloat16)
        score = torch.randn(m, e, dtype=torch.bfloat16)
        score_softmax = torch.softmax(score, dim=-1, dtype=torch.float32)
        topk_weight, topk_ids = torch.topk(score_softmax, topk)

        ref = torch_naive_fused_moe(
            a,
            w13_ref,
            w2_ref,
            score,
            topk,
            renormalize=False,
            activation="silu",
        )

        got = torch.ops.sgl_kernel.fused_experts_cpu(
            a,
            layer_pack.w13_qweight,
            layer_pack.w2_qweight,
            topk_weight,
            topk_ids.to(torch.int32),
            False,
            CPUQuantMethod.INT4_W4A8,
            layer_pack.w13_scales,
            layer_pack.w2_scales,
            layer_pack.w13_qzeros,
            layer_pack.w2_qzeros,
            None,
            None,
            None,
            None,
            None,
            True,
            "silu",
        )

        # Shape checks prove padded tails were discarded before AMX packing.
        self.assertEqual(tuple(layer_raw.w2_qweight.shape), (128, 112, 2688))
        self.assertEqual(tuple(layer_raw.w13_qweight.shape), (128, 336, 1792))
        self.assertEqual(tuple(layer_raw.w13_qzeros.shape), (128, 42, 224))

        # AMX pack output should be blocked 4-D layout.
        self.assertEqual(layer_pack.w2_qweight.dim(), 4)
        self.assertEqual(layer_pack.w13_qweight.dim(), 4)
        self.assertEqual(layer_pack.w2_qweight.shape[0], 128)
        self.assertEqual(layer_pack.w13_qweight.shape[0], 128)
        self.assertEqual(layer_pack.w2_qweight.shape[-1], 1152)
        self.assertEqual(layer_pack.w13_qweight.shape[-1], 1152)

        # Large-shape INT4 path can differ at bf16 accumulation order after packing.
        torch.testing.assert_close(ref.bfloat16(), got, atol=7e-2, rtol=5e-2)


def _pack_gptq_rows(codes: torch.Tensor) -> torch.Tensor:
    # [K, N] int (0..15) -> [K/8, N] int32, GPTQ layout (8 rows per int32)
    k, n = codes.shape
    c = codes.view(k // 8, 8, n).to(torch.int64)
    out = torch.zeros(k // 8, n, dtype=torch.int64)
    for i in range(8):
        out |= c[:, i, :] << (4 * i)
    return (out - ((out >> 31) << 32)).to(torch.int32)


def _pack_gptq_cols(codes: torch.Tensor) -> torch.Tensor:
    # [G, N] int (0..15) -> [G, N/8] int32 (8 columns per int32)
    g, n = codes.shape
    c = codes.view(g, n // 8, 8).to(torch.int64)
    out = torch.zeros(g, n // 8, dtype=torch.int64)
    for i in range(8):
        out |= c[:, :, i] << (4 * i)
    return (out - ((out >> 31) << 32)).to(torch.int32)


@unittest.skipUnless(
    cpu_has_amx_support(),
    "group-aligned TP shard test requires Intel AMX backend",
)
class TestGroupAlignedTPShard(unittest.TestCase):
    """TP=2 shard of a non-group-aligned, non-gated (relu2) MoE intermediate
    dim (Nemotron-3-Nano INT4: 1856 / 2 = 928 = 14.5 groups of 64)."""

    def _build_rank(self, rank, tp, ckpt, e, k, inter, gs):
        from types import SimpleNamespace

        from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
        from sglang.srt.layers.quantization.gptq.schemes.gptq_cpu import (
            GPTQIntelAMXMoEScheme,
        )

        class Layer(torch.nn.Module):
            _weight_loader_expert_ids = FusedMoE._weight_loader_expert_ids
            _map_global_expert_id_to_local_expert_id = (
                lambda self, eid: eid  # noqa: E731
            )

        layer = Layer()
        layer.moe_tp_size, layer.moe_tp_rank = tp, rank
        layer.use_presharded_weights = False
        layer.uses_expert_location = False
        layer.moe_runner_config = SimpleNamespace(is_gated=False, activation="relu2")

        def base_loader(*a, **kw):
            raise AssertionError("unexpected fallback to base weight loader")

        qcfg = SimpleNamespace(
            group_size=gs,
            pack_factor=8,
            is_sym=True,
            desc_act=False,
            weight_bits=4,
            checkpoint_format="gptq",
            true_sequential=True,
            static_groups=False,
        )
        scheme = GPTQIntelAMXMoEScheme(qcfg)
        scheme.create_weights(
            layer, e, k, inter // tp, torch.bfloat16, weight_loader=base_loader
        )
        pad = layer._gptq_group_aligned_shard
        for eid in range(e):
            for name, sid in [("w13", "w1"), ("w2", "w2")]:
                for t in ("qweight", "scales", "qzeros"):
                    p = getattr(layer, f"{name}_{t}")
                    p.weight_loader(
                        p, ckpt[name][t][eid], f"experts.{name}_{t}", sid, eid
                    )
        scheme.process_weights_after_loading(layer)
        return layer, pad

    def test_tp2_non_aligned_relu2_matches_full(self):
        torch.manual_seed(0)
        e, k, inter, gs, tp, topk, m = 4, 256, 448, 64, 2, 2, 8  # 224 = 3.5 groups
        # checkpoint-like tensors: up [K, I] (w13), down [I, K] (w2), sym zp=8
        ckpt, ref_w13, ref_w2 = {"w13": {}, "w2": {}}, [], []
        for name, (kin, nout) in {"w13": (k, inter), "w2": (inter, k)}.items():
            qws, scs, qzs = [], [], []
            for _ in range(e):
                codes = torch.randint(0, 16, (kin, nout))
                sc = torch.rand(kin // gs, nout) * 2e-2 + 1e-3
                qws.append(_pack_gptq_rows(codes))
                scs.append(sc.to(torch.bfloat16))
                qzs.append(_pack_gptq_cols(torch.full((kin // gs, nout), 7)))
                deq = (codes.float() - 8) * scs[-1].float().repeat_interleave(gs, 0)
                (ref_w13 if name == "w13" else ref_w2).append(deq.t())
            ckpt[name] = dict(qweight=qws, scales=scs, qzeros=qzs)
        w13_full = torch.stack(ref_w13)  # [E, I, K]
        w2_full = torch.stack(ref_w2)  # [E, K, I]

        a = torch.randn(m, k, dtype=torch.bfloat16)
        score = torch.randn(m, e)
        topk_w, topk_ids = torch.topk(torch.softmax(score, -1), topk)
        ref = torch_naive_fused_moe(
            a.float(), w13_full, w2_full, score, topk, False, activation="relu2"
        )

        got = torch.zeros(m, k)
        for rank in range(tp):
            layer, pad = self._build_rank(rank, tp, ckpt, e, k, inter, gs)
            self.assertEqual(pad.padded_size % gs, 0)
            self.assertEqual(pad.g0, (rank * inter // tp) // gs)
            got += torch.ops.sgl_kernel.fused_experts_cpu(
                a,
                layer.w13_qweight,
                layer.w2_qweight,
                topk_w,
                topk_ids.to(torch.int32),
                False,
                CPUQuantMethod.INT4_W4A8,
                layer.w13_scales,
                layer.w2_scales,
                layer.w13_qzeros,
                layer.w2_qzeros,
                None,
                None,
                None,
                None,
                None,
                True,
                "relu2",
            ).float()

        cos = torch.nn.functional.cosine_similarity(got.flatten(), ref.flatten(), 0)
        self.assertGreater(cos.item(), 0.995)


if __name__ == "__main__":
    unittest.main()
