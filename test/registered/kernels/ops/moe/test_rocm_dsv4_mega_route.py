"""DeepSeek-V4 MegaMoE router front (sglang.kernels.ops.moe.rocm_dsv4_mega_route) vs the stock
gfx950 chain it replaces in _run_mega_routed: aiter topk_gating / triton hash top-k, the static
EPLB map, the padded-row fills, the EPLB recorder and aiter's MXFP8 quant, bit for bit."""

import unittest

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

# DeepSeek-V4-Pro: 384 routed experts, top-6, hidden 7168, routed scaling 2.5
EXPERTS, TOPK, HIDDEN, RSF = 384, 6, 7168, 2.5


def _gfx950():
    return (
        bool(torch.version.hip)
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    )


@unittest.skipUnless(_gfx950(), "gfx950 (MI35x) only")
class TestRocmDsv4MegaRoute(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.kernels.ops.moe import rocm_dsv4_mega_route as R

        cls.R = R
        cls.dev = torch.device("cuda", 0)

    def _gen(self, seed):
        return torch.Generator(device=self.dev).manual_seed(seed)

    def _logits(self, m, seed):
        g = self._gen(seed)
        logits = torch.randn(m, EXPERTS, device=self.dev, generator=g).bfloat16()
        bias = (torch.randn(EXPERTS, device=self.dev, generator=g) * 0.1).bfloat16()
        # row 0: experts 0-7 and 64-71 tie on top, so aiter's lane-then-slot order decides
        logits[0] = 0.5
        bias[:8] = 1.0
        bias[64:72] = 1.0
        return logits, bias

    def _stock_routed(self, logits, bias, ntnp, dmap, load_buffer):
        """_run_mega_routed's stock chain on gfx950 for an aiter sqrtsoftplus TopK."""
        from aiter import topk_gating

        from sglang.kernels.ops.moe.eplb_map_record import eplb_map_and_record
        from sglang.kernels.ops.moe.fill_padded_rows import _fill_padded_rows

        m = logits.shape[0]
        w = torch.empty(m, TOPK, dtype=torch.float32, device=self.dev)
        ids = torch.empty(m, TOPK, dtype=torch.int32, device=self.dev)
        topk_gating(w, ids, logits, bias, True, RSF, score_func="sqrtsoftplus")
        if ntnp is not None:
            _fill_padded_rows(ids, ntnp, 0)
        if load_buffer is not None:
            ids = eplb_map_and_record(ids, dmap, load_buffer, ntnp)
        elif dmap is not None:
            ids = dmap[ids].to(torch.int32)
        recorder_ids = ids.clone()
        if ntnp is not None:
            _fill_padded_rows(w, ntnp, 0.0)
            _fill_padded_rows(ids, ntnp, EXPERTS)
        return w, ids, recorder_ids

    def test_routed_route_quant_equals_stock(self):
        from aiter.ops.flydsl.kernels.mega_moe.quant import per_1x32_mx_quant

        from sglang.kernels.ops.moe.eplb_map_record import record_physical_counts

        for m, ntnp_val, use_map, fused_record in (
            (1, None, False, False),
            (37, 30, True, False),
            (200, 200, False, False),
            (513, 500, True, True),
            (4096, 4000, True, True),
        ):
            with self.subTest(m=m, ntnp=ntnp_val, map=use_map, record=fused_record):
                logits, bias = self._logits(m, seed=m)
                g = self._gen(m + 1)
                x = (
                    torch.randn(m, HIDDEN, device=self.dev, generator=g) * 3
                ).bfloat16()
                dmap = None
                if use_map:
                    dmap = torch.randperm(EXPERTS, device=self.dev, generator=g)
                ntnp = None
                if ntnp_val is not None:
                    ntnp = torch.tensor([ntnp_val], dtype=torch.int32, device=self.dev)
                stock_load = got_load = None
                if fused_record:
                    stock_load = torch.zeros(
                        EXPERTS, dtype=torch.int32, device=self.dev
                    )
                    got_load = torch.zeros_like(stock_load)
                w_ref, ids_ref, rec_ref = self._stock_routed(
                    logits, bias, ntnp, dmap, stock_load
                )
                quantize = m <= 512
                _, w, ids, a1, a1_scale, rec = self.R.dsv4_mega_route_quant(
                    router_logits=logits,
                    hidden_states=x if quantize else None,
                    correction_bias=bias,
                    topk=TOPK,
                    routed_scaling_factor=RSF,
                    pad_id=EXPERTS,
                    num_token_non_padded=ntnp,
                    dispatch_map=dmap,
                    quantize=quantize,
                    record_ids=ntnp is not None and not fused_record,
                )
                self.assertTrue(torch.equal(ids, ids_ref))
                self.assertTrue(torch.equal(w, w_ref))
                if rec is not None:
                    self.assertTrue(torch.equal(rec, rec_ref))
                if fused_record:
                    record_physical_counts(ids, got_load)
                    self.assertTrue(torch.equal(got_load, stock_load))
                if quantize:
                    q_ref, s_ref = per_1x32_mx_quant(x, quant_mode="fp8")
                    self.assertTrue(
                        torch.equal(a1.view(torch.uint8), q_ref.view(torch.uint8))
                    )
                    self.assertTrue(torch.equal(a1_scale, s_ref.view(torch.uint8)))

    def test_split_k_gate_routes_its_own_logits_like_stock(self):
        for m in (1, 14, 48, 49, 90, 91, 140):
            with self.subTest(m=m):
                g = self._gen(1000 + m)
                x = torch.randn(m, HIDDEN, device=self.dev, generator=g).bfloat16()
                w_gate = (
                    torch.randn(EXPERTS, HIDDEN, device=self.dev, generator=g) * 0.02
                ).bfloat16()
                _, bias = self._logits(2, seed=m)
                ntnp = torch.tensor([max(m - 3, 0)], dtype=torch.int32, device=self.dev)
                logits, w, ids, a1, _, _ = self.R.dsv4_mega_route_quant(
                    hidden_states=x,
                    gate_weight=w_gate,
                    correction_bias=bias,
                    topk=TOPK,
                    routed_scaling_factor=RSF,
                    pad_id=EXPERTS,
                    num_token_non_padded=ntnp,
                    quantize=True,
                )
                # bf16 of an fp32 GEMM: within one bf16 rounding of torch's
                ref = x.float() @ w_gate.float().t()
                torch.testing.assert_close(logits.float(), ref, rtol=1e-2, atol=1e-2)
                w_ref, ids_ref, _ = self._stock_routed(logits, bias, ntnp, None, None)
                self.assertTrue(torch.equal(ids, ids_ref))
                self.assertTrue(torch.equal(w, w_ref))
                self.assertEqual(a1.shape, (m, HIDDEN))

    def test_hash_route_equals_stock(self):
        from sglang.kernels.ops.moe.fill_padded_rows import _fill_padded_rows
        from sglang.kernels.ops.moe.triton_hash_topk import hash_topk_triton

        vocab = 1000
        for m, ntnp_val, use_map in ((5, None, False), (300, 290, True)):
            with self.subTest(m=m, ntnp=ntnp_val, map=use_map):
                g = self._gen(2000 + m)
                logits, _ = self._logits(m, seed=2000 + m)
                tid2eid = torch.randint(
                    0, EXPERTS, (vocab, TOPK), device=self.dev, generator=g
                ).to(torch.int32)
                input_ids = torch.randint(0, vocab, (m,), device=self.dev, generator=g)
                # log(1 + exp(x)) rounds to 0 at -20 in fp32; exp(x) underflows at -120.
                for row, val in enumerate((-20.0, -120.0)):
                    logits[row, tid2eid[input_ids[row]].long()] = val
                dmap = (
                    torch.randperm(EXPERTS, device=self.dev, generator=g)
                    if use_map
                    else None
                )
                ntnp = None
                if ntnp_val is not None:
                    ntnp = torch.tensor([ntnp_val], dtype=torch.int32, device=self.dev)
                w_ref, ids_ref = hash_topk_triton(
                    logits, input_ids, tid2eid, 0, RSF, "sqrtsoftplus"
                )
                if dmap is not None:
                    ids_ref = dmap[ids_ref].to(torch.int32)
                rec_ref = ids_ref.clone()
                if ntnp is not None:
                    _fill_padded_rows(w_ref, ntnp, 0.0)
                    _fill_padded_rows(ids_ref, ntnp, EXPERTS)
                w, ids, _, _, rec = self.R.dsv4_mega_hash_route_quant(
                    logits,
                    input_ids,
                    tid2eid,
                    pad_id=EXPERTS,
                    num_token_non_padded=ntnp,
                    dispatch_map=dmap,
                    record_ids=ntnp is not None,
                )
                self.assertTrue(torch.equal(ids, ids_ref))
                self.assertTrue(torch.equal(w, w_ref))
                if rec is not None:
                    self.assertTrue(torch.equal(rec, rec_ref))

    def test_hidden_width_the_split_k_gate_cannot_tile_takes_the_layer_gate(self):
        """At decode row counts, a hidden width that no split-K bucket tiles (4096) must route
        on the layer's own gate logits instead of failing inside the launch."""
        from types import SimpleNamespace

        from transformers import PretrainedConfig

        from sglang.srt.configs.shared_experts import SharedExpertsConfig
        from sglang.srt.layers.moe.mega_moe_dsv4_router import dsv4_mega_route
        from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
        from sglang.srt.model_loader.utils import set_default_torch_dtype
        from sglang.srt.models.deepseek_v2 import MoEGate
        from sglang.srt.runtime_context import get_context

        hidden = 4096
        config = PretrainedConfig(
            n_routed_experts=EXPERTS, hidden_size=hidden, topk_method="noaux_tc"
        )
        _, bias = self._logits(2, seed=3000)
        with get_context().override_server_args(model_path="dummy"):
            with self.dev, set_default_torch_dtype(torch.bfloat16):
                gate = MoEGate(config, quant_config=None, is_deepseek_v4=True)
            gate.weight.data.normal_(std=0.02, generator=self._gen(3001))
            topk = TopK(
                top_k=TOPK,
                layer_id=3,
                renormalize=True,
                scoring_func="sqrtsoftplus",
                correction_bias=bias,
                routed_scaling_factor=RSF,
                output_format=TopKOutputFormat.STANDARD,
                allow_routed_experts_capture=False,
                shared_experts=SharedExpertsConfig(),
            )
            moe = SimpleNamespace(
                gate=gate,
                topk=topk,
                is_hash=False,
                num_fused_shared_experts=0,
                experts=SimpleNamespace(num_experts=EXPERTS),
            )
            for m in (4, 60, 100):
                with self.subTest(m=m):
                    x = torch.randn(
                        m, hidden, device=self.dev, generator=self._gen(3002 + m)
                    ).bfloat16()
                    route = dsv4_mega_route(moe, x, None, quantize=False)
                    self.assertIsNotNone(route)
                    self.assertTrue(torch.equal(route.router_logits, gate(x)))
                    w_ref, ids_ref, _ = self._stock_routed(
                        route.router_logits, bias, None, None, None
                    )
                    self.assertTrue(torch.equal(route.topk_ids, ids_ref))
                    self.assertTrue(torch.equal(route.topk_weights, w_ref))


if __name__ == "__main__":
    unittest.main()
