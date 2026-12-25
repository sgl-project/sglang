import types
import unittest
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=90, suite="base-b-test-1-gpu-small-amd")

H, I, E, TOPK, RSF = 7168, 256, 257, 9, 2.5
MS = (1, 3, 8, 16, 17, 24)


def _gfx942_aiter():
    if not (torch.version.hip and torch.cuda.is_available()):
        return False
    if not torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx942"):
        return False
    try:
        import aiter  # noqa: F401
    except ImportError:
        return False
    return True


def _fp8_codes(shape, gen):
    n = 1
    for d in shape:
        n *= d
    b = torch.randint(0, 64, (n,), dtype=torch.uint8, device="cuda", generator=gen)
    b |= torch.randint(0, 2, (n,), dtype=torch.uint8, device="cuda", generator=gen) << 7
    b[b == 0x80] = 0
    return b.view(torch.float8_e4m3fnuz).view(*shape)


def _default_chain(x, logits, bias, block_m):
    """topk.py aiter branch, shared expert append, moe_sorting, per-128 FP8 quantization."""
    from aiter import QuantType, dtypes, get_hip_quant
    from aiter.fused_moe import moe_sorting
    from aiter.ops.topk import biased_grouped_topk

    from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
        fused_append_shared_experts,
    )

    M = x.shape[0]
    if bias.dtype == torch.float32:
        lg, b = logits.to(torch.float32), bias
    else:
        lg, b = logits, bias.to(logits.dtype)
    tw = torch.empty((M, TOPK - 1), dtype=torch.float32, device="cuda")
    ti = torch.empty((M, TOPK - 1), dtype=torch.int32, device="cuda")
    biased_grouped_topk(lg, b, tw, ti, 8, 4, True, RSF)
    ti, tw = fused_append_shared_experts(ti, tw, 1, 1.0, E - 1)
    srt = moe_sorting(ti, tw, E, H, torch.bfloat16, block_m)
    xq, xs = get_hip_quant(QuantType.per_1x128)(x, quant_dtype=dtypes.fp8)
    return (ti, tw), tuple(srt[:5]), (xq, xs)


class _Gate:
    def __init__(self, weight, bias):
        self.weight = weight
        self.e_score_correction_bias = bias

    def __call__(self, hidden_states, *args, **kwargs):
        return torch.mm(hidden_states, self.weight.t())


def _bytes(t):
    return t.contiguous().view(torch.uint8)


@unittest.skipUnless(_gfx942_aiter(), "gfx942 (MI300X / MI325X) with AITER only")
class TestDsr1RouteSortGfx942(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from aiter.ops.shuffle import shuffle_weight

        from sglang.kernels.ops.moe import dsr1_route_sort_gfx942 as rs
        from sglang.srt.models.deepseek_common.amd import deepseek_v2_hip_moe as hm
        from sglang.srt.runtime_context import get_context, get_parallel

        cls.enterClassContext(get_context().override_server_args(model_path="dummy"))
        cls.enterClassContext(
            get_parallel().override(tp_size=1, attn_dp_size=1, tp_group=None)
        )
        cls.rs, cls.hm = rs, hm
        gen = torch.Generator(device="cuda")
        gen.manual_seed(1234)
        cls.w1 = shuffle_weight(_fp8_codes((E, 2 * I, H), gen), (16, 16)).contiguous()
        cls.w2 = shuffle_weight(_fp8_codes((E, H, I), gen), (16, 16)).contiguous()
        cls.w1.is_shuffled = True
        cls.w2.is_shuffled = True
        cls.s1 = (
            torch.rand(E, 2 * I // 128, H // 128, device="cuda", generator=gen) * 0.01
            + 0.005
        ).float()
        cls.s2 = (
            torch.rand(E, H // 128, I // 128, device="cuda", generator=gen) * 0.01
            + 0.005
        ).float()
        cls.gw = (torch.randn(E - 1, H, device="cuda", generator=gen) * 0.02).bfloat16()
        cls.bias = (torch.randn(E - 1, device="cuda", generator=gen) * 0.01).bfloat16()
        cls.gen = gen

    def _inputs(self, M, tie=False):
        x = torch.randn(M, H, device="cuda", generator=self.gen).bfloat16()
        if not tie:
            return x, torch.mm(x, self.gw.t()).contiguous()
        lg = (
            torch.randint(-3, 4, (M, E - 1), device="cuda", generator=self.gen).float()
            * 0.25
        ).bfloat16()
        lg[0] = 0.5
        return x, lg.contiguous()

    def test_same_bytes_as_default_chain(self):
        for M in MS:
            for bias in (self.bias, self.bias.float()):
                for tie in (False, True):
                    x, lg = self._inputs(M, tie)
                    bm = self.rs._rows()[M]
                    (oi, ow), osrt, (oq, os_) = _default_chain(x, lg, bias, bm)
                    (ni, nw), nsrt, (nq, ns) = self.rs.route_sort_quant(
                        x, lg, bias, RSF
                    )
                    tot = int(osrt[3][0])
                    with self.subTest(M=M, bias=bias.dtype, tie=tie):
                        self.assertTrue(torch.equal(oi, ni))
                        self.assertTrue(torch.equal(_bytes(ow), _bytes(nw)))
                        self.assertTrue(torch.equal(osrt[3], nsrt[3]))
                        self.assertTrue(torch.equal(osrt[0][:tot], nsrt[0][:tot]))
                        self.assertTrue(
                            torch.equal(_bytes(osrt[1][:tot]), _bytes(nsrt[1][:tot]))
                        )
                        self.assertTrue(
                            torch.equal(osrt[2][: tot // bm], nsrt[2][: tot // bm])
                        )
                        self.assertEqual(int((nsrt[4] != 0).sum()), 0)
                        self.assertTrue(torch.equal(_bytes(oq), _bytes(nq)))
                        self.assertTrue(torch.equal(_bytes(os_), _bytes(ns)))

    def test_layer_output_matches_fused_moe(self):
        import aiter
        from aiter import ActivationType, QuantType

        for M in (1, 8, 24):
            x, lg = self._inputs(M)
            (ti, tw), _, _ = _default_chain(x, lg, self.bias, self.rs._rows()[M])
            ref = aiter.fused_moe.fused_moe(
                x,
                self.w1,
                self.w2,
                tw,
                ti,
                quant_type=QuantType.per_1x128,
                activation=ActivationType.Silu,
                w1_scale=self.s1,
                w2_scale=self.s2,
            ).float()
            out = self.rs.dsr1_route_sort_moe(
                x, lg, self.bias, self.w1, self.w2, self.s1, self.s2, RSF
            ).float()
            rel = float((out - ref).norm() / ref.norm())
            # Two runs of the default path already differ by about 3e-3.
            with self.subTest(M=M):
                self.assertTrue(bool(torch.isfinite(out).all()))
                self.assertLess(rel, 2e-2)

    def test_cuda_graph_replay(self):
        for M in (8, 17, 24):
            x, lg = self._inputs(M)
            (ei, ew), esrt, (eq, es) = self.rs.route_sort_quant(x, lg, self.bias, RSF)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                (gi, gw), gsrt, (gq, gs) = self.rs.route_sort_quant(
                    x, lg, self.bias, RSF
                )
            for _ in range(3):
                g.replay()
                torch.cuda.synchronize()
                tot = int(esrt[3][0])
                with self.subTest(M=M):
                    self.assertTrue(torch.equal(ei, gi))
                    self.assertTrue(torch.equal(_bytes(ew), _bytes(gw)))
                    self.assertTrue(torch.equal(esrt[0][:tot], gsrt[0][:tot]))
                    self.assertTrue(torch.equal(_bytes(eq), _bytes(gq)))
                    self.assertTrue(torch.equal(_bytes(es), _bytes(gs)))

    def test_graphs_that_share_a_memory_pool(self):
        pool, stream = torch.cuda.graph_pool_handle(), torch.cuda.Stream()

        def capture(fn, *args):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool, stream=stream):
                out = fn(*args)
            return graph, out

        def fill():
            for block in [
                torch.empty(128, dtype=torch.int32, device="cuda") for _ in range(2048)
            ]:
                block.fill_(7)

        def run(x, lg):
            return self.rs.route_sort_quant(x, lg, self.bias, RSF)[1]

        inputs = {M: self._inputs(M) for M in (24, 20)}
        refs = {M: run(*v) for M, v in inputs.items()}
        overwrite, _ = capture(fill)
        graphs = {M: capture(run, *v) for M, v in inputs.items()}
        torch.cuda.synchronize()
        for M in (20, 24, 20):
            overwrite.replay()
            graphs[M][0].replay()
            outs = {"graph": graphs[M][1], "eager": run(*inputs[M])}
            with torch.cuda.stream(torch.cuda.Stream()):
                outs["second stream"] = run(*inputs[M])
            torch.cuda.synchronize()
            ref, tot = refs[M], int(refs[M][3][0])
            for name, out in outs.items():
                with self.subTest(M=M, run=name):
                    self.assertTrue(torch.equal(ref[0][:tot], out[0][:tot]))
                    self.assertTrue(
                        torch.equal(_bytes(ref[1][:tot]), _bytes(out[1][:tot]))
                    )

    def test_first_call_in_a_capture(self):
        moe = self._moe()
        x, _ = self._inputs(20)
        with mock.patch.object(self.rs, "_counters", {}):
            with torch.cuda.graph(torch.cuda.CUDAGraph()):
                self.assertIsNone(self.hm.dsr1_route_sort_output(moe, x))
            self.assertIsNotNone(self.hm.dsr1_route_sort_output(moe, x))

    def _moe(self):
        cfg = types.SimpleNamespace(
            n_routed_experts=256,
            num_experts_per_tok=8,
            n_group=8,
            topk_group=4,
            scoring_func="sigmoid",
            norm_topk_prob=True,
        )
        tc = types.SimpleNamespace(
            use_grouped_topk=True,
            num_expert_group=8,
            topk_group=4,
            renormalize=True,
            custom_routing_function=None,
            apply_routed_scaling_factor_on_output=False,
            fused_shared_experts_scaling_factor=None,
            routed_scaling_factor=RSF,
        )
        return types.SimpleNamespace(
            config=cfg,
            topk=types.SimpleNamespace(topk_config=tc, enable_waterfill=False),
            gate=_Gate(self.gw, self.bias),
            experts=types.SimpleNamespace(
                w13_weight=self.w1,
                w2_weight=self.w2,
                w13_weight_scale_inv=self.s1,
                w2_weight_scale_inv=self.s2,
            ),
            num_fused_shared_experts=1,
            routed_scaling_factor_fused_in_topk=True,
        )

    def test_table_and_switch(self):
        moe, calls = self._moe(), []
        real = self.rs._launch

        def count(*a, **k):
            calls.append(1)
            return real(*a, **k)

        with mock.patch.object(self.rs, "_launch", count):
            for M, hit in ((1, True), (24, True), (25, False), (64, False)):
                x, _ = self._inputs(M)
                calls.clear()
                with mock.patch.object(self.hm, "_DSR1_ROUTE_SORT", True):
                    out = self.hm.dsr1_route_sort_output(moe, x)
                with self.subTest(M=M, switch="on"):
                    self.assertEqual(out is not None, hit)
                    self.assertEqual(len(calls) > 0, hit)
                calls.clear()
                with mock.patch.object(self.hm, "_DSR1_ROUTE_SORT", False):
                    out = self.hm.dsr1_route_sort_output(moe, x)
                with self.subTest(M=M, switch="off"):
                    self.assertIsNone(out)
                    self.assertEqual(len(calls), 0)
            x, _ = self._inputs(8)
            unshuffled = self.w1.clone()
            moe.experts.w13_weight = unshuffled
            with mock.patch.object(self.hm, "_DSR1_ROUTE_SORT", True):
                self.assertIsNone(self.hm.dsr1_route_sort_output(moe, x))

    def test_layer_returns_its_output(self):
        from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

        layer = types.SimpleNamespace(
            **vars(self._moe()),
            shared_experts=None,
            reduce_results=False,
            _fuse_shared_experts_inside_sbo=False,
            _finalize_normal_output=lambda output, shared: output,
        )
        x, want = self._inputs(8)[0], object()
        with mock.patch.object(
            self.hm, "dsr1_route_sort_output", return_value=want
        ) as fused:
            self.assertIs(DeepseekV2MoE.forward_normal(layer, x), want)
        fused.assert_called_once_with(layer, x)

    def test_current_path_when_topk_does_more(self):
        from sglang.srt.configs.shared_experts import SharedExpertsConfig
        from sglang.srt.eplb.expert_location import ExpertLocationMetadata
        from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
        from sglang.srt.runtime_context import get_context, get_resources

        moe = self._moe()
        phys = torch.randperm(E - 1, device="cuda").unsqueeze(0)
        to_phys = phys.argsort(dim=-1)
        meta = ExpertLocationMetadata._init_raw(
            ep_size=1,
            physical_to_logical_map=phys,
            logical_to_all_physical_map=to_phys.unsqueeze(-1),
            moe_ep_rank=0,
        )
        remap = dict(init_expert_location="map.json", ep_dispatch_algorithm="dynamic")
        for args, hit in (
            ({}, True),
            (remap, False),
            (dict(expert_distribution_recorder_mode="stat"), False),
            (dict(enable_return_routed_experts=True), False),
        ):
            with (
                self.subTest(args=args),
                get_context().override_server_args(model_path="dummy", **args),
                mock.patch.object(get_resources(), "expert_location_metadata", meta),
            ):
                topk = TopK(
                    top_k=TOPK - 1,
                    layer_id=0,
                    use_grouped_topk=True,
                    num_expert_group=8,
                    topk_group=4,
                    renormalize=True,
                    correction_bias=moe.gate.e_score_correction_bias,
                    scoring_func="sigmoid",
                    routed_scaling_factor=RSF,
                    shared_experts=SharedExpertsConfig(num_fused_shared_experts=1),
                    output_format=TopKOutputFormat.STANDARD,
                )
                x = self._inputs(8)[0]
                with mock.patch.object(moe, "topk", topk, create=True):
                    out = self.hm.dsr1_route_sort_output(moe, x)
                self.assertEqual(out is not None, hit)
                if args is remap:
                    ids = topk(x, moe.gate(x)).topk_ids[:, : TOPK - 1].long()
                    with get_context().override_server_args(model_path="dummy"):
                        plain = topk(x, moe.gate(x)).topk_ids[:, : TOPK - 1].long()
                    self.assertTrue(torch.equal(ids, to_phys[0][plain]))
                    self.assertFalse(torch.equal(ids, plain))


if __name__ == "__main__":
    unittest.main()
