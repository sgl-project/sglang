import os
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd")

H, I, E, TOPK, M, RSF = 7168, 256, 257, 9, 64, 2.5
MS = (1, 3, 4, 5, 8, 9, 16, 28, 33, 63, 64)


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


class _Gate:
    def __init__(self, weight, bias):
        self.weight = weight
        self.e_score_correction_bias = bias

    def __call__(self, hidden_states, *args, **kwargs):
        return torch.mm(hidden_states, self.weight.t())


_CFG = types.SimpleNamespace(
    n_routed_experts=256,
    num_experts_per_tok=8,
    n_group=8,
    topk_group=4,
    scoring_func="sigmoid",
    norm_topk_prob=True,
)


def _route_truth(logits, bias):
    """Sigmoid scores, 8 groups ranked by their top-2 sum (with bias), top 4 groups,
    top 8 experts (with bias), weights = unbiased scores renormalized x RSF, then the shared expert.
    """
    s = torch.sigmoid(logits.float())
    sc = s + bias.float()
    gs = sc.view(-1, 8, 32).topk(2, dim=-1).values.sum(-1)
    keep = torch.zeros_like(gs, dtype=torch.bool).scatter_(
        1, gs.topk(4, dim=-1).indices, True
    )
    sc = sc.masked_fill(~keep.repeat_interleave(32, 1), float("-inf"))
    ids = sc.topk(TOPK - 1, dim=-1).indices
    w = s.gather(1, ids)
    w = w / w.sum(-1, keepdim=True) * RSF
    n = ids.shape[0]
    ids = torch.cat([ids, torch.full((n, 1), E - 1, device=ids.device)], 1).int()
    w = torch.cat([w, torch.ones(n, 1, device=w.device)], 1)
    return ids, w


def _by_id(ids, w):
    o = ids.long().sort(1)
    return o.values, w.gather(1, o.indices)


@unittest.skipUnless(_gfx942_aiter(), "gfx942 (MI300X / MI325X) with AITER only")
class TestFmoeDsr1L64Gfx942(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from aiter.ops.shuffle import shuffle_weight

        from sglang.kernels.ops.moe import fmoe_dsr1_l64_gfx942 as l64
        from sglang.srt.models.deepseek_common.amd import deepseek_v2_hip_moe as hm
        from sglang.srt.runtime_context import get_context, get_parallel

        cls.enterClassContext(get_context().override_server_args(model_path="dummy"))
        cls.enterClassContext(
            get_parallel().override(tp_size=1, attn_dp_size=1, tp_group=None)
        )
        cls.l64, cls.hm = l64, hm
        cls._switch = mock.patch.object(hm, "_FMOE_DSR1_L64", True)
        cls._switch.start()
        gen = torch.Generator(device="cuda")
        gen.manual_seed(1234)
        cls.w1 = _fp8_codes((E, 2 * I, H), gen)
        cls.w2 = _fp8_codes((E, H, I), gen)
        cls.s1 = (
            torch.rand(E, 2 * I // 128, H // 128, device="cuda", generator=gen) * 0.01
            + 0.005
        ).float()
        cls.s2 = (
            torch.rand(E, H // 128, I // 128, device="cuda", generator=gen) * 0.01
            + 0.005
        ).float()
        w1s = shuffle_weight(cls.w1, (16, 16)).contiguous()
        w2s = shuffle_weight(cls.w2, (16, 16)).contiguous()
        w1s.is_shuffled = True
        w2s.is_shuffled = True
        cls.gate = _Gate(
            (torch.randn(E - 1, H, device="cuda", generator=gen) * 0.02).bfloat16(),
            (torch.randn(E - 1, device="cuda", generator=gen) * 0.01).bfloat16(),
        )
        cls.moe = types.SimpleNamespace(
            config=_CFG,
            num_fused_shared_experts=1,
            gate=cls.gate,
            experts=types.SimpleNamespace(
                w13_weight=w1s,
                w2_weight=w2s,
                w13_weight_scale_inv=cls.s1,
                w2_weight_scale_inv=cls.s2,
            ),
            routed_scaling_factor=RSF,
            topk=types.SimpleNamespace(enable_waterfill=False),
        )

    @classmethod
    def tearDownClass(cls):
        cls._switch.stop()
        super().tearDownClass()

    def _x(self, seed, m=M):
        gen = torch.Generator(device="cuda")
        gen.manual_seed(seed)
        scale = 0.5 if seed % 2 else 2.0
        return (torch.randn(m, H, device="cuda", generator=gen) * scale).bfloat16()

    def _ours(self, x):
        out = self.hm.fmoe_dsr1_l64_output(self.moe, x)
        self.assertIsNotNone(out)
        m, ws = (
            x.shape[0],
            self.l64._ws(
                x.device.index, x.shape[0], torch.cuda.current_stream().cuda_stream
            ),
        )
        if self.l64.is_small(m):
            pos, ids = ws["sl9"].view(2, m, TOPK)
            return out.clone(), ids.clone(), ws["sw"][(pos >> 2).long()]
        ne = int(ws["ne"][0])
        ids = ws["eid"][:ne].repeat_interleave(ws["cnt"][:ne])
        order = ws["stok"].sort(stable=True).indices
        return (
            out.clone(),
            ids[order].view(m, TOPK),
            ws["sw"][order].view(m, TOPK),
        )

    def _router(self, x):
        from aiter.tuned_gemm import tgemm

        return tgemm.mm(x, self.gate.weight, otype=torch.bfloat16)

    def _stock(self, x, ids, w):
        from aiter import ActivationType, QuantType
        from aiter.fused_moe import fused_moe

        ex = self.moe.experts
        return fused_moe(
            x,
            ex.w13_weight,
            ex.w2_weight,
            w,
            ids,
            quant_type=QuantType.per_1x128,
            activation=ActivationType.Silu,
            w1_scale=self.s1,
            w2_scale=self.s2,
        )

    def _truth(self, x, ids, w):
        from aiter import QuantType, dtypes, get_hip_quant

        xq, xs = get_hip_quant(QuantType.per_1x128)(x, quant_dtype=dtypes.fp8)
        m = x.shape[0]
        xd = (
            xq.view(dtypes.fp8).double().view(m, -1, 128)
            * xs.double().reshape(m, -1, 1)
        ).view(m, H)
        out = torch.zeros(m, H, dtype=torch.float64, device="cuda")
        for e in ids.unique().tolist():
            rows, cols = (ids == e).nonzero(as_tuple=True)
            g1 = self.s1[e].double().repeat_interleave(128, 0)[:, :, None]
            y = (
                xd[rows]
                @ (self.w1[e].double().view(2 * I, -1, 128) * g1).view(2 * I, H).t()
            )
            a = y[:, :I] * torch.sigmoid(y[:, :I]) * y[:, I:]
            g2 = self.s2[e].double().repeat_interleave(128, 0)[:, :, None]
            d = (self.w2[e].double().view(H, -1, 128) * g2).view(H, I)
            out.index_add_(0, rows, w[rows, cols].double()[:, None] * (a @ d.t()))
        return out

    def test_table_and_switch(self):
        ex, g = self.moe.experts, self.gate
        args = (g.weight, g.e_score_correction_bias, ex.w13_weight, ex.w2_weight)
        scales = (ex.w13_weight_scale_inv, ex.w2_weight_scale_inv)
        for m, want in (
            (1, True),
            (2, True),
            (16, True),
            (17, False),
            (27, False),
            (28, True),
            (63, True),
            (64, True),
            (128, False),
            (65, False),
            (127, False),
            (129, False),
        ):
            x = self._x(3, m)
            self.assertEqual(self.l64.supported(x, *args, *scales), want, m)
            self.assertEqual(
                self.hm.fmoe_dsr1_l64_output(self.moe, x) is not None, want, m
            )
        x = self._x(3)
        w2_bf16 = ex.w2_weight.view(torch.uint8).to(torch.bfloat16)
        w2_bf16.is_shuffled = True
        w2_256 = ex.w2_weight[: E - 1]
        w2_256.is_shuffled = True
        for name, bad in (
            ("unshuffled", (args[0], args[1], self.w1, self.w2, *scales)),
            ("w2 bf16", (*args[:3], w2_bf16, *scales)),
            ("w2 256 experts", (*args[:3], w2_256, *scales)),
            ("w1_scale shape", (*args, scales[0][:, :2], scales[1])),
            ("w2_scale dtype", (*args, scales[0], scales[1].bfloat16())),
            ("gate fp32", (g.weight.float(), *args[1:], *scales)),
            ("no bias", (args[0], None, *args[2:], *scales)),
        ):
            self.assertFalse(self.l64.supported(x, *bad), name)
        for field, val in (
            ("n_group", 1),
            ("topk_group", 8),
            ("scoring_func", "softmax"),
            ("norm_topk_prob", False),
        ):
            cfg = types.SimpleNamespace(**{**vars(_CFG), field: val})
            with mock.patch.object(self.moe, "config", cfg):
                self.assertIsNone(self.hm.fmoe_dsr1_l64_output(self.moe, x), field)
        with mock.patch.object(self.moe, "num_fused_shared_experts", 0):
            self.assertIsNone(self.hm.fmoe_dsr1_l64_output(self.moe, x))
        with mock.patch.object(self.l64, "_launch", wraps=self.l64._launch) as launch:
            self.assertIsNotNone(self.hm.fmoe_dsr1_l64_output(self.moe, x))
            self.assertGreater(launch.call_count, 0)
            launch.reset_mock()
            with mock.patch.object(self.hm, "_FMOE_DSR1_L64", False):
                self.assertIsNone(self.hm.fmoe_dsr1_l64_output(self.moe, x))
            self.assertEqual(launch.call_count, 0)

    def test_routing(self):
        for m, seed in ((k[0], s) for k in self.l64._rows() for s in (21, 22, 23)):
            x = self._x(seed, m)
            logits = self._router(x) if self.l64.is_small(m) else self.gate(x)
            _, ti, tw = self._ours(x)
            ids, w = _route_truth(logits, self.gate.e_score_correction_bias)
            oi, ow = _by_id(ti, tw)
            ri, rw = _by_id(ids, w)
            self.assertTrue(torch.equal(oi, ri), (m, seed))
            torch.testing.assert_close(ow, rw, rtol=1e-5, atol=0)

    def test_run_to_run_and_accuracy(self):
        for m, seed in ((m, s) for m in MS for s in (11, 12, 13)):
            x = self._x(seed, m)
            runs = [self._ours(x) for _ in range(4)]
            for o in runs[1:]:
                self.assertTrue(
                    torch.equal(o[0].view(torch.int16), runs[0][0].view(torch.int16)),
                    (m, seed),
                )
            out, ti, tw = runs[0]
            truth = self._truth(x, ti, tw)
            err = (out.double() - truth).abs().max().item()
            rel = ((out.double() - truth).norm() / truth.norm()).item()
            base = [self._stock(x, ti, tw).double() for _ in range(8)]
            base_err = max((b - truth).abs().max().item() for b in base)
            base_rel = max(((b - truth).norm() / truth.norm()).item() for b in base)
            print(
                f"M {m} seed {seed} err {err:.6g} stock {base_err:.6g} rel {rel:.6g} stock {base_rel:.6g}"
            )
            self.assertLessEqual(err, base_err, (m, seed))
            self.assertLessEqual(rel, base_rel, (m, seed))

    def test_two_streams(self):
        for m in (4, 16, M):
            with self.subTest(m=m):
                self._two_streams(m)

    def _two_streams(self, m):
        xs = [self._x(31, m), self._x(32, m)]
        st = [torch.cuda.Stream(), torch.cuda.Stream()]
        ref = []
        for x, s in zip(xs, st):
            with torch.cuda.stream(s):
                ref.append(self.hm.fmoe_dsr1_l64_output(self.moe, x).clone())
            s.synchronize()
        outs = [None, None]
        for _ in range(3):
            for k in (0, 1):
                with torch.cuda.stream(st[k]):
                    outs[k] = self.hm.fmoe_dsr1_l64_output(self.moe, xs[k])
            torch.cuda.synchronize()
            for k in (0, 1):
                self.assertTrue(
                    torch.equal(outs[k].view(torch.int16), ref[k].view(torch.int16)), k
                )
        graphs = [torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()]
        for k in (0, 1):
            with torch.cuda.stream(st[k]):
                self.hm.fmoe_dsr1_l64_output(self.moe, xs[k])
                with torch.cuda.graph(graphs[k], stream=st[k]):
                    outs[k] = self.hm.fmoe_dsr1_l64_output(self.moe, xs[k])
        torch.cuda.synchronize()
        for _ in range(5):
            for k in (0, 1):
                with torch.cuda.stream(st[k]):
                    graphs[k].replay()
            torch.cuda.synchronize()
            for k in (0, 1):
                self.assertTrue(
                    torch.equal(outs[k].view(torch.int16), ref[k].view(torch.int16)), k
                )

    def test_layer_returns_its_output(self):
        from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

        layer = types.SimpleNamespace(
            **vars(self.moe),
            shared_experts=None,
            reduce_results=False,
            _fuse_shared_experts_inside_sbo=False,
            _finalize_normal_output=lambda output, shared: output,
        )
        x, want = self._x(3), object()
        with mock.patch.object(
            self.hm, "fmoe_dsr1_l64_output", return_value=want
        ) as fused:
            self.assertIs(DeepseekV2MoE.forward_normal(layer, x), want)
        fused.assert_called_once_with(layer, x)

    def test_current_path_when_topk_does_more(self):
        from sglang.srt.configs.shared_experts import SharedExpertsConfig
        from sglang.srt.eplb.expert_location import ExpertLocationMetadata
        from sglang.srt.layers.moe.topk import TopK, TopKOutputFormat
        from sglang.srt.runtime_context import get_context, get_resources

        moe = self.moe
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
                x = self._x(3)
                with mock.patch.object(moe, "topk", topk, create=True):
                    out = self.hm.fmoe_dsr1_l64_output(moe, x)
                self.assertEqual(out is not None, hit)
                if args is remap:
                    ids = topk(x, moe.gate(x)).topk_ids[:, : TOPK - 1].long()
                    with get_context().override_server_args(model_path="dummy"):
                        plain = topk(x, moe.gate(x)).topk_ids[:, : TOPK - 1].long()
                    self.assertTrue(torch.equal(ids, to_phys[0][plain]))
                    self.assertFalse(torch.equal(ids, plain))

    def test_python_O(self):
        want = self._ours(self._x(11))[0].cpu()
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "out.pt")
            code = (
                "import importlib.util, torch\n"
                f"s = importlib.util.spec_from_file_location('t', {__file__!r})\n"
                "t = importlib.util.module_from_spec(s)\n"
                "s.loader.exec_module(t)\n"
                "c = t.TestFmoeDsr1L64Gfx942\n"
                "c.setUpClass()\n"
                "o = c('test_routing')\n"
                f"torch.save(o._ours(o._x(11))[0].cpu(), {path!r})\n"
            )
            subprocess.run([sys.executable, "-O", "-c", code], check=True)
            got = torch.load(path)
        self.assertTrue(torch.equal(got.view(torch.int16), want.view(torch.int16)))


if __name__ == "__main__":
    unittest.main()
