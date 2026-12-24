import contextlib
import math
import sys
import types
import unittest
from unittest import mock

import torch

from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod
from sglang.srt.models.gpt_oss import GptOssForCausalLM
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MXFP4_BLOCK = 32
GPT_OSS_INTERMEDIATE = 2880
GPT_OSS_HIDDEN = 2880


def loader_rank_intermediate(intermediate_size, tp_size):
    # Mirrors per_rank_intermediate_size in
    # GptOssForCausalLM._load_mxfp4_experts_weights (models/gpt_oss.py).
    blocks = intermediate_size // MXFP4_BLOCK
    return math.ceil(blocks / tp_size) * MXFP4_BLOCK


class TestMxfp4CutlassTpShard(CustomTestCase):
    """Loading gpt-oss MXFP4 weights with tp=4 or tp=8 on the CUTLASS MoE path
    crashed with a size mismatch: the checkpoint is split into whole 32-element
    blocks per rank, which is wider than the buffer allocated for
    intermediate_size / tp.
    """

    def _create_weights(
        self, fi_kernel, tp_size, tp_rank=0, intermediate=GPT_OSS_INTERMEDIATE
    ):
        method = object.__new__(Mxfp4MoEMethod)
        method.use_marlin = False
        method.use_deep_gemm = False
        method.use_mega_moe = False
        method.use_aiter_moe = False
        method.use_flashinfer = True
        method._fi_kernel = fi_kernel
        self.method = method
        layer = torch.nn.Module()
        layer.num_local_experts = 2
        layer.moe_tp_size = tp_size
        layer.moe_tp_rank = tp_rank
        with override_platform(is_sm100=False):
            method.create_weights(
                layer,
                num_experts=2,
                hidden_size=GPT_OSS_HIDDEN,
                intermediate_size_per_partition=intermediate // tp_size,
                params_dtype=torch.bfloat16,
                with_bias=True,
            )
        return layer

    def test_buffers_match_the_loader_shard(self):
        for fi_kernel in ("cutlass_sm90", "cutlass_sm120"):
            for tp_size in (1, 2, 4, 8):
                with self.subTest(fi_kernel=fi_kernel, tp_size=tp_size):
                    layer = self._create_weights(fi_kernel, tp_size)
                    rows = loader_rank_intermediate(GPT_OSS_INTERMEDIATE, tp_size)
                    self.assertEqual(layer.w2_weight.shape[2], rows // 2)
                    self.assertEqual(
                        layer.w2_weight_scale.shape[2], rows // MXFP4_BLOCK
                    )
                    self.assertEqual(layer.w13_weight.shape[1], 2 * rows)
                    self.assertEqual(layer.w13_weight_bias.shape[1], 2 * rows)

    def test_humming_range_ignores_short_shard_tail(self):
        # The last rank loads fewer channels than its buffer holds; the rest
        # keeps scale 127 and must not reach Humming's per-expert range.
        # (3072, 2880): the config is wider than the checkpoint.
        tp_size, tp_rank = 4, 3
        for config_inter, expect_loaded in (
            (GPT_OSS_INTERMEDIATE, 672),
            (3072, 576),
        ):
            with self.subTest(config_intermediate=config_inter):
                self._check_humming_inputs(
                    config_inter, tp_size, tp_rank, expect_loaded
                )

    def _load_through_gpt_oss_loader(self, layer, config_inter, loaded, tp_rank):
        gen = torch.Generator().manual_seed(0)

        def checkpoint(*shape):
            return torch.randint(100, 111, shape, generator=gen).to(torch.uint8)

        n = GPT_OSS_INTERMEDIATE
        e = layer.num_local_experts
        ckpt_w13 = checkpoint(e, 2 * n, GPT_OSS_HIDDEN // MXFP4_BLOCK)
        ckpt_w2 = checkpoint(e, GPT_OSS_HIDDEN, n // MXFP4_BLOCK)

        def copy_into_leading_slice(param, loaded_weight, **kwargs):
            param.data[tuple(slice(0, d) for d in loaded_weight.shape)] = loaded_weight

        mlp = torch.nn.Module()
        mlp.experts = layer
        model = GptOssForCausalLM.__new__(GptOssForCausalLM)
        torch.nn.Module.__init__(model)
        model.config = types.SimpleNamespace(
            intermediate_size=config_inter,
            original_intermediate_size=n,
            num_local_experts=e,
        )
        model.model = torch.nn.Module()
        model.model.layers = torch.nn.ModuleList([torch.nn.Module()])
        model.model.layers[0].mlp = mlp
        layer.moe_ep_rank, layer.moe_ep_size = 0, 1
        for name in ("w13_weight_scale", "w2_weight_scale"):
            param = getattr(layer, name)
            param.data.fill_(127)
            param.weight_loader = copy_into_leading_slice
        model._load_mxfp4_experts_weights(
            iter(
                [
                    ("model.layers.0.mlp.experts.gate_up_proj_scales", ckpt_w13),
                    ("model.layers.0.mlp.experts.down_proj_scales", ckpt_w2),
                ]
            )
        )

        start = tp_rank * loader_rank_intermediate(config_inter, 4)
        w13_src = torch.full_like(layer.w13_weight_scale.data, 127)
        w2_src = torch.full_like(layer.w2_weight_scale.data, 127)
        w13_src[:, : 2 * loaded] = ckpt_w13[:, 2 * start : 2 * (start + loaded)]
        w2_src[:, :, : loaded // MXFP4_BLOCK] = ckpt_w2[
            :, :, start // MXFP4_BLOCK : (start + loaded) // MXFP4_BLOCK
        ]
        return w13_src, w2_src

    def _check_humming_inputs(self, config_inter, tp_size, tp_rank, loaded):
        captured = []

        def fake_humming(weights, scales, **kwargs):
            captured.append(scales.clone())
            return weights, scales, torch.zeros(scales.shape[0], 2)

        fake_fused_moe = types.ModuleType("flashinfer.fused_moe")
        fake_fused_moe.preprocess_moe_weights_for_sm90_mixed_gemm_humming = fake_humming
        fake_flashinfer = types.ModuleType("flashinfer")
        fake_flashinfer.fused_moe = fake_fused_moe

        layer = self._create_weights("cutlass_sm90", tp_size, tp_rank, config_inter)
        layer.moe_runner_config = types.SimpleNamespace(gate_up_interleaved=True)
        w13_src, w2_src = self._load_through_gpt_oss_loader(
            layer, config_inter, loaded, tp_rank
        )
        n_groups = loaded // MXFP4_BLOCK
        self.assertTrue(torch.equal(layer.w13_weight_scale.data, w13_src))
        self.assertTrue(torch.equal(layer.w2_weight_scale.data, w2_src))

        method = self.method
        method._use_sm90_humming = True
        with mock.patch.dict(
            sys.modules,
            {"flashinfer": fake_flashinfer, "flashinfer.fused_moe": fake_fused_moe},
        ):
            method._process_weights_for_sm90_cutlass(layer)

        w13_in, w2_in = captured
        n_pad = method._padded_intermediate
        k_groups = GPT_OSS_HIDDEN // MXFP4_BLOCK
        for name, got, src in (("w13", w13_in, w13_src), ("w2", w2_in, w2_src)):
            expected = src[:, 0, 0].view(-1, 1, 1).expand_as(got).clone()
            if name == "w13":
                expected[:, :loaded, :k_groups] = src[:, 1 : 2 * loaded : 2, :k_groups]
                expected[:, n_pad : n_pad + loaded, :k_groups] = src[
                    :, 0 : 2 * loaded : 2, :k_groups
                ]
            else:
                expected[:, :GPT_OSS_HIDDEN, :n_groups] = src[
                    :, :GPT_OSS_HIDDEN, :n_groups
                ]
            self.assertTrue(torch.equal(got, expected), name)
            self.assertFalse((got == 127).any(), name)

    def test_sm120_layout_and_swiglu_params_cpu(self):
        cases = (
            (
                "gpt-oss",
                {"gemm1_alpha": 1.702, "gemm1_clamp_limit": 7.0},
                True,
                (1.702, 1.0, 7.0),
                False,
            ),
            ("silu", {}, False, (None, None, None), False),
            (
                "custom-swiglu",
                {
                    "gate_up_interleaved": False,
                    "gemm1_alpha": 1.5,
                    "gemm1_clamp_limit": 5.0,
                },
                False,
                (1.5, 1.0, 5.0),
                False,
            ),
            ("clamped-silu", {"swiglu_limit": 6.0}, False, (1.0, 0.0, 6.0), False),
            (
                "post-silu-clamp",
                {"gemm1_clamp_limit": 2.0},
                False,
                (1.0, 0.0, 2.0),
                True,
            ),
        )
        # Pre-import flashinfer_cutlass before patching sys.modules so its
        # @register_fused_func decorators run only once across subtests.
        import sglang.srt.layers.moe.moe_runner.flashinfer_cutlass  # noqa: F401

        fake_flashinfer = types.ModuleType("flashinfer")
        fake_flashinfer.block_scale_interleave = lambda x: x

        for name, cfg_kwargs, interleaved, swiglu_params, expect_step in cases:
            with self.subTest(case=name):
                layer = self._create_weights("cutlass_sm120", tp_size=4, tp_rank=0)
                method = self.method
                # TP=4 shard on 2880: 736 -> 768 padded intermediate, 2880 -> 2944 hidden.
                n_un = loader_rank_intermediate(GPT_OSS_INTERMEDIATE, 4)
                n_pad = method._padded_intermediate
                k_un = GPT_OSS_HIDDEN
                self.assertEqual((n_un, n_pad), (736, 768))

                gen = torch.Generator().manual_seed(17)
                w13 = torch.randint(
                    0, 256, layer.w13_weight.shape, dtype=torch.uint8, generator=gen
                )
                w13_s = torch.randint(
                    100,
                    140,
                    layer.w13_weight_scale.shape,
                    dtype=torch.uint8,
                    generator=gen,
                )
                w13_b = torch.randn(
                    layer.w13_weight_bias.shape, dtype=torch.bfloat16, generator=gen
                )
                layer.w13_weight.data.copy_(w13)
                layer.w13_weight_scale.data.copy_(w13_s)
                layer.w13_weight_bias.data.copy_(w13_b)

                method.moe_runner_config = MoeRunnerConfig(
                    num_experts=layer.num_local_experts,
                    num_local_experts=layer.num_local_experts,
                    hidden_size=k_un,
                    intermediate_size_per_partition=n_un,
                    top_k=2,
                    activation="silu",
                    is_gated=True,
                    **cfg_kwargs,
                )
                with (
                    mock.patch.dict(sys.modules, {"flashinfer": fake_flashinfer}),
                    mock.patch.object(torch.cuda, "empty_cache"),
                ):
                    method._process_weights_for_sm120_cutlass(layer)

                gate = slice(0, None, 2) if interleaved else slice(n_un)
                up = slice(1, None, 2) if interleaved else slice(n_un, None)
                gate_out = slice(n_pad, n_pad + n_un)
                expected_w13 = torch.zeros_like(layer.w13_weight)
                expected_w13[:, :n_un, : k_un // 2] = w13[:, up]
                expected_w13[:, gate_out, : k_un // 2] = w13[:, gate]
                expected_s = torch.zeros_like(layer.w13_weight_scale)
                expected_s[:, :n_un, : k_un // MXFP4_BLOCK] = w13_s[:, up]
                expected_s[:, gate_out, : k_un // MXFP4_BLOCK] = w13_s[:, gate]
                expected_b = torch.zeros_like(layer.w13_weight_bias)
                expected_b[:, :n_un] = w13_b[:, up]
                expected_b[:, gate_out] = w13_b[:, gate]

                self.assertTrue(torch.equal(layer.w13_weight, expected_w13))
                self.assertTrue(torch.equal(layer.w13_weight_scale, expected_s))
                self.assertTrue(torch.equal(layer.w13_weight_bias, expected_b))
                self.assertIs(method._use_swiglu_step, expect_step)
                self.assertEqual(layer._mxfp4_backend, "flashinfer_cutlass_sm120")
                for actual, expected in zip(
                    (layer.swiglu_alpha, layer.swiglu_beta, layer.swiglu_limit),
                    swiglu_params,
                ):
                    if expected is None:
                        self.assertIsNone(actual)
                    else:
                        torch.testing.assert_close(
                            actual, torch.full_like(actual, expected)
                        )

    def test_online_mxfp4_slab_and_ipc_restore(self):
        import sglang.srt.model_executor.model_runner_components.weight_updater as wu
        from sglang.srt.layers.moe.moe_runner import deep_gemm as dg_mod
        from sglang.srt.layers.quantization import fp8_utils, mxfp4
        from sglang.srt.model_executor.model_interfaces import ModelForwardPreparation
        from sglang.srt.model_executor.model_runner import ModelRunner

        get, ns = getattr, types.SimpleNamespace
        nop, pt = mock.Mock(return_value=None), mock.patch.object
        M, P, u8, bf = torch.nn.Module, torch.nn.Parameter, torch.uint8, torch.bfloat16
        eq, ra = self.assertEqual, self.assertRaises
        ok_eq = lambda a, b: self.assertTrue(torch.equal(a, b))

        def _mk(gated=False, tp=1, rank=0):
            qm = object.__new__(mxfp4.Mxfp4OnlineMoEMethod)
            qm.use_marlin = qm.use_mega_moe = qm.use_aiter_moe = False
            qm.use_flashinfer, qm.use_deep_gemm, qm._fi_kernel = False, True, None
            ly = M()
            ly.moe_runner_config = MoeRunnerConfig(is_gated=gated)
            ly.num_local_experts, ly.quant_method = 2, qm
            ly.moe_tp_size, ly.moe_tp_rank, ly.use_presharded_weights = tp, rank, False
            ly._weight_loader_expert_ids = lambda _p, e: [e - 2] if 2 <= e < 4 else []
            qm.create_weights(ly, 2, 64, 32, bf, weight_loader=nop if gated else None)
            return qm, ly

        m, ly = _mk()
        w = torch.randn(2, 32, 64, dtype=bf)
        m.load_online_slab(ly, "w13_weight", slice(0, 2), w)
        ep, es = mxfp4.quantize_to_mxfp4(w)
        eq((ly.w13_weight.dtype, ly.w13_weight.shape), (u8, (2, 32, 32)))
        ok_eq(ly.w13_weight.data, ep)
        ok_eq(ly.w13_weight_scale.data, es)
        ra(ValueError, m.load_online_slab, ly, "w13_weight", slice(0, 2), w[:, :16])
        ly.w13_weight.data = torch.ones(2, 48, 32, dtype=u8)
        ly.w13_weight_scale.data = torch.zeros(2, 48, 2, dtype=u8)
        m.load_online_slab(ly, "w13_weight", slice(0, 2), w)
        ok_eq(ly.w13_weight.data[:, :32], ep)
        ok_pad = (ly.w13_weight.data[:, 32:] == 0).all()
        self.assertTrue(ok_pad and (ly.w13_weight_scale.data[:, 32:] == 127).all())
        wk = "tp_rank device gpu_id model_config custom_weight_loaders get_model "
        wk = (wk + "update_model_fields recapture_cuda_graph get_model_runner").split()
        ce = "sglang.srt.checkpoint_engine.checkpoint_engine_worker"
        off = pt(wu, "assert_weight_cache_inactive")

        def _ipc(mod, fn, post=False, loader=None):
            df = lambda _: lambda ts: ts and mod.lm_head.weight.data.copy_(ts[0][1])
            d = {"__init__": lambda s, _: None, "get_model_loader": loader or df}
            d["update_weights_from_ipc"] = lambda s, _: fn(s)
            d |= {"get_post_hook": lambda s: lambda: None} if post else {}
            wv = (0, "cpu", 0, None, {}, lambda: mod, nop, nop, nop)
            up = wu.WeightUpdater(**dict(zip(wk, wv)))
            wm = {ce: ns(SGLangCheckpointEngineWorkerExtensionImpl=type("_W", (), d))}
            with mock.patch.dict(sys.modules, wm), off:
                return up.update_weights_from_ipc(ns(zmq_handles={}))

        nv, nv_d, nv_h = M(), M(), M()
        nv.dense, nv.lm_head, nv_d.nvfp4_online_quantized = nv_d, nv_h, True
        bad = mock.Mock(side_effect=AssertionError())
        nv_d.quant_method = ns(restore_weights_before_loading=bad)
        nv_d.weight = P(torch.full((4, 4), 7, dtype=u8), False)
        nv_h.weight = P(torch.zeros(2, 2), False)
        ok, _ = _ipc(nv, lambda s: s.get_model_loader()([("lm", torch.ones(2, 2))]))
        self.assertTrue(ok and (nv_d.weight == 7).all() and (nv_h.weight == 1).all())
        m2, ps, i32, i8 = M(), ("w13", "w2"), torch.int32, torch.int8
        m2.l0, m2.l1 = _mk()[1], _mk()[1]
        lbs, ptrs, unp = (m2.l0, m2.l1), [], []
        u0 = fp8_utils.unpack_deepgemm_ue8m0_scale
        pad0 = lambda s: torch.zeros((*s.shape[:-1], (-s.shape[-1]) % 4), dtype=u8)
        pack = lambda s: torch.cat([s, pad0(s)], -1).contiguous().view(i32)
        bps = [(b, p) for b in lbs for p in ps]
        for lb, p in bps:
            wp, sc = get(lb, f"{p}_weight"), get(lb, f"{p}_weight_scale")
            wp.data, sc.data = wp.data.view(i8), pack(sc.data)
            ptrs.append(sc.data.data_ptr())
            unp.append(u0(sc.data, wp.shape[2] // 16))
        st = lambda: (
            [get(b, f"{p}_weight_scale").data.data_ptr() for b, p in bps],
            [get(b, f"{p}_weight_scale").dtype for b, p in bps],
            [get(b, f"{p}_weight").dtype for b, p in bps],
        )
        oom = [*unp[:3], MemoryError("OOM")]
        with pt(fp8_utils, "unpack_deepgemm_ue8m0_scale", side_effect=oom):
            ok, msg = _ipc(m2, lambda s: s.get_model_loader()([]))
        eq((ok, "OOM" in msg, st()[0], st()[2]), (False, True, ptrs, [i8] * 4))
        self.assertIsNone(get(m2, "_weights_invalid_error", None))
        mr = object.__new__(ModelRunner)
        mr.model, mr.model_context = m2, contextlib.nullcontext
        ap = lambda _: lambda ts: [get(b, n).data.copy_(v) for b, n, v in ts]
        nw = torch.full_like(m2.l0.w13_weight.data, 9, dtype=u8)
        b_all = [(m2.l0, "w13_weight", nw)]
        b_all += [(m2.l0, "w13_weight_scale", torch.full((2, 32, 2), 120, dtype=u8))]
        ld = lambda s, b: s.get_model_loader()(b)
        sw = lambda s: (ld(s, b_all), ra(RuntimeError, s.get_post_hook()))
        rp = RuntimeError("rp")
        with pt(wu.DefaultModelLoader, "postprocess_weights", side_effect=rp):
            ok, msg = _ipc(m2, sw, True, ap)
        eq((ok, "rp" in msg, *st()), (False, True, ptrs, [i32] * 4, [i8] * 4))
        for fn in (mr.forward, mr._forward_raw):
            self.assertRaisesRegex(RuntimeError, "inconsistent.*rp", fn, ns(), None)
        ok, _ = _ipc(m2, lambda _: None, True, ap)
        self.assertTrue(ok and isinstance(m2._weights_invalid_error, str))
        ok, _ = _ipc(m2, lambda s: (ld(s, b_all[:1]), 1 / 0), True, ap)
        eq((ok, st()[2]), (False, [i8] * 4))
        self.assertRaisesRegex(RuntimeError, "inconsistent", mr.forward, ns(), None)

        def _pp(*_):
            for b, p in bps:
                wp = get(b, f"{p}_weight")
                wp.data = wp.data.view(i8)
                fp8_utils.repack_deepgemm_ue8m0_scale(b, f"{p}_weight_scale", pack)

        with pt(wu.DefaultModelLoader, "postprocess_weights", side_effect=_pp):
            ok, _ = _ipc(m2, lambda s: (ld(s, b_all), s.get_post_hook()()), True, ap)
        eq((ok, m2._weights_invalid_error, st()[0]), (True, None, ptrs))
        bare = object.__new__(ModelRunner)
        bare.model_context = contextlib.nullcontext
        stop = mock.Mock(side_effect=StopIteration)
        fb = ns(apply_deprecated_skip_attn_backend_init=stop)
        ra(StopIteration, bare.forward, fb)
        bare.model = mock.MagicMock(
            spec=ModelForwardPreparation, prepare_for_forward=stop
        )
        ra(StopIteration, bare._forward_raw, ns(), None)
        seen, z = [], lambda *s: torch.zeros(*s, dtype=bf)
        gm = lambda a, *_: seen.append(tuple(a.shape))
        sm = lambda *a, gemm1_clamp_limit=None: seen.append(("silu", gemm1_clamp_limit))
        r2 = lambda x, *_: (seen.append("relu2"), x)[1]
        ep = ns(relu2_masked_fwd_=r2, silu_and_mul_masked_fwd=sm)
        ac = ns(situ_and_mul_masked=lambda *a, **k: seen.append("situ"))
        k = "sglang.kernels.ops."
        m_d = {f"{k}moe.ep_moe_kernels": ep, f"{k}activation": ac}
        g_si = dict(is_gated=True, activation="situ", gemm1_alpha=1.5, top_k=2)
        g_cl = dict(is_gated=True, activation="silu", gemm1_clamp_limit=7.0)
        cases = (
            (dict(is_gated=False, activation="relu2"), "relu2", 8),
            (g_si | dict(gemm1_clamp_limit=7.0), "situ", 4),
            (g_cl, ("silu", 7.0), 4),
            (dict(is_gated=True, activation="silu"), ("silu", None), 4),
        )
        core = object.__new__(dg_mod.DeepGemmRunnerCore)
        core.swiglu_limit = None
        with (
            pt(dg_mod, "deep_gemm_wrapper", ns(grouped_gemm_nt_bf16_masked=gm)),
            pt(dg_mod, "get_parallel", return_value=ns(tp_group=None)),
            pt(dg_mod, "is_allocation_symmetric", return_value=False),
            mock.patch.dict(sys.modules, m_d),
        ):
            mm = torch.ones(2, dtype=i32)
            for cfg_kw, exp_act, exp_w in cases:
                seen.clear()
                core.config = MoeRunnerConfig(**cfg_kw)
                inp = ns(hidden_states=z(2, 3, 4), masked_m=mm, expected_m=2)
                qi = ns(w13_weight=z(2, 8, 4), w2_weight=z(2, 4, exp_w))
                core._run_masked_bf16_gemm(inp, qi, {"hidden_states_device": "cpu"})
                eq((seen[1], seen[2]), (exp_act, (2, 3, exp_w)))
        deq = mxfp4._dequant_mxfp4_to_bf16_torch
        dq = lambda x, n="w13_weight": deq(get(x, n).data, get(x, f"{n}_scale").data)
        mu = lambda t: t.mean().item()
        vs = [torch.full((2, 32, 64), v) for v in (1.0, 2.0, -2.0, -4.0)]
        g3, w1 = torch.cat(vs, 1).to(bf), torch.full((64, 64), 3.0, dtype=bf)
        ep13 = torch.cat([torch.zeros(2, 128, 64, dtype=bf), g3], 0)
        ep2 = torch.cat([z(2, 64, 64), torch.full((2, 64, 64), 4.0, dtype=bf)], 0)
        wl = lambda x, *a, **k: x.weight_loader(x, *a, **k)
        for rank, want in ((0, (1.0, -2.0)), (1, (2.0, -4.0))):
            _, lg = _mk(True, 2, rank)
            w13, w2 = lg.w13_weight, lg.w2_weight
            wl(w13, g3, "w13", "w13")
            eq((mu(dq(lg)[0, :32]), mu(dq(lg)[0, 32:])), want)
            wl(w13, g3[0], "w13", shard_id="w13", expert_id=2)
            wl(w13, w1, "w1", shard_id="w1", expert_id=3)
            eq((mu(dq(lg)[0, 32:]), mu(dq(lg)[1, :32])), (want[1], 3.0))
            wl(w13, ep13, "w13", "w13")
            wl(w2, ep2, "w2", "w2")
            d13, d2 = dq(lg), dq(lg, "w2_weight")
            eq((mu(d13[1, :32]), mu(d13[1, 32:]), mu(d2[0])), (*want, 4.0))
        ra(ValueError, wl, w13, z(65, 64), "w1", shard_id="w1", expert_id=3)
        from sglang.srt.models import ergo as emod

        em = object.__new__(emod.ErgoForCausalLM)
        ff = object.__new__(emod.ErgoMoEFeedForward)
        M.__init__(em)
        M.__init__(ff)
        em._weights_loaded, em.model, ff.quantize_experts_on_load = False, M(), False
        ff.persistent_experts = None
        ff.first_local_expert_id, ff.end_local_expert_id = 0, 32
        ff.experts, em.model.ff = M(), ff
        ff.experts.num_local_experts, ff.experts.quant_method = 32, None
        ff.experts.w13_weight = P(torch.full((32, 4, 4), -1.0, dtype=bf), False)
        ff.experts.w2_weight = P(torch.zeros(32, 4, 4, dtype=bf), False)
        s1, s2 = torch.ones(16, 4, 4, dtype=bf), torch.full((24, 4, 4), 2.0, dtype=bf)
        with pt(emod, "get_parallel", return_value=ns(tp_rank=0, moe_ep_rank=0)):
            b2 = [("ff.up_proj[0:16]", s1), ("ff.up_proj[8:32]", s2)]
            self.assertRaisesRegex(ValueError, "Duplicate Ergo", em.load_weights, b2)
            w13e = ff.experts.w13_weight
            self.assertTrue((w13e[:16] == 1).all() and (w13e[16:] == -1).all())


if __name__ == "__main__":
    unittest.main()
