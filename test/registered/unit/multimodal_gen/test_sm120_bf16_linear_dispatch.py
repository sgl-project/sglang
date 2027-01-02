"""Diffusion Linear routing, exact-quality fallback and cold/hot graph behavior."""

import gc
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.kernels.ops.gemm.sm120_bf16 import (
    Sm120Bf16SwiGLU,
    linear_bf16_quack,
    linear_bf16_swiglu_quack,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    ColumnParallelLinear,
    RowParallelLinear,
    UnquantizedLinearMethod,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits.cosmos3video import (
    Cosmos3GatedMLP,
    Cosmos3GenDecoderLayer,
    _Sm120LinearMethod,
)
from sglang.multimodal_gen.test.quality_tier_admission import (
    assert_error_no_worse_than_reference,
)
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-diffusion", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestSm120Bf16Linear(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        prop = torch.cuda.get_device_properties(0)
        if (prop.major, prop.minor) != (12, 0):
            raise unittest.SkipTest("SM120 required")

    def context(self, quality="lossless"):
        return set_forward_context(
            0,
            None,
            forward_batch=SimpleNamespace(
                sampling_params=SimpleNamespace(quality=quality)
            ),
        )

    def inputs(self, n=6144, k=4096, m=448):
        x = torch.randn(1, m, k, device="cuda", dtype=torch.bfloat16)
        layer = SimpleNamespace(
            weight=torch.randn(n, k, device="cuda", dtype=x.dtype) / k**0.5,
            prefix="gen_layers.0.self_attn.to_qkv",
            tp_size=1,
        )
        return x, layer

    @torch.inference_mode()
    def test_exact_and_generic_fallbacks_preserve_native_output(self):
        x, layer = self.inputs()
        with envs.SGLANG_OPT_COSMOS3_SM120_GEMM.override(True):
            for method, quality in (
                (_Sm120LinearMethod(), "exact"),
                (UnquantizedLinearMethod(), "lossless"),
            ):
                with (
                    self.subTest(method=type(method), quality=quality),
                    self.context(quality),
                ):
                    self.assertTrue(
                        torch.equal(method.apply(layer, x), F.linear(x, layer.weight))
                    )
                    if isinstance(method, _Sm120LinearMethod):
                        self.assertFalse(method._gemm._warmed)
        method = _Sm120LinearMethod()
        with self.context():
            compiled = torch.compile(method.apply, backend="eager", fullgraph=True)
            self.assertTrue(torch.equal(compiled(layer, x), F.linear(x, layer.weight)))
        self.assertFalse(method._gemm._warmed)

    def test_only_gen_tp1_unquantized_layers_opt_in_at_construction(self):
        class ProjectionOnlyAttention(torch.nn.Module):
            def __init__(self, hidden_size, prefix, quant_config, **kwargs):
                super().__init__()
                self.to_qkv = ColumnParallelLinear(
                    hidden_size,
                    hidden_size,
                    bias=False,
                    prefix=prefix,
                    quant_config=quant_config,
                )
                self.to_out = RowParallelLinear(
                    hidden_size,
                    hidden_size,
                    bias=False,
                    prefix=prefix,
                    quant_config=quant_config,
                )

        class CustomMethod(UnquantizedLinearMethod):
            pass

        custom_config = SimpleNamespace(
            get_quant_method=lambda *a, **kw: CustomMethod()
        )
        for enabled, tp, config, expected in (
            (False, 1, None, UnquantizedLinearMethod),
            (True, 2, None, UnquantizedLinearMethod),
            (True, 1, custom_config, CustomMethod),
            (True, 1, None, _Sm120LinearMethod),
        ):
            with (
                self.subTest(enabled=enabled, tp=tp, config=config),
                envs.SGLANG_OPT_COSMOS3_SM120_GEMM.override(enabled),
                patch(
                    "sglang.multimodal_gen.runtime.layers.linear.get_tp_group",
                    return_value=SimpleNamespace(world_size=tp, rank_in_group=0),
                ),
            ):
                block = Cosmos3GenDecoderLayer(
                    hidden_size=256,
                    num_attention_heads=2,
                    num_key_value_heads=2,
                    head_dim=128,
                    intermediate_size=512,
                    rms_norm_eps=1e-6,
                    hidden_act="silu",
                    layer_idx=0,
                    quant_config=config,
                    cross_attention_cls=ProjectionOnlyAttention,
                )
                projections = [
                    block.cross_attention.to_qkv,
                    block.cross_attention.to_out,
                    block.mlp.gate_up_proj,
                    block.mlp.down_proj,
                ]
                for projection in projections:
                    self.assertIs(type(projection.quant_method), expected)
                # A separate ordinary Linear never opts in, even with a GEN prefix.
                ordinary = ColumnParallelLinear(256, 256, prefix="gen_layers.0.other")
                self.assertIs(type(ordinary.quant_method), UnquantizedLinearMethod)

    @torch.inference_mode()
    def test_cold_capture_then_warmed_real_backends(self):
        from flashinfer.autotuner import AutoTuner
        from quack import gemm_interface

        # Exercise the real backends on CI's SM120 5090 as well. Only the SKU
        # performance gate is relaxed; shapes, dtypes and kernel calls are real.
        for m, n, module, name in (
            (394, 6144, gemm_interface, "gemm"),
            (808, 24576, gemm_interface, "gemm"),
        ):
            with (
                self.subTest(m=m, n=n),
                patch(
                    "sglang.multimodal_gen.runtime.models.dits.cosmos3video._sm120_gemm_device_supported",
                    return_value=True,
                ),
            ):
                method = _Sm120LinearMethod()
                x, layer = self.inputs(n=n, m=m)
                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                modes = []
                call = getattr(module, name)

                def record_mode(*args, **kwargs):
                    modes.append(AutoTuner.get().is_tuning_mode)
                    return call(*args, **kwargs)

                with (
                    torch.cuda.stream(stream),
                    self.context(),
                    envs.SGLANG_OPT_COSMOS3_SM120_GEMM.override(True),
                ):
                    F.linear(x, layer.weight)
                    stream.synchronize()
                    with patch.object(
                        module, name, side_effect=record_mode
                    ) as actual_backend:
                        cold = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(cold, stream=stream):
                            cold_out = method.apply(layer, x)
                        cold.replay()
                        stream.synchronize()
                        self.assertTrue(
                            torch.equal(cold_out, F.linear(x, layer.weight))
                        )
                        self.assertEqual(actual_backend.call_count, 0)
                        method.apply(layer, x)
                        calls = actual_backend.call_count
                        self.assertGreater(calls, 0)
                        self.assertFalse(modes[-1])
                        method.apply(layer, x)
                        self.assertFalse(modes[-1])
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, stream=stream):
                            out = method.apply(layer, x)
                        self.assertGreater(actual_backend.call_count, calls)
                        self.assertFalse(modes[-1])
                        x.mul_(0.5)
                        layer.weight.neg_()
                        graph.replay()
                        stream.synchronize()
                        torch.testing.assert_close(
                            out.float(),
                            F.linear(x.float(), layer.weight.float()),
                            rtol=0.02,
                            atol=0.03,
                        )

    @torch.inference_mode()
    def test_fallback_does_not_retain_workspace(self):
        # Outside the measured intervals, including their gaps, execution
        # stays native even though the generic executor accepts these shapes.
        for m, n, k in (
            (63, 24576, 4096),
            (2049, 24576, 4096),
            (192, 4096, 12288),
            (2049, 4096, 12288),
            (192, 6144, 4096),
            (641, 6144, 4096),
            (1023, 6144, 4096),
            (192, 4096, 4096),
            (4096, 4096, 4096),
            (224, 512, 256),
        ):
            with (
                self.subTest(m=m, n=n, k=k),
                patch(
                    "sglang.multimodal_gen.runtime.models.dits.cosmos3video._sm120_gemm_device_supported",
                    return_value=True,
                ),
            ):
                x, layer = self.inputs(n=n, k=k, m=m)
                method = _Sm120LinearMethod()
                F.linear(x, layer.weight)
                gc.collect()
                torch.cuda.synchronize()
                before = torch.cuda.memory_allocated()
                with self.context(), envs.SGLANG_OPT_COSMOS3_SM120_GEMM.override(True):
                    y = method.apply(layer, x)
                    self.assertTrue(torch.equal(y, F.linear(x, layer.weight)))
                    del y
                gc.collect()
                torch.cuda.synchronize()
                self.assertLessEqual(torch.cuda.memory_allocated(), before)
                self.assertFalse(method._gemm._warmed)

    @torch.inference_mode()
    def test_range_interiors_execute_real_backends_with_bf16_parity(self):
        # Odd lengths must not silently fall back to the former M224/M448
        # whitelist. Check real execution as well as the FP64 error gate.
        for m, n, k, backend in (
            (65, 24576, 4096, linear_bf16_quack),
            (511, 4096, 12288, linear_bf16_quack),
            (193, 6144, 4096, linear_bf16_quack),
            (385, 6144, 4096, linear_bf16_quack),
            (449, 6144, 4096, linear_bf16_quack),
            (3510, 6144, 4096, linear_bf16_quack),
            (193, 4096, 4096, linear_bf16_quack),
            (3510, 4096, 4096, linear_bf16_quack),
            (7020, 4096, 4096, linear_bf16_quack),
        ):
            with (
                self.subTest(m=m, n=n, k=k),
                self.context(),
                patch(
                    "sglang.multimodal_gen.runtime.models.dits.cosmos3video._sm120_gemm_device_supported",
                    return_value=True,
                ),
            ):
                x, layer = self.inputs(n=n, k=k, m=m)
                method = _Sm120LinearMethod()
                out = method.apply(layer, x)
                self.assertIn((backend, x.device.index, m, n, k), method._gemm._warmed)
                assert_error_no_worse_than_reference(
                    reference_fp64=F.linear(x.double(), layer.weight.double()),
                    baseline=F.linear(x, layer.weight),
                    candidate=out,
                )

    @torch.inference_mode()
    def test_sm120_swiglu_fp64_parity_and_graph_capture(self):
        from quack import gemm_interface

        swiglu = Sm120Bf16SwiGLU()
        for m in (65, 2048, 3510):
            with self.subTest(m=m):
                x = torch.randn(1, m, 4096, device="cuda", dtype=torch.bfloat16)
                weight = (
                    torch.randn(24576, 4096, device="cuda", dtype=torch.bfloat16)
                    / 4096**0.5
                )
                out = swiglu(x, weight)
                self.assertIsNotNone(out)
                self.assertIn(
                    (linear_bf16_swiglu_quack, x.device.index, m, 24576, 4096),
                    swiglu._warmed,
                )
                gu_base = F.linear(x, weight)
                g_b, u_b = gu_base.chunk(2, dim=-1)
                baseline = F.silu(g_b) * u_b
                gu_ref = F.linear(x.double(), weight.double())
                g_r, u_r = gu_ref.chunk(2, dim=-1)
                reference_fp64 = F.silu(g_r) * u_r
                assert_error_no_worse_than_reference(
                    reference_fp64=reference_fp64,
                    baseline=baseline,
                    candidate=out,
                )

        # Verify cold CUDA graph capture falls back cleanly and warmed graph replays.
        swiglu_cold = Sm120Bf16SwiGLU()
        x = torch.randn(1, 320, 4096, device="cuda", dtype=torch.bfloat16)
        weight = (
            torch.randn(24576, 4096, device="cuda", dtype=torch.bfloat16) / 4096**0.5
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with (
            torch.cuda.stream(stream),
            patch.object(
                gemm_interface,
                "gemm_gated_out",
                wraps=gemm_interface.gemm_gated_out,
            ) as spy,
        ):
            F.linear(x, weight)
            stream.synchronize()
            cold = torch.cuda.CUDAGraph()
            with torch.cuda.graph(cold, stream=stream):
                cold_out = swiglu_cold(x, weight)
                fallback_out = F.linear(x, weight)
            self.assertIsNone(cold_out)
            self.assertIsNotNone(fallback_out)
            self.assertEqual(spy.call_count, 0)
            warm_out = swiglu_cold(x, weight)
            self.assertIsNotNone(warm_out)
            self.assertEqual(spy.call_count, 1)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                graph_out = swiglu_cold(x, weight)
            self.assertEqual(spy.call_count, 2)
            x.mul_(0.5)
            weight.neg_()
            graph.replay()
            stream.synchronize()
            gu_ref = F.linear(x.float(), weight.float())
            g_r, u_r = gu_ref.chunk(2, dim=-1)
            torch.testing.assert_close(
                graph_out.float(), F.silu(g_r) * u_r, rtol=0.02, atol=0.03
            )

    @torch.inference_mode()
    def test_gated_mlp_exact_quality_keeps_native_output(self):
        with (
            patch(
                "sglang.multimodal_gen.runtime.layers.linear.get_tp_group",
                return_value=SimpleNamespace(world_size=1, rank_in_group=0),
            ),
            patch(
                "sglang.multimodal_gen.runtime.models.dits.cosmos3video._sm120_gemm_device_supported",
                return_value=True,
            ),
        ):
            mlp = Cosmos3GatedMLP(hidden_size=4096, intermediate_size=12288).to(
                device="cuda", dtype=torch.bfloat16
            )
            mlp.gate_up_proj.quant_method = _Sm120LinearMethod()
            mlp.down_proj.quant_method = _Sm120LinearMethod()
            x = torch.randn(1, 256, 4096, device="cuda", dtype=torch.bfloat16)
            expected = F.linear(
                mlp.act_fn(F.linear(x, mlp.gate_up_proj.weight)),
                mlp.down_proj.weight,
            )
            with self.context("exact"):
                out_exact = mlp(x)
            self.assertTrue(torch.equal(out_exact, expected))
            self.assertFalse(mlp._sm120_swiglu._warmed)
            with self.context("lossless"):
                out_lossless = mlp(x)
            self.assertTrue(mlp._sm120_swiglu._warmed)
            torch.testing.assert_close(
                out_lossless.float(), expected.float(), rtol=0.03, atol=0.05
            )

    @torch.inference_mode()
    def test_ragged_cfg_fused_kv_pack_is_bitexact(self):
        from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm
        from sglang.multimodal_gen.runtime.models.dits.cosmos3video import (
            _apply_qwen3_qk_norm_rope,
            _apply_qwen3_qk_norm_rope_pack_kv,
        )

        for branch_batch, round_norm in ((1, False), (1, True), (2, False)):
            with self.subTest(branch_batch=branch_batch, round_norm=round_norm):
                seq_gen = 64
                seq_u, seq_c = 19, 37
                h_q, h_kv, head_dim = 32, 8, 128
                batch = 2 * branch_batch
                qkv = torch.randn(
                    batch,
                    seq_gen,
                    h_q + 2 * h_kv,
                    head_dim,
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                k_u = torch.randn(
                    branch_batch,
                    seq_u,
                    h_kv,
                    head_dim,
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                v_u = torch.randn_like(k_u)
                k_c = torch.randn(
                    branch_batch,
                    seq_c,
                    h_kv,
                    head_dim,
                    device="cuda",
                    dtype=torch.bfloat16,
                )
                v_c = torch.randn_like(k_c)
                norm_q = RMSNorm(head_dim, eps=1e-6).to("cuda", dtype=torch.bfloat16)
                norm_k = RMSNorm(head_dim, eps=1e-6).to("cuda", dtype=torch.bfloat16)
                cos_sin = torch.randn(
                    batch * seq_gen, head_dim, device="cuda", dtype=torch.float32
                )
                pos = torch.arange(batch * seq_gen, device="cuda", dtype=torch.int64)

                # Reference unfused path
                qkv_ref = qkv.clone()
                q_ref = qkv_ref[:, :, :h_q, :]
                k_ref = qkv_ref[:, :, h_q : h_q + h_kv, :]
                v_ref = qkv_ref[:, :, h_q + h_kv :, :]
                q_ref, k_ref = _apply_qwen3_qk_norm_rope(
                    q_ref,
                    k_ref,
                    norm_q,
                    norm_k,
                    head_dim,
                    cos_sin,
                    pos,
                    round_norm_before_rope=round_norm,
                )
                ku_ref = torch.cat((k_u, k_ref[:branch_batch]), dim=1)
                vu_ref = torch.cat((v_u, v_ref[:branch_batch]), dim=1)
                kc_ref = torch.cat((k_c, k_ref[branch_batch:]), dim=1)
                vc_ref = torch.cat((v_c, v_ref[branch_batch:]), dim=1)

                # Fused ragged per-branch pack_kv path
                qkv_cand = qkv.clone()
                q_cand = qkv_cand[:, :, :h_q, :]
                k_cand = qkv_cand[:, :, h_q : h_q + h_kv, :]
                v_cand = qkv_cand[:, :, h_q + h_kv :, :]
                half_tokens = branch_batch * seq_gen
                qu_c, ku_c, vu_c = _apply_qwen3_qk_norm_rope_pack_kv(
                    q_cand[:branch_batch],
                    k_cand[:branch_batch],
                    v_cand[:branch_batch],
                    k_u,
                    v_u,
                    norm_q,
                    norm_k,
                    head_dim,
                    cos_sin,
                    pos[:half_tokens],
                    round_norm_before_rope=round_norm,
                )
                qc_c, kc_c, vc_c = _apply_qwen3_qk_norm_rope_pack_kv(
                    q_cand[branch_batch:],
                    k_cand[branch_batch:],
                    v_cand[branch_batch:],
                    k_c,
                    v_c,
                    norm_q,
                    norm_k,
                    head_dim,
                    cos_sin,
                    pos[half_tokens:],
                    round_norm_before_rope=round_norm,
                )

                self.assertTrue(torch.equal(qu_c, q_ref[:branch_batch]))
                self.assertTrue(torch.equal(qc_c, q_ref[branch_batch:]))
                self.assertTrue(torch.equal(ku_c, ku_ref))
                self.assertTrue(torch.equal(vu_c, vu_ref))
                self.assertTrue(torch.equal(kc_c, kc_ref))
                self.assertTrue(torch.equal(vc_c, vc_ref))

    @torch.inference_mode()
    def test_sm120_linear_apply_into_slices_matches_batched(self):
        x, layer = self.inputs(n=4096, k=4096, m=2048)
        x = x.view(2, 1024, 4096)
        method = _Sm120LinearMethod()
        out = torch.empty((2, 1024, 4096), device="cuda", dtype=torch.bfloat16)
        with (
            self.context("lossless"),
            patch(
                "sglang.multimodal_gen.runtime.models.dits.cosmos3video._sm120_gemm_device_supported",
                return_value=True,
            ),
        ):
            r0 = method.apply_into(layer, x[:1], out[:1])
            r1 = method.apply_into(layer, x[1:], out[1:])
        self.assertIsNotNone(r0)
        self.assertIsNotNone(r1)
        assert_error_no_worse_than_reference(
            reference_fp64=F.linear(x.double(), layer.weight.double()),
            baseline=F.linear(x, layer.weight),
            candidate=out,
        )


if __name__ == "__main__":
    unittest.main()
