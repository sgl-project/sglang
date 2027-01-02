"""Quark FP8 GDN packing: actual TP widths, scales, padding and dispatch."""

import gc
import os
import types
import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=90, suite="base-b-test-1-gpu-small-amd-mi35x")


class _FP8Linear(torch.nn.Module):
    def __init__(self, rows, processed=True, out_dtype=torch.bfloat16):
        super().__init__()
        from sglang.srt.layers.quantization.quark.schemes.quark_w8a8_fp8 import (
            QuarkW8A8Fp8,
        )

        self.weight = torch.nn.Parameter(
            torch.randn(rows, 4096, device="cuda").to(torch.float8_e4m3fn),
            requires_grad=False,
        )
        self.weight_scale = torch.nn.Parameter(
            torch.linspace(0.001, 0.1, rows, device="cuda", dtype=torch.float32),
            requires_grad=False,
        )
        self.scheme = QuarkW8A8Fp8(
            {"qscheme": "per_channel"},
            {"qscheme": "per_channel", "is_dynamic": True},
        )
        self.scheme.out_dtype = out_dtype
        if processed:
            self.scheme.process_weights_after_loading(self)
        self.bias = None
        self.quant_method = object()

    def forward(self, x):
        return self.scheme.apply_weights(self, x), None


@unittest.skipUnless(torch.cuda.is_available() and torch.version.hip, "ROCm FP8 GEMM")
class TestQwen35GDNPackedFP8InProj(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("SGLANG_USE_AITER", "1")
        from sglang.srt.models import qwen3_5

        if not qwen3_5._use_aiter:
            raise unittest.SkipTest("SGLANG_USE_AITER was disabled at import")
        from sglang.srt.layers.quantization.fp8_utils import (
            use_aiter_bpreshuffle_gemm,
        )

        if not use_aiter_bpreshuffle_gemm(64, 32):
            raise unittest.SkipTest("packing targets aiter's bpreshuffle FP8 GEMM")
        cls.module = qwen3_5
        cls.gdn_cls = qwen3_5.Qwen3_5GatedDeltaNet

    def build_gdn(
        self,
        tp,
        model_type="qwen3_5_moe_text",
        processed=True,
        out_dtype=torch.bfloat16,
    ):
        gdn = types.SimpleNamespace(
            config=types.SimpleNamespace(model_type=model_type),
            in_proj_qkvz=_FP8Linear(20480 // tp, processed, out_dtype),
            in_proj_ba=_FP8Linear(128 // tp, processed, out_dtype),
            _fused_in_proj_weight=None,
            _fused_in_proj_scale=None,
            _fused_in_proj_mxfp4=False,
            _fused_in_proj_sources=None,
            alt_stream=None,
            _fused_input_proj_cpu_enabled=types.SimpleNamespace(value=False),
        )
        for name in (
            "_finalize_fused_fp8_in_proj",
            "_finalize_fused_mxfp4_in_proj",
            "_fused_fp8_in_proj_sources_valid",
            "_forward_input_proj_fused_quant_amd",
        ):
            setattr(gdn, name, types.MethodType(getattr(self.gdn_cls, name), gdn))
        return gdn

    def finalize(
        self, gdn, pp_size=1, memory_saver=False, deterministic=False, te_seed=False
    ):
        exec_config = types.SimpleNamespace(
            features=types.SimpleNamespace(enable_memory_saver=memory_saver),
            deterministic=types.SimpleNamespace(
                enable_deterministic_inference=deterministic
            ),
        )
        model_config = types.SimpleNamespace(
            remote_instance_weight_loader_start_seed_via_transfer_engine=te_seed,
            load_format="auto",
        )
        with (
            patch.object(
                self.module,
                "get_parallel",
                return_value=types.SimpleNamespace(pp_size=pp_size),
            ),
            patch.object(
                self.module,
                "get_lora",
                return_value=types.SimpleNamespace(enable_lora=False, lora_paths=None),
            ),
            patch.object(self.module, "get_exec", return_value=exec_config),
            patch.object(self.module, "get_model", return_value=model_config),
            patch.dict(os.environ, {"SGLANG_QWEN35_PACKED_IN_PROJ": "1"}),
        ):
            self.gdn_cls.finalize_fused_in_proj(gdn)

    def make_gdn(self, tp, pp_size=1, model_type="qwen3_5_moe_text", processed=True):
        gdn = self.build_gdn(tp, model_type, processed)
        self.finalize(gdn, pp_size=pp_size)
        return gdn

    def test_fp8_dispatch_matches_separate_projections(self):
        torch.manual_seed(42)
        for tp in (2, 4):
            gdn = self.make_gdn(tp)
            self.assertIsNotNone(gdn._fused_in_proj_scale)
            self.assertEqual(gdn._fused_in_proj_weight.shape[0] % 64, 0)
            self.assertTrue(gdn._fused_fp8_in_proj_sources_valid())
            for m in (1, 4, 33, 64, 65, 300):
                with self.subTest(tp=tp, tokens=m):
                    x = torch.randn(m, 4096, device="cuda", dtype=torch.bfloat16)
                    expected = (gdn.in_proj_qkvz(x)[0], gdn.in_proj_ba(x)[0])
                    for hidden in (x, (x, None, None)):
                        got = self.gdn_cls._forward_input_proj(gdn, hidden)
                        for actual, reference in zip(got, expected):
                            self.assertEqual(actual.shape, reference.shape)
                            error = (actual.float() - reference.float()).norm()
                            self.assertLess(
                                (error / reference.float().norm()).item(), 0.008
                            )
                    if m > 64:
                        self.assertTrue(
                            all(torch.equal(a, b) for a, b in zip(got, expected))
                        )

    def test_fp8_packing_needs_preshuffled_consumer(self):
        # Without AITER CK (gfx1250) apply_fp8_linear reads the packed weight as
        # a plain [K, N] matrix, so a CK-shuffled pack would be garbage.
        from sglang.srt.layers.quantization import fp8_utils

        torch.manual_seed(42)
        with patch.object(fp8_utils, "_use_aiter_ck", False):
            gdn = self.make_gdn(4)
            for m in (1, 64, 65):
                with self.subTest(tokens=m):
                    x = torch.randn(m, 4096, device="cuda", dtype=torch.bfloat16)
                    expected = (gdn.in_proj_qkvz(x)[0], gdn.in_proj_ba(x)[0])
                    got = self.gdn_cls._forward_input_proj(gdn, x)
                    for actual, reference in zip(got, expected):
                        error = (actual.float() - reference.float()).norm()
                        self.assertLess(
                            (error / reference.float().norm()).item(), 0.008
                        )
        self.assertIsNone(gdn._fused_in_proj_weight)

    def test_fp8_packing_eligibility(self):
        from sglang.srt.model_loader.remote_instance_weight_loader_utils import (
            register_memory_region,
        )

        engine = types.SimpleNamespace(register_memory=lambda address, size: 0)
        for case, out_dtype, kwargs, packs in (
            ("deterministic", torch.bfloat16, {"deterministic": True}, False),
            ("memory_saver", torch.bfloat16, {"memory_saver": True}, False),
            ("fp16", torch.float16, {}, False),
            # FP8 copies into the packed buffers, so published addresses stay.
            ("transfer_engine_seed", torch.bfloat16, {"te_seed": True}, True),
        ):
            with self.subTest(case=case):
                gdn = self.build_gdn(4, out_dtype=out_dtype)
                projections = torch.nn.ModuleDict(
                    {"qkvz": gdn.in_proj_qkvz, "ba": gdn.in_proj_ba}
                )
                published = register_memory_region(projections, engine)
                gc.collect()  # the earlier cases' fakes are reference cycles
                allocated = torch.cuda.memory_allocated()
                self.finalize(gdn, **kwargs)
                self.assertEqual(gdn._fused_in_proj_weight is not None, packs)
                self.assertEqual(hasattr(gdn, "_derived_weight_cache_error"), packs)
                if not packs:
                    self.assertEqual(torch.cuda.memory_allocated(), allocated)
                for name, param in projections.named_parameters():
                    self.assertEqual(
                        published[name],
                        (param.data_ptr(), param.numel(), param.element_size()),
                    )

    def test_replaced_parameters_disable_cached_projection(self):
        gdn = self.make_gdn(4)
        gdn.in_proj_ba.weight = torch.nn.Parameter(
            gdn.in_proj_ba.weight.clone(), requires_grad=False
        )
        self.assertFalse(gdn._fused_fp8_in_proj_sources_valid())
        x = torch.randn(4, 4096, device="cuda", dtype=torch.bfloat16)
        got = self.gdn_cls._forward_input_proj(gdn, x)
        expected = (gdn.in_proj_qkvz(x)[0], gdn.in_proj_ba(x)[0])
        self.assertTrue(all(torch.equal(a, b) for a, b in zip(got, expected)))

    def test_pipeline_parallel_keeps_original_projections(self):
        gdn = self.make_gdn(4, pp_size=2)
        self.assertIsNone(gdn._fused_in_proj_weight)

    def test_fp8_packing_model_types(self):
        for model_type, supported in (
            ("qwen3_5_text", True),
            ("qwen3_5_moe_text", True),
            ("qwen4_exp_text", True),
            ("other_text_model", False),
        ):
            with self.subTest(model_type=model_type):
                gdn = self.make_gdn(4, model_type=model_type)
                self.assertEqual(gdn._fused_in_proj_weight is not None, supported)
                self.assertEqual(gdn._fused_in_proj_scale is not None, supported)
                self.assertEqual(hasattr(gdn, "_derived_weight_cache_error"), supported)

    def test_finalize_before_weight_processing_keeps_projections(self):
        # qwen4_exp calls finalize from load_weights, before Quark registers
        # input_scale and transposes the weights; the capture hook packs later.
        for model_type in ("qwen3_5_moe_text", "qwen4_exp_text"):
            with self.subTest(model_type=model_type):
                gdn = self.make_gdn(4, model_type=model_type, processed=False)
                self.assertFalse(hasattr(gdn.in_proj_qkvz, "input_scale"))
                self.assertIsNone(gdn._fused_in_proj_weight)
                self.assertIsNone(gdn._fused_in_proj_scale)


if __name__ == "__main__":
    unittest.main()
