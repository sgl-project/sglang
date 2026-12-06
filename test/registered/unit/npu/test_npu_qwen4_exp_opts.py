import sys
import types
import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=3, suite="extra-a-test-npu")


def _clear_hyperconnection_caches(hc_mod):
    hc_mod._npu_hc_combine_supports_norm.cache_clear()
    hc_mod._npu_norm_supports_general_shapes.cache_clear()
    hc_mod._npu_hc_mix_supports_general_shapes.cache_clear()
    hc_mod._npu_hc_combine_supports_general_shapes.cache_clear()


class TestNPUQwen4ExpOpts(CustomTestCase):
    def test_ple_grouped_norm_falls_back_when_sgl_kernel_npu_missing(self):
        from sglang.srt.models import qwen4_exp

        norm = qwen4_exp.Qwen4ExpPLEGroupedNorm(
            hidden_size=10240, group_size=2560, eps=1e-6
        ).to(torch.bfloat16)
        x = torch.randn((4, 10240), dtype=torch.bfloat16)

        with patch.object(qwen4_exp, "_is_npu", False):
            ref = norm(x)

        with (
            patch.object(qwen4_exp, "_is_npu", True),
            patch.dict(sys.modules, {"sgl_kernel_npu.operators.norm": None}),
        ):
            act = norm(x)

        torch.testing.assert_close(act, ref, atol=0.0, rtol=0.0)

    def test_ple_grouped_norm_general_shapes_dispatch_and_legacy_fallback(self):
        from sglang.srt.models import qwen4_exp

        norm = qwen4_exp.Qwen4ExpPLEGroupedNorm(
            hidden_size=4096, group_size=1024, eps=1e-6
        ).to(torch.bfloat16)
        x = torch.randn((3, 4096), dtype=torch.bfloat16)

        with patch.object(qwen4_exp, "_is_npu", False):
            ref = norm(x)

        calls = []

        def fake_norm_general(inp, weight, group_size, eps):
            calls.append((tuple(inp.shape), tuple(weight.shape), group_size, eps))
            return ref

        fake_norm_general.SUPPORTS_GENERAL_SHAPES = True
        mod_general = types.ModuleType("sgl_kernel_npu.operators.norm")
        mod_general.grouped_gemma_rmsnorm = fake_norm_general

        with (
            patch.object(qwen4_exp, "_is_npu", True),
            patch.dict(sys.modules, {"sgl_kernel_npu.operators.norm": mod_general}),
        ):
            act = norm(x)

        self.assertEqual(calls, [((3, 4096), (4096,), 1024, 1e-6)])
        torch.testing.assert_close(act, ref, atol=0.0, rtol=0.0)

        legacy_calls = []

        def fake_norm_legacy(inp, weight, group_size, eps):
            legacy_calls.append(group_size)
            raise AssertionError("legacy operator must not be called on non-2560 shape")

        mod_legacy = types.ModuleType("sgl_kernel_npu.operators.norm")
        mod_legacy.grouped_gemma_rmsnorm = fake_norm_legacy

        with (
            patch.object(qwen4_exp, "_is_npu", True),
            patch.dict(sys.modules, {"sgl_kernel_npu.operators.norm": mod_legacy}),
        ):
            act_legacy = norm(x)

        self.assertEqual(legacy_calls, [])
        torch.testing.assert_close(act_legacy, ref, atol=0.0, rtol=0.0)

    def test_grouped_gemma_rmsnorm_general_shapes_dispatch_and_fallback(self):
        from sglang.srt.layers import hyperconnection as hc_mod

        norm = hc_mod.GroupedGemmaRMSNorm(
            hidden_size=3072, eps=1e-6, group_size=768
        ).to(torch.bfloat16)
        single_norm = hc_mod.GroupedGemmaRMSNorm(
            hidden_size=512, eps=1e-6, group_size=None
        ).to(torch.bfloat16)
        x = torch.randn((4, 3072), dtype=torch.bfloat16)
        x_single = torch.randn((4, 512), dtype=torch.bfloat16)

        with patch.object(hc_mod, "_is_npu", False):
            ref = norm(x)
            ref_single = single_norm(x_single)

        calls = []

        def fake_norm_general(inp, weight, group_size, eps):
            calls.append((tuple(inp.shape), group_size))
            return ref if group_size == 768 else ref_single

        fake_norm_general.SUPPORTS_GENERAL_SHAPES = True
        mod_general = types.ModuleType("sgl_kernel_npu.operators.norm")
        mod_general.grouped_gemma_rmsnorm = fake_norm_general

        try:
            _clear_hyperconnection_caches(hc_mod)
            with (
                patch.object(hc_mod, "_is_npu", True),
                patch.dict(sys.modules, {"sgl_kernel_npu.operators.norm": mod_general}),
            ):
                act = norm(x)
                act_single = single_norm(x_single)
            self.assertEqual(calls, [((4, 3072), 768), ((4, 512), 512)])
            torch.testing.assert_close(act, ref, atol=0.0, rtol=0.0)
            torch.testing.assert_close(act_single, ref_single, atol=0.0, rtol=0.0)

            def fake_norm_legacy(inp, weight, group_size, eps):
                raise AssertionError(
                    "legacy operator must not be called on non-2560 shape"
                )

            mod_legacy = types.ModuleType("sgl_kernel_npu.operators.norm")
            mod_legacy.grouped_gemma_rmsnorm = fake_norm_legacy

            _clear_hyperconnection_caches(hc_mod)
            with (
                patch.object(hc_mod, "_is_npu", True),
                patch.dict(sys.modules, {"sgl_kernel_npu.operators.norm": mod_legacy}),
            ):
                act_legacy = norm(x)
            torch.testing.assert_close(act_legacy, ref, atol=0.0, rtol=0.0)

            _clear_hyperconnection_caches(hc_mod)
            with (
                patch.object(hc_mod, "_is_npu", True),
                patch.dict(sys.modules, {"sgl_kernel_npu.operators.norm": None}),
            ):
                act_missing = norm(x)
            torch.testing.assert_close(act_missing, ref, atol=0.0, rtol=0.0)
        finally:
            _clear_hyperconnection_caches(hc_mod)

    def test_gated_residual_general_shapes_mix_combine_and_norm(self):
        from sglang.srt.layers import hyperconnection as hc_mod

        cfg = hc_mod.HyperConnectionConfig(
            hc_count=2,
            hidden_size=512,
            params_dtype=torch.bfloat16,
            hc_lowrank=64,
            rms_norm_eps=1e-6,
            hc_per_branch_norm=True,
        )
        with patch.object(hc_mod, "_is_npu", True):
            gr = hc_mod.GatedResidual(cfg).to(torch.bfloat16)
        next_norm = hc_mod.GroupedGemmaRMSNorm(
            hidden_size=1024, eps=1e-6, group_size=512
        ).to(torch.bfloat16)

        hyper_input = torch.randn((4, 1024), dtype=torch.bfloat16)
        block_output = torch.randn((4, 512), dtype=torch.bfloat16)

        with patch.object(hc_mod, "_is_npu", False):
            ref_mixed, ref_res = gr.mix(hyper_input)
            ref_comb = gr.combine(block_output, ref_res)
            ref_next_normed = next_norm(ref_comb)

        calls = []

        def fake_hc_mix(x, down, up, hc, hs):
            calls.append(("mix", hc, hs, down.shape[0]))
            return ref_mixed

        def fake_hc_combine(
            block, residual, normed, weight, hc, hs, *, norm_weight=None, norm_eps=1e-6
        ):
            calls.append(("combine", hc, hs, norm_weight is not None))
            if norm_weight is not None:
                return ref_comb, ref_next_normed
            return ref_comb

        fake_hc_mix.SUPPORTS_GENERAL_SHAPES = True
        fake_hc_combine.SUPPORTS_GENERAL_SHAPES = True

        mod_hc = types.ModuleType("sgl_kernel_npu.operators.hyper_conn")
        mod_hc.hc_mix = fake_hc_mix
        mod_hc.hc_combine = fake_hc_combine

        def fake_norm_general(inp, weight, group_size, eps):
            calls.append(("norm", group_size))
            return ref_res[1]

        fake_norm_general.SUPPORTS_GENERAL_SHAPES = True
        mod_norm = types.ModuleType("sgl_kernel_npu.operators.norm")
        mod_norm.grouped_gemma_rmsnorm = fake_norm_general

        try:
            _clear_hyperconnection_caches(hc_mod)
            with (
                patch.object(hc_mod, "_is_npu", True),
                patch.dict(
                    sys.modules,
                    {
                        "sgl_kernel_npu.operators.hyper_conn": mod_hc,
                        "sgl_kernel_npu.operators.norm": mod_norm,
                    },
                ),
            ):
                act_mixed, act_res = gr.mix(hyper_input)
                act_comb = gr.combine(block_output, act_res)
                act_comb2, act_normed = gr.combine_and_normalize(
                    block_output, act_res, next_norm
                )

            self.assertEqual(
                calls,
                [
                    ("norm", 512),
                    ("mix", 2, 512, 64),
                    ("combine", 2, 512, False),
                    ("combine", 2, 512, True),
                ],
            )
            torch.testing.assert_close(act_mixed, ref_mixed, atol=0.0, rtol=0.0)
            torch.testing.assert_close(act_comb, ref_comb, atol=0.0, rtol=0.0)
            torch.testing.assert_close(act_comb2, ref_comb, atol=0.0, rtol=0.0)
            torch.testing.assert_close(act_normed, ref_next_normed, atol=0.0, rtol=0.0)

            def fake_legacy_mix(*args, **kwargs):
                raise AssertionError("legacy hc_mix must not be called on (2, 512)")

            def fake_legacy_combine(
                block, residual, normed, weight, hc, hs, *, norm_weight=None, norm_eps=1e-6
            ):
                raise AssertionError("legacy hc_combine must not be called on (2, 512)")

            mod_hc_legacy = types.ModuleType("sgl_kernel_npu.operators.hyper_conn")
            mod_hc_legacy.hc_mix = fake_legacy_mix
            mod_hc_legacy.hc_combine = fake_legacy_combine

            _clear_hyperconnection_caches(hc_mod)
            with (
                patch.object(hc_mod, "_is_npu", True),
                patch.dict(
                    sys.modules,
                    {
                        "sgl_kernel_npu.operators.hyper_conn": mod_hc_legacy,
                        "sgl_kernel_npu.operators.norm": None,
                    },
                ),
            ):
                leg_mixed, leg_res = gr.mix(hyper_input)
                leg_comb = gr.combine(block_output, leg_res)
                leg_comb2, leg_normed = gr.combine_and_normalize(
                    block_output, leg_res, next_norm
                )

            self.assertIsNone(leg_normed)
            torch.testing.assert_close(leg_mixed, ref_mixed, atol=0.0, rtol=0.0)
            torch.testing.assert_close(leg_comb, ref_comb, atol=0.0, rtol=0.0)
            torch.testing.assert_close(leg_comb2, ref_comb, atol=0.0, rtol=0.0)
        finally:
            _clear_hyperconnection_caches(hc_mod)

    def test_qsa_logical_to_physical_1d_matches_2d_indexing(self):
        from types import SimpleNamespace

        from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa

        num_reqs, max_seq = 4, 32
        req_to_token = torch.arange(
            num_reqs * max_seq, dtype=torch.int32
        ).reshape(num_reqs, max_seq)
        metadata = SimpleNamespace(
            token_to_batch_idx=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
            sequence_lengths=torch.tensor([25, 12, 8, 32], dtype=torch.int32),
            is_cuda_graph=True,
            req_to_token=req_to_token,
            row_req_pool_indices=torch.tensor([3, 1, 0, 2], dtype=torch.int32),
        )
        logical_indices = torch.tensor(
            [
                [0, 5, 10, -1, 15, 20, -1, 31],
                [1, 2, 3, 4, 5, 6, 7, 8],
                [-1, -1, 0, 1, 2, 3, 4, 5],
                [31, 30, 29, 28, -1, 0, 1, 2],
            ],
            dtype=torch.int32,
        )

        with patch.object(qsa, "_is_npu", False):
            ref = qsa.QwenSparseAttnBackend._logical_to_physical(
                logical_indices, metadata
            )
        with patch.object(qsa, "_is_npu", True):
            act = qsa.QwenSparseAttnBackend._logical_to_physical(
                logical_indices, metadata
            )

        torch.testing.assert_close(act, ref, atol=0, rtol=0)

    def test_fp8_embedding_uint8_gather_matches_float8_gather(self):
        weight_fp8 = torch.randn((64, 32), dtype=torch.float32).to(torch.float8_e4m3fn)
        idx = torch.tensor([0, 7, 15, 63, 3], dtype=torch.long)

        ref = torch.nn.functional.embedding(idx, weight_fp8)
        act = torch.nn.functional.embedding(idx, weight_fp8.view(torch.uint8)).view(
            weight_fp8.dtype
        )

        self.assertEqual(act.dtype, ref.dtype)
        torch.testing.assert_close(act.view(torch.uint8), ref.view(torch.uint8))


if __name__ == "__main__":
    unittest.main()
