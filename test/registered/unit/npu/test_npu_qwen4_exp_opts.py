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
    hc_mod._npu_hc_fused_down_supported.cache_clear()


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
        from sglang.srt.layers import hyperconnection as hc_mod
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

        try:
            # Unpatched device guard must keep CPU tensors off sgl_kernel_npu.
            _clear_hyperconnection_caches(hc_mod)
            with (
                patch.object(qwen4_exp, "_is_npu", True),
                patch.dict(sys.modules, {"sgl_kernel_npu.operators.norm": mod_general}),
            ):
                act_cpu = norm(x)
            self.assertEqual(calls, [])
            torch.testing.assert_close(act_cpu, ref, atol=0.0, rtol=0.0)

            _clear_hyperconnection_caches(hc_mod)
            with (
                patch.object(qwen4_exp, "_is_npu", True),
                patch.object(qwen4_exp, "_is_npu_tensors", return_value=True),
                patch.dict(sys.modules, {"sgl_kernel_npu.operators.norm": mod_general}),
            ):
                act = norm(x)

            self.assertEqual(calls, [((3, 4096), (4096,), 1024, 1e-6)])
            torch.testing.assert_close(act, ref, atol=0.0, rtol=0.0)

            legacy_calls = []

            def fake_norm_legacy(inp, weight, group_size, eps):
                legacy_calls.append(group_size)
                raise AssertionError(
                    "legacy operator must not be called on non-2560 shape"
                )

            mod_legacy = types.ModuleType("sgl_kernel_npu.operators.norm")
            mod_legacy.grouped_gemma_rmsnorm = fake_norm_legacy

            _clear_hyperconnection_caches(hc_mod)
            with (
                patch.object(qwen4_exp, "_is_npu", True),
                patch.object(qwen4_exp, "_is_npu_tensors", return_value=True),
                patch.dict(sys.modules, {"sgl_kernel_npu.operators.norm": mod_legacy}),
            ):
                act_legacy = norm(x)

            self.assertEqual(legacy_calls, [])
            torch.testing.assert_close(act_legacy, ref, atol=0.0, rtol=0.0)
        finally:
            _clear_hyperconnection_caches(hc_mod)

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
            # Unpatched device guard must keep CPU tensors off sgl_kernel_npu.
            _clear_hyperconnection_caches(hc_mod)
            with (
                patch.object(hc_mod, "_is_npu", True),
                patch.dict(sys.modules, {"sgl_kernel_npu.operators.norm": mod_general}),
            ):
                act_cpu = norm(x)
            self.assertEqual(calls, [])
            torch.testing.assert_close(act_cpu, ref, atol=0.0, rtol=0.0)

            _clear_hyperconnection_caches(hc_mod)
            with (
                patch.object(hc_mod, "_is_npu", True),
                patch.object(hc_mod, "_is_npu_tensors", return_value=True),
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
                patch.object(hc_mod, "_is_npu_tensors", return_value=True),
                patch.dict(sys.modules, {"sgl_kernel_npu.operators.norm": mod_legacy}),
            ):
                act_legacy = norm(x)
            torch.testing.assert_close(act_legacy, ref, atol=0.0, rtol=0.0)

            _clear_hyperconnection_caches(hc_mod)
            with (
                patch.object(hc_mod, "_is_npu", True),
                patch.object(hc_mod, "_is_npu_tensors", return_value=True),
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
                patch.object(hc_mod, "_is_npu_tensors", return_value=True),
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
                # Empty batch and mismatched next_norm shape must fall back cleanly.
                empty_hyper = torch.empty((0, 1024), dtype=torch.bfloat16)
                empty_block = torch.empty((0, 512), dtype=torch.bfloat16)
                empty_out, empty_normed = gr.combine_and_normalize(
                    empty_block, (empty_hyper, empty_hyper, None), next_norm
                )
                self.assertEqual(tuple(empty_out.shape), (0, 1024))
                self.assertIsNone(empty_normed)

                bad_next_norm = hc_mod.GroupedGemmaRMSNorm(
                    hidden_size=1536, eps=1e-6, group_size=512
                ).to(torch.bfloat16)
                mismatch_out, mismatch_normed = gr.combine_and_normalize(
                    block_output, act_res, bad_next_norm
                )
                self.assertIsNone(mismatch_normed)
                torch.testing.assert_close(mismatch_out, ref_comb, atol=0.0, rtol=0.0)

            self.assertEqual(
                calls,
                [
                    ("norm", 512),
                    ("mix", 2, 512, 64),
                    ("combine", 2, 512, False),
                    ("combine", 2, 512, True),
                    ("combine", 2, 512, False),
                ],
            )
            torch.testing.assert_close(act_mixed, ref_mixed, atol=0.0, rtol=0.0)
            torch.testing.assert_close(act_comb, ref_comb, atol=0.0, rtol=0.0)
            torch.testing.assert_close(act_comb2, ref_comb, atol=0.0, rtol=0.0)
            torch.testing.assert_close(act_normed, ref_next_normed, atol=0.0, rtol=0.0)

            def fake_legacy_mix(*args, **kwargs):
                raise AssertionError("legacy hc_mix must not be called on (2, 512)")

            def fake_legacy_combine(
                block,
                residual,
                normed,
                weight,
                hc,
                hs,
                *,
                norm_weight=None,
                norm_eps=1e-6,
            ):
                raise AssertionError("legacy hc_combine must not be called on (2, 512)")

            mod_hc_legacy = types.ModuleType("sgl_kernel_npu.operators.hyper_conn")
            mod_hc_legacy.hc_mix = fake_legacy_mix
            mod_hc_legacy.hc_combine = fake_legacy_combine

            _clear_hyperconnection_caches(hc_mod)
            with (
                patch.object(hc_mod, "_is_npu", True),
                patch.object(hc_mod, "_is_npu_tensors", return_value=True),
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
        req_to_token = torch.arange(num_reqs * max_seq, dtype=torch.int32).reshape(
            num_reqs, max_seq
        )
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

        # Also exercise the is_cuda_graph=False token_slot_table branch (including non-contiguous).
        token_slot_table = (
            torch.arange(num_reqs * max_seq, dtype=torch.int32)
            .reshape(max_seq, num_reqs)
            .t()
        )
        metadata_eager = SimpleNamespace(
            token_to_batch_idx=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
            sequence_lengths=torch.tensor([25, 12, 8, 32], dtype=torch.int32),
            is_cuda_graph=False,
            token_slot_table=token_slot_table,
        )
        with patch.object(qsa, "_is_npu", False):
            ref_eager = qsa.QwenSparseAttnBackend._logical_to_physical(
                logical_indices, metadata_eager
            )
        with patch.object(qsa, "_is_npu", True):
            act_eager = qsa.QwenSparseAttnBackend._logical_to_physical(
                logical_indices, metadata_eager
            )
        torch.testing.assert_close(act_eager, ref_eager, atol=0, rtol=0)

    def test_qsa_token_to_kv_pool_npu_index_copy_matches_default(self):
        from sglang.srt.mem_cache import qsa_kv_pool

        def _make_pool():
            pool = object.__new__(qsa_kv_pool.QSATokenToKVPool)
            key_buf = torch.zeros((16, 2, 8), dtype=torch.bfloat16)
            comp_buf = torch.zeros((16, 2, 8), dtype=torch.bfloat16)
            pool.get_qsa_key_state_buffer = lambda _lid: key_buf
            pool.get_qsa_compressed_k_buffer = lambda _lid: comp_buf
            pool.qsa_rope_position_buffer = torch.zeros((16, 3), dtype=torch.int64)
            return pool, key_buf, comp_buf

        loc = torch.tensor([1, 4, 9], dtype=torch.int32)
        token_k = torch.randn((3, 2, 8), dtype=torch.float32)
        comp_k = torch.randn((3, 2, 8), dtype=torch.float32)
        positions_1d = torch.tensor([10, 20, 30], dtype=torch.int64)
        positions_3d = torch.tensor(
            [[1, 2, 3], [4, 5, 6], [7, 8, 9]], dtype=torch.int64
        )

        ref_pool, ref_key, ref_comp = _make_pool()
        act_pool, act_key, act_comp = _make_pool()

        with patch.object(qsa_kv_pool, "_is_npu", False):
            ref_pool.set_qsa_key_state_buffer(0, loc, token_k)
            ref_pool.set_qsa_compressed_k_buffer(0, loc, comp_k)
            ref_pool.set_qsa_rope_position_buffer(loc, positions_1d)
            ref_pos_1d = ref_pool.qsa_rope_position_buffer.clone()
            ref_pool.set_qsa_rope_position_buffer(loc, positions_3d)

        with patch.object(qsa_kv_pool, "_is_npu", True):
            act_pool.set_qsa_key_state_buffer(0, loc, token_k)
            act_pool.set_qsa_compressed_k_buffer(0, loc, comp_k)
            act_pool.set_qsa_rope_position_buffer(loc, positions_1d)
            act_pos_1d = act_pool.qsa_rope_position_buffer.clone()
            act_pool.set_qsa_rope_position_buffer(loc, positions_3d)

        torch.testing.assert_close(act_key, ref_key, atol=0.0, rtol=0.0)
        torch.testing.assert_close(act_comp, ref_comp, atol=0.0, rtol=0.0)
        torch.testing.assert_close(act_pos_1d, ref_pos_1d, atol=0, rtol=0)
        torch.testing.assert_close(
            act_pool.qsa_rope_position_buffer,
            ref_pool.qsa_rope_position_buffer,
            atol=0,
            rtol=0,
        )

    def test_fp8_embedding_uint8_gather_matches_float8_gather(self):
        from types import SimpleNamespace

        from sglang.srt.layers.quantization import unquant

        idx = torch.tensor([0, 7, 15, 63, 3], dtype=torch.long)
        method = unquant.UnquantizedEmbeddingMethod()

        for fp8_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            weight_fp8 = torch.randn((64, 32), dtype=torch.float32).to(fp8_dtype)
            layer = SimpleNamespace(weight=weight_fp8)

            with patch.object(unquant, "_is_npu", False):
                ref = method.embedding(layer, idx)
            with patch.object(unquant, "_is_npu", True):
                act = method.embedding(layer, idx)

            self.assertEqual(act.dtype, fp8_dtype)
            torch.testing.assert_close(act.view(torch.uint8), ref.view(torch.uint8))

    def test_gated_residual_npu_fused_down_and_precomputed_gates(self):
        from sglang.srt.layers import hyperconnection as hc_mod

        cfg = hc_mod.HyperConnectionConfig(
            hc_count=4,
            hidden_size=64,
            params_dtype=torch.bfloat16,
            hc_lowrank=16,
            rms_norm_eps=1e-6,
            hc_per_branch_norm=True,
        )
        with patch.object(hc_mod, "_is_npu", True):
            gr = hc_mod.GatedResidual(cfg).to(torch.bfloat16)
        next_norm = hc_mod.GroupedGemmaRMSNorm(
            hidden_size=256, eps=1e-6, group_size=64
        ).to(torch.bfloat16)

        # M=8 triggers fused down+bw weight path; M=4 uses unfused hc_mix.
        hyper_8 = torch.randn((8, 256), dtype=torch.bfloat16)
        block_8 = torch.randn((8, 64), dtype=torch.bfloat16)
        hyper_4 = torch.randn((4, 256), dtype=torch.bfloat16)
        fake_gates = torch.randn((8, 4), dtype=torch.float32)

        calls = []

        def fake_hc_mix(x, down, up, hc, hs, *, return_extra_rows=0):
            calls.append(("mix", x.shape[0], down.shape[0], return_extra_rows))
            out = torch.zeros((x.shape[0], hs), dtype=x.dtype)
            if return_extra_rows > 0:
                return out, fake_gates
            return out

        def fake_hc_combine(
            block,
            residual,
            normed,
            weight,
            hc,
            hs,
            *,
            norm_weight=None,
            norm_eps=1e-6,
            precomputed_gates=None,
        ):
            calls.append(
                ("combine", norm_weight is not None, precomputed_gates is not None)
            )
            if norm_weight is not None:
                return residual.clone(), residual.clone()
            return residual.clone()

        fake_hc_mix.SUPPORTS_GENERAL_SHAPES = True
        fake_hc_combine.SUPPORTS_GENERAL_SHAPES = True
        mod_hc = types.ModuleType("sgl_kernel_npu.operators.hyper_conn")
        mod_hc.hc_mix = fake_hc_mix
        mod_hc.hc_combine = fake_hc_combine

        try:
            _clear_hyperconnection_caches(hc_mod)
            with (
                patch.object(hc_mod, "_is_npu", True),
                patch.object(hc_mod, "_is_npu_tensors", return_value=True),
                patch(
                    "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                    return_value=False,
                ),
                patch.dict(
                    sys.modules,
                    {
                        "sgl_kernel_npu.operators.hyper_conn": mod_hc,
                        "sgl_kernel_npu.operators.norm": None,
                    },
                ),
                torch.inference_mode(),
            ):
                # 16 (lowrank) + 4 (hc_count) = 20 -> padded to 32 (multiple of 16)
                fused_w = gr._get_npu_fused_down_weight()
                self.assertIsNotNone(fused_w)
                self.assertEqual(tuple(fused_w.shape), (32, 256))
                torch.testing.assert_close(
                    fused_w[:16], gr.input_mix_weight_down.weight
                )
                torch.testing.assert_close(
                    fused_w[16:20], gr.block_inject_weight.weight
                )
                self.assertEqual(fused_w[20:].abs().max().item(), 0.0)
                self.assertIs(gr._get_npu_fused_down_weight(), fused_w)

                # Online weight reload via weight_loader must refresh fused_w in-place.
                old_ptr = fused_w.data_ptr()
                new_down = torch.randn_like(gr.input_mix_weight_down.weight)
                new_bw = torch.randn_like(gr.block_inject_weight.weight)
                gr.input_mix_weight_down.weight.weight_loader(
                    gr.input_mix_weight_down.weight, new_down
                )
                gr.block_inject_weight.weight.weight_loader(
                    gr.block_inject_weight.weight, new_bw
                )
                refreshed = gr._get_npu_fused_down_weight()
                self.assertIs(refreshed, fused_w)
                self.assertEqual(refreshed.data_ptr(), old_ptr)
                torch.testing.assert_close(refreshed[:16], new_down)
                torch.testing.assert_close(refreshed[16:20], new_bw)
                self.assertEqual(refreshed[20:].abs().max().item(), 0.0)

                # Mix-only GatedResidual (use_combine=False) must skip fused-down safely.
                gr_mix_only = hc_mod.GatedResidual(cfg, use_combine=False).to(
                    torch.bfloat16
                )
                self.assertIsNone(gr_mix_only._get_npu_fused_down_weight())
                _, res_mix_only = gr_mix_only.mix(hyper_8)
                self.assertIsNone(res_mix_only[2])

                _, res_8 = gr.mix(hyper_8)
                self.assertIs(res_8[2], fake_gates)
                gr.combine(block_8, res_8)
                gr.combine_and_normalize(block_8, res_8, next_norm)

                _, res_4 = gr.mix(hyper_4)
                self.assertIsNone(res_4[2])

            self.assertEqual(
                calls,
                [
                    ("mix", 8, 16, 0),
                    ("mix", 8, 32, 4),
                    ("combine", False, True),
                    ("combine", True, True),
                    ("mix", 4, 16, 0),
                ],
            )
        finally:
            _clear_hyperconnection_caches(hc_mod)

    def test_gated_residual_npu_fused_down_inference_mode_and_direct_reload(self):
        from sglang.srt.layers import hyperconnection as hc_mod
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _model_load_weights_direct,
        )

        cfg = hc_mod.HyperConnectionConfig(
            hc_count=4,
            hidden_size=64,
            params_dtype=torch.bfloat16,
            hc_lowrank=16,
            rms_norm_eps=1e-6,
            hc_per_branch_norm=True,
        )

        def fake_hc_mix(x, down, up, hc, hs, *, return_extra_rows=0):
            return torch.zeros((x.shape[0], hs), dtype=x.dtype)

        def fake_hc_combine(
            block,
            residual,
            normed,
            weight,
            hc,
            hs,
            *,
            norm_weight=None,
            norm_eps=1e-6,
            precomputed_gates=None,
        ):
            return residual.clone()

        mod_hc = types.ModuleType("sgl_kernel_npu.operators.hyper_conn")
        mod_hc.hc_mix = fake_hc_mix
        mod_hc.hc_combine = fake_hc_combine

        try:
            _clear_hyperconnection_caches(hc_mod)
            with (
                patch.object(hc_mod, "_is_npu", True),
                patch(
                    "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                    return_value=False,
                ),
                patch.dict(
                    sys.modules,
                    {"sgl_kernel_npu.operators.hyper_conn": mod_hc},
                ),
            ):
                # Case 1: Cache populated inside inference_mode(), then updated outside
                # inference_mode() via direct update, weight_loader, and load_state_dict.
                gr = hc_mod.GatedResidual(cfg).to(torch.bfloat16)
                with torch.inference_mode():
                    fused_w = gr._get_npu_fused_down_weight()
                self.assertIsNotNone(fused_w)
                self.assertTrue(fused_w.is_inference())
                old_ptr = fused_w.data_ptr()

                # Direct weight update (load_format="direct") must refresh in-place
                # without leaving stale weights or failing on inference tensor copy_.
                direct_down = torch.randn_like(gr.input_mix_weight_down.weight)
                direct_bw = torch.randn_like(gr.block_inject_weight.weight)
                _model_load_weights_direct(
                    gr,
                    [
                        ("input_mix_weight_down.weight", direct_down),
                        ("block_inject_weight.weight", direct_bw),
                    ],
                )
                refreshed = gr._get_npu_fused_down_weight()
                self.assertIs(refreshed, fused_w)
                self.assertEqual(refreshed.data_ptr(), old_ptr)
                torch.testing.assert_close(refreshed[:16], direct_down)
                torch.testing.assert_close(refreshed[16:20], direct_bw)
                self.assertEqual(refreshed[20:].abs().max().item(), 0.0)

                # weight_loader outside inference_mode() must also refresh in-place.
                loader_down = torch.randn_like(gr.input_mix_weight_down.weight)
                loader_bw = torch.randn_like(gr.block_inject_weight.weight)
                gr.input_mix_weight_down.weight.weight_loader(
                    gr.input_mix_weight_down.weight, loader_down
                )
                gr.block_inject_weight.weight.weight_loader(
                    gr.block_inject_weight.weight, loader_bw
                )
                refreshed = gr._get_npu_fused_down_weight()
                self.assertIs(refreshed, fused_w)
                self.assertEqual(refreshed.data_ptr(), old_ptr)
                torch.testing.assert_close(refreshed[:16], loader_down)
                torch.testing.assert_close(refreshed[16:20], loader_bw)

                # load_state_dict outside inference_mode() must also refresh in-place.
                sd = gr.state_dict()
                sd_down = torch.randn_like(gr.input_mix_weight_down.weight)
                sd_bw = torch.randn_like(gr.block_inject_weight.weight)
                sd["input_mix_weight_down.weight"] = sd_down
                sd["block_inject_weight.weight"] = sd_bw
                gr.load_state_dict(sd)
                refreshed = gr._get_npu_fused_down_weight()
                self.assertIs(refreshed, fused_w)
                self.assertEqual(refreshed.data_ptr(), old_ptr)
                torch.testing.assert_close(refreshed[:16], sd_down)
                torch.testing.assert_close(refreshed[16:20], sd_bw)

                # Case 2: Inference-tensor parameters must not fail on ._version and
                # must still refresh in-place on direct weight updates.
                with torch.inference_mode():
                    gr_inf = hc_mod.GatedResidual(cfg).to(torch.bfloat16)
                self.assertTrue(gr_inf.input_mix_weight_down.weight.is_inference())
                self.assertTrue(gr_inf.block_inject_weight.weight.is_inference())
                with torch.inference_mode():
                    fused_inf = gr_inf._get_npu_fused_down_weight()
                self.assertIsNotNone(fused_inf)
                inf_ptr = fused_inf.data_ptr()
                torch.testing.assert_close(
                    fused_inf[:16], gr_inf.input_mix_weight_down.weight
                )
                torch.testing.assert_close(
                    fused_inf[16:20], gr_inf.block_inject_weight.weight
                )

                inf_down = torch.randn_like(gr_inf.input_mix_weight_down.weight)
                inf_bw = torch.randn_like(gr_inf.block_inject_weight.weight)
                _model_load_weights_direct(
                    gr_inf,
                    [
                        ("input_mix_weight_down.weight", inf_down),
                        ("block_inject_weight.weight", inf_bw),
                    ],
                )
                refreshed_inf = gr_inf._get_npu_fused_down_weight()
                self.assertIs(refreshed_inf, fused_inf)
                self.assertEqual(refreshed_inf.data_ptr(), inf_ptr)
                torch.testing.assert_close(refreshed_inf[:16], inf_down)
                torch.testing.assert_close(refreshed_inf[16:20], inf_bw)
                self.assertEqual(refreshed_inf[20:].abs().max().item(), 0.0)
        finally:
            _clear_hyperconnection_caches(hc_mod)

    def test_fused_qwen4_short_conv_state_npu_fast_path_and_slot0_immutable(self):
        if not (hasattr(torch, "npu") and torch.npu.is_available()):
            self.skipTest("Requires Ascend NPU")
        from sglang.kernels.ops.mamba.qwen4_short_conv import (
            fused_qwen4_short_conv_state,
        )

        dev = torch.device("npu")
        state_init = torch.randn((8, 16, 9), dtype=torch.bfloat16, device=dev)
        slot0_before = state_init[0].clone()
        state_indices = torch.tensor([0, 3, 5, 0], dtype=torch.int64, device=dev)
        x = torch.randn((4, 16), dtype=torch.bfloat16, device=dev)

        state = state_init.clone()
        conv_input = fused_qwen4_short_conv_state(state, state_indices, x)

        expected_old = state_init.index_select(0, state_indices)
        expected_conv = torch.cat([expected_old, x.unsqueeze(-1)], dim=-1)
        torch.testing.assert_close(conv_input, expected_conv, atol=0.0, rtol=0.0)
        # Slot 0 must remain untouched
        torch.testing.assert_close(state[0], slot0_before, atol=0.0, rtol=0.0)
        # Non-zero slots shift left by 1 and append x
        torch.testing.assert_close(
            state[3], expected_conv[1, :, 1:], atol=0.0, rtol=0.0
        )
        torch.testing.assert_close(
            state[5], expected_conv[2, :, 1:], atol=0.0, rtol=0.0
        )

    def test_qwen2_moe_npu_fused_gate_sigmoid_mul_add_dispatch_and_fallback(self):
        from types import SimpleNamespace

        from sglang.srt.models import qwen2_moe

        class _DummyBlock(qwen2_moe.Qwen2MoeSparseMoeBlock):
            def __init__(self, with_bias=False):
                torch.nn.Module.__init__(self)
                self._use_mega_moe = False
                self.moe_a2a_backend = SimpleNamespace(
                    is_deepep=lambda: False,
                    is_ascend_ops=lambda: False,
                    is_deepep_v2=lambda: False,
                    is_mori=lambda: False,
                    is_ascend_fuseep=lambda: False,
                )
                self.shared_expert = lambda h: h * 0.5
                self.shared_expert_gate = torch.nn.Linear(
                    8, 1, bias=with_bias, dtype=torch.bfloat16
                )
                self.alt_stream = None
                self.reduce_results = False

            def _forward_shared_experts(self, hidden_states, apply_gate=True):
                out = self.shared_expert(hidden_states)
                if apply_gate:
                    out = torch.sigmoid(self.shared_expert_gate(hidden_states)) * out
                return out

            def _forward_router_experts(self, hidden_states, defer_finalize=False):
                return hidden_states.clone()

        class _FakeDeviceTensor(torch.Tensor):
            @staticmethod
            def __new__(cls, data, fake_device):
                obj = torch.Tensor._make_subclass(cls, data, require_grad=False)
                obj._fake_device = fake_device
                return obj

            @property
            def device(self):
                return self._fake_device

            @classmethod
            def __torch_function__(cls, func, types, args=(), kwargs=None):
                res = super().__torch_function__(func, types, args, kwargs or {})
                if isinstance(res, _FakeDeviceTensor):
                    for a in args:
                        if isinstance(a, _FakeDeviceTensor):
                            res._fake_device = a._fake_device
                            break
                return res

        hidden = torch.randn((4, 8), dtype=torch.bfloat16)
        block = _DummyBlock(with_bias=False)
        calls = []

        def fake_npu_fused(h, gate_w, shared_out, out):
            calls.append((tuple(h.shape), tuple(gate_w.shape)))
            g = torch.sigmoid(torch.matmul(h.float(), gate_w.float())).unsqueeze(-1)
            out.add_((shared_out.float() * g).to(out.dtype))

        with (
            patch.object(qwen2_moe, "_is_npu", True),
            patch.object(qwen2_moe, "_npu_fused_gate_sigmoid_mul_add", None),
            patch.object(qwen2_moe, "use_intel_amx_backend", return_value=False),
        ):
            out_fallback = block.forward(hidden.clone())

        # CPU tensors must stay off the NPU fused gate kernel.
        with (
            patch.object(qwen2_moe, "_is_npu", True),
            patch.object(qwen2_moe, "_npu_fused_gate_sigmoid_mul_add", fake_npu_fused),
            patch.object(qwen2_moe, "use_intel_amx_backend", return_value=False),
        ):
            out_cpu = block.forward(hidden.clone())
        self.assertEqual(calls, [])
        torch.testing.assert_close(out_cpu, out_fallback, atol=0.0, rtol=0.0)

        # Device mismatch (npu:0 hidden vs cpu weight or npu:1 weight) must stay off.
        npu_dev0 = SimpleNamespace(type="npu", index=0)
        npu_dev1 = SimpleNamespace(type="npu", index=1)
        hidden_npu0 = _FakeDeviceTensor(hidden.clone(), npu_dev0)
        with (
            patch.object(qwen2_moe, "_is_npu", True),
            patch.object(qwen2_moe, "_npu_fused_gate_sigmoid_mul_add", fake_npu_fused),
            patch.object(qwen2_moe, "use_intel_amx_backend", return_value=False),
        ):
            out_mismatch_cpu = block.forward(hidden_npu0)
        self.assertEqual(calls, [])
        torch.testing.assert_close(
            out_mismatch_cpu.as_subclass(torch.Tensor), out_fallback, atol=0.0, rtol=0.0
        )

        class _FakeGate(torch.nn.Module):
            def __init__(self, weight, bias=None):
                super().__init__()
                self.weight = weight
                self.bias = bias

            def forward(self, h):
                return torch.nn.functional.linear(
                    h.as_subclass(torch.Tensor),
                    self.weight.as_subclass(torch.Tensor),
                    self.bias,
                )

        orig_gate = block.shared_expert_gate
        block.shared_expert_gate = _FakeGate(
            _FakeDeviceTensor(orig_gate.weight.detach().clone(), npu_dev1),
            bias=None,
        )
        with (
            patch.object(qwen2_moe, "_is_npu", True),
            patch.object(qwen2_moe, "_npu_fused_gate_sigmoid_mul_add", fake_npu_fused),
            patch.object(qwen2_moe, "use_intel_amx_backend", return_value=False),
        ):
            out_mismatch_npu = block.forward(
                _FakeDeviceTensor(hidden.clone(), npu_dev0)
            )
        self.assertEqual(calls, [])
        torch.testing.assert_close(
            out_mismatch_npu.as_subclass(torch.Tensor), out_fallback, atol=0.0, rtol=0.0
        )

        # Matching NPU devices dispatch to the fused NPU kernel.
        block.shared_expert_gate = _FakeGate(
            _FakeDeviceTensor(orig_gate.weight.detach().clone(), npu_dev0),
            bias=None,
        )
        with (
            patch.object(qwen2_moe, "_is_npu", True),
            patch.object(qwen2_moe, "_npu_fused_gate_sigmoid_mul_add", fake_npu_fused),
            patch.object(qwen2_moe, "use_intel_amx_backend", return_value=False),
        ):
            out_fused = block.forward(_FakeDeviceTensor(hidden.clone(), npu_dev0))
        self.assertEqual(calls, [((4, 8), (8,))])
        torch.testing.assert_close(
            out_fused.as_subclass(torch.Tensor), out_fallback, atol=2e-2, rtol=2e-2
        )

    def test_qwen4_exp_qsa_dense_fia_skip_scoring_and_reuse(self):
        from types import SimpleNamespace

        from sglang.srt.layers.attention.qsa import glue as qsa_glue
        from sglang.srt.models import qwen4_exp

        indexer_calls = []
        captured = []

        class _FakeIndexer:
            def __call__(self, hidden_states, positions, forward_batch, meta, **kw):
                indexer_calls.append(dict(kw))
                return torch.zeros((hidden_states.shape[0], 4), dtype=torch.int32)

        layer = object.__new__(qwen4_exp.Qwen4ExpAttentionDecoderLayer)
        layer.layer_id = 0
        layer.indexer = _FakeIndexer()

        hidden = torch.zeros((6, 16), dtype=torch.bfloat16)
        pos = torch.arange(6, dtype=torch.int64)
        fb = SimpleNamespace(forward_mode=SimpleNamespace())

        # Case 1: dense FIA active + not capturing -> skip_scoring=True
        sparse_dense = SimpleNamespace(
            should_reuse_mtp_sparse_indices=lambda _fb: False,
            is_npu_dense_fia_active=lambda _fb: True,
            should_capture_mtp_sparse_indices=lambda _fb: False,
        )
        sparse_dense.resolve = lambda _mode: sparse_dense
        with (
            patch.object(qwen4_exp, "get_attn_backend", return_value=sparse_dense),
            patch.object(
                qsa_glue, "get_qsa_indexer_metadata", return_value=SimpleNamespace()
            ),
            patch.object(qwen4_exp, "_shards_rows_over_cp", return_value=False),
        ):
            layer._compute_qsa_topk_indices_eager(hidden, pos, fb)
        self.assertEqual(indexer_calls, [{"skip_scoring": True}])

        # Case 2: dense FIA active + capturing MTP -> must NOT skip scoring
        indexer_calls.clear()
        sparse_cap = SimpleNamespace(
            should_reuse_mtp_sparse_indices=lambda _fb: False,
            is_npu_dense_fia_active=lambda _fb: True,
            should_capture_mtp_sparse_indices=lambda _fb: True,
            capture_mtp_sparse_indices=lambda *a, **kw: captured.append(a[2]),
        )
        sparse_cap.resolve = lambda _mode: sparse_cap
        with (
            patch.object(qwen4_exp, "get_attn_backend", return_value=sparse_cap),
            patch.object(
                qsa_glue, "get_qsa_indexer_metadata", return_value=SimpleNamespace()
            ),
            patch.object(qwen4_exp, "_shards_rows_over_cp", return_value=False),
        ):
            layer._compute_qsa_topk_indices_eager(hidden, pos, fb)
        self.assertEqual(indexer_calls, [{}])
        self.assertEqual(captured, [0])

        # Case 3: dense FIA active + reuse MTP -> returns empty (N, 0) without lookup
        sparse_reuse = SimpleNamespace(
            should_reuse_mtp_sparse_indices=lambda _fb: True,
            is_npu_dense_fia_active=lambda _fb: True,
            lookup_mtp_sparse_indices=lambda *a, **kw: (_ for _ in ()).throw(
                AssertionError("lookup must not be called in dense FIA reuse")
            ),
        )
        sparse_reuse.resolve = lambda _mode: sparse_reuse
        with patch.object(qwen4_exp, "get_attn_backend", return_value=sparse_reuse):
            res = layer._compute_qsa_topk_indices_eager(hidden, pos, fb)
        self.assertEqual(tuple(res.shape), (6, 0))
        self.assertEqual(res.dtype, torch.int32)

        # Case 4: legacy indexer without skip_scoring parameter -> must NOT pass skip_scoring
        legacy_calls = []

        class _LegacyIndexer:
            def forward_npu(self, hidden_states, positions, forward_batch, meta):
                legacy_calls.append(hidden_states.shape[0])
                return torch.zeros((hidden_states.shape[0], 4), dtype=torch.int32)

            def __call__(self, hidden_states, positions, forward_batch, meta):
                return self.forward_npu(hidden_states, positions, forward_batch, meta)

        legacy_layer = object.__new__(qwen4_exp.Qwen4ExpAttentionDecoderLayer)
        legacy_layer.layer_id = 0
        legacy_layer.indexer = _LegacyIndexer()
        with (
            patch.object(qwen4_exp, "get_attn_backend", return_value=sparse_dense),
            patch.object(
                qsa_glue, "get_qsa_indexer_metadata", return_value=SimpleNamespace()
            ),
            patch.object(qwen4_exp, "_shards_rows_over_cp", return_value=False),
        ):
            legacy_layer._compute_qsa_topk_indices_eager(hidden, pos, fb)
        self.assertEqual(legacy_calls, [6])


if __name__ == "__main__":
    unittest.main()
