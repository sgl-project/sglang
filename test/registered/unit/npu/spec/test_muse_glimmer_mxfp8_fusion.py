"""Regression tests for Ascend 950 online MXFP8 LM-head, QKV+gate fusion,
and DFlash draft derived-weight caching & refresh."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=25, suite="extra-a-test-npu")

_IS_NPU = is_npu()


def _is_arch35() -> bool:
    if not _IS_NPU:
        return False
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    return bool(is_npu_arch35())


class TestMuseGlimmerMXFP8FusionContracts(unittest.TestCase):
    def test_base_dflash_post_load_and_subclass_heads(self):
        """Base DFlashDraftModel (no lm_head attr) must not crash on
        post_load_weights / refresh_npu_derived_weights, and subclasses with
        lm_head or own_lm_head refresh both safely."""
        from sglang.srt.models.dflash import DFlashDraftModel

        base_draft = DFlashDraftModel.__new__(DFlashDraftModel)
        base_draft.layers = []
        base_draft.own_lm_head = None
        base_draft.corrector = None
        base_draft._npu_stacked_kv_mxfp8_cache = None
        self.assertFalse(hasattr(base_draft, "lm_head"))
        base_draft.post_load_weights()

        refreshed_weights = []
        w_own = torch.nn.Parameter(torch.zeros((4, 4)), requires_grad=False)
        w_lm = torch.nn.Parameter(torch.zeros((4, 4)), requires_grad=False)
        base_draft.own_lm_head = SimpleNamespace(weight=w_own)
        base_draft.lm_head = SimpleNamespace(weight=w_lm)
        with mock.patch(
            "sglang.srt.hardware_backend.npu.quantization.linear_method_npu."
            "refresh_npu_mxfp8_weight_cache",
            side_effect=lambda w: refreshed_weights.append(w),
        ):
            base_draft.refresh_npu_derived_weights()
        self.assertEqual(len(refreshed_weights), 2)
        self.assertIs(refreshed_weights[0], w_lm)
        self.assertIs(refreshed_weights[1], w_own)

    def test_mxfp8_qkv_ignored_layers_and_fused_exclusion(self):
        from sglang.srt.layers.quantization.utils import is_layer_skipped
        from sglang.srt.models.muse_glimmer import _can_fuse_npu_mxfp8_qkv

        prefix = "model.layers.0.self_attn"
        with mock.patch("sglang.srt.models.muse_glimmer._is_npu", True):
            qcfg_hom = SimpleNamespace(
                use_mxfp8=True, ignored_layers=[], packed_modules_mapping={}
            )
            self.assertTrue(_can_fuse_npu_mxfp8_qkv(qcfg_hom, prefix))

            qcfg_het = SimpleNamespace(
                use_mxfp8=True,
                ignored_layers=[f"{prefix}.k_proj", f"{prefix}.v_proj"],
                packed_modules_mapping={},
            )
            self.assertFalse(_can_fuse_npu_mxfp8_qkv(qcfg_het, prefix))

            qcfg_fused_excl = SimpleNamespace(
                use_mxfp8=True,
                ignored_layers=[f"{prefix}.qkv_proj"],
                packed_modules_mapping={},
            )
            self.assertTrue(_can_fuse_npu_mxfp8_qkv(qcfg_fused_excl, prefix))
            self.assertTrue(
                is_layer_skipped(
                    f"{prefix}.qkv_proj", qcfg_fused_excl.ignored_layers
                )
            )

            qcfg_all_excl = SimpleNamespace(
                use_mxfp8=True,
                ignored_layers=[
                    f"{prefix}.q_proj",
                    f"{prefix}.k_proj",
                    f"{prefix}.v_proj",
                ],
                packed_modules_mapping={},
            )
            self.assertTrue(_can_fuse_npu_mxfp8_qkv(qcfg_all_excl, prefix))

    def test_mxfp8_lm_head_env_defaults(self):
        from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
            npu_arch35_mxfp8_lm_head_enabled,
        )

        self.assertEqual(envs.SGLANG_NPU_ARCH35_MXFP8_LM_HEAD.default, "off")
        with envs.SGLANG_NPU_ARCH35_MXFP8_LM_HEAD.override(
            envs.SGLANG_NPU_ARCH35_MXFP8_LM_HEAD.default
        ):
            self.assertFalse(npu_arch35_mxfp8_lm_head_enabled(is_draft=True))
            self.assertFalse(npu_arch35_mxfp8_lm_head_enabled(is_draft=False))
        with envs.SGLANG_NPU_ARCH35_MXFP8_LM_HEAD.override("draft"):
            self.assertTrue(npu_arch35_mxfp8_lm_head_enabled(is_draft=True))
            self.assertFalse(npu_arch35_mxfp8_lm_head_enabled(is_draft=False))
        with envs.SGLANG_NPU_ARCH35_MXFP8_LM_HEAD.override("all"):
            self.assertTrue(npu_arch35_mxfp8_lm_head_enabled(is_draft=True))
            self.assertTrue(npu_arch35_mxfp8_lm_head_enabled(is_draft=False))

    @unittest.skipUnless(_is_arch35(), "Requires Ascend 950 (arch35)")
    def test_inference_mode_create_no_grad_refresh_and_graph_replay(self):
        from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
            _NPU_ARCH35_MXFP8_WEIGHT_CACHE,
            NPUMXFP8LinearMethod,
            npu_arch35_online_mxfp8_matmul,
            refresh_npu_mxfp8_weight_cache,
        )
        from sglang.srt.models.dflash import DFlashAttention, DFlashDraftModel

        w = torch.nn.Parameter(
            torch.ones((128, 128), dtype=torch.bfloat16, device="npu"),
            requires_grad=False,
        )
        x = torch.ones((2, 128), dtype=torch.bfloat16, device="npu")
        with torch.inference_mode():
            y1 = npu_arch35_online_mxfp8_matmul(x, weight=w)
        entry_before = _NPU_ARCH35_MXFP8_WEIGHT_CACHE[w.data_ptr()]
        self.assertFalse(entry_before[1].is_inference())
        self.assertFalse(entry_before[2].is_inference())
        q_ptr_before = entry_before[1].data_ptr()
        s_ptr_before = entry_before[2].data_ptr()

        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            y_graph = npu_arch35_online_mxfp8_matmul(x, weight=w)
        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(
            y_graph.cpu().float(), torch.full((2, 128), 128.0), rtol=0.05, atol=1.0
        )

        with torch.no_grad():
            w.data.copy_(torch.full_like(w.data, 2.0))
            refresh_npu_mxfp8_weight_cache(w)

        entry_after = _NPU_ARCH35_MXFP8_WEIGHT_CACHE[w.data_ptr()]
        self.assertEqual(entry_after[1].data_ptr(), q_ptr_before)
        self.assertEqual(entry_after[2].data_ptr(), s_ptr_before)

        graph.replay()
        torch.npu.synchronize()
        torch.testing.assert_close(
            y_graph.cpu().float(), torch.full((2, 128), 256.0), rtol=0.05, atol=1.0
        )
        torch.testing.assert_close(
            y1.cpu().float(), torch.full((2, 128), 128.0), rtol=0.05, atol=1.0
        )

        # Inference-mode source parameter must not raise on _version access.
        with torch.inference_mode():
            w_inf = torch.ones((128, 128), dtype=torch.bfloat16, device="npu")
            self.assertTrue(w_inf.is_inference())
            y_inf = npu_arch35_online_mxfp8_matmul(x, weight=w_inf)
        self.assertIn(w_inf.data_ptr(), _NPU_ARCH35_MXFP8_WEIGHT_CACHE)
        self.assertFalse(
            _NPU_ARCH35_MXFP8_WEIGHT_CACHE[w_inf.data_ptr()][1].is_inference()
        )
        torch.testing.assert_close(
            y_inf.cpu().float(), torch.full((2, 128), 128.0), rtol=0.05, atol=1.0
        )
        with torch.no_grad():
            refresh_npu_mxfp8_weight_cache(w_inf)

        # Stacked draft KV MXFP8 cache created under inference_mode, refreshed in no_grad.
        hidden, q_size, kv_size = 128, 128, 128
        attn = DFlashAttention.__new__(DFlashAttention)
        torch.nn.Module.__init__(attn)
        attn.q_size = q_size
        attn.kv_size = kv_size
        attn.head_dim = 128
        attn.v_scale = None
        attn.use_gemma_norm = False
        attn.k_norm = SimpleNamespace(bias=None)
        attn.rotary_emb = SimpleNamespace(
            cos_sin_cache=torch.ones((16, 128), dtype=torch.bfloat16, device="npu"),
            rotary_dim=128,
            is_neox_style=True,
        )
        attn.qkv_proj = SimpleNamespace(
            quant_method=NPUMXFP8LinearMethod(quant_config=None),
            bias=None,
            weight=torch.nn.Parameter(
                torch.full((hidden, q_size + 2 * kv_size), 1.0, dtype=torch.bfloat16)
                .to(torch.float8_e4m3fn)
                .to("npu"),
                requires_grad=False,
            ),
            weight_scale_inv=torch.nn.Parameter(
                torch.full(
                    (hidden // 64, q_size + 2 * kv_size, 2),
                    127,
                    dtype=torch.uint8,
                    device="npu",
                ),
                requires_grad=False,
            ),
        )
        draft = DFlashDraftModel.__new__(DFlashDraftModel)
        draft.layers = [SimpleNamespace(self_attn=attn)]
        draft.own_lm_head = None
        draft.corrector = None
        draft._npu_stacked_kv_mxfp8_cache = None

        with (
            mock.patch(
                "sglang.srt.models.dflash._tl_draft_kv_knorm_rope_store",
                object(),
            ),
            torch.inference_mode(),
        ):
            stacked = draft._get_npu_stacked_kv_mxfp8()
        self.assertIsInstance(stacked, tuple)
        w_cat, ws_cat, kv0 = stacked
        self.assertEqual(kv0, kv_size)
        self.assertFalse(w_cat.is_inference())
        w_cat_ptr = w_cat.data_ptr()

        with (
            mock.patch(
                "sglang.srt.models.dflash._tl_draft_kv_knorm_rope_store",
                object(),
            ),
            torch.no_grad(),
        ):
            attn.qkv_proj.weight.data.copy_(
                torch.full((hidden, q_size + 2 * kv_size), 2.0, dtype=torch.bfloat16)
                .to(torch.float8_e4m3fn)
                .to("npu")
            )
            draft.refresh_npu_derived_weights()
        self.assertEqual(draft._npu_stacked_kv_mxfp8_cache[0].data_ptr(), w_cat_ptr)
        self.assertTrue(
            torch.all(draft._npu_stacked_kv_mxfp8_cache[0].float() == 2.0).item()
        )

    @unittest.skipUnless(_is_arch35(), "Requires Ascend 950 (arch35)")
    def test_muse_qkv_gate_fusion_preserves_canonical_params_and_refreshes(self):
        from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
            NPUMXFP8LinearMethod,
        )
        from sglang.srt.models.muse_glimmer import MuseGlimmerAttention

        hidden, q_size, kv_size = 128, 128, 64
        qkv_out = q_size + 2 * kv_size

        class _MockMXFP8Linear(torch.nn.Module):
            def __init__(self, in_f, out_f, fill_val):
                super().__init__()
                self.quant_method = NPUMXFP8LinearMethod(quant_config=None)
                self.bias = None
                self.gather_output = False
                self.weight = torch.nn.Parameter(
                    torch.full((in_f, out_f), fill_val, dtype=torch.bfloat16)
                    .to(torch.float8_e4m3fn)
                    .to("npu"),
                    requires_grad=False,
                )
                self.weight_scale_inv = torch.nn.Parameter(
                    torch.full(
                        (in_f // 64, out_f, 2), 127, dtype=torch.uint8, device="npu"
                    ),
                    requires_grad=False,
                )

        attn = MuseGlimmerAttention.__new__(MuseGlimmerAttention)
        torch.nn.Module.__init__(attn)
        attn.q_size = q_size
        attn.kv_size = kv_size
        attn.use_output_gate = True
        attn.unfused_qkv = False
        attn._can_tilelang_qkv_rope = True
        attn._fuse_o_proj_mxfp8 = True
        attn._qkv_gate_fused = False
        attn._qkv_gate_fuse_checked = False
        attn._fused_qkv_gate_weight = None
        attn._fused_qkv_gate_scale = None
        attn.qkv_proj = _MockMXFP8Linear(hidden, qkv_out, 1.0)
        attn.output_gate_proj = _MockMXFP8Linear(hidden, q_size, 2.0)

        orig_qkv_shape = attn.qkv_proj.weight.shape
        orig_gate_shape = attn.output_gate_proj.weight.shape

        with torch.inference_mode():
            attn.refresh_fused_qkv_gate()
        self.assertTrue(attn._qkv_gate_fused)
        self.assertFalse(attn._fused_qkv_gate_weight.is_inference())
        self.assertEqual(attn.qkv_proj.weight.shape, orig_qkv_shape)
        self.assertEqual(attn.output_gate_proj.weight.shape, orig_gate_shape)
        self.assertEqual(attn._fused_qkv_gate_weight.shape, (hidden, qkv_out + q_size))

        w_ptr = attn._fused_qkv_gate_weight.data_ptr()
        s_ptr = attn._fused_qkv_gate_scale.data_ptr()
        with torch.no_grad():
            attn.output_gate_proj.weight.data.copy_(
                torch.full((hidden, q_size), 3.0, dtype=torch.bfloat16)
                .to(torch.float8_e4m3fn)
                .to("npu")
            )
            attn.refresh_fused_qkv_gate()
        self.assertEqual(attn._fused_qkv_gate_weight.data_ptr(), w_ptr)
        self.assertEqual(attn._fused_qkv_gate_scale.data_ptr(), s_ptr)
        self.assertTrue(
            torch.all(attn._fused_qkv_gate_weight[:, qkv_out:].float() == 3.0).item()
        )

    def test_w4a8_prequantized_tuple_and_fusion_guards(self):
        """W4A8 linears accept pre-quantized MXFP8 activation tuples and fuse
        prologues/QKV while excluding ND QKV+gate weight concat."""
        from sglang.srt.hardware_backend.npu.quantization import (
            linear_method_npu as lm_npu,
        )
        from sglang.srt.models.muse_glimmer import (
            _can_fuse_npu_mxfp8_qkv,
            _is_npu_mxfp8_linear,
            _is_npu_w8a8_mxfp8_linear,
        )

        w8_lin = SimpleNamespace(quant_method=lm_npu.NPUMXFP8LinearMethod(None))
        w4_lin = SimpleNamespace(quant_method=lm_npu.NPUMXFP4W4A8LinearMethod(None))
        w4_off = SimpleNamespace(
            quant_method=lm_npu.NPUMXFP4W4A8OfflineLinearMethod(None)
        )

        with mock.patch("sglang.srt.models.muse_glimmer._is_npu", True):
            self.assertTrue(_is_npu_mxfp8_linear(w8_lin))
            self.assertTrue(_is_npu_mxfp8_linear(w4_lin))
            self.assertTrue(_is_npu_mxfp8_linear(w4_off))
            self.assertTrue(_is_npu_w8a8_mxfp8_linear(w8_lin))
            self.assertFalse(_is_npu_w8a8_mxfp8_linear(w4_lin))
            self.assertFalse(_is_npu_w8a8_mxfp8_linear(w4_off))

            class Mxfp4W4A8Config:
                ignored_layers = []

            self.assertTrue(
                _can_fuse_npu_mxfp8_qkv(Mxfp4W4A8Config(), "model.layers.0.self_attn")
            )

            class Mxfp4W4A8ConfigHet:
                ignored_layers = ["model.layers.0.self_attn.k_proj"]

            Mxfp4W4A8ConfigHet.__name__ = "Mxfp4W4A8Config"
            self.assertFalse(
                _can_fuse_npu_mxfp8_qkv(
                    Mxfp4W4A8ConfigHet(), "model.layers.0.self_attn"
                )
            )

        captured_mm = {}

        def _fake_qmm(qx, w, ws, **kwargs):
            captured_mm["qx_shape"] = tuple(qx.shape)
            captured_mm["ps_shape"] = tuple(kwargs["pertoken_scale"].shape)
            return torch.zeros((qx.shape[0], 32), dtype=torch.bfloat16)

        qx = torch.zeros((2, 3, 128), dtype=torch.float8_e4m3fn)
        scale_2d = torch.full((6, 4), 127, dtype=torch.uint8)
        with (
            mock.patch.object(
                lm_npu, "_get_float8_e8m0fnu_dtype", return_value=torch.uint8
            ),
            mock.patch.object(
                lm_npu, "_get_float4_e2m1fn_x2_dtype", return_value=296
            ),
            mock.patch.object(
                lm_npu.npu_quant_ops,
                "dynamic_mx_quant",
                side_effect=AssertionError("must not re-quantize tuple input"),
            ),
            mock.patch.object(
                lm_npu.npu_matmul_ops, "quant_matmul", side_effect=_fake_qmm
            ),
        ):
            out = lm_npu.npu_w4a8_mxfp4_linear(
                (qx, scale_2d),
                torch.zeros((64, 32), dtype=torch.uint8),
                torch.zeros((2, 32, 2), dtype=torch.uint8),
            )
        self.assertEqual(tuple(out.shape), (2, 3, 32))
        self.assertEqual(captured_mm["qx_shape"], (6, 128))
        self.assertEqual(captured_mm["ps_shape"], (6, 2, 2))


if __name__ == "__main__":
    unittest.main()
