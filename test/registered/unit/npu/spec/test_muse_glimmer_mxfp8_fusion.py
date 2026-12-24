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
        with (
            mock.patch("sglang.srt.models.dflash._is_npu", True),
            mock.patch(
                "sglang.srt.hardware_backend.npu.quantization.linear_method_npu."
                "refresh_npu_mxfp8_weight_cache",
                side_effect=lambda w: refreshed_weights.append(w),
            ),
        ):
            base_draft.refresh_npu_derived_weights()
        self.assertEqual(len(refreshed_weights), 2)
        self.assertIs(refreshed_weights[0], w_lm)
        self.assertIs(refreshed_weights[1], w_own)

    def test_mxfp8_qkv_ignored_layers_and_fused_exclusion(self):
        from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
            can_fuse_npu_mxfp8_qkv,
        )
        from sglang.srt.layers.quantization.modelslim.modelslim import ModelSlimConfig
        from sglang.srt.layers.quantization.utils import is_layer_skipped

        prefix = "model.layers.0.self_attn"
        with mock.patch(
            "sglang.srt.hardware_backend.npu.quantization.linear_method_npu.is_npu",
            return_value=True,
        ):
            qcfg_hom = SimpleNamespace(
                use_mxfp8=True, ignored_layers=[], packed_modules_mapping={}
            )
            self.assertTrue(can_fuse_npu_mxfp8_qkv(qcfg_hom, prefix))

            qcfg_het = SimpleNamespace(
                use_mxfp8=True,
                ignored_layers=[f"{prefix}.k_proj", f"{prefix}.v_proj"],
                packed_modules_mapping={},
            )
            self.assertFalse(can_fuse_npu_mxfp8_qkv(qcfg_het, prefix))

            qcfg_fused_excl = SimpleNamespace(
                use_mxfp8=True,
                ignored_layers=[f"{prefix}.qkv_proj"],
                packed_modules_mapping={},
            )
            self.assertTrue(can_fuse_npu_mxfp8_qkv(qcfg_fused_excl, prefix))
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
            self.assertTrue(can_fuse_npu_mxfp8_qkv(qcfg_all_excl, prefix))

            # Offline ModelSlim checkpoint metadata detection.
            ms_mxfp8 = ModelSlimConfig(
                {
                    f"{prefix}.q_proj.weight": "W8A8_MXFP8",
                    f"{prefix}.k_proj.weight": "W8A8_MXFP8",
                    f"{prefix}.v_proj.weight": "W8A8_MXFP8",
                }
            )
            self.assertTrue(can_fuse_npu_mxfp8_qkv(ms_mxfp8, prefix))

            ms_w4a8 = ModelSlimConfig(
                {
                    f"{prefix}.q_proj.weight": "W4A8_MXFP",
                    f"{prefix}.k_proj.weight": "W4A8_MXFP",
                    f"{prefix}.v_proj.weight": "W4A8_MXFP",
                }
            )
            self.assertTrue(can_fuse_npu_mxfp8_qkv(ms_w4a8, prefix))

            ms_het = ModelSlimConfig(
                {
                    f"{prefix}.q_proj.weight": "W8A8_MXFP8",
                    f"{prefix}.k_proj.weight": "FLOAT",
                    f"{prefix}.v_proj.weight": "FLOAT",
                }
            )
            self.assertFalse(can_fuse_npu_mxfp8_qkv(ms_het, prefix))

            ms_int8 = ModelSlimConfig(
                {
                    f"{prefix}.q_proj.weight": "W8A8",
                    f"{prefix}.k_proj.weight": "W8A8",
                    f"{prefix}.v_proj.weight": "W8A8",
                }
            )
            self.assertFalse(can_fuse_npu_mxfp8_qkv(ms_int8, prefix))

    def test_mxfp8_lm_head_env_defaults(self):
        from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
            npu_arch35_mxfp8_lm_head_enabled,
        )

        self.assertFalse(hasattr(envs, "SGLANG_NPU_ENABLE_MXFP8_FUSION"))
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
        """Backend helpers detect online, offline, and ModelSlim MXFP8/W4A8
        linears while excluding LoRA-wrapped, padded TP, and non-MXFP8 layers."""
        from sglang.srt.hardware_backend.npu.quantization import (
            linear_method_npu as lm_npu,
        )
        from sglang.srt.layers.quantization.modelslim.modelslim import (
            ModelSlimConfig,
            ModelSlimLinearMethod,
        )
        from sglang.srt.layers.quantization.modelslim.schemes import (
            ModelSlimMXFP4Scheme,
            ModelSlimMXFP4W4A8Scheme,
            ModelSlimMXFP8Scheme,
        )
        from sglang.srt.layers.quantization.npu_mxfp4 import Mxfp4W4A8Config

        w8_lin = SimpleNamespace(quant_method=lm_npu.NPUMXFP8LinearMethod(None))
        w4_lin = SimpleNamespace(quant_method=lm_npu.NPUMXFP4W4A8LinearMethod(None))
        w4_off = SimpleNamespace(
            quant_method=lm_npu.NPUMXFP4W4A8OfflineLinearMethod(None)
        )
        ms_cfg = ModelSlimConfig({})
        ms_w8_lin = SimpleNamespace(
            quant_method=ModelSlimLinearMethod(ms_cfg),
            scheme=ModelSlimMXFP8Scheme(),
        )
        ms_w8_padded = SimpleNamespace(
            quant_method=ModelSlimLinearMethod(ms_cfg),
            scheme=ModelSlimMXFP8Scheme(),
            mxfp8_tp_padding=(8, 8),
        )
        ms_w4a8_lin = SimpleNamespace(
            quant_method=ModelSlimLinearMethod(ms_cfg),
            scheme=ModelSlimMXFP4W4A8Scheme(),
        )
        ms_w4a4_lin = SimpleNamespace(
            quant_method=ModelSlimLinearMethod(ms_cfg),
            scheme=ModelSlimMXFP4Scheme(),
        )
        lora_wrapped = SimpleNamespace(
            quant_method=lm_npu.NPUMXFP8LinearMethod(None),
            base_layer=w8_lin,
        )

        with mock.patch.object(lm_npu, "is_npu", return_value=True):
            self.assertTrue(lm_npu.is_npu_mxfp8_act_linear(w8_lin))
            self.assertTrue(lm_npu.is_npu_mxfp8_act_linear(w4_lin))
            self.assertTrue(lm_npu.is_npu_mxfp8_act_linear(w4_off))
            self.assertTrue(lm_npu.is_npu_mxfp8_act_linear(ms_w8_lin))
            self.assertTrue(lm_npu.is_npu_mxfp8_act_linear(ms_w4a8_lin))
            self.assertFalse(lm_npu.is_npu_mxfp8_act_linear(ms_w8_padded))
            self.assertFalse(lm_npu.is_npu_mxfp8_act_linear(ms_w4a4_lin))
            self.assertFalse(lm_npu.is_npu_mxfp8_act_linear(lora_wrapped))

            self.assertTrue(lm_npu.is_npu_w8a8_mxfp8_linear(w8_lin))
            self.assertTrue(lm_npu.is_npu_w8a8_mxfp8_linear(ms_w8_lin))
            self.assertFalse(lm_npu.is_npu_w8a8_mxfp8_linear(ms_w8_padded))
            self.assertFalse(lm_npu.is_npu_w8a8_mxfp8_linear(w4_lin))
            self.assertFalse(lm_npu.is_npu_w8a8_mxfp8_linear(w4_off))
            self.assertFalse(lm_npu.is_npu_w8a8_mxfp8_linear(ms_w4a8_lin))
            self.assertFalse(lm_npu.is_npu_w8a8_mxfp8_linear(lora_wrapped))
            self.assertIsInstance(
                lm_npu.resolve_npu_linear_method(ms_w8_lin),
                lm_npu.NPUMXFP8LinearMethod,
            )

            self.assertTrue(
                lm_npu.can_fuse_npu_mxfp8_qkv(
                    Mxfp4W4A8Config(ignored_layers=[]),
                    "model.layers.0.self_attn",
                )
            )
            self.assertFalse(
                lm_npu.can_fuse_npu_mxfp8_qkv(
                    Mxfp4W4A8Config(
                        ignored_layers=["model.layers.0.self_attn.k_proj"]
                    ),
                    "model.layers.0.self_attn",
                )
            )

        captured_mm = {}

        def _fake_qmm(qx, w, ws, **kwargs):
            captured_mm["qx_shape"] = tuple(qx.shape)
            captured_mm["ps_shape"] = tuple(kwargs["pertoken_scale"].shape)
            return torch.zeros((qx.shape[0], 32), dtype=torch.bfloat16)

        qx = torch.zeros((2, 3, 128), dtype=torch.float8_e4m3fn)
        scale_2d = torch.full((6, 4), 127, dtype=torch.uint8)
        fake_quant_ops = SimpleNamespace(
            dynamic_mx_quant=mock.Mock(
                side_effect=AssertionError("must not re-quantize tuple input")
            )
        )
        fake_matmul_ops = SimpleNamespace(quant_matmul=_fake_qmm)
        with (
            mock.patch.object(
                lm_npu, "_get_float8_e8m0fnu_dtype", return_value=torch.uint8
            ),
            mock.patch.object(
                lm_npu, "_get_float4_e2m1fn_x2_dtype", return_value=296
            ),
            mock.patch.object(lm_npu, "npu_quant_ops", fake_quant_ops, create=True),
            mock.patch.object(lm_npu, "npu_matmul_ops", fake_matmul_ops, create=True),
        ):
            out = lm_npu.npu_w4a8_mxfp4_linear(
                (qx, scale_2d),
                torch.zeros((64, 32), dtype=torch.uint8),
                torch.zeros((2, 32, 2), dtype=torch.uint8),
            )
        self.assertEqual(tuple(out.shape), (2, 3, 32))
        self.assertEqual(captured_mm["qx_shape"], (6, 128))
        self.assertEqual(captured_mm["ps_shape"], (6, 2, 2))

    def test_lora_wrapped_projections_disable_prequant_tuple_fusion(self):
        """Wrapping projections with LoRA ``base_layer`` after __init__ must
        dynamically disable pre-quantized MXFP8 tuples and pass plain tensors."""
        from sglang.srt.models import dflash as dflash_mod
        from sglang.srt.models import muse_glimmer as mg_mod

        class _LoRAWrapper(torch.nn.Module):
            """Mimics LoRA wrapper accessing ``x.shape`` (fails on tuples)."""

            def __init__(self, base_layer, out_dim=None):
                super().__init__()
                self.base_layer = base_layer
                self.out_dim = out_dim
                self.seen_inputs = []

            def forward(self, x):
                # Raises AttributeError if x is a (qx, xs) tuple.
                _ = x.shape
                self.seen_inputs.append(x)
                out = (
                    torch.zeros(
                        (x.shape[0], self.out_dim), dtype=x.dtype, device=x.device
                    )
                    if self.out_dim is not None
                    else x
                )
                return out, None

        class _PlainLinear(torch.nn.Module):
            def __init__(self, out_dim=None):
                super().__init__()
                self.out_dim = out_dim
                self.seen_inputs = []

            def forward(self, x):
                self.seen_inputs.append(x)
                out = (
                    torch.zeros(
                        (x.shape[0], self.out_dim), dtype=x.dtype, device=x.device
                    )
                    if self.out_dim is not None
                    else x
                )
                return out, None

        class _IdentityNorm(torch.nn.Module):
            def forward(self, x):
                return x

        def _make_layer(unfused_qkv: bool):
            layer = mg_mod.MuseGlimmerDecoderLayer.__new__(
                mg_mod.MuseGlimmerDecoderLayer
            )
            torch.nn.Module.__init__(layer)
            layer.input_layernorm = _IdentityNorm()
            layer.post_attn_norm = _IdentityNorm()
            layer.post_attention_layernorm = _IdentityNorm()
            layer.post_ffn_norm = _IdentityNorm()
            layer._fuse_attn_norm_mxfp8 = True
            layer._fuse_mlp_norm_mxfp8 = True
            layer._fuse_tl_double_norm = False

            attn_seen = []

            class _FakeAttn(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.unfused_qkv = unfused_qkv
                    self.use_output_gate = False
                    if unfused_qkv:
                        self.q_proj = _PlainLinear()
                        self.k_proj = _PlainLinear()
                        self.v_proj = _PlainLinear()
                    else:
                        self.qkv_proj = _PlainLinear()

                def forward(self, positions, hidden_states, forward_batch):
                    attn_seen.append(hidden_states)
                    if isinstance(hidden_states, tuple):
                        return torch.zeros(
                            hidden_states[0].shape, dtype=torch.bfloat16
                        )
                    return hidden_states

            mlp_seen = []

            class _FakeMLP(torch.nn.Module):
                def __init__(self):
                    super().__init__()
                    self.gate_up_proj = _PlainLinear()
                    self.down_proj = _PlainLinear()

                def forward(self, x):
                    mlp_seen.append(x)
                    if isinstance(x, tuple):
                        return torch.zeros(x[0].shape, dtype=torch.bfloat16)
                    return self.gate_up_proj(x)[0]

            layer.self_attn = _FakeAttn()
            layer.mlp = _FakeMLP()
            return layer, attn_seen, mlp_seen

        x_bf16 = torch.ones((2, 128), dtype=torch.bfloat16)
        pos = torch.arange(2)

        def _fake_norm_quant(norm, x, residual):
            return (
                torch.zeros_like(x, dtype=torch.float8_e4m3fn),
                torch.zeros((x.shape[0], 2, 2), dtype=torch.uint8),
            ), (x if residual is None else residual + x)

        # 1. LoRA wrapping mlp.gate_up_proj disables MLP norm pre-quant tuple.
        layer, attn_seen, mlp_seen = _make_layer(unfused_qkv=False)
        layer.mlp.gate_up_proj = _LoRAWrapper(layer.mlp.gate_up_proj)
        with mock.patch.object(
            mg_mod, "_run_npu_norm_mx_quant", side_effect=_fake_norm_quant
        ):
            out = layer(pos, x_bf16, forward_batch=None)
        self.assertEqual(tuple(out.shape), (2, 128))
        self.assertIsInstance(attn_seen[0], tuple)
        self.assertIsInstance(mlp_seen[0], torch.Tensor)
        self.assertEqual(len(layer.mlp.gate_up_proj.seen_inputs), 1)

        # 2. LoRA wrapping self_attn.qkv_proj disables attn norm pre-quant tuple.
        layer, attn_seen, mlp_seen = _make_layer(unfused_qkv=False)
        layer.self_attn.qkv_proj = _LoRAWrapper(layer.self_attn.qkv_proj)
        with mock.patch.object(
            mg_mod, "_run_npu_norm_mx_quant", side_effect=_fake_norm_quant
        ):
            out = layer(pos, x_bf16, forward_batch=None)
        self.assertEqual(tuple(out.shape), (2, 128))
        self.assertIsInstance(attn_seen[0], torch.Tensor)
        self.assertIsInstance(mlp_seen[0], tuple)

        # 3. LoRA wrapping self_attn.q_proj (unfused_qkv) disables attn norm tuple.
        layer, attn_seen, _ = _make_layer(unfused_qkv=True)
        layer.self_attn.q_proj = _LoRAWrapper(layer.self_attn.q_proj)
        with mock.patch.object(
            mg_mod, "_run_npu_norm_mx_quant", side_effect=_fake_norm_quant
        ):
            out = layer(pos, x_bf16, forward_batch=None)
        self.assertEqual(tuple(out.shape), (2, 128))
        self.assertIsInstance(attn_seen[0], torch.Tensor)

        # 4. LoRA wrapping MuseGlimmerMLP.down_proj disables fused SwiGLU tuple.
        mlp = mg_mod.MuseGlimmerMLP.__new__(mg_mod.MuseGlimmerMLP)
        torch.nn.Module.__init__(mlp)
        mlp.gate_up_proj = _PlainLinear(out_dim=256)
        mlp.down_proj = _LoRAWrapper(_PlainLinear(out_dim=128), out_dim=128)
        mlp.act_fn = lambda t: t[:, :128]
        mlp._fuse_swiglu_mx_quant = True
        out = mlp(x_bf16)
        self.assertEqual(tuple(out.shape), (2, 128))
        self.assertEqual(len(mlp.down_proj.seen_inputs), 1)
        self.assertIsInstance(mlp.down_proj.seen_inputs[0], torch.Tensor)

        # 5. LoRA wrapping DFlashMLP.down_proj disables cached fused SwiGLU tuple.
        dmlp = dflash_mod.DFlashMLP.__new__(dflash_mod.DFlashMLP)
        torch.nn.Module.__init__(dmlp)
        dmlp.gate_up_on_hipblaslt = False
        dmlp.gate_up_proj = _PlainLinear(out_dim=256)
        dmlp.down_proj = _LoRAWrapper(_PlainLinear(out_dim=128), out_dim=128)
        dmlp.act_fn = lambda t: t[:, :128]
        dmlp._enable_npu_swiglu_mx_quant = True
        with mock.patch.object(dflash_mod, "_is_npu", True):
            out = dmlp(x_bf16)
        self.assertEqual(tuple(out.shape), (2, 128))
        self.assertEqual(len(dmlp.down_proj.seen_inputs), 1)
        self.assertIsInstance(dmlp.down_proj.seen_inputs[0], torch.Tensor)

    def test_muse_mlp_fp16_skips_fused_swiglu_and_preserves_fp16(self):
        """FP16 input must skip BF16-only fused SwiGLU MXFP8 and keep FP16 output."""
        from sglang.srt.models.muse_glimmer import MuseGlimmerMLP

        mlp = MuseGlimmerMLP.__new__(MuseGlimmerMLP)
        torch.nn.Module.__init__(mlp)
        down_inputs = []
        mlp.gate_up_proj = lambda t: (
            torch.ones((t.shape[0], 256), dtype=t.dtype),
            None,
        )
        mlp.act_fn = lambda t: t[:, :128]

        def _fake_down(t):
            down_inputs.append(t)
            return torch.ones((t.shape[0], 128), dtype=t.dtype), None

        mlp.down_proj = _fake_down
        mlp._fuse_swiglu_mx_quant = True

        x_fp16 = torch.ones((2, 128), dtype=torch.float16)
        out = mlp(x_fp16)
        self.assertEqual(out.dtype, torch.float16)
        self.assertEqual(len(down_inputs), 1)
        self.assertIsInstance(down_inputs[0], torch.Tensor)
        self.assertEqual(down_inputs[0].dtype, torch.float16)

    def test_dflash_attention_conv_prefix_honors_ignored_layers(self):
        """attention_conv must pass canonical ``layers.<i>.attention_conv``
        prefix so ignored_layers exclusions match the module path."""
        from sglang.srt.hardware_backend.npu.quantization import (
            linear_method_npu as lm_npu,
        )
        from sglang.srt.layers.quantization.fp8 import Fp8Config
        from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
        from sglang.srt.models import dflash as dflash_mod

        qcfg = Fp8Config(
            use_mxfp8=True,
            ignored_layers=["layers.0.attention_conv.kernel_projection"],
        )
        cfg = SimpleNamespace(
            hidden_size=128,
            intermediate_size=256,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            head_dim=64,
            vocab_size=256,
            rms_norm_eps=1e-6,
            hidden_act="silu",
            max_position_embeddings=512,
            dflash_config={
                "target_layer_ids": [0],
                "block_size": 4,
                "conv_kernel_size": 2,
                "conv_group_size": 16,
            },
        )
        fake_parallel = SimpleNamespace(
            tp_size=1,
            tp_rank=0,
            tp_group=None,
            attn_tp_size=1,
            attn_tp_rank=0,
            attn_dp_enabled=False,
            attn_cp_size=1,
        )

        class _QuantizableDFlash(dflash_mod.DFlashDraftModel):
            supports_quantization = True

        with (
            mock.patch.object(dflash_mod, "_is_npu", True),
            mock.patch.object(lm_npu, "is_npu", return_value=True),
            mock.patch("sglang.srt.layers.quantization.fp8.is_npu", return_value=True),
            mock.patch.object(dflash_mod, "get_parallel", return_value=fake_parallel),
            mock.patch.object(dflash_mod, "get_rope", return_value=torch.nn.Identity()),
            mock.patch("sglang.srt.layers.linear.get_parallel", return_value=fake_parallel),
        ):
            model = _QuantizableDFlash(config=cfg, quant_config=qcfg, prefix="")

        attn_conv_qm = model.layers[0].attention_conv.kernel_projection.quant_method
        mlp_conv_qm = model.layers[0].mlp_conv.kernel_projection.quant_method
        self.assertIsInstance(attn_conv_qm, UnquantizedLinearMethod)
        self.assertIsInstance(mlp_conv_qm, lm_npu.NPUMXFP8LinearMethod)

    def test_lm_head_projection_call_sites_wired(self):
        """LogitsProcessor._compute_lm_head and dflash_candidate_topk must both
        call npu_arch35_maybe_project_mxfp8_lm_head and fall back cleanly."""
        from sglang.srt.hardware_backend.npu.quantization import (
            linear_method_npu as lm_npu,
        )
        from sglang.srt.layers import logits_processor as lp_mod
        from sglang.srt.speculative import dflash_candidate_topk as topk_mod

        lp = lp_mod.LogitsProcessor.__new__(lp_mod.LogitsProcessor)
        lp.use_fp32_lm_head = False
        lp.use_fp32_lm_head_output = False
        lp.rl_on_policy_target = None

        w = torch.ones((16, 64), dtype=torch.bfloat16)
        h = torch.ones((2, 64), dtype=torch.bfloat16)
        lm_head = SimpleNamespace(weight=w, quant_method=None)
        fake_logits = torch.full((2, 16), 7.0, dtype=torch.bfloat16)

        calls = []

        def _fake_proj(hs, head, *, is_draft=True):
            calls.append(is_draft)
            return fake_logits.clone()

        with (
            mock.patch.object(lp_mod, "_is_npu", True),
            mock.patch.object(
                lm_npu, "npu_arch35_maybe_project_mxfp8_lm_head", side_effect=_fake_proj
            ),
        ):
            out = lp._compute_lm_head(h, lm_head, embedding_bias=None)
        self.assertEqual(calls, [False])
        torch.testing.assert_close(out, fake_logits)

        with (
            mock.patch.object(lp_mod, "_is_npu", True),
            mock.patch.object(
                lm_npu, "npu_arch35_maybe_project_mxfp8_lm_head", return_value=None
            ),
        ):
            out_fb = lp._compute_lm_head(h, lm_head, embedding_bias=None)
        torch.testing.assert_close(out_fb, torch.matmul(h, w.T))

        calls.clear()
        with (
            mock.patch.object(topk_mod, "_is_npu", True),
            mock.patch.object(
                lm_npu, "npu_arch35_maybe_project_mxfp8_lm_head", side_effect=_fake_proj
            ),
        ):
            out_cand = topk_mod._project_candidate_logits(
                h, lm_head, num_org=10, use_quant_head=False
            )
        self.assertEqual(calls, [True])
        self.assertTrue(torch.all(out_cand[:, :10] == 7.0).item())
        self.assertTrue(torch.all(out_cand[:, 10:] == float("-inf")).item())

        with (
            mock.patch.object(topk_mod, "_is_npu", True),
            mock.patch.object(
                lm_npu, "npu_arch35_maybe_project_mxfp8_lm_head", return_value=None
            ),
        ):
            out_cand_fb = topk_mod._project_candidate_logits(
                h, lm_head, num_org=10, use_quant_head=False
            )
        torch.testing.assert_close(out_cand_fb, torch.matmul(h, w[:10].T))

    def test_dflash_worker_wires_stacked_npu_kv_writer(self):
        """DFlashWorkerV2 must invoke write_target_hidden_kv_npu_fused in both
        prefix and sequential append paths and fall back when it returns False."""
        from contextlib import nullcontext

        from sglang.srt.speculative import dflash_worker_v2 as worker_mod

        worker = worker_mod.DFlashWorkerV2.__new__(worker_mod.DFlashWorkerV2)
        worker.model_runner = SimpleNamespace(device=torch.device("cpu"))
        worker.draft_parallel_layout = None
        worker.draft_model_runner = SimpleNamespace(token_to_kv_pool=object())
        worker.lilicorr = None
        worker._use_fused_kv_materialize = False
        worker._fused_kv_helper = None
        worker._draft_writes_window_kv = lambda: False

        seq_calls = []
        worker._append_target_hidden_sequential = lambda **kw: seq_calls.append(kw)

        kv_calls = []

        def _make_draft(ret_val: bool):
            return SimpleNamespace(
                layers=[],
                write_target_hidden_kv_npu_fused=lambda **kw: (
                    kv_calls.append(kw) or ret_val
                ),
            )

        hidden = torch.ones((4, 64), dtype=torch.bfloat16)
        locs = torch.arange(4, dtype=torch.int64)
        pos = torch.arange(4, dtype=torch.int64)
        loc_2d = locs.view(2, 2)
        commit_lens = torch.tensor([2, 2], dtype=torch.int32)

        with (
            mock.patch.object(worker_mod, "_is_npu", True),
            mock.patch.object(
                worker_mod, "draft_tp_context", return_value=nullcontext()
            ),
            mock.patch.object(
                worker_mod, "draft_model_scope", return_value=nullcontext()
            ),
        ):
            # Prefix path short-circuits when fused writer returns True.
            worker.draft_model = _make_draft(True)
            worker._append_target_hidden_to_draft_kv_by_loc(
                target_hidden=hidden,
                cache_loc=locs,
                positions=pos,
                cache_loc_2d=loc_2d,
                commit_lens=commit_lens,
                projected=True,
            )
            self.assertEqual(len(kv_calls), 1)
            self.assertEqual(kv_calls[0]["block_size"], 2)
            self.assertIs(kv_calls[0]["commit_lens"], commit_lens)

            # Non-prefix path short-circuits when fused writer returns True.
            worker._append_target_hidden_to_draft_kv_by_loc(
                target_hidden=hidden,
                cache_loc=locs,
                positions=pos,
                projected=True,
            )
            self.assertEqual(len(kv_calls), 2)
            self.assertEqual(len(seq_calls), 0)

            # Non-prefix path falls back to sequential when fused writer returns False.
            worker.draft_model = _make_draft(False)
            worker._append_target_hidden_to_draft_kv_by_loc(
                target_hidden=hidden,
                cache_loc=locs,
                positions=pos,
                projected=True,
            )
            self.assertEqual(len(kv_calls), 3)
            self.assertEqual(len(seq_calls), 1)

    def test_postprocess_and_direct_weight_reload_refresh_mxfp8_cache(self):
        """Generic model reloads (postprocess_weights & direct tensor load) must
        refresh cached online MXFP8 LM-head weights in-place for any model."""
        from sglang.srt.hardware_backend.npu.quantization import (
            linear_method_npu as lm_mod,
        )
        from sglang.srt.model_executor.model_runner_components import (
            weight_updater as wu_mod,
        )
        from sglang.srt.model_loader import loader as loader_mod

        class _PlainModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.lm_head = torch.nn.Linear(64, 16, bias=False, dtype=torch.bfloat16)

        model = _PlainModel()
        new_weight = torch.full((16, 64), 2.5, dtype=torch.bfloat16)

        with (
            mock.patch.object(loader_mod, "is_npu", return_value=True),
            mock.patch.object(
                lm_mod, "refresh_npu_mxfp8_weight_cache"
            ) as mock_refresh,
        ):
            loader_mod.DefaultModelLoader.postprocess_weights(
                model, torch.device("cpu")
            )
            mock_refresh.assert_called_once_with()

        with (
            mock.patch.object(wu_mod, "is_npu", return_value=True),
            mock.patch.object(
                lm_mod, "refresh_npu_mxfp8_weight_cache"
            ) as mock_refresh,
        ):
            wu_mod._model_load_weights_direct(
                model, [("lm_head.weight", new_weight)]
            )
            mock_refresh.assert_called_once_with(model.lm_head.weight)
        torch.testing.assert_close(model.lm_head.weight.data, new_weight)

    @unittest.skipUnless(_is_arch35(), "Requires Ascend 950 (arch35)")
    def test_w4a8_concat_nd_to_nz_and_lm_head_refresh(self):
        """W4A8 ND->NZ concat/slice matches separate matmuls bit-exactly and
        supports capture-stable in-place NZ base refresh (QKV+gate & lm_head)."""
        import sglang.srt.layers.quantization  # noqa: F401
        from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
            _NPU_ARCH35_MXFP8_WEIGHT_CACHE,
            _NPU_ARCH35_W4A8_WEIGHT_CACHE,
            _quantize_online_w4a8_weight_pair,
            concat_npu_w4a8_weights_nd_to_nz,
            npu_arch35_online_mxfp8_matmul,
            npu_arch35_online_w4a8_matmul,
            npu_w4a8_mxfp4_linear,
            refresh_npu_mxfp8_weight_cache,
        )

        torch.manual_seed(11)
        device = torch.device("npu")
        x = torch.randn(16, 1024, dtype=torch.bfloat16, device=device)
        w1 = torch.randn(256, 1024, dtype=torch.bfloat16, device=device) * 0.02
        w2 = torch.randn(128, 1024, dtype=torch.bfloat16, device=device) * 0.02

        w1_t, s1_t, _, _ = _quantize_online_w4a8_weight_pair(w1)
        w2_t, s2_t, _, _ = _quantize_online_w4a8_weight_pair(w2)
        y1 = npu_w4a8_mxfp4_linear(x, w1_t, s1_t)
        y2 = npu_w4a8_mxfp4_linear(x, w2_t, s2_t)

        w_cat, s_cat, w_base, s_base = concat_npu_w4a8_weights_nd_to_nz(
            ((w1_t, None), (w2_t, None)),
            ((s1_t, None), (s2_t, None)),
        )
        y_cat = npu_w4a8_mxfp4_linear(x, w_cat, s_cat)
        self.assertEqual(float((y_cat[:, :256] - y1).abs().max().item()), 0.0)
        self.assertEqual(float((y_cat[:, 256:] - y2).abs().max().item()), 0.0)

        sl = slice(64, 192)
        w_sl, s_sl, _, _ = concat_npu_w4a8_weights_nd_to_nz(
            ((w1_t, sl), (w2_t, slice(0, 64))),
            ((s1_t, sl), (s2_t, slice(0, 64))),
        )
        y_sl = npu_w4a8_mxfp4_linear(x, w_sl, s_sl)
        self.assertEqual(float((y_sl[:, :128] - y1[:, sl]).abs().max().item()), 0.0)
        self.assertEqual(float((y_sl[:, 128:] - y2[:, :64]).abs().max().item()), 0.0)

        ptr_w, ptr_s = w_cat.data_ptr(), s_cat.data_ptr()
        w1_new = torch.randn_like(w1) * 0.02
        w1_nt, s1_nt, _, _ = _quantize_online_w4a8_weight_pair(w1_new)
        _, _, w_base_new, s_base_new = concat_npu_w4a8_weights_nd_to_nz(
            ((w1_nt, None), (w2_t, None)),
            ((s1_nt, None), (s2_t, None)),
        )
        w_base.copy_(w_base_new)
        s_base.copy_(s_base_new)
        self.assertEqual(w_cat.data_ptr(), ptr_w)
        self.assertEqual(s_cat.data_ptr(), ptr_s)
        y_cat_new = npu_w4a8_mxfp4_linear(x, w_cat, s_cat)
        y1_new = npu_w4a8_mxfp4_linear(x, w1_nt, s1_nt)
        self.assertEqual(float((y_cat_new[:, :256] - y1_new).abs().max().item()), 0.0)

        w_lm = torch.randn(256, 1024, dtype=torch.bfloat16, device=device) * 0.02
        out_m8_1 = npu_arch35_online_mxfp8_matmul(x, weight=w_lm)
        out_w4_1 = npu_arch35_online_w4a8_matmul(x, weight=w_lm)
        m8_ptr = _NPU_ARCH35_MXFP8_WEIGHT_CACHE[w_lm.data_ptr()][1].data_ptr()
        w4_ptr = _NPU_ARCH35_W4A8_WEIGHT_CACHE[w_lm.data_ptr()][1].data_ptr()
        w_lm.mul_(2.0)
        refresh_npu_mxfp8_weight_cache(w_lm)
        self.assertEqual(
            _NPU_ARCH35_MXFP8_WEIGHT_CACHE[w_lm.data_ptr()][1].data_ptr(), m8_ptr
        )
        self.assertEqual(
            _NPU_ARCH35_W4A8_WEIGHT_CACHE[w_lm.data_ptr()][1].data_ptr(), w4_ptr
        )
        out_m8_2 = npu_arch35_online_mxfp8_matmul(x, weight=w_lm)
        out_w4_2 = npu_arch35_online_w4a8_matmul(x, weight=w_lm)
        self.assertLess(float((out_m8_2 - 2.0 * out_m8_1).abs().max().item()), 1e-2)
        self.assertLess(float((out_w4_2 - 2.0 * out_w4_1).abs().max().item()), 1e-2)

    def test_draft_w4a8_and_muse_w4a8_guards(self):
        """W4A8 linear methods are admitted by Muse W4A8 QKV+gate and DFlashMLP
        SwiGLU MXFP8 fusion guards."""
        from sglang.srt.hardware_backend.npu.quantization import (
            linear_method_npu as lm_npu,
        )
        from sglang.srt.layers.activation import SiluAndMul
        from sglang.srt.models.dflash import DFlashMLP
        from sglang.srt.models.muse_glimmer import _is_npu_w4a8_linear

        w4_lin = SimpleNamespace(quant_method=lm_npu.NPUMXFP4W4A8LinearMethod(None))
        w4_off = SimpleNamespace(
            quant_method=lm_npu.NPUMXFP4W4A8OfflineLinearMethod(None)
        )
        w8_lin = SimpleNamespace(quant_method=lm_npu.NPUMXFP8LinearMethod(None))
        with (
            mock.patch("sglang.srt.models.muse_glimmer._is_npu", True),
            mock.patch.object(lm_npu, "is_npu", return_value=True),
        ):
            self.assertTrue(_is_npu_w4a8_linear(w4_lin))
            self.assertTrue(_is_npu_w4a8_linear(w4_off))
            self.assertFalse(_is_npu_w4a8_linear(w8_lin))

        mlp = DFlashMLP.__new__(DFlashMLP)
        torch.nn.Module.__init__(mlp)
        mlp.act_fn = SiluAndMul()
        mlp.down_proj = w4_lin
        mlp._enable_npu_swiglu_mx_quant = None
        fake_npu = SimpleNamespace(npu_swiglu_mx_quant=object())
        with (
            mock.patch("sglang.srt.models.dflash._is_npu", True),
            mock.patch("sglang.srt.models.dflash.is_npu_arch35", return_value=True),
            mock.patch.object(lm_npu, "is_npu", return_value=True),
            mock.patch.object(torch.ops, "npu", fake_npu, create=True),
        ):
            self.assertTrue(
                mlp._can_run_npu_swiglu_mx_quant(
                    torch.zeros((4, 128), dtype=torch.bfloat16)
                )
            )


if __name__ == "__main__":
    unittest.main()
