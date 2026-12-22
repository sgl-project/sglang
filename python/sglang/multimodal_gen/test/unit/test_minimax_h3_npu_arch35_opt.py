# SPDX-License-Identifier: Apache-2.0
"""Unit tests for MiniMax-H3 Ascend 950 (arch35) sgl-kernel-npu TileLang wiring."""

from __future__ import annotations

import types
import unittest
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn

from sglang.kernels.ops.diffusion import MINIMAX_H3_NORM_MODULATE
from sglang.multimodal_gen.runtime.layers.attention.backends.ascend_fa import (
    AscendFAImpl,
)
from sglang.multimodal_gen.runtime.layers.linear import LinearBase
from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA
from sglang.multimodal_gen.runtime.layers.quantization.modelslim_mxfp8_scheme import (
    ModelSlimMXFP8Scheme,
)
from sglang.multimodal_gen.runtime.models.dits import (
    minimax_h3_npu_arch35_opt as dit_opt,
)
from sglang.multimodal_gen.runtime.models.vaes import (
    minimax_h3_vae_npu_arch35_opt as vae_opt,
)
from sglang.multimodal_gen.runtime.models.vaes.alias_free import UpSample1d
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import (
    VaeFastPathGate,
    use_vae_fast_path,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum


def _is_arch35_hw_ready() -> bool:
    return (
        dit_opt.is_minimax_h3_arch35_tilelang_enabled()
        and hasattr(torch, "npu")
        and torch.npu.is_available()
    )


class _DummyMXFP8Linear(LinearBase):
    def __init__(self, in_features: int, out_features: int, *, bias: bool = False):
        super().__init__(in_features, out_features)
        self.weight = nn.Parameter(
            torch.zeros((out_features, in_features), dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        self.weight_scale = nn.Parameter(
            torch.zeros((out_features, in_features // 64, 2), dtype=torch.uint8),
            requires_grad=False,
        )
        self.bias = (
            nn.Parameter(torch.zeros((out_features,), dtype=torch.bfloat16))
            if bias
            else None
        )

    def forward(self, x):
        if isinstance(x, tuple):
            t_pad = x[0].shape[0]
            return (
                torch.zeros(
                    (t_pad, self.weight.shape[0]),
                    device=x[0].device,
                    dtype=torch.bfloat16,
                ),
                None,
            )
        return torch.zeros((*x.shape[:-1], self.weight.shape[0]), dtype=x.dtype), None


def _make_fake_dit_block(layer_index: int, *, mxfp8: bool = True):
    class MiniMaxH3DiTBlock(nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_index = layer_index
            self.preserve_input_for_cache_dit = False
            self.norm1 = nn.Module()
            self.norm1.weight = nn.Parameter(torch.ones(5376, dtype=torch.bfloat16))
            self.norm1.eps = 1e-6
            self.norm2 = nn.Module()
            self.norm2.weight = nn.Parameter(torch.ones(5376, dtype=torch.bfloat16))
            self.norm2.eps = 1e-6
            self.adaln_proj = None

            self.attn = nn.Module()
            self.attn.num_heads = 56
            self.attn.head_dim = 128
            self.attn.hybrid = None
            self.attn.softmax_scale = 128**-0.5
            self.attn.q_norm = nn.Module()
            self.attn.q_norm.weight = nn.Parameter(
                torch.ones(128, dtype=torch.bfloat16)
            )
            self.attn.q_norm.eps = 1e-6
            self.attn.k_norm = nn.Module()
            self.attn.k_norm.weight = nn.Parameter(
                torch.ones(128, dtype=torch.bfloat16)
            )
            self.attn.k_norm.eps = 1e-6
            self.attn._attention_backend_enum = AttentionBackendEnum.FA
            impl = AscendFAImpl.__new__(AscendFAImpl)
            impl._quant_scheme = "MXFP8"
            impl.use_offline_qk_rotation = False
            impl._sd_metadata = None
            self.attn._attention_impl = impl

            self.mlp = nn.Module()
            if mxfp8:
                self.attn.qkv_proj = _DummyMXFP8Linear(5376, 21504)
                self.attn.out_proj = _DummyMXFP8Linear(7168, 5376)
                self.mlp.fc1 = _DummyMXFP8Linear(5376, 28672)
                self.mlp.fc2 = _DummyMXFP8Linear(14336, 5376)
            else:
                self.attn.qkv_proj = nn.Linear(5376, 21504, bias=False)
                self.attn.out_proj = nn.Linear(7168, 5376, bias=False)
                self.mlp.fc1 = nn.Linear(5376, 28672, bias=False)
                self.mlp.fc2 = nn.Linear(14336, 5376, bias=False)

        def forward(self, x, **kwargs):
            return x

    return MiniMaxH3DiTBlock()


# ===========================================================================
# 1. Platform / Arch35 Gating, Fallbacks, & P1 Bug Regression Tests (CPU)
# ===========================================================================
class TestMiniMaxH3Arch35Guards(unittest.TestCase):
    def test_arch35_gate_disabled_on_non_arch35_npu(self):
        with (
            patch.object(dit_opt.current_platform, "is_npu", return_value=True),
            patch.object(dit_opt, "_is_arch35_npu", return_value=False),
            patch.object(vae_opt.current_platform, "is_npu", return_value=True),
            patch.object(vae_opt, "_is_arch35_npu", return_value=False),
        ):
            self.assertFalse(dit_opt.is_minimax_h3_arch35_tilelang_enabled())
            self.assertFalse(vae_opt.is_minimax_h3_vae_arch35_tilelang_enabled())
            dummy = nn.Module()
            self.assertIsNone(dit_opt.maybe_optimize_minimax_h3_dit_npu_arch35(dummy))
            self.assertIs(
                vae_opt.maybe_optimize_minimax_h3_vae_npu_arch35(dummy), dummy
            )

    def test_arch35_gate_disabled_when_sgl_kernel_npu_module_missing(self):
        with (
            patch.object(dit_opt, "_is_arch35_npu", return_value=True),
            patch.object(vae_opt, "_is_arch35_npu", return_value=True),
            patch.object(dit_opt, "_load_minimax_h3_ops", return_value=None),
            patch.object(vae_opt, "_load_minimax_h3_ops", return_value=None),
        ):
            self.assertFalse(dit_opt.is_minimax_h3_arch35_tilelang_enabled())
            self.assertFalse(vae_opt.is_minimax_h3_vae_arch35_tilelang_enabled())
            dummy = nn.Module()
            self.assertIsNone(dit_opt.maybe_optimize_minimax_h3_dit_npu_arch35(dummy))
            self.assertIs(
                vae_opt.maybe_optimize_minimax_h3_vae_npu_arch35(dummy), dummy
            )

    def test_arch35_gate_respects_tilelang_availability(self):
        fake_ops_off = types.SimpleNamespace(
            is_minimax_h3_tilelang_available=lambda: False
        )
        fake_ops_on = types.SimpleNamespace(
            is_minimax_h3_tilelang_available=lambda: True
        )
        with (
            patch.object(dit_opt, "_is_arch35_npu", return_value=True),
            patch.object(vae_opt, "_is_arch35_npu", return_value=True),
            patch.object(dit_opt, "_load_minimax_h3_ops", return_value=fake_ops_off),
            patch.object(vae_opt, "_load_minimax_h3_ops", return_value=fake_ops_off),
        ):
            self.assertFalse(dit_opt.is_minimax_h3_arch35_tilelang_enabled())
            self.assertFalse(vae_opt.is_minimax_h3_vae_arch35_tilelang_enabled())

        with (
            patch.object(dit_opt, "_is_arch35_npu", return_value=True),
            patch.object(vae_opt, "_is_arch35_npu", return_value=True),
            patch.object(dit_opt, "_load_minimax_h3_ops", return_value=fake_ops_on),
            patch.object(vae_opt, "_load_minimax_h3_ops", return_value=fake_ops_on),
        ):
            self.assertTrue(dit_opt.is_minimax_h3_arch35_tilelang_enabled())
            self.assertTrue(vae_opt.is_minimax_h3_vae_arch35_tilelang_enabled())

    def test_plain_mxfp8_linear_rejects_lora_wrapper(self):
        plain = _DummyMXFP8Linear(64, 64)
        self.assertTrue(dit_opt._is_plain_mxfp8_linear(plain))
        wrapped = BaseLayerWithLoRA(plain)
        self.assertFalse(dit_opt._is_plain_mxfp8_linear(wrapped))

    def test_cache_dit_boundary_sets(self):
        model_std = types.SimpleNamespace(blocks=[object() for _ in range(50)])
        mat, preserve, known = (
            dit_opt.MiniMaxH3Arch35TileLangRuntime.compute_cache_dit_sets(model_std)
        )
        self.assertEqual(mat, {49})
        self.assertEqual(preserve, set())
        self.assertTrue(known)

        cm = MagicMock()
        cm.Fn_compute_blocks.return_value = 1
        cm.Bn_compute_blocks.return_value = 1
        wrapper = types.SimpleNamespace(
            context_manager=cm,
            cache_context="ctx0",
            transformer_blocks=[object() for _ in range(50)],
        )
        model_cd = types.SimpleNamespace(blocks=[wrapper])
        mat, preserve, known = (
            dit_opt.MiniMaxH3Arch35TileLangRuntime.compute_cache_dit_sets(model_cd)
        )
        self.assertEqual(mat, {0, 48, 49})
        self.assertEqual(preserve, {0, 1, 49})
        self.assertTrue(known)

    def test_adaln_lru_eviction_and_epoch_invalidation(self):
        rt = dit_opt.MiniMaxH3Arch35TileLangRuntime(
            enable_adaln_cache=True, adaln_cache_max_steps=2
        )
        dummy_model = types.SimpleNamespace(blocks=[object()], _arch35_dit_blocks=())
        adaln_in = torch.zeros((2, 16), dtype=torch.bfloat16)

        with patch.object(dit_opt, "conditioning_weights_epoch", return_value=1):
            rt.begin_step(dummy_model, {"adaln_timestep_bits": (10,)})
            d1 = rt.get_step_cache_dict(adaln_in)
            d1[0] = ("v1",)
            rt.begin_step(dummy_model, {"adaln_timestep_bits": (20,)})
            d2 = rt.get_step_cache_dict(adaln_in)
            d2[0] = ("v2",)
            rt.begin_step(dummy_model, {"adaln_timestep_bits": (10,)})
            self.assertEqual(rt.get_step_cache_dict(adaln_in)[0], ("v1",))
            rt.begin_step(dummy_model, {"adaln_timestep_bits": (30,)})
            rt.get_step_cache_dict(adaln_in)[0] = ("v3",)
            self.assertEqual(len(rt._adaln_lru), 2)
            rt.begin_step(dummy_model, {"adaln_timestep_bits": (10,)})
            self.assertIn(0, rt.get_step_cache_dict(adaln_in))
            rt.begin_step(dummy_model, {"adaln_timestep_bits": (20,)})
            self.assertNotIn(0, rt.get_step_cache_dict(adaln_in))

        with patch.object(dit_opt, "conditioning_weights_epoch", return_value=2):
            rt.begin_step(dummy_model, {"adaln_timestep_bits": (10,)})
            self.assertEqual(len(rt._adaln_lru), 0)

    def test_p1_defer_gate_materializes_before_unpatched_successor(self):
        """Regression test for P1 #1: never defer gate into an unpatched block."""
        blk0 = _make_fake_dit_block(0, mxfp8=True)
        blk1 = _make_fake_dit_block(1, mxfp8=False)  # skipped (ignored_layers)
        blk2 = _make_fake_dit_block(2, mxfp8=True)

        class _FakeTransformer(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = nn.ModuleList([blk0, blk1, blk2])

            def forward(self, **kwargs):
                return kwargs

        model = _FakeTransformer()
        fake_ops = MagicMock()
        fake_ops.is_minimax_h3_tilelang_available.return_value = True
        fake_ops.build_permuted_hadamard_and_shuf.return_value = (
            torch.zeros((128, 128), dtype=torch.bfloat16),
            torch.zeros((3, 64), dtype=torch.uint8),
        )

        with (
            patch.object(dit_opt, "_is_arch35_npu", return_value=True),
            patch.object(dit_opt, "_load_minimax_h3_ops", return_value=fake_ops),
        ):
            rt = dit_opt.maybe_optimize_minimax_h3_dit_npu_arch35(
                model, precompile=False, enable_defer_gate=True
            )
            self.assertIsNotNone(rt)
            self.assertEqual(rt._patched_indices, {0, 2})
            self.assertFalse(hasattr(blk1, "_orig_arch35_block_forward"))

            rt.begin_step(model, {})
            self.assertEqual(rt._materialize_set, {2})

            # Simulate running blk0 on the fused path (bypassing device=="npu" check)
            x = torch.zeros((64, 5376), dtype=torch.bfloat16)
            adaln_p = tuple(
                torch.zeros((2, 5376), dtype=torch.bfloat16) for _ in range(6)
            )
            idx = torch.zeros((64,), dtype=torch.int64)
            rope = (torch.zeros((64, 96), dtype=torch.float32), torch.zeros(1))
            cu = torch.tensor([0, 64], dtype=torch.int32)

            fake_fa = MagicMock(
                side_effect=lambda q, *a, **kw: (
                    torch.zeros(
                        (q.shape[0], q.shape[1], q.shape[2]), dtype=torch.bfloat16
                    ),
                )
            )
            fake_torch_npu = types.SimpleNamespace(float8_e8m0fnu="e8m0")
            fake_attn_mod = types.SimpleNamespace(
                fused_infer_attention_score_v2=fake_fa
            )
            fake_ops_pkg = types.SimpleNamespace(
                matmul=MagicMock(), attention=fake_attn_mod
            )
            with (
                patch.object(dit_opt, "_block_runtime_compatible", return_value=True),
                patch.dict(
                    "sys.modules",
                    {
                        "torch_npu": fake_torch_npu,
                        "sgl_kernel_npu": types.SimpleNamespace(operators=fake_ops_pkg),
                        "sgl_kernel_npu.operators": fake_ops_pkg,
                        "sgl_kernel_npu.operators.attention": fake_attn_mod,
                    },
                ),
            ):
                blk0(
                    x,
                    adaln_input=torch.zeros((2, 5376), dtype=torch.bfloat16),
                    combined_indices=idx,
                    rope_cache=rope,
                    cu_seqlens=cu,
                    cu_seqlens_host=(0, 64),
                    max_seqlen=64,
                    adaln_params=adaln_p,
                )

            # Because block 1 is NOT in _patched_indices, block 0 MUST materialize immediately!
            self.assertIsNone(rt._pending_gate)
            fake_ops.indexed_gate_add.assert_called_once()

            # Conversely, when block 1 IS in _patched_indices, block 0 defers cleanly.
            fake_ops.indexed_gate_add.reset_mock()
            rt._patched_indices = {0, 1, 2}
            with (
                patch.object(dit_opt, "_block_runtime_compatible", return_value=True),
                patch.dict(
                    "sys.modules",
                    {
                        "torch_npu": fake_torch_npu,
                        "sgl_kernel_npu": types.SimpleNamespace(operators=fake_ops_pkg),
                        "sgl_kernel_npu.operators": fake_ops_pkg,
                        "sgl_kernel_npu.operators.attention": fake_attn_mod,
                    },
                ),
            ):
                blk0(
                    x,
                    adaln_input=torch.zeros((2, 5376), dtype=torch.bfloat16),
                    combined_indices=idx,
                    rope_cache=rope,
                    cu_seqlens=cu,
                    cu_seqlens_host=(0, 64),
                    max_seqlen=64,
                    adaln_params=adaln_p,
                )
            self.assertIsNotNone(rt._pending_gate)
            self.assertEqual(rt._pending_gate[3], 1)
            fake_ops.indexed_gate_add.assert_not_called()

    def test_p1_video_vae_layerwise_offload_and_placeholder_shapes_bypass(self):
        """Regression test for P1 #2: offloaded VideoVAE & 1-elem placeholders bypass fast path."""
        called = []

        dec = vae_opt.ViT3DDecoder.__new__(vae_opt.ViT3DDecoder)
        nn.Module.__init__(dec)
        dec._sgl_gate = VaeFastPathGate()
        dec._sgl_gate.enabled = True

        # Build a minimal TransformerBlock-like module with 1-element offload placeholders
        blk = nn.Module()
        blk.use_scale = True
        blk.norm1 = nn.RMSNorm(2048, eps=1e-5)
        blk.norm2 = nn.RMSNorm(2048, eps=1e-5)
        blk.norm1.weight = nn.Parameter(torch.empty((1,), dtype=torch.float32))
        blk.norm2.weight = nn.Parameter(torch.empty((1,), dtype=torch.float32))
        blk.scale1 = nn.Parameter(torch.empty((1,), dtype=torch.float32))
        blk.scale2 = nn.Parameter(torch.empty((1,), dtype=torch.float32))
        blk.attn = nn.Module()
        blk.attn.heads = 32
        blk.attn.dim_head = 64
        blk.attn.norm_q = nn.RMSNorm(64, eps=1e-5, elementwise_affine=False)
        blk.attn.norm_k = nn.RMSNorm(64, eps=1e-5, elementwise_affine=False)
        blk.attn.to_qkv = nn.Linear(2048, 6144, bias=False)
        blk.attn.to_qkv.weight = nn.Parameter(torch.empty((1,), dtype=torch.float16))
        blk.attn.to_out = nn.Linear(2048, 2048, bias=False)
        blk.attn.to_out.weight = nn.Parameter(torch.empty((1,), dtype=torch.float16))
        blk.ff = nn.Module()
        blk.ff.w1 = nn.Linear(2048, 8192, bias=False)
        blk.ff.w1.weight = nn.Parameter(torch.empty((1,), dtype=torch.float16))
        blk.ff.w2 = nn.Linear(4096, 2048, bias=False)
        blk.ff.w2.weight = nn.Parameter(torch.empty((1,), dtype=torch.float16))
        dec.transformer_blocks = nn.ModuleList([blk])

        def _orig_forward(self, hidden_states, rotary_pos_emb):
            called.append("orig")
            return hidden_states + 2.0

        dec.forward_transformer_blocks = types.MethodType(_orig_forward, dec)

        fake_vae = nn.Module()
        fake_vae.decoder = dec
        fake_vae.decoder_tile_batch = 64
        fake_vae._sgl_gate = dec._sgl_gate

        vae_opt._install_video_vae_arch35(fake_vae, tile_batch=7, precompile=False)
        self.assertTrue(hasattr(dec, "_orig_arch35_forward_blocks"))

        # Case A: 1-element placeholder shapes MUST fail _vit_blocks_compatible
        self.assertFalse(vae_opt._vit_blocks_compatible(dec.transformer_blocks))

        # Case B: Layerwise-offloaded video_vae MUST bypass fused path even if blocks mocked ok
        x = torch.zeros((1, 4, 2048), dtype=torch.float32)
        cos = torch.ones((1, 4, 1, 48), dtype=torch.float32)
        sin = torch.zeros((1, 4, 1, 48), dtype=torch.float32)
        with (
            patch.object(vae_opt, "is_layerwise_offloaded_module", return_value=True),
            patch.object(vae_opt, "_vit_blocks_compatible", return_value=True),
        ):
            out = dec.forward_transformer_blocks(x, (cos, sin))
        self.assertEqual(called, ["orig"])
        self.assertTrue(torch.equal(out, x + 2.0))
        vae_opt.uninstall_minimax_h3_vae_npu_arch35(fake_vae)

    def test_p1_fp32_derived_caches_invalidate_on_weights_epoch_bump(self):
        """Regression test for P1 #3: in-place inference-tensor copy_ invalidates caches."""
        with torch.inference_mode():
            w1 = torch.ones(16, dtype=torch.bfloat16)
            w2 = torch.full((16,), 2.0, dtype=torch.bfloat16)
            bias = torch.full((16,), 3.0, dtype=torch.bfloat16)

        blk = types.SimpleNamespace(
            norm1=types.SimpleNamespace(weight=w1),
            norm2=types.SimpleNamespace(weight=w2),
        )
        lin = types.SimpleNamespace(bias=bias)

        with patch.object(dit_opt, "conditioning_weights_epoch", return_value=1):
            n12_v1 = dit_opt._get_block_norm12_f32(blk)
            b_v1 = dit_opt._get_bias_f32(lin)
            self.assertEqual(n12_v1[0, 0].item(), 1.0)
            self.assertEqual(n12_v1[1, 0].item(), 2.0)
            self.assertEqual(b_v1[0].item(), 3.0)

        # In-place update on inference tensors keeps data_ptr identical and _version unavailable
        ptr_w1, ptr_b = w1.data_ptr(), bias.data_ptr()
        w1.data.copy_(torch.full((16,), 5.0, dtype=torch.bfloat16))
        w2.data.copy_(torch.full((16,), 6.0, dtype=torch.bfloat16))
        bias.data.copy_(torch.full((16,), 7.0, dtype=torch.bfloat16))
        self.assertEqual(w1.data_ptr(), ptr_w1)
        self.assertEqual(bias.data_ptr(), ptr_b)

        with patch.object(dit_opt, "conditioning_weights_epoch", return_value=2):
            n12_v2 = dit_opt._get_block_norm12_f32(blk)
            b_v2 = dit_opt._get_bias_f32(lin)
            self.assertEqual(n12_v2[0, 0].item(), 5.0)
            self.assertEqual(n12_v2[1, 0].item(), 6.0)
            self.assertEqual(b_v2[0].item(), 7.0)

    def test_p2_dit_blocks_and_final_layer_honor_exact_quality(self):
        """Regression test for P2 #1: quality='exact' bypasses DiT block & final layer fusion."""
        blk0 = _make_fake_dit_block(0, mxfp8=True)
        MINIMAX_H3_NORM_MODULATE.mark(blk0)
        final_called = []

        class _FakeFinalLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = nn.Module()
                self.norm.weight = nn.Parameter(torch.ones(5376, dtype=torch.bfloat16))
                self.norm.eps = 1e-6
                self.adaln_proj = None

            def forward(self, x, **kwargs):
                final_called.append("orig")
                return x, x

        class _FakeTransformer(nn.Module):
            def __init__(self):
                super().__init__()
                self.blocks = nn.ModuleList([blk0])
                self.final_layer = _FakeFinalLayer()

            def forward(self, **kwargs):
                return kwargs

        model = _FakeTransformer()
        fake_ops = MagicMock()
        fake_ops.is_minimax_h3_tilelang_available.return_value = True

        with (
            patch.object(dit_opt, "_is_arch35_npu", return_value=True),
            patch.object(dit_opt, "_load_minimax_h3_ops", return_value=fake_ops),
        ):
            rt = dit_opt.maybe_optimize_minimax_h3_dit_npu_arch35(
                model, precompile=False
            )
            self.assertIsNotNone(rt)
            self.assertTrue(
                hasattr(model.final_layer, MINIMAX_H3_NORM_MODULATE.marker_attr)
            )

            # quality="exact" -> MINIMAX_H3_NORM_MODULATE unmounted -> both bypass
            MINIMAX_H3_NORM_MODULATE.unmount(model)
            self.assertFalse(MINIMAX_H3_NORM_MODULATE.is_enabled(blk0))
            self.assertFalse(MINIMAX_H3_NORM_MODULATE.is_enabled(model.final_layer))
            x = torch.zeros((64, 5376), dtype=torch.bfloat16)
            rope = (torch.zeros((64, 96), dtype=torch.float32), torch.zeros(1))
            self.assertFalse(
                dit_opt._block_runtime_compatible(blk0, x, rope, False, False, None, rt)
            )
            model.final_layer(
                x,
                adaln_input=torch.zeros((2, 5376), dtype=torch.bfloat16),
                inverse_indices=torch.zeros((64,), dtype=torch.int64),
            )
            self.assertEqual(final_called, ["orig"])
            fake_ops.final_norm_adaln_f32.assert_not_called()

            # quality="lossless" -> MINIMAX_H3_NORM_MODULATE mounted -> both enabled
            MINIMAX_H3_NORM_MODULATE.mount(model)
            self.assertTrue(MINIMAX_H3_NORM_MODULATE.is_enabled(blk0))
            self.assertTrue(MINIMAX_H3_NORM_MODULATE.is_enabled(model.final_layer))

            dit_opt.uninstall_minimax_h3_dit_npu_arch35(model)
            self.assertFalse(
                hasattr(model.final_layer, MINIMAX_H3_NORM_MODULATE.marker_attr)
            )

    def test_p2_audio_vae_fast_path_honors_exact_quality_gate(self):
        """Regression test for P2 #2: AudioVAE UpSample1d honors VaeFastPathGate."""
        up = UpSample1d(ratio=2, kernel_size=12)
        orig_calls = []

        def _orig_forward(self, x):
            orig_calls.append("orig")
            return x

        up.forward = types.MethodType(_orig_forward, up)
        wrapper = nn.Module()
        wrapper.up = up

        rt = vae_opt._install_audio_vae_arch35(wrapper, precompile=False)
        self.assertEqual(rt.patched_audio_upsamples, 1)
        self.assertIsNotNone(getattr(wrapper, "_sgl_gate", None))
        self.assertFalse(wrapper._sgl_gate.enabled)

        # quality="exact" -> gate stays disabled -> original forward runs
        x = torch.randn(1, 4, 16, dtype=torch.float32)
        with (
            torch.no_grad(),
            use_vae_fast_path(wrapper, False),
            patch.object(vae_opt, "_load_minimax_h3_ops") as mock_ops,
        ):
            out = wrapper.up(x)
            self.assertEqual(orig_calls, ["orig"])
            self.assertIs(out, x)
            mock_ops.assert_not_called()

        # quality="lossless" -> use_vae_fast_path enables the gate and resets on exit
        with use_vae_fast_path(wrapper, True):
            self.assertTrue(wrapper._sgl_gate.enabled)
        self.assertFalse(wrapper._sgl_gate.enabled)
        vae_opt.uninstall_minimax_h3_vae_npu_arch35(wrapper)

    def test_step_scoped_caches_cleared_between_steps(self):
        rt = dit_opt.MiniMaxH3Arch35TileLangRuntime()
        idx1 = torch.tensor([0, 1, 2, 0], dtype=torch.int64)
        out1 = rt.get_indices_i32(idx1)
        self.assertIs(rt.get_indices_i32(idx1), out1)

        rope1 = torch.randn(4, 96, dtype=torch.float32)
        c1, _ = rt.get_rope_pad64(rope1)
        self.assertIs(rt.get_rope_pad64(rope1)[0], c1)

        rt.end_step()
        self.assertEqual(len(rt._idx_cache), 0)
        self.assertEqual(len(rt._rope_cache), 0)
        self.assertIsNone(rt._cur_step_adaln_q)

    def test_choose_chunk_h(self):
        self.assertEqual(
            dit_opt.MiniMaxH3Arch35TileLangRuntime.choose_chunk_h(12000), 14
        )
        self.assertEqual(
            dit_opt.MiniMaxH3Arch35TileLangRuntime.choose_chunk_h(32000), 8
        )

    def test_rotary_compatible_rejects_non_broadcast_batch(self):
        cos_ok = torch.ones(1, 16, 1, 48).expand(7, -1, -1, -1)
        sin_ok = torch.zeros(1, 16, 1, 48).expand(7, -1, -1, -1)
        self.assertTrue(vae_opt._rotary_compatible((cos_ok, sin_ok), 16))

        cos_bad_batch = torch.ones(7, 16, 1, 48)
        sin_bad_batch = torch.zeros(7, 16, 1, 48)
        self.assertFalse(vae_opt._rotary_compatible((cos_bad_batch, sin_bad_batch), 16))

        cos_bad_dim = torch.ones(1, 16, 1, 64)
        sin_bad_dim = torch.zeros(1, 16, 1, 64)
        self.assertFalse(vae_opt._rotary_compatible((cos_bad_dim, sin_bad_dim), 16))

    def test_video_vae_gate_disabled_and_memory_mode(self):
        called = []

        dec = vae_opt.ViT3DDecoder.__new__(vae_opt.ViT3DDecoder)
        nn.Module.__init__(dec)
        dec.transformer_blocks = nn.ModuleList()
        dec._sgl_gate = VaeFastPathGate()

        def _orig_forward(self, hidden_states, rotary_pos_emb):
            called.append("orig")
            return hidden_states + 1.0

        dec.forward_transformer_blocks = types.MethodType(_orig_forward, dec)

        fake_vae = nn.Module()
        fake_vae.decoder = dec
        fake_vae.decoder_tile_batch = 64
        fake_vae._sgl_gate = dec._sgl_gate

        vae_opt._install_video_vae_arch35(fake_vae, tile_batch=7, precompile=False)
        self.assertEqual(fake_vae.decoder_tile_batch, 7)

        # quality="exact" -> gate disabled -> original path runs
        fake_vae._sgl_gate.enabled = False
        x = torch.zeros(1, 4, 2048, dtype=torch.float32)
        out = dec.forward_transformer_blocks(x, None)
        self.assertEqual(called, ["orig"])
        self.assertTrue(torch.equal(out, x + 1.0))

        # Respect --performance-mode memory (decoder_tile_batch == 1)
        vae_opt.uninstall_minimax_h3_vae_npu_arch35(fake_vae)
        fake_vae.decoder_tile_batch = 1
        vae_opt._install_video_vae_arch35(fake_vae, tile_batch=7, precompile=False)
        self.assertEqual(fake_vae.decoder_tile_batch, 1)
        vae_opt.uninstall_minimax_h3_vae_npu_arch35(fake_vae)

    def test_ascend_fa_packed_trailing_padding_and_alignment_guard(self):
        impl = AscendFAImpl.__new__(AscendFAImpl)
        impl.causal = False
        impl.softmax_scale = 0.125
        impl._head_size = 128
        impl._quant_scheme = "MXFP8"
        impl._is_cross_attention = False
        impl.packed_trailing_padding = True
        impl._sd_metadata = None
        impl._sd_executor = None

        mxfp8_calls = []

        def _fake_mxfp8(q, k, v, *, actual_seq_qlen, actual_seq_kvlen, **kw):
            mxfp8_calls.append((q.shape[0], list(actual_seq_qlen)))
            return q + 1.0

        impl._forward_mxfp8_tnd = _fake_mxfp8

        q = torch.ones((128, 4, 128), dtype=torch.bfloat16)
        cu = torch.tensor([0, 100, 128], dtype=torch.int32)
        out = impl.forward_varlen(
            q, q, q, cu_seqlens=cu, max_seqlen=100, cu_seqlens_host=(0, 100, 128)
        )
        self.assertEqual(mxfp8_calls, [(100, [100])])
        self.assertTrue(torch.equal(out[:100], q[:100] + 1.0))
        self.assertTrue(torch.equal(out[100:], torch.zeros_like(q[100:])))

        mxfp8_calls.clear()
        cu_empty = torch.tensor([0, 0, 128], dtype=torch.int32)
        out_zero = impl.forward_varlen(
            q, q, q, cu_seqlens=cu_empty, max_seqlen=0, cu_seqlens_host=(0, 0, 128)
        )
        self.assertEqual(mxfp8_calls, [])
        self.assertTrue(torch.equal(out_zero, torch.zeros_like(q)))

        impl.packed_trailing_padding = False
        cu_multi = torch.tensor([0, 50, 128], dtype=torch.int32)
        with patch(
            "sglang.multimodal_gen.runtime.layers.attention.backends.ascend_fa.fused_infer_attention_varlen",
            return_value=q + 2.0,
        ) as mock_varlen:
            out_fb = impl.forward_varlen(
                q,
                q,
                q,
                cu_seqlens=cu_multi,
                max_seqlen=78,
                cu_seqlens_host=(0, 50, 128),
            )
            mock_varlen.assert_called_once()
            self.assertEqual(mxfp8_calls, [])
            self.assertTrue(torch.equal(out_fb, q + 2.0))

    def test_modelslim_mxfp8_scheme_tuple_bypass(self):
        import sglang.multimodal_gen.runtime.layers.quantization.modelslim_mxfp8_scheme as ms

        scheme = ModelSlimMXFP8Scheme()
        layer = types.SimpleNamespace(
            weight=torch.zeros((64, 64), dtype=torch.float8_e4m3fn),
            weight_scale=torch.zeros((64, 1, 2), dtype=torch.uint8),
        )
        qx = torch.zeros((2, 4, 64), dtype=torch.float8_e4m3fn)
        sc = torch.zeros((8, 1, 2), dtype=torch.uint8)

        fake_npu = types.SimpleNamespace(float8_e8m0fnu="e8m0")
        fake_matmul = MagicMock()
        fake_matmul.quant_matmul.return_value = torch.ones(
            (8, 64), dtype=torch.bfloat16
        )
        fake_quant = MagicMock()

        with (
            patch.object(ms, "torch_npu", fake_npu, create=True),
            patch.object(ms, "npu_matmul_ops", fake_matmul, create=True),
            patch.object(ms, "npu_quant_ops", fake_quant, create=True),
        ):
            out = scheme.apply_weights(layer, (qx, sc))
            fake_quant.dynamic_mx_quant.assert_not_called()
            fake_matmul.quant_matmul.assert_called_once()
            self.assertEqual(tuple(out.shape), (2, 4, 64))


# ===========================================================================
# 2. Ascend 950 (arch35) sgl-kernel-npu Integration Tests
# ===========================================================================
@unittest.skipUnless(
    _is_arch35_hw_ready(),
    "Requires Ascend 950 (arch35) NPU with sgl-kernel-npu minimax_h3 + TileLang",
)
class TestMiniMaxH3Arch35HardwareIntegration(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.dev = torch.device("npu:0")

    def test_dit_runtime_flush_pending_gate_via_sgl_kernel_npu(self):
        rt = dit_opt.MiniMaxH3Arch35TileLangRuntime()
        rt.ensure_device(self.dev)
        m_val, hidden = 128, 5376
        res = torch.randn(m_val, hidden, device=self.dev, dtype=torch.bfloat16)
        upd = torch.randn(m_val, hidden, device=self.dev, dtype=torch.bfloat16)
        gate = torch.randn(4, hidden, device=self.dev, dtype=torch.bfloat16) * 0.2
        idx = torch.randint(0, 4, (m_val,), device=self.dev, dtype=torch.int32)
        ref = (res.float() + gate[idx.long()].float() * upd.float()).bfloat16()

        rt._pending_gate = (res, upd, gate, 1)
        out = rt.flush_pending_gate(idx)
        torch.npu.synchronize()
        self.assertIs(out, res)
        self.assertIsNone(rt._pending_gate)
        self.assertTrue(torch.equal(out, ref))

    def test_audio_vae_upsample1d_patch_matches_cpu_reference(self):
        up_cpu = UpSample1d(ratio=2, kernel_size=12)
        up_npu = UpSample1d(ratio=2, kernel_size=12).to(self.dev)
        wrapper = nn.Module()
        wrapper.up = up_npu

        rt = vae_opt._install_audio_vae_arch35(wrapper, precompile=False)
        self.assertEqual(rt.patched_audio_upsamples, 1)

        # quality="exact" (gate disabled) must bypass TileLang
        with torch.no_grad(), use_vae_fast_path(wrapper, False):
            _ = wrapper.up(torch.randn(1, 4, 16, device=self.dev, dtype=torch.float32))
        self.assertIsNone(rt.up_sh_a)

        with torch.no_grad(), use_vae_fast_path(wrapper, True):
            for length in (1, 7, 511, 513):
                x_cpu = torch.randn(2, 16, length, dtype=torch.float32)
                ref = up_cpu(x_cpu)
                out = wrapper.up(x_cpu.to(self.dev)).cpu()
                self.assertLess((out - ref).abs().max().item(), 2e-5)
        self.assertIsNotNone(rt.up_sh_a)

        vae_opt.uninstall_minimax_h3_vae_npu_arch35(wrapper)
        self.assertFalse(hasattr(wrapper.up, "_orig_arch35_forward"))


if __name__ == "__main__":
    unittest.main()
