"""Unit tests for Ascend 950 TileLang GDN prefill/decode/verify/commit wiring."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=5, suite="extra-a-test-npu")


class TestNpuTileLangGdnWiring(unittest.TestCase):
    def test_enable_flags_honor_disable_env_vars(self):
        from sglang.srt.hardware_backend.npu.attention import ascend_gdn_backend as mod

        with (
            patch.object(mod, "_sgl_fused_gdn_decode_rmsnorm", object()),
            patch.object(mod, "_can_run_fused_gdn_decode_rmsnorm", object()),
            patch.object(mod, "_sgl_fused_gdn_verify_rmsnorm", object()),
            patch.object(mod, "_can_run_fused_gdn_verify_rmsnorm", object()),
            patch.object(mod, "_create_gdn_verify_workspace", object()),
            patch.object(mod, "_sgl_fused_gdn_prefill", object()),
            patch.object(mod, "_can_run_fused_gdn_prefill", object()),
            patch.object(mod, "_build_gdn_prefill_chunk_meta", object()),
            patch.object(mod, "_tilelang_available", return_value=True),
            patch.object(mod, "is_npu_arch35", return_value=True),
        ):
            with patch.dict(os.environ, {}, clear=False):
                for k in (
                    "SGL_NPU_DISABLE_TILELANG",
                    "SGL_NPU_DISABLE_FUSED_GDN_DECODE",
                    "SGL_NPU_DISABLE_FUSED_GDN_DECODE_TILELANG",
                    "SGL_NPU_DISABLE_FUSED_GDN_VERIFY_TILELANG",
                    "SGL_NPU_DISABLE_FUSED_GDN_PREFILL_TILELANG",
                ):
                    os.environ.pop(k, None)
                self.assertTrue(mod.tilelang_fused_gdn_decode_enabled())
                self.assertTrue(mod.tilelang_fused_gdn_verify_enabled())
                self.assertTrue(mod.tilelang_fused_gdn_prefill_enabled())

                os.environ["SGL_NPU_DISABLE_TILELANG"] = "1"
                self.assertFalse(mod.tilelang_fused_gdn_decode_enabled())
                self.assertFalse(mod.tilelang_fused_gdn_verify_enabled())
                self.assertFalse(mod.tilelang_fused_gdn_prefill_enabled())
                os.environ.pop("SGL_NPU_DISABLE_TILELANG")

                os.environ["SGL_NPU_DISABLE_FUSED_GDN_PREFILL_TILELANG"] = "1"
                self.assertFalse(mod.tilelang_fused_gdn_prefill_enabled())
                self.assertTrue(mod.tilelang_fused_gdn_decode_enabled())
                os.environ.pop("SGL_NPU_DISABLE_FUSED_GDN_PREFILL_TILELANG")

                os.environ["SGL_NPU_DISABLE_FUSED_GDN_DECODE_TILELANG"] = "1"
                self.assertFalse(mod.tilelang_fused_gdn_decode_enabled())
                self.assertTrue(mod.tilelang_fused_gdn_verify_enabled())
                os.environ.pop("SGL_NPU_DISABLE_FUSED_GDN_DECODE_TILELANG")

                os.environ["SGL_NPU_DISABLE_FUSED_GDN_VERIFY_TILELANG"] = "1"
                self.assertFalse(mod.tilelang_fused_gdn_verify_enabled())
                os.environ.pop("SGL_NPU_DISABLE_FUSED_GDN_VERIFY_TILELANG")

                # Canonical SGLANG_NPU_DISABLE_* flags from srt/environ.py
                from sglang.srt.environ import envs

                with envs.SGLANG_NPU_DISABLE_TILELANG.override(True):
                    self.assertFalse(mod.tilelang_fused_gdn_decode_enabled())
                    self.assertFalse(mod.tilelang_fused_gdn_verify_enabled())
                    self.assertFalse(mod.tilelang_fused_gdn_prefill_enabled())
                with envs.SGLANG_NPU_DISABLE_FUSED_GDN_PREFILL_TILELANG.override(True):
                    self.assertFalse(mod.tilelang_fused_gdn_prefill_enabled())
                    self.assertTrue(mod.tilelang_fused_gdn_decode_enabled())
                with envs.SGLANG_NPU_DISABLE_FUSED_GDN_DECODE_TILELANG.override(True):
                    self.assertFalse(mod.tilelang_fused_gdn_decode_enabled())
                    self.assertTrue(mod.tilelang_fused_gdn_verify_enabled())
                with envs.SGLANG_NPU_DISABLE_FUSED_GDN_VERIFY_TILELANG.override(True):
                    self.assertFalse(mod.tilelang_fused_gdn_verify_enabled())

    def test_verify_fallback_uses_actual_v_width(self):
        """Regression test: unequal head_k_dim != head_v_dim slices full q+k+v width."""
        from sglang.srt.hardware_backend.npu.attention import ascend_gdn_backend as mod

        backend = mod.AscendGDNAttnBackend.__new__(mod.AscendGDNAttnBackend)
        backend.graph_mode = False
        backend.topk = 1
        backend.state_layer_indices = {0: 0}
        backend._fused_verify_ws = None
        backend._get_conv_weights_t = lambda layer: layer.conv_weights.transpose(0, 1)
        backend.forward_metadata = SimpleNamespace(
            mamba_cache_indices=torch.tensor([0], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
            mamba_track_indices=None,
            mamba_track_mask=None,
            mamba_track_seqlens=None,
            fused_verify_active=False,
        )

        # Unequal head widths: head_k_dim=64, head_v_dim=128 -> q=128, k=128, v=512, qkv=768
        layer = SimpleNamespace(
            layer_id=0,
            num_q_heads=2,
            num_k_heads=2,
            num_v_heads=4,
            head_q_dim=64,
            head_k_dim=64,
            head_v_dim=128,
            q_dim=128,
            k_dim=128,
            v_dim=512,
            conv_weights=torch.zeros(768, 4),
            bias=None,
            A_log=torch.zeros(4),
            dt_bias=torch.zeros(4),
        )
        conv_states = torch.zeros(1, 4, 768)
        ssm_states = torch.zeros(1, 4, 64, 128)
        intermediate_ssm = torch.zeros(1, 2, 4, 64, 128)
        spec_state = mod.MambaPool.SpeculativeState(
            conv=[conv_states],
            temporal=ssm_states,
            intermediate_ssm=intermediate_ssm,
            intermediate_conv_window=[None],
        )
        backend.state_layer_cache = lambda lid: spec_state
        qkvz = torch.zeros(2, 768 + 512)
        ba = torch.zeros(2, 8)
        fb = SimpleNamespace(
            forward_mode=ForwardMode.TARGET_VERIFY,
            batch_size=1,
            input_ids=torch.zeros(2, dtype=torch.int64),
            global_num_token_non_padded_cpu=2,
            spec_info=SimpleNamespace(draft_token_num=2),
        )

        captured_x = {}

        def _fake_causal_conv1d_update(x, *args, **kwargs):
            captured_x["shape"] = tuple(x.shape)
            raise StopIteration("verified slice width")

        with (
            patch.object(mod, "tilelang_fused_gdn_verify_enabled", return_value=False),
            patch.object(mod, "causal_conv1d", side_effect=_fake_causal_conv1d_update),
        ):
            with self.assertRaises(StopIteration):
                backend.forward_extend(
                    layer=layer,
                    forward_batch=fb,
                    mixed_qkv=(qkvz, ba),
                    b=None,
                    a=None,
                    core_attn_out=torch.zeros(2, 4, 128),
                )
        self.assertEqual(captured_x["shape"], (2, 768))

    def test_unpack_fused_qkvz_ba(self):
        from sglang.srt.hardware_backend.npu.attention.ascend_gdn_backend import (
            _unpack_fused_qkvz_ba,
        )

        qkvz = torch.zeros(2, 16)
        ba = torch.zeros(2, 4)
        nw = torch.ones(128)
        self.assertEqual(
            _unpack_fused_qkvz_ba((qkvz, ba)),
            (qkvz, ba, None, 1e-6, "silu"),
        )
        self.assertEqual(
            _unpack_fused_qkvz_ba((qkvz, ba, nw, 1e-5, "sigmoid")),
            (qkvz, ba, nw, 1e-5, "sigmoid"),
        )

    def test_radix_linear_attention_handles_tuple_mixed_qkv_on_extend(self):
        from sglang.srt.layers import radix_linear_attention as rla_mod

        layer = rla_mod.RadixLinearAttention.__new__(rla_mod.RadixLinearAttention)
        layer.num_v_heads = 32
        layer.head_v_dim = 128

        fake_backend = MagicMock()
        sentinel_out = (torch.zeros(4, 32 * 128), "__npu_fused_gdn_rmsnorm__")
        fake_backend.forward.return_value = sentinel_out

        fb = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            global_num_token_non_padded_cpu=4,
        )
        tuple_qkv = (
            torch.zeros(4, 16),
            torch.zeros(4, 32),
            torch.ones(128),
            1e-6,
            "sigmoid",
        )
        a = torch.zeros(4, 32)
        b = torch.zeros(4, 32)

        with (
            patch.object(rla_mod, "is_in_prefill_graph_scope", return_value=True),
            patch.object(rla_mod, "get_attn_backend", return_value=fake_backend),
        ):
            out = rla_mod.RadixLinearAttention.forward(layer, fb, tuple_qkv, a, b)

        self.assertIs(out, sentinel_out)
        fake_backend.forward.assert_called_once()

    def test_qwen3_5_fused_gdn_mode_guards_prefill_graph_and_dp_padding(self):
        from sglang.srt.hardware_backend.npu.attention import ascend_gdn_backend as gdn_mod
        from sglang.srt.model_executor.runner_utils import prefill_graph as pg_mod
        from sglang.srt.models import qwen3_5 as q35_mod

        m = q35_mod.Qwen3_5GatedDeltaNet.__new__(q35_mod.Qwen3_5GatedDeltaNet)
        m.conv_kernel_size = 4
        m.head_v_dim = 128
        m.norm = SimpleNamespace(
            group_size=None, norm_before_gate=True, activation="sigmoid"
        )
        qkvz = torch.zeros(8, 64)
        ba = torch.zeros(8, 16)

        with (
            patch.object(q35_mod, "_is_npu", True),
            patch.object(gdn_mod, "tilelang_fused_gdn_prefill_enabled", return_value=True),
            patch.object(gdn_mod, "tilelang_fused_gdn_decode_enabled", return_value=True),
            patch.object(gdn_mod, "tilelang_fused_gdn_verify_enabled", return_value=True),
        ):
            fb_prefill = SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                global_num_token_non_padded_cpu=8,
            )
            with patch.object(pg_mod, "is_in_prefill_graph_scope", return_value=False):
                self.assertEqual(
                    m._can_use_npu_fused_gdn_rmsnorm(fb_prefill, qkvz, ba),
                    ("prefill", "sigmoid"),
                )
            with patch.object(pg_mod, "is_in_prefill_graph_scope", return_value=True):
                self.assertIsNone(
                    m._can_use_npu_fused_gdn_rmsnorm(fb_prefill, qkvz, ba)
                )
            fb_dp_padded = SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                global_num_token_non_padded_cpu=6,
            )
            with patch.object(pg_mod, "is_in_prefill_graph_scope", return_value=False):
                self.assertIsNone(
                    m._can_use_npu_fused_gdn_rmsnorm(fb_dp_padded, qkvz, ba)
                )

            fb_decode = SimpleNamespace(forward_mode=ForwardMode.DECODE)
            self.assertEqual(
                m._can_use_npu_fused_gdn_rmsnorm(fb_decode, qkvz, ba),
                ("decode", "sigmoid"),
            )

            fb_verify = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
            self.assertEqual(
                m._can_use_npu_fused_gdn_rmsnorm(fb_verify, qkvz, ba),
                ("verify", "sigmoid"),
            )

    def test_hybrid_backend_delegates_to_fused_gdn_commit(self):
        from sglang.srt.hardware_backend.npu.attention import (
            ascend_hybrid_linear_attn_backend as mod,
        )

        backend = mod.AscendHybridLinearAttnBackend.__new__(
            mod.AscendHybridLinearAttnBackend
        )
        ws = SimpleNamespace(
            rec_k_all=torch.zeros(2, 4, 4, 4, 128),
            rec_v_all=torch.zeros(2, 4, 4, 8, 128),
            rec_g_all=torch.zeros(2, 4, 4, 8),
        )
        mamba_caches = SimpleNamespace(
            conv=[torch.zeros(2, 8, 6, 128)],
            temporal=torch.zeros(2, 8, 8, 128, 128),
            intermediate_ssm=torch.zeros(2, 4, 4, 8, 128, 128),
        )
        backend.linear_attn_backend = SimpleNamespace(
            forward_metadata=SimpleNamespace(fused_verify_active=True),
            _fused_verify_ws=ws,
            state_pool=SimpleNamespace(
                get_speculative_mamba2_params_all_layers=lambda: mamba_caches
            ),
        )
        state_slots = SimpleNamespace(
            working=torch.tensor([0, 1], dtype=torch.int32),
            track=torch.tensor([4, 5], dtype=torch.int32),
        )

        mock_commit = MagicMock()
        mock_rollback = MagicMock()
        with (
            patch.object(mod, "_sgl_fused_gdn_commit", mock_commit),
            patch.object(mod, "conv_state_rollback", mock_rollback),
        ):
            mod.AscendHybridLinearAttnBackend.update_mamba_state_after_mtp_verify(
                backend,
                last_correct_step_indices=torch.tensor([1, 2], dtype=torch.int32),
                mamba_track_indices=torch.tensor([4, 5], dtype=torch.int32),
                mamba_steps_to_track=torch.tensor([0, -1], dtype=torch.int32),
                model=None,
                req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
                state_slots=state_slots,
            )

        mock_commit.assert_called_once()
        self.assertEqual(mock_rollback.call_count, 2)


if __name__ == "__main__":
    unittest.main()
