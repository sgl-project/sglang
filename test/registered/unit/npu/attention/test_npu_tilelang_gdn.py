"""Unit tests for Ascend 950 TileLang GDN prefill/decode/verify/commit wiring."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ascend.test_ascend_utils import maybe_stub_modules
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=5, suite="extra-a-test-npu")
maybe_stub_modules("torch_npu", "sgl_kernel_npu")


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
        from sglang.srt.hardware_backend.npu.attention import (
            ascend_gdn_backend as gdn_mod,
        )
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
            patch.object(
                gdn_mod, "tilelang_fused_gdn_prefill_enabled", return_value=True
            ),
            patch.object(
                gdn_mod, "tilelang_fused_gdn_decode_enabled", return_value=True
            ),
            patch.object(
                gdn_mod, "tilelang_fused_gdn_verify_enabled", return_value=True
            ),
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

            fb_decode = SimpleNamespace(
                forward_mode=ForwardMode.DECODE,
                batch_size=8,
                global_num_token_non_padded_cpu=4,
            )
            self.assertEqual(
                m._can_use_npu_fused_gdn_rmsnorm(fb_decode, qkvz, ba),
                ("decode", "sigmoid"),
            )

            fb_verify = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
            self.assertEqual(
                m._can_use_npu_fused_gdn_rmsnorm(fb_verify, qkvz, ba),
                ("verify", "sigmoid"),
            )

            # Physical EXTEND relabeled as logical TARGET_VERIFY must stay off fused tuple path.
            fb_verify_mismatch = SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                logical_forward_mode=ForwardMode.TARGET_VERIFY,
            )
            self.assertIsNone(
                m._can_use_npu_fused_gdn_rmsnorm(fb_verify_mismatch, qkvz, ba)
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

    def test_arch22_tilelang_npuir_enable_flags(self):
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
            patch.object(mod, "_tilelang_available", return_value=False),
            patch.object(mod, "is_npu_arch35", return_value=False),
            patch.dict(os.environ, {}, clear=False),
        ):
            for k in (
                "SGL_NPU_DISABLE_TILELANG",
                "SGL_NPU_DISABLE_FUSED_GDN_DECODE",
                "SGL_NPU_DISABLE_FUSED_GDN_DECODE_TILELANG",
                "SGL_NPU_DISABLE_FUSED_GDN_VERIFY_TILELANG",
                "SGL_NPU_DISABLE_FUSED_GDN_PREFILL_TILELANG",
            ):
                os.environ.pop(k, None)

            with patch.object(mod, "_tilelang_npuir_available", return_value=True):
                self.assertTrue(mod.tilelang_fused_gdn_decode_enabled())
                self.assertTrue(mod.tilelang_fused_gdn_verify_enabled())
                self.assertTrue(mod.tilelang_fused_gdn_prefill_enabled())

                os.environ["SGL_NPU_DISABLE_TILELANG"] = "1"
                self.assertFalse(mod.tilelang_fused_gdn_decode_enabled())
                self.assertFalse(mod.tilelang_fused_gdn_verify_enabled())
                self.assertFalse(mod.tilelang_fused_gdn_prefill_enabled())
                os.environ.pop("SGL_NPU_DISABLE_TILELANG")

            with patch.object(mod, "_tilelang_npuir_available", return_value=False):
                self.assertFalse(mod.tilelang_fused_gdn_decode_enabled())
                self.assertFalse(mod.tilelang_fused_gdn_verify_enabled())
                self.assertFalse(mod.tilelang_fused_gdn_prefill_enabled())

    def test_prepare_gdn_inputs_caches_constant_tensors(self):
        from sglang.srt.hardware_backend.npu.attention import ascend_gdn_backend as mod

        backend = mod.AscendGDNAttnBackend.__new__(mod.AscendGDNAttnBackend)
        backend.forward_metadata = SimpleNamespace(
            mamba_cache_indices=torch.tensor([1, 2, 3, 4], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 1, 2, 3, 4], dtype=torch.int32),
        )
        spec_info = SimpleNamespace(draft_token_num=3)

        npu_mod = getattr(torch, "npu", None)
        with (
            patch.object(npu_mod, "is_current_stream_capturing", return_value=False)
            if npu_mod is not None
            else patch.object(
                torch,
                "npu",
                SimpleNamespace(is_current_stream_capturing=lambda: False),
                create=True,
            )
        ):
            backend.prepare_gdn_inputs(4, ForwardMode.DECODE, None)
            first_accept = backend.num_accept_tokens
            first_seq = backend.actual_seq_lengths
            self.assertIs(first_accept, first_seq)

            backend.prepare_gdn_inputs(4, ForwardMode.DECODE, None)
            self.assertIs(backend.num_accept_tokens, first_accept)
            self.assertIs(backend.actual_seq_lengths, first_seq)

            backend.forward_metadata.query_start_loc = torch.tensor(
                [0, 3, 6, 9, 12], dtype=torch.int32
            )
            backend.prepare_gdn_inputs(4, ForwardMode.TARGET_VERIFY, spec_info)
            v_seq, v_idx = backend.actual_seq_lengths, backend.ssm_state_indices
            self.assertEqual(v_seq.tolist(), [3, 3, 3, 3])
            self.assertEqual(v_idx.tolist(), list(range(12)))

            backend.prepare_gdn_inputs(4, ForwardMode.TARGET_VERIFY, spec_info)
            self.assertEqual(backend.actual_seq_lengths.tolist(), [3, 3, 3, 3])
            self.assertIs(backend.ssm_state_indices, v_idx)

    def test_replay_cuda_graph_skips_redundant_qsl_and_gdn_idx_copies(self):
        from sglang.srt.hardware_backend.npu.attention import (
            ascend_hybrid_linear_attn_backend as mod,
        )

        backend = mod.AscendMambaAttnBackendBase.__new__(mod.AscendMambaAttnBackendBase)
        backend.get_cuda_graph_seq_len_fill_value = lambda: 0
        backend.req_to_token_pool = SimpleNamespace(
            get_mamba_indices=lambda req: req.to(torch.int32)
        )
        backend.state_indices_list = [None, torch.zeros(2, dtype=torch.int32)]
        qsl_buf = torch.zeros(3, dtype=torch.int32)
        gdn_buf = torch.zeros(6, dtype=torch.int32)
        backend.query_start_loc_list = [None, qsl_buf]
        backend.state_indices_list_gdn = [None, gdn_buf]
        backend.cached_cuda_graph_decode_query_start_loc = torch.arange(
            4, dtype=torch.int32
        )
        backend.cached_cuda_graph_verify_query_start_loc = (
            torch.arange(4, dtype=torch.int32) * 3
        )
        backend.forward_metadata = SimpleNamespace(
            mamba_cache_indices=None,
            query_start_loc=None,
            mamba_track_indices=None,
            mamba_track_mask=None,
            mamba_track_seqlens=None,
        )

        copy_counts = {"qsl": 0, "gdn": 0}
        orig_qsl_copy = qsl_buf.copy_
        orig_gdn_copy = gdn_buf.copy_

        class _TrackingBuf:
            def __init__(self, t, key):
                self._t = t
                self._key = key

            def copy_(self, src):
                copy_counts[self._key] += 1
                return self._t.copy_(src)

            def __getitem__(self, sl):
                return self._t[sl]

        backend.query_start_loc_list[1] = _TrackingBuf(qsl_buf, "qsl")
        backend.state_indices_list_gdn[1] = _TrackingBuf(gdn_buf, "gdn")

        spec = SimpleNamespace(draft_token_num=3, topk=1)
        req_ids = torch.tensor([1, 2], dtype=torch.int32)
        seq_cpu = torch.tensor([10, 20], dtype=torch.int32)

        npu_mod = getattr(torch, "npu", None)
        with (
            patch.object(npu_mod, "is_current_stream_capturing", return_value=False)
            if npu_mod is not None
            else patch.object(
                torch,
                "npu",
                SimpleNamespace(is_current_stream_capturing=lambda: False),
                create=True,
            )
        ):
            backend._replay_metadata(
                bs=2,
                req_pool_indices=req_ids.clone(),
                forward_mode=ForwardMode.TARGET_VERIFY,
                spec_info=spec,
                seq_lens_cpu=seq_cpu,
                in_capture=False,
            )
            self.assertEqual(copy_counts, {"qsl": 1, "gdn": 1})
            self.assertEqual(qsl_buf.tolist(), [0, 3, 6])
            self.assertEqual(gdn_buf.tolist(), [0, 1, 2, 3, 4, 5])

            # Second identical replay skips both constant copies.
            backend._replay_metadata(
                bs=2,
                req_pool_indices=req_ids.clone(),
                forward_mode=ForwardMode.TARGET_VERIFY,
                spec_info=spec,
                seq_lens_cpu=seq_cpu,
                in_capture=False,
            )
            self.assertEqual(copy_counts, {"qsl": 1, "gdn": 1})

            # Changing num_padding refreshes query_start_loc while keeping gdn_idx cached.
            seq_pad = torch.tensor([10, 0], dtype=torch.int32)
            backend._replay_metadata(
                bs=2,
                req_pool_indices=req_ids.clone(),
                forward_mode=ForwardMode.TARGET_VERIFY,
                spec_info=spec,
                seq_lens_cpu=seq_pad,
                in_capture=False,
            )
            self.assertEqual(qsl_buf.tolist(), [0, 3, 3])
            self.assertEqual(copy_counts["gdn"], 1)

    def test_qwen3_5_fused_gdn_mode_uses_logical_forward_mode(self):
        from sglang.srt.hardware_backend.npu.attention import ascend_gdn_backend as mod
        from sglang.srt.model_executor.runner_utils import prefill_graph as pg_mod
        from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet

        layer = Qwen3_5GatedDeltaNet.__new__(Qwen3_5GatedDeltaNet)
        layer.conv_kernel_size = 4
        layer.head_k_dim = 128
        layer.head_v_dim = 128
        layer.num_k_heads = 4
        layer.num_v_heads = 8
        layer.attn_tp_size = 1
        layer._fused_npu_gdn_norm_act = lambda: "silu"

        qkvz = torch.zeros(4, 3072, dtype=torch.bfloat16)
        ba = torch.zeros(4, 16, dtype=torch.bfloat16)
        # Unpadded DP-relabeled decode batch outside prefill graph uses fused decode.
        fb = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            logical_forward_mode=ForwardMode.DECODE,
            batch_size=4,
            global_num_token_non_padded_cpu=4,
        )
        with (
            patch("sglang.srt.models.qwen3_5._is_npu", True),
            patch.object(mod, "tilelang_fused_gdn_decode_enabled", return_value=True),
            patch.object(mod, "tilelang_fused_gdn_prefill_enabled", return_value=True),
            patch.object(pg_mod, "is_in_prefill_graph_scope", return_value=False),
        ):
            self.assertEqual(
                layer._can_use_npu_fused_gdn_rmsnorm(fb, qkvz, ba),
                ("decode", "silu"),
            )

            # Padded DP mixed step: logical decode relabeled to EXTEND and padded
            # beyond batch_size must stay on tensor path so RadixLinearAttention trims.
            qkvz_padded = torch.zeros(8, 3072, dtype=torch.bfloat16)
            ba_padded = torch.zeros(8, 16, dtype=torch.bfloat16)
            self.assertIsNone(
                layer._can_use_npu_fused_gdn_rmsnorm(fb, qkvz_padded, ba_padded)
            )

            # Even if batch_size matches physical rows, fewer non-padded tokens on a
            # physical EXTEND must stay on the tensor path for trimming.
            fb_non_pad_less = SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                logical_forward_mode=ForwardMode.DECODE,
                batch_size=8,
                global_num_token_non_padded_cpu=4,
            )
            self.assertIsNone(
                layer._can_use_npu_fused_gdn_rmsnorm(
                    fb_non_pad_less, qkvz_padded, ba_padded
                )
            )

            # Mismatched qkvz / ba row counts must stay off the fused tuple path.
            self.assertIsNone(layer._can_use_npu_fused_gdn_rmsnorm(fb, qkvz, ba_padded))

        # Inside prefill graph scope, physical EXTEND must stay on tensor path for
        # RadixLinearAttention's eager break.
        with (
            patch("sglang.srt.models.qwen3_5._is_npu", True),
            patch.object(mod, "tilelang_fused_gdn_decode_enabled", return_value=True),
            patch.object(pg_mod, "is_in_prefill_graph_scope", return_value=True),
        ):
            self.assertIsNone(layer._can_use_npu_fused_gdn_rmsnorm(fb, qkvz, ba))

    def test_conv_weights_t_cache_refreshes_in_place_on_reload(self):
        from sglang.srt.hardware_backend.npu.attention import ascend_gdn_backend as mod
        from sglang.srt.layers.radix_linear_attention import RadixLinearAttention

        backend = mod.AscendGDNAttnBackend.__new__(mod.AscendGDNAttnBackend)
        conv_param = torch.nn.Parameter(torch.randn(16, 1, 4), requires_grad=False)
        attn = RadixLinearAttention(
            layer_id=0,
            num_q_heads=1,
            num_k_heads=1,
            num_v_heads=1,
            head_q_dim=4,
            head_k_dim=4,
            head_v_dim=4,
            conv_weights=conv_param.view(16, 4),
            bias=None,
            activation="silu",
            A_log=torch.zeros(1),
            dt_bias=torch.zeros(1),
        )
        w_t1 = backend._get_conv_weights_t(attn)
        orig_ptr = w_t1.data_ptr()
        torch.testing.assert_close(w_t1, conv_param.view(16, 4).transpose(0, 1))

        # Simulate online weight update via param.data.copy_() + refresh_conv_weights().
        new_w = torch.randn(16, 1, 4)
        conv_param.data.copy_(new_w)
        attn.refresh_conv_weights(conv_param)
        w_t2 = backend._get_conv_weights_t(attn)
        self.assertIs(w_t2, w_t1)
        self.assertEqual(w_t2.data_ptr(), orig_ptr)
        torch.testing.assert_close(w_t2, new_w.view(16, 4).transpose(0, 1))

    def test_conv_weights_t_inference_mode_and_direct_reload(self):
        from sglang.srt.hardware_backend.npu.attention import ascend_gdn_backend as mod
        from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _model_load_weights_direct,
        )
        from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet

        def _make_gdn_layer(*, inference_param: bool):
            layer = Qwen3_5GatedDeltaNet.__new__(Qwen3_5GatedDeltaNet)
            torch.nn.Module.__init__(layer)
            conv_mod = torch.nn.Module()
            if inference_param:
                with torch.inference_mode():
                    conv_mod.weight = torch.nn.Parameter(
                        torch.randn(16, 1, 4), requires_grad=False
                    )
            else:
                conv_mod.weight = torch.nn.Parameter(
                    torch.randn(16, 1, 4), requires_grad=False
                )
            layer.conv1d = conv_mod
            layer.attn = RadixLinearAttention(
                layer_id=0,
                num_q_heads=1,
                num_k_heads=1,
                num_v_heads=1,
                head_q_dim=4,
                head_k_dim=4,
                head_v_dim=4,
                conv_weights=layer.conv1d.weight.view(16, 4),
                bias=None,
                activation="silu",
                A_log=torch.zeros(1),
                dt_bias=torch.zeros(1),
            )
            layer._bind_conv_weight_refresh_hooks()
            return layer

        backend = mod.AscendGDNAttnBackend.__new__(mod.AscendGDNAttnBackend)

        # Case 1: Cache populated inside inference_mode(), then updated outside
        # inference_mode() via direct reload, weight_loader, load_state_dict,
        # and cache-miss fallback in _get_conv_weights_t.
        layer = _make_gdn_layer(inference_param=False)
        with torch.inference_mode():
            w_t = backend._get_conv_weights_t(layer.attn)
        self.assertTrue(w_t.is_inference())
        orig_ptr = w_t.data_ptr()

        direct_w = torch.randn(16, 1, 4)
        _model_load_weights_direct(layer, [("conv1d.weight", direct_w)])
        w_after_direct = backend._get_conv_weights_t(layer.attn)
        self.assertIs(w_after_direct, w_t)
        self.assertEqual(w_after_direct.data_ptr(), orig_ptr)
        torch.testing.assert_close(w_after_direct, direct_w.view(16, 4).transpose(0, 1))

        loader_w = torch.randn(16, 1, 4)
        layer.conv1d.weight.weight_loader(layer.conv1d.weight, loader_w)
        w_after_loader = backend._get_conv_weights_t(layer.attn)
        self.assertIs(w_after_loader, w_t)
        self.assertEqual(w_after_loader.data_ptr(), orig_ptr)
        torch.testing.assert_close(w_after_loader, loader_w.view(16, 4).transpose(0, 1))

        sd_w = torch.randn(16, 1, 4)
        layer.load_state_dict({"conv1d.weight": sd_w})
        w_after_sd = backend._get_conv_weights_t(layer.attn)
        self.assertIs(w_after_sd, w_t)
        self.assertEqual(w_after_sd.data_ptr(), orig_ptr)
        torch.testing.assert_close(w_after_sd, sd_w.view(16, 4).transpose(0, 1))

        # Replacing conv_weights triggers _get_conv_weights_t's in-place refresh
        # outside inference_mode() on an inference-tensor cache buffer.
        replaced_w = torch.randn(16, 4)
        layer.attn.conv_weights = replaced_w
        w_after_replace = backend._get_conv_weights_t(layer.attn)
        self.assertIs(w_after_replace, w_t)
        self.assertEqual(w_after_replace.data_ptr(), orig_ptr)
        torch.testing.assert_close(w_after_replace, replaced_w.transpose(0, 1))

        # Case 2: Inference-tensor conv1d.weight must not crash on ._version and
        # must still refresh in-place on direct weight updates.
        layer_inf = _make_gdn_layer(inference_param=True)
        self.assertTrue(layer_inf.conv1d.weight.is_inference())
        with torch.inference_mode():
            w_inf = backend._get_conv_weights_t(layer_inf.attn)
        inf_ptr = w_inf.data_ptr()
        torch.testing.assert_close(
            w_inf, layer_inf.conv1d.weight.view(16, 4).transpose(0, 1)
        )

        new_inf_w = torch.randn(16, 1, 4)
        _model_load_weights_direct(layer_inf, [("conv1d.weight", new_inf_w)])
        w_inf_refreshed = backend._get_conv_weights_t(layer_inf.attn)
        self.assertIs(w_inf_refreshed, w_inf)
        self.assertEqual(w_inf_refreshed.data_ptr(), inf_ptr)
        torch.testing.assert_close(
            w_inf_refreshed, new_inf_w.view(16, 4).transpose(0, 1)
        )

    def test_prefill_can_run_omits_norm_kwargs_on_legacy_wheel(self):
        from sglang.srt.hardware_backend.npu.attention import ascend_gdn_backend as mod

        seen_kwargs = []

        def legacy_can_run(
            mixed_qkv, a, b, A_log, dt_bias, ssm, cache_idx, qsl, nk, nv
        ):
            seen_kwargs.append((nk, nv))
            return False

        backend = mod.AscendGDNAttnBackend.__new__(mod.AscendGDNAttnBackend)
        backend.graph_mode = False
        backend._gdn_tl_chunk_meta = (torch.zeros(1), torch.zeros(1), 1, 2)
        backend.state_layer_indices = {0: 0}
        backend.forward_metadata = SimpleNamespace(
            mamba_cache_indices=torch.tensor([0], dtype=torch.int32),
            query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
            has_mamba_track_mask=False,
        )
        ssm_states = torch.zeros(2, 2, 128, 128, dtype=torch.float32)
        conv_states = torch.zeros(2, 4, 512, dtype=torch.bfloat16)
        backend.state_layer_cache = lambda _lid: SimpleNamespace(
            conv=[conv_states], temporal=ssm_states
        )
        layer = SimpleNamespace(
            layer_id=0,
            num_q_heads=1,
            num_k_heads=1,
            num_v_heads=2,
            head_q_dim=128,
            head_k_dim=128,
            head_v_dim=128,
            q_dim=128,
            k_dim=128,
            v_dim=256,
            conv_weights=torch.zeros(512, 4, dtype=torch.bfloat16),
            bias=None,
            activation="silu",
            A_log=torch.zeros(2, dtype=torch.float32),
            dt_bias=torch.zeros(2, dtype=torch.bfloat16),
        )
        fb = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            num_token_non_padded=None,
            extend_prefix_lens=torch.zeros(1, dtype=torch.int32),
        )
        mixed_qkv = torch.zeros(2, 512, dtype=torch.bfloat16)
        a = torch.zeros(2, 2, dtype=torch.bfloat16)
        b = torch.zeros(2, 2, dtype=torch.bfloat16)

        with (
            patch.object(mod, "tilelang_fused_gdn_prefill_enabled", return_value=True),
            patch.object(mod, "_PREFILL_SUPPORTS_NORM", False),
            patch.object(mod, "_PREFILL_CAN_RUN_SUPPORTS_NORM", False),
            patch.object(mod, "_can_run_fused_gdn_prefill", legacy_can_run),
            patch.object(mod, "causal_conv1d", return_value=mixed_qkv),
            patch.object(
                mod,
                "fused_gdn_gating",
                return_value=(torch.zeros(2, 2), torch.zeros(2, 2)),
            ),
            patch.object(
                backend,
                "chunk_gdn",
                return_value=(torch.zeros(2, 2, 128), None, None),
            ),
        ):
            backend.forward_extend(layer, fb, mixed_qkv, a, b)
        self.assertEqual(seen_kwargs, [(1, 2)])


if __name__ == "__main__":
    unittest.main()
