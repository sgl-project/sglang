import sys
import unittest
from collections import namedtuple
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_common.amd import deepseek_v41_mega_mhc as mega
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_HC = namedtuple("Hc", "cfg fn scale base norm gfx1250_mega_mhc")
_HIDDEN = 5120


def _hc(packed=None):
    # No HIP device is needed to exercise the metadata checks and packed ABI.
    fn = torch.empty(24, 4 * _HIDDEN)
    landing = SimpleNamespace(
        is_cuda=True,
        device=fn.device,
        dtype=fn.dtype,
        shape=fn.shape,
        is_contiguous=fn.is_contiguous,
        data_ptr=fn.data_ptr,
    )
    return _HC(
        SimpleNamespace(
            pre_from_prev=True,
            cp_prefill=False,
            hidden=_HIDDEN,
            mult=4,
            sinkhorn_iters=20,
            rms_eps=1e-6,
            eps=1e-6,
        ),
        landing,
        torch.ones(3),
        torch.zeros(24),
        SimpleNamespace(
            variance_epsilon=1e-6,
            weight=torch.ones(_HIDDEN, dtype=torch.bfloat16),
            cast_x_before_out_mul=False,
            variance_size_override=None,
        ),
        packed,
    )


class TestGfx1250MegaMHC(unittest.TestCase):
    def setUp(self):
        self.flags = SimpleNamespace(
            prefill_graph_replay=False, sp_active=False, attn_input_scattered=False
        )
        self.batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            attn_cp_metadata=None,
            attn_tp_sequence_sharded=False,
            batch_size=2,
            extend_num_tokens=8192,
            global_num_token_non_padded_cpu=8192,
            extend_seq_lens_cpu=[2048, 6144],
            extend_prefix_lens_cpu=[0, 0],
            extend_is_final_cpu=[True, True],
        )

    def test_prefill_eager_unpadded_full_prompts(self):
        self.assertTrue(mega.prefill_batch_supported(self.batch, 8192, self.flags))
        self.assertFalse(mega.prefill_batch_supported(self.batch, 8193, self.flags))
        for field, value in (
            ("forward_mode", ForwardMode.MIXED),
            ("attn_tp_sequence_sharded", True),
            ("extend_prefix_lens_cpu", [0, 1]),
            ("extend_is_final_cpu", [True, False]),
            ("extend_seq_lens_cpu", [0, 8192]),
        ):
            with self.subTest(field=field), patch.object(self.batch, field, value):
                self.assertFalse(
                    mega.prefill_batch_supported(self.batch, 8192, self.flags)
                )
        with patch.object(self.flags, "prefill_graph_replay", True):
            self.assertFalse(mega.prefill_batch_supported(self.batch, 8192, self.flags))

    def test_verify_and_draft_require_verify_mode_and_local_rows(self):
        for mode in (ForwardMode.EXTEND, ForwardMode.IDLE, ForwardMode.DECODE):
            with (
                self.subTest(mode=mode),
                patch.object(self.batch, "forward_mode", mode),
            ):
                self.assertFalse(mega.verify_batch_supported(self.batch, self.flags))
        self.batch.forward_mode = ForwardMode.TARGET_VERIFY
        self.assertTrue(mega.verify_batch_supported(self.batch, self.flags))
        for field in ("attn_input_scattered", "sp_active"):
            with self.subTest(field=field), patch.object(self.flags, field, True):
                self.assertFalse(mega.verify_batch_supported(self.batch, self.flags))
        with patch.object(self.batch, "attn_cp_metadata", object()):
            self.assertFalse(mega.verify_batch_supported(self.batch, self.flags))

    def test_pack_refit_keeps_storage_and_keeps_raw_weights(self):
        hc = _hc()
        values = torch.ones((_HIDDEN // 32, 4, 3, 4, 16, 4), dtype=torch.int32)
        launch, shuffle = Mock(), Mock(return_value=values)
        api = mega.MegaMHC(launch, shuffle)
        bound = mega.pack(hc, api, None)
        self.assertIs(bound.fn, hc.fn)
        shuffle.assert_called_once_with(hc.fn)
        packed = bound.gfx1250_mega_mhc
        self.assertIs(packed.launch, launch)
        addr = packed.fn.data_ptr()
        shuffle.return_value = torch.full_like(values, 3)
        rebound = mega.pack(hc, api, packed)
        self.assertEqual(rebound.gfx1250_mega_mhc.fn.data_ptr(), addr)
        torch.testing.assert_close(packed.fn, shuffle.return_value)

        shuffle.return_value = torch.empty(1, dtype=torch.int32)
        self.assertIsNone(mega.pack(hc, api, None).gfx1250_mega_mhc)
        with self.assertRaisesRegex(RuntimeError, "on refit"):
            mega.pack(hc, api, packed)

        hc.norm.cast_x_before_out_mul = True
        shuffle.reset_mock()
        self.assertIsNone(mega.pack(hc, api, None).gfx1250_mega_mhc)
        shuffle.assert_not_called()

    def test_delayed_seam_uses_carried_pre_and_exports_bf16(self):
        residual = torch.ones((2, 4, _HIDDEN), dtype=torch.bfloat16)
        out = torch.full((2, _HIDDEN), 2, dtype=torch.bfloat16)
        pre = torch.tensor([[0.1, 0.2, 0.3, 0.4]]).repeat(2, 1)
        post = torch.full_like(pre, 0.5)
        comb = torch.eye(4).repeat(2, 1, 1)
        next_pre = torch.ones_like(pre)
        updated = torch.full_like(residual, 2)
        normalized = torch.ones_like(out)
        launch = Mock(
            return_value=(updated, post.unsqueeze(-1), comb, normalized, next_pre)
        )
        weights = torch.empty(1, dtype=torch.int32)
        hc = _hc(mega.PackedMegaMHC(launch, weights))

        seam = mega.run(hc, residual, pre, out, post, comb, post_mult_value=2.0)
        args, kwargs = launch.call_args
        self.assertIs(args[0], residual)
        self.assertIs(args[1], weights)
        self.assertIs(args[9], pre)
        self.assertIs(kwargs["sublayer_out"], out)
        self.assertIs(kwargs["post_layer_mix"], post)
        self.assertIs(kwargs["comb_res_mix"], comb)
        self.assertIs(kwargs["norm_weight"], hc.norm.weight)
        self.assertTrue(kwargs["w_preshuffle_bf16"])
        self.assertEqual(kwargs["out_dtype"], "bf16")
        self.assertIs(seam.residual, updated)
        self.assertIs(seam.normalized, normalized)
        self.assertIs(seam.stats[0], next_pre)
        torch.testing.assert_close(seam.stats[1], post)
        self.assertIs(seam.stats[2], comb)

        launch.reset_mock()
        mega.run(hc, residual, None, post_mult_value=2.0)
        args, kwargs = launch.call_args
        self.assertIsNone(args[9])
        self.assertIsNone(kwargs["sublayer_out"])

    def test_unsupported_activations_never_launch(self):
        residual = torch.ones((2, 4, _HIDDEN), dtype=torch.bfloat16)
        launch = Mock()
        hc = _hc(mega.PackedMegaMHC(launch, torch.empty(1, dtype=torch.int32)))
        for value in (residual[:0], residual.float(), residual[..., ::2]):
            self.assertIsNone(mega.run(hc, value, None, post_mult_value=2.0))
        misaligned = torch.empty(residual.numel() + 1, dtype=torch.bfloat16)[1:]
        self.assertIsNone(
            mega.run(hc, misaligned.view_as(residual), None, post_mult_value=2.0)
        )
        self.assertIsNone(
            mega.run(hc, residual, None, residual[:, 0], post_mult_value=2.0)
        )
        launch.assert_not_called()

    def test_missing_aiter_api_falls_back(self):
        mega.load_aiter.cache_clear()
        self.addCleanup(mega.load_aiter.cache_clear)
        with patch.dict(sys.modules, {"aiter.ops.mega_mhc": None}):
            self.assertIsNone(mega.load_aiter())


if __name__ == "__main__":
    unittest.main()
