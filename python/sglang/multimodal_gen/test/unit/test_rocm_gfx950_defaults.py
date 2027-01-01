# SPDX-License-Identifier: Apache-2.0
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch


class TestRocmGfx950Defaults(unittest.TestCase):
    """Unit tests for gfx950 hybrid MHA v4, NHWC FP32 Wan VAE, and MI355X QKV dispatch."""

    def test_tail_split_chunks_and_max_split_rows_gate(self):
        from sglang.multimodal_gen.runtime.layers.attention.backends import (
            aiter as backend,
        )

        device = torch.device("cpu")
        with mock.patch.object(backend, "_num_cus", return_value=256):
            # 18900 rows, H=4 -> 1 wave (64*256=16384 full rows), tail=2516 > 2048 -> None
            # (falls through to native mha_v4 kv_splits="auto").
            self.assertEqual(backend._tail_split_chunks(18900, 4, device), 4)
            self.assertIsNone(backend._tail_split_rows(18900, 4, 128, device))
            # 37888 rows, H=7 -> 4 waves (146*256=37376 full rows), tail=512 <= 2048 -> split!
            self.assertEqual(backend._tail_split_chunks(37888, 7, device), 16)
            self.assertEqual(backend._tail_split_rows(37888, 7, 128, device), 146 * 256)
            # 75600 rows, H=10 -> rem=144 (>96) -> None
            self.assertIsNone(backend._tail_split_rows(75600, 10, 128, device))
            # 75600 rows, H=20 -> 23 waves (294*256=75264 full rows), tail=336 <= 2048 -> split!
            self.assertEqual(backend._tail_split_chunks(75600, 20, device), 8)
            self.assertEqual(
                backend._tail_split_rows(75600, 20, 128, device),
                23 * 256 // 20 * 256,
            )
            # Non-power-of-two head_dim stays disabled
            self.assertIsNone(backend._tail_split_rows(75600, 20, 72, device))

    def test_flash_hybrid_kv_splits_auto_dispatch(self):
        from sglang.multimodal_gen.runtime.layers.attention.backends import (
            aiter as backend,
        )

        calls = {}

        def _fake_mha_v4(q, k, v, qf, kf, vf, **kwargs):
            calls["mha_v4"] = (qf, kf, vf, kwargs)
            return torch.zeros_like(q)

        def _fake_packed(q, k, v, scale, out=None, return_lse=False):
            calls["packed"] = (scale, return_lse)
            o = torch.zeros_like(q)
            return (o, torch.zeros((q.shape[0], q.shape[2], q.shape[1]))) if return_lse else o

        fake_mod = SimpleNamespace(
            AttentionFormat=SimpleNamespace(BF16="BF16"),
            mha_v4=_fake_mha_v4,
        )
        q = torch.randn(1, 32, 4, 128, dtype=torch.bfloat16)
        k = torch.randn(1, 32, 4, 128, dtype=torch.bfloat16)
        v = torch.randn(1, 32, 4, 128, dtype=torch.bfloat16)

        with (
            mock.patch.object(backend, "_MHA_V4", fake_mod),
            mock.patch.object(backend, "_mha_v4_bf16_packed", side_effect=_fake_packed),
        ):
            # Contiguous + kv_splits="auto" + return_lse=False -> direct mha_v4
            backend._flash(q, k, v, 0.125, return_lse=False, kv_splits="auto")
            self.assertIn("mha_v4", calls)
            self.assertEqual(calls["mha_v4"][3]["kv_splits"], "auto")
            self.assertNotIn("packed", calls)

            # Non-contiguous q -> falls back to _mha_v4_bf16_packed
            calls.clear()
            q_nc = q.transpose(1, 2).contiguous().transpose(1, 2)
            backend._flash(q_nc, k, v, 0.125, return_lse=False, kv_splits="auto")
            self.assertIn("packed", calls)
            self.assertNotIn("mha_v4", calls)

            # return_lse=True -> falls back to _mha_v4_bf16_packed
            calls.clear()
            backend._flash(q, k, v, 0.125, return_lse=True, kv_splits="auto")
            self.assertIn("packed", calls)
            self.assertNotIn("mha_v4", calls)

    def test_encode_while_decoding_discard_returned_frames_flag(self):
        from sglang.multimodal_gen.runtime.pipelines_core.stages.encode_while_decoding import (
            EncodeWhileDecoding,
        )

        self.assertTrue(EncodeWhileDecoding.discard_returned_frames)

    def test_rocm_optimize_vae_enables_nhwc_and_wan_opt_on_gfx950(self):
        from sglang.multimodal_gen.runtime.platforms import rocm as rocm_mod

        fake_vae = torch.nn.Identity()
        seen = {}

        def _fake_opt_wan(vae):
            seen["wan"] = True
            return vae

        def _fake_opt_qwen(vae):
            seen["qwen"] = True
            return vae

        env = {k: v for k, v in os.environ.items() if k != "PYTORCH_MIOPEN_SUGGEST_NHWC"}
        with (
            mock.patch.dict(os.environ, env, clear=True),
            mock.patch.object(rocm_mod, "is_gfx95_supported", return_value=True),
            mock.patch.object(rocm_mod, "is_gfx1250_supported", return_value=False),
            mock.patch(
                "sglang.multimodal_gen.runtime.models.vaes.wan_vae_cuda_opt.maybe_optimize_wan_vae",
                side_effect=_fake_opt_wan,
            ),
            mock.patch(
                "sglang.multimodal_gen.runtime.models.vaes.wan_vae_cuda_opt.maybe_optimize_qwen_image_vae",
                side_effect=_fake_opt_qwen,
            ),
        ):
            rocm_mod.RocmPlatform.optimize_vae(fake_vae)
            self.assertEqual(os.environ.get("PYTORCH_MIOPEN_SUGGEST_NHWC"), "1")
            self.assertTrue(seen.get("wan"))
            self.assertTrue(seen.get("qwen"))

    def test_is_mi355_device_dispatch(self):
        from sglang.multimodal_gen.runtime.models.dits import wanvideo

        wanvideo._is_mi355_device.cache_clear()
        with (
            mock.patch.object(wanvideo, "_is_rocm", True),
            mock.patch.object(
                torch.cuda,
                "get_device_name",
                return_value="AMD Instinct MI355X",
            ),
        ):
            self.assertTrue(wanvideo._is_mi355_device(0))

        wanvideo._is_mi355_device.cache_clear()
        with (
            mock.patch.object(wanvideo, "_is_rocm", True),
            mock.patch.object(
                torch.cuda,
                "get_device_name",
                return_value="AMD Instinct MI350X",
            ),
        ):
            self.assertFalse(wanvideo._is_mi355_device(0))
        wanvideo._is_mi355_device.cache_clear()


if __name__ == "__main__":
    unittest.main()
