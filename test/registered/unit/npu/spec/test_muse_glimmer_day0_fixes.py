"""Regression tests for Ascend NPU Muse Glimmer 1.5 Day-0 bring-up fixes.

Covers lazy PyAV container counting/slicing/budget enforcement and NPU 4D NHD
prefix-valid KV cache writes across both FIA and paged layouts.
"""

from __future__ import annotations

import io
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch

from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=15, suite="extra-a-test-npu")

_IS_NPU = is_npu()


class TestMuseGlimmerDay0Bringup(unittest.TestCase):
    def test_pyav_real_mkv_counting_slicing_and_budget(self):
        """Test _PyAVVideoReader against a real in-memory Matroska video
        (where stream.frames == 0), verifying exact frame count, slice indexing,
        negative indexing, and decoded-byte budget enforcement before alloc."""
        from sglang.srt.utils.video_decoder import _PyAVVideoReader

        try:
            import av
        except ImportError:
            self.skipTest("PyAV (av) not installed")

        buf = io.BytesIO()
        num_frames = 12
        h, w = 64, 64
        with av.open(buf, mode="w", format="matroska") as out_c:
            stream = out_c.add_stream("mpeg4", rate=24)
            stream.width = w
            stream.height = h
            stream.pix_fmt = "yuv420p"
            for i in range(num_frames):
                arr = np.full((h, w, 3), i * 20, dtype=np.uint8)
                frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
                for pkt in stream.encode(frame):
                    out_c.mux(pkt)
            for pkt in stream.encode():
                out_c.mux(pkt)
        mkv_bytes = buf.getvalue()

        reader = _PyAVVideoReader(mkv_bytes)
        self.assertEqual(len(reader), num_frames)
        self.assertEqual(reader.frame_shape, (h, w))

        first_two = reader[:2]
        self.assertEqual(first_two.shape, (2, h, w, 3))
        last_frame = reader[-1]
        self.assertEqual(last_frame.shape, (h, w, 3))
        self.assertGreater(int(last_frame.mean()), int(first_two[0].mean()))

        with mock.patch(
            "sglang.srt.multimodal.media_budget.check_decoded_bytes",
            side_effect=ValueError("media budget exceeded"),
        ) as mocked_check:
            with self.assertRaisesRegex(ValueError, "media budget exceeded"):
                reader.get_batch([0, 1, 2, 3])
            mocked_check.assert_called_once_with(h * w * 3 * 4)

    @unittest.skipUnless(_IS_NPU, "Requires Ascend NPU")
    def test_prefix_valid_kv_store_paged_and_fia_with_canary(self):
        """Test _set_mha_kv_buffer_prefix_valid with both page_size=1 (FIA) and
        page_size=128 (non-FIA 4D [pages, page_size, H, D]) and verify a
        neighboring layer canary is never corrupted."""
        from sglang.srt.mem_cache.memory_pool import _set_mha_kv_buffer_prefix_valid

        head_num, head_dim = 4, 128
        for page_size, use_fia in ((1, True), (128, True), (128, False)):
            with self.subTest(page_size=page_size, use_fia=use_fia):
                num_pages = max(6, 520 // page_size + 1)
                total_slots = num_pages * page_size
                backing_k = torch.full(
                    (2, num_pages, page_size, head_num, head_dim),
                    -7.0,
                    dtype=torch.bfloat16,
                    device="npu",
                )
                backing_v = torch.full_like(backing_k, -9.0)
                if use_fia:
                    k_buf = [
                        backing_k[i].view(-1, 1, head_num, head_dim) for i in range(2)
                    ]
                    v_buf = [
                        backing_v[i].view(-1, 1, head_num, head_dim) for i in range(2)
                    ]
                else:
                    k_buf = backing_k
                    v_buf = backing_v

                pool = SimpleNamespace(
                    start_layer=0,
                    k_buffer=k_buf,
                    v_buffer=v_buf,
                    dtype=torch.bfloat16,
                    store_dtype=torch.bfloat16,
                    head_num=head_num,
                    head_dim=head_dim,
                    row_dim=head_num * head_dim,
                    v_row_dim=head_num * head_dim,
                    page_size=page_size,
                    use_hnd=False,
                )
                layer = SimpleNamespace(layer_id=0)
                bs, block = 3, 4
                loc_2d = torch.tensor(
                    [
                        [1, 2, 3, 4],
                        [127, 128, 129, 256],
                        [383, 384, 511, 512],
                    ],
                    dtype=torch.int64,
                    device="npu",
                )
                if total_slots <= 512:
                    loc_2d = loc_2d % (total_slots - 1) + 1
                commit_lens = torch.tensor([0, 3, 2], dtype=torch.int32, device="npu")
                src_k = (
                    torch.arange(
                        bs * block * head_num * head_dim,
                        dtype=torch.float32,
                        device="npu",
                    )
                    .view(bs * block, head_num, head_dim)
                    .to(torch.bfloat16)
                )
                src_v = -src_k

                _set_mha_kv_buffer_prefix_valid(
                    pool, layer, loc_2d, commit_lens, src_k, src_v
                )
                torch.npu.synchronize()

                self.assertTrue(torch.all(backing_k[1] == -7.0).item())
                self.assertTrue(torch.all(backing_v[1] == -9.0).item())

                flat_k = backing_k[0].view(-1, head_num, head_dim).cpu()
                flat_v = backing_v[0].view(-1, head_num, head_dim).cpu()
                src_k_cpu = src_k.cpu()
                src_v_cpu = src_v.cpu()
                loc_cpu = loc_2d.cpu().tolist()
                cl_cpu = commit_lens.cpu().tolist()
                written = set()
                for b in range(bs):
                    for r in range(block):
                        loc = loc_cpu[b][r]
                        src_row = b * block + r
                        if r < cl_cpu[b]:
                            written.add(loc)
                            torch.testing.assert_close(
                                flat_k[loc], src_k_cpu[src_row], rtol=0, atol=0
                            )
                            torch.testing.assert_close(
                                flat_v[loc], src_v_cpu[src_row], rtol=0, atol=0
                            )
                for b in range(bs):
                    for r in range(cl_cpu[b], block):
                        loc = loc_cpu[b][r]
                        if loc not in written:
                            self.assertTrue(torch.all(flat_k[loc] == -7.0).item())
                            self.assertTrue(torch.all(flat_v[loc] == -9.0).item())


if __name__ == "__main__":
    unittest.main()
