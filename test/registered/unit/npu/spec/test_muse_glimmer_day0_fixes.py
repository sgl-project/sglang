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

        # Verify ascending scalar accesses reuse a single PyAV decode pass
        # and every bytes open enforces protocol_whitelist="data".
        open_calls = []
        real_open = av.open

        def _spy_open(*args, **kwargs):
            open_calls.append(kwargs.get("options"))
            return real_open(*args, **kwargs)

        with mock.patch("av.open", side_effect=_spy_open):
            reader2 = _PyAVVideoReader(mkv_bytes)
            init_opens = len(open_calls)
            self.assertGreaterEqual(init_opens, 1)
            self.assertTrue(
                all(opt == {"protocol_whitelist": "data"} for opt in open_calls)
            )

            expected_batch = reader2.get_batch([0, 3, 7, 11])
            self.assertEqual(len(open_calls), init_opens + 1)
            self.assertEqual(open_calls[-1], {"protocol_whitelist": "data"})

            # Ascending scalar reads + repeat of last index should open once total.
            opens_before_seq = len(open_calls)
            seq_frames = [reader2[i] for i in (0, 3, 7, 11, 11)]
            self.assertEqual(len(open_calls), opens_before_seq + 1)
            self.assertEqual(open_calls[-1], {"protocol_whitelist": "data"})
            for k in range(4):
                np.testing.assert_array_equal(seq_frames[k], expected_batch[k])
            np.testing.assert_array_equal(seq_frames[4], expected_batch[3])

            # Backward scalar read reopens cleanly with the same protocol whitelist.
            back_frame = reader2[0]
            self.assertEqual(len(open_calls), opens_before_seq + 2)
            self.assertEqual(open_calls[-1], {"protocol_whitelist": "data"})
            np.testing.assert_array_equal(back_frame, expected_batch[0])
            reader2.close()

        reader.close()

    def test_pyav_protocol_whitelist_and_muse_video_batching(self):
        """Verify bytes vs file-path protocol_whitelist and that muse_spark_omni
        batches VideoDecoderWrapper reads through get_frames_at()."""
        from sglang.srt.multimodal.processors.muse_spark_omni import _video_frames
        from sglang.srt.utils.video_decoder import (
            VideoDecoderWrapper,
            _PyAVVideoReader,
        )

        # Fake PyAV container that hits both metadata open and shape-fallback open.
        recorded_options = []

        class _FakeFrame:
            def __init__(self, val):
                self.height = 4
                self.width = 4
                self._val = val

            def to_ndarray(self, format="rgb24"):
                return np.full((4, 4, 3), self._val, dtype=np.uint8)

        class _FakeContainer:
            def __init__(self):
                stream = SimpleNamespace(
                    average_rate=24,
                    base_rate=24,
                    frames=4,
                    codec_context=SimpleNamespace(height=0, width=0),
                )
                self.streams = SimpleNamespace(video=[stream])

            def decode(self, stream):
                return iter([_FakeFrame(i) for i in range(4)])

            def close(self):
                pass

            def __enter__(self):
                return self

            def __exit__(self, *args):
                self.close()

        def _fake_open(src, options=None):
            recorded_options.append(options)
            return _FakeContainer()

        fake_av = SimpleNamespace(open=_fake_open)
        with mock.patch.dict("sys.modules", {"av": fake_av}):
            r_bytes = _PyAVVideoReader(b"fake-bytes")
            _ = r_bytes.get_batch([0, 2])
            _ = r_bytes[1]
            r_bytes.close()
            # 1 metadata probe + 1 shape fallback + 1 get_batch + 1 scalar open
            self.assertEqual(len(recorded_options), 4)
            self.assertTrue(
                all(opt == {"protocol_whitelist": "data"} for opt in recorded_options)
            )

            recorded_options.clear()
            r_path = _PyAVVideoReader("/tmp/fake.mp4")
            _ = r_path.get_batch([0])
            r_path.close()
            self.assertTrue(all(opt == {} for opt in recorded_options))

        # Verify muse_spark_omni._video_frames batches via get_frames_at().
        class _FakeWrapper(VideoDecoderWrapper):
            def __init__(self):
                self.batch_calls = []

            def __len__(self):
                return 8

            @property
            def avg_fps(self):
                return 2.0

            def __getitem__(self, idx):
                raise AssertionError("scalar __getitem__ should not be called")

            def get_frames_at(self, indices):
                self.batch_calls.append(list(indices))
                return np.zeros((len(indices), 4, 4, 3), dtype=np.uint8)

            def close(self):
                pass

        wrapper = _FakeWrapper()
        cfg = SimpleNamespace(
            frame_factor=2,
            patch_temporal=2,
            sampling_fps=1.0,
            num_frames_per_video=4,
            use_gpu_preprocess=False,
        )
        frames, timestamps = _video_frames(wrapper, cfg)
        self.assertEqual(len(wrapper.batch_calls), 1)
        self.assertEqual(len(wrapper.batch_calls[0]), 4)
        self.assertEqual(len(frames), 4)
        self.assertEqual(len(timestamps), 4)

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
