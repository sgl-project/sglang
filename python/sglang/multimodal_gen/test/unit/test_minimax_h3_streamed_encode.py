# SPDX-License-Identifier: Apache-2.0
"""Encoding MiniMax-H3 video while it decodes must not change the MP4."""

import os
import subprocess
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.multimodal_gen.runtime.entrypoints.utils import (
    CudaVideoEncoder,
    _try_save_cuda_video_direct,
)
from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_video_vae import (
    AutoencoderKLLegacy,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages.decoding import (
    MiniMaxH3DecodingStage,
)
from sglang.test.test_utils import CustomTestCase

FPS = 24
SAMPLE_RATE = 24000


def _temporal_vae() -> AutoencoderKLLegacy:
    """The released temporal chunking, with each clip decoded by repetition."""
    vae = AutoencoderKLLegacy.__new__(AutoencoderKLLegacy)
    torch.nn.Module.__init__(vae)
    vae.vae_ratio = 16
    vae.vae_ratio_t = 4
    vae.use_3d_conv = True
    vae.transform = None
    vae.transform_rev = None
    vae.transform_rev_inplace = None
    vae.setup_forward(clip_length=17, token_drop=3)
    vae._adaptive_decode = lambda clip_z: clip_z.repeat_interleave(4, dim=2)
    return vae.eval()


class TestDecodeHandsOutFinishedFrames(CustomTestCase):
    def test_finished_callbacks_preserve_the_decode_buffer_for_fallback(self):
        for device in ("cpu", "cuda"):
            for stream_cat in ("1", "0"):
                with (
                    self.subTest(device=device, stream_cat=stream_cat),
                    mock.patch.dict(
                        os.environ,
                        {"MINIMAX_H3_VAE_DECODER_STREAM_TEMPORAL_CAT": stream_cat},
                    ),
                ):
                    vae = _temporal_vae()
                    latents = torch.randn(1, 3, 31, 2, 2, device=device)
                    expected_decode = vae.decode_base(latents)
                    batch = SimpleNamespace(extra={})
                    parts = []

                    def finish_frames(frames):
                        parts.append(
                            MiniMaxH3DecodingStage._finish_visual_frames(
                                batch, vae, frames, batch_size=1
                            )
                        )

                    decoded = vae.decode_base(latents, on_frames=finish_frames)
                    torch.testing.assert_close(decoded, expected_decode, rtol=0, atol=0)
                    expected_output = vae.processor.revert_tensor(expected_decode)
                    torch.testing.assert_close(
                        torch.cat(parts, dim=2), expected_output, rtol=0, atol=0
                    )
                    fallback = MiniMaxH3DecodingStage._finish_visual_frames(
                        batch, vae, decoded, batch_size=1, runtime_owned=True
                    )
                    torch.testing.assert_close(
                        fallback, expected_output, rtol=0, atol=0
                    )

    def test_every_frame_arrives_once_in_order_and_final(self):
        vae = _temporal_vae()
        latents = torch.randn(1, 3, 31, 2, 2)
        for stream_cat in ("1", "0"):
            with (
                self.subTest(stream_cat=stream_cat),
                mock.patch.dict(
                    os.environ,
                    {"MINIMAX_H3_VAE_DECODER_STREAM_TEMPORAL_CAT": stream_cat},
                ),
            ):
                parts = []
                video = vae.decode_base(
                    latents, on_frames=lambda frames: parts.append(frames.clone())
                )
                self.assertTrue(torch.equal(torch.cat(parts, dim=2), video))
                self.assertEqual(len(parts) > 1, stream_cat == "1")

    def test_trimmed_decodes_refuse_the_callback(self):
        with self.assertRaises(ValueError):
            _temporal_vae().decode_base(
                torch.randn(1, 3, 31, 2, 2), frame_num=100, on_frames=print
            )


@unittest.skipUnless(condition=torch.cuda.is_available(), reason="needs CUDA")
class TestStreamedEncode(CustomTestCase):
    @staticmethod
    def _video(height: int, width: int) -> torch.Tensor:
        generator = torch.Generator(device="cuda").manual_seed(0)
        return torch.rand(3, 30, height, width, device="cuda", generator=generator)

    def test_writes_in_pieces_match_the_one_shot_save(self):
        audio = torch.sin(torch.arange(2 * 2 * SAMPLE_RATE) / 7).reshape(2, -1)
        # 70x90 is not a macroblock multiple, so it also covers the scale filter
        for height, width, with_audio in ((64, 96, False), (70, 90, True)):
            video = self._video(height, width)
            sample_audio = audio if with_audio else None
            sample_rate = SAMPLE_RATE if with_audio else None
            with (
                self.subTest(size=(height, width)),
                tempfile.TemporaryDirectory() as tmp,
            ):
                one_shot, streamed = (
                    Path(tmp, "one_shot.mp4"),
                    Path(tmp, "streamed.mp4"),
                )
                self.assertTrue(
                    _try_save_cuda_video_direct(
                        save_file_path=str(one_shot),
                        sample=(video, sample_audio) if with_audio else video,
                        fps=FPS,
                        audio_sample_rate=sample_rate,
                        output_compression=None,
                    )
                )
                encoder = CudaVideoEncoder.open(
                    str(streamed),
                    device=video.device,
                    height=height,
                    width=width,
                    fps=FPS,
                    num_frames=video.shape[1],
                    audio=sample_audio,
                    audio_sample_rate=sample_rate,
                    max_queued_frames=64,
                )
                for start, end in ((0, 1), (1, 6), (6, 25), (25, 30)):
                    encoder.write(video[:, start:end])
                encoder.close()
                self.assertEqual(one_shot.read_bytes(), streamed.read_bytes())

    def test_deferred_audio_gives_the_same_mp4(self):
        """Audio handed over as a callable starts ffmpeg from the writer thread
        once it returns; frames written before then wait in the queue."""
        audio = torch.sin(torch.arange(2 * 2 * SAMPLE_RATE) / 7).reshape(2, -1)
        video = self._video(64, 96)
        with tempfile.TemporaryDirectory() as tmp:
            paths = {}
            for deferred in (False, True):
                paths[deferred] = Path(tmp, f"deferred_{deferred}.mp4")
                ready = threading.Event()

                def late_audio():
                    ready.wait()
                    return audio

                encoder = CudaVideoEncoder.open(
                    str(paths[deferred]),
                    device=video.device,
                    height=64,
                    width=96,
                    fps=FPS,
                    num_frames=video.shape[1],
                    audio=late_audio if deferred else audio,
                    audio_sample_rate=SAMPLE_RATE,
                    max_queued_frames=64,
                )
                encoder.write(video[:, :10])
                self.assertEqual(encoder._process is None, deferred)
                ready.set()
                encoder.write(video[:, 10:])
                encoder.close()
            self.assertEqual(paths[False].read_bytes(), paths[True].read_bytes())

    def test_failed_deferred_audio_leaves_no_file(self):
        video = self._video(64, 96)

        def failing_audio():
            raise RuntimeError("audio decode failed")

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "clip.mp4")
            encoder = CudaVideoEncoder.open(
                str(path),
                device=video.device,
                height=64,
                width=96,
                fps=FPS,
                num_frames=video.shape[1],
                audio=failing_audio,
                audio_sample_rate=SAMPLE_RATE,
                max_queued_frames=64,
            )
            try:
                encoder.write(video)
            except RuntimeError:
                pass
            with self.assertRaises(RuntimeError):
                encoder.close()
            self.assertIsNone(encoder._process)
            self.assertFalse(path.exists())

    def test_concurrent_encodes_both_finish(self):
        # only one staging buffer is cached, so the other one is closed on release
        video = self._video(64, 96)
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp, f"clip_{i}.mp4") for i in range(2)]
            encoders = [
                CudaVideoEncoder.open(
                    str(path),
                    device=video.device,
                    height=64,
                    width=96,
                    fps=FPS,
                    num_frames=video.shape[1],
                )
                for path in paths
            ]
            for encoder in encoders:
                encoder.write(video)
            for encoder in encoders:
                encoder.close()
            self.assertEqual(paths[0].read_bytes(), paths[1].read_bytes())

    def test_staging_buffer_serves_smaller_frames(self):
        from sglang.multimodal_gen.runtime.entrypoints import utils

        utils._close_cached_cuda_video_buffer()
        with utils._acquire_cuda_video_buffer((4, 100)) as (array, rows):
            address = array.ctypes.data
            self.assertTrue(rows.is_pinned())
        with utils._acquire_cuda_video_buffer((3, 50)) as (array, rows):
            self.assertEqual((array.shape, tuple(rows.shape)), ((3, 50), (3, 50)))
            self.assertEqual(array.ctypes.data, address)
            self.assertEqual(rows.data_ptr(), address)
        utils._close_cached_cuda_video_buffer()

    def test_cuda_video_encoder_works_without_memfd_create(self):
        import os

        from sglang.multimodal_gen.runtime.entrypoints import utils

        video = self._video(64, 96)
        utils._close_cached_cuda_video_buffer()
        had_memfd = hasattr(os, "memfd_create")
        orig_memfd = getattr(os, "memfd_create", None)
        try:
            if had_memfd:
                delattr(os, "memfd_create")
            with tempfile.TemporaryDirectory() as tmp:
                path = Path(tmp, "no_memfd.mp4")
                encoder = CudaVideoEncoder.open(
                    str(path),
                    device=video.device,
                    height=64,
                    width=96,
                    fps=FPS,
                    num_frames=video.shape[1],
                )
                self.assertIsNotNone(encoder)
                encoder.write(video)
                encoder.close()
                self.assertTrue(path.exists() and path.stat().st_size > 0)
        finally:
            if had_memfd:
                os.memfd_create = orig_memfd
            utils._close_cached_cuda_video_buffer()

    def test_a_failed_encode_leaves_no_file(self):
        video = self._video(64, 96)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "clip.mp4")
            encoder = CudaVideoEncoder.open(
                str(path),
                device=video.device,
                height=64,
                width=96,
                fps=FPS,
                num_frames=video.shape[1],
            )
            encoder.write(video[:, :10])
            encoder._process.kill()
            encoder._process.wait()
            try:
                encoder.write(video[:, 10:])
            except RuntimeError:
                pass
            with self.assertRaises((RuntimeError, subprocess.CalledProcessError)):
                encoder.close()
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main(verbosity=3)
