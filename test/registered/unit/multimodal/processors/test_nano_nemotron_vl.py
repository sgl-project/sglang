import unittest
from unittest.mock import patch

from sglang.srt.multimodal.processors import nano_nemotron_vl
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class FakeVideo:
    avg_fps = 2

    def get_frames_at(self, frames):
        return [f"frame-{frame}" for frame in frames]


class TestNanoNemotronVLVideoParsing(unittest.TestCase):
    def test_parse_video_preserves_static_default_call(self):
        calls = []

        def sample_video_frames(video, *, desired_fps, max_frames):
            calls.append((video, desired_fps, max_frames))
            return [0, 2]

        video = FakeVideo()

        with patch.object(nano_nemotron_vl, "sample_video_frames", sample_video_frames):
            video_array, timestamps = (
                nano_nemotron_vl.NanoNemotronVLImageProcessor.parse_video(video)
            )

        self.assertEqual(
            calls, [(video, nano_nemotron_vl.DESIRED_FPS, nano_nemotron_vl.MAX_FRAMES)]
        )
        self.assertEqual(video_array, ["frame-0", "frame-2"])
        self.assertEqual(timestamps, [0.0, 1.0])

    def test_parse_video_accepts_configured_sampling_values(self):
        calls = []

        def sample_video_frames(video, *, desired_fps, max_frames):
            calls.append((desired_fps, max_frames))
            return [1]

        with patch.object(nano_nemotron_vl, "sample_video_frames", sample_video_frames):
            video_array, timestamps = (
                nano_nemotron_vl.NanoNemotronVLImageProcessor.parse_video(
                    FakeVideo(), desired_fps=7, max_frames=9
                )
            )

        self.assertEqual(calls, [(7, 9)])
        self.assertEqual(video_array, ["frame-1"])
        self.assertEqual(timestamps, [0.5])


if __name__ == "__main__":
    unittest.main()
