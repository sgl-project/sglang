import re
import unittest

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.dots_note_omni import DotsNoteOmniProcessor
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=9, stage="nightly", runner_config="cpu-intel-ut")

# The dots.note chat template renders a video content part as this single token.
_VIDEO_PLACEHOLDER = "<|video_pad|>"


class _FakeMultimodalTokens:
    _pattern = re.compile(r"(<image>|<audio>)")

    def get_combined_regex(self):
        return self._pattern

    def get_modality_of_token(self, token):
        return {
            "<image>": Modality.IMAGE,
            "<audio>": Modality.AUDIO,
        }.get(token)


class TestDotsNoteOmniVideoMixing(CustomTestCase):
    def setUp(self):
        self.processor = DotsNoteOmniProcessor.__new__(DotsNoteOmniProcessor)
        self.processor.image_start_token = ""
        self.processor.image_token = "<image>"
        self.processor.image_end_token = ""
        self.processor.audio_start_token = ""
        self.processor.audio_token = "<audio>"
        self.processor.audio_end_token = ""
        self.processor.mm_tokens = _FakeMultimodalTokens()
        self.processor.video_placeholder_regex = re.compile(
            re.escape(_VIDEO_PLACEHOLDER)
        )

    def test_multiple_videos_and_native_media_keep_prompt_order(self):
        prompt = f"{_VIDEO_PLACEHOLDER}<image>between{_VIDEO_PLACEHOLDER}question"
        all_video_media = {}
        contents = [
            [
                {"type": "image_url", "image_url": {"url": "video-0-frame"}},
                {"type": "text", "text": "question"},
            ],
            [
                {"type": "audio_url", "audio_url": {"url": "video-1-audio"}},
                {"type": "text", "text": "question"},
            ],
        ]

        for index, content in enumerate(contents):
            prompt, video_media = self.processor._render_video_content(
                prompt, "question", index, content
            )
            all_video_media.update(video_media)

        prompt, images, audios = self.processor._merge_video_media(
            prompt,
            image_data=["native-image"],
            audio_data=None,
            video_media=all_video_media,
        )

        self.assertEqual(prompt, "<image><image>between<audio>question")
        self.assertEqual(images, ["video-0-frame", "native-image"])
        self.assertEqual(audios, ["video-1-audio"])


if __name__ == "__main__":
    unittest.main()
