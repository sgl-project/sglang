import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
from sglang.test.server_fixtures.mmmu_fixture import MMMUServerBase
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=298, stage="nightly", runner_config="8-gpu-h200")

MIMO_V2_MODEL = "XiaomiMiMo/MiMo-V2.5"
MIMO_V2_OTHER_ARGS = [
    "--tp",
    "8",
    "--attn-dp-size",
    "2",
    "--mm-enable-dp-encoder",
    "--attention-backend",
    "fa3",
    "--mm-attention-backend",
    "fa3",
    "--reasoning-parser",
    "mimo",
    "--enable-hierarchical-cache",
    "--hicache-ratio",
    "1.5",
    "--hicache-mem-layout",
    "page_first_direct",
    "--hicache-io-backend",
    "direct",
]
MIMO_V2_MTP_OTHER_ARGS = MIMO_V2_OTHER_ARGS + [
    "--speculative-algorithm",
    "EAGLE",
    "--speculative-num-steps",
    "3",
    "--speculative-eagle-topk",
    "1",
    "--speculative-num-draft-tokens",
    "4",
    "--enable-multi-layer-eagle",
]


class TestMiMoV2Processor(CustomTestCase):
    def test_video_audio_split_preserves_token_count(self):
        """Video segments must cover every token produced from the full audio track."""
        from sglang.srt.multimodal.processors.mimo_v2 import MiMoProcessor, VideoInput
        from sglang.srt.multimodal.qwen_vl_media_processing import smart_nframes

        processor = MiMoProcessor.from_hf_config(
            SimpleNamespace(vision_config={}), use_video_timestamps=True
        )
        audio = processor.audio_pipeline
        sample_rate = audio.audio_sampling_rate
        # Cover the 1 s repro, an exact token boundary, and a 10 s clip.
        for num_frames, fps in ((25, 25), (8, 10), (30, 3)):
            with self.subTest(num_frames=num_frames, fps=fps):
                nframes = smart_nframes(
                    processor.default_video_processor_kwargs, num_frames, fps
                )
                frames = torch.zeros(nframes, 3, 56, 56)
                indices = torch.linspace(0, num_frames - 1, nframes, dtype=torch.long)
                video = VideoInput(video=(frames, indices / fps))
                _, grid, timestamps, meta = processor.process_video(video)
                waveform = torch.zeros(num_frames * sample_rate // fps)
                mel, token_len = audio.preprocess_audio((waveform, sample_rate))
                units = processor._build_video_audio_units(
                    grid,
                    timestamps,
                    meta,
                    mel,
                    is_tokenized=False,
                    audio_token_len=token_len,
                )
                split_len = sum(u["segment_audio_token_len"] for u in units)
                self.assertEqual(split_len, token_len)


class TestMiMoV2(GSM8KMixin, MMMUServerBase):
    gsm8k_accuracy_thres = 0.75
    gsm8k_accept_length_thres = 2.5
    model = MIMO_V2_MODEL
    mem_fraction_static = 0.65
    server_api_key = None
    other_args = MIMO_V2_MTP_OTHER_ARGS


if __name__ == "__main__":
    unittest.main()
