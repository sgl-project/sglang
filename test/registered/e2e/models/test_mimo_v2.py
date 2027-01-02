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
    def test_one_second_video_audio_split_at_25fps(self):
        """The last video segment must include the final partial audio token group."""
        from sglang.srt.multimodal.processors.mimo_v2 import MiMoProcessor, VideoInput

        processor = MiMoProcessor.from_hf_config(
            SimpleNamespace(vision_config={}), use_video_timestamps=True
        )
        timestamps = torch.linspace(0, 24, 8, dtype=torch.long) / 25
        video = VideoInput(video=(torch.zeros(8, 3, 56, 56), timestamps))
        _, grid, timestamps, meta = processor.process_video(video)
        mel, token_len = processor.audio_pipeline.preprocess_audio(
            (torch.zeros(24000), 24000)
        )
        units = processor._build_video_audio_units(
            grid, timestamps, meta, mel, is_tokenized=False, audio_token_len=token_len
        )
        self.assertEqual([u["segment_audio_token_len"] for u in units], [1, 2, 2, 2])


class TestMiMoV2(GSM8KMixin, MMMUServerBase):
    gsm8k_accuracy_thres = 0.75
    gsm8k_accept_length_thres = 2.5
    model = MIMO_V2_MODEL
    mem_fraction_static = 0.65
    server_api_key = None
    other_args = MIMO_V2_MTP_OTHER_ARGS


if __name__ == "__main__":
    unittest.main()
