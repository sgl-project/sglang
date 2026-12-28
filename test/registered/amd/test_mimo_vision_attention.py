import unittest

import torch

from sglang.srt.layers.attention.vision import (
    VisionAiterAttention,
    VisionAttentionMetadata,
)
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd")


class TestMiMoVisionAttention(unittest.TestCase):
    def test_checkpoint_stats_on_the_same_device(self):
        """MiMo processors on one device must not share normalization across checkpoints."""
        from transformers import PretrainedConfig

        from sglang.srt.multimodal.processors.mimo_v2 import MiMoProcessor

        config = PretrainedConfig(
            vision_config={"patch_size": 16},
            processor_config={"use_video_timestamps": True},
        )
        default = MiMoProcessor.from_hf_config(config)
        imagenet = MiMoProcessor.from_hf_config(
            config,
            mm_config={
                "image": {
                    "image_mean": [0.485, 0.456, 0.406],
                    "image_std": [0.229, 0.224, 0.225],
                }
            },
        )
        white = torch.full((1, 3, 1, 1), 255.0, device="cuda")
        original = default.standardize_batch(white)
        torch.testing.assert_close(
            imagenet.standardize_batch(white).flatten(),
            white.new_tensor([2.2489083, 2.4285714, 2.64]),
        )
        torch.testing.assert_close(default.standardize_batch(white), original)

    def test_packed_window_and_sinks(self):
        """Local attention must respect each image boundary and each TP-local sink."""
        device = "cuda"
        bounds = torch.tensor([0, 36, 292], device=device, dtype=torch.int32)
        metadata = VisionAttentionMetadata.for_layout(
            bounds, max_seqlen=256, host_ends=[36, 292]
        )
        q = torch.zeros(292, 4, 64, device=device, dtype=torch.bfloat16)
        k = torch.zeros(292, 1, 64, device=device, dtype=q.dtype)
        v = torch.full_like(k, -1)
        v[36:, 0] = torch.arange(256, device=device)[:, None] / 256
        sinks = torch.tensor([-1, 1, 3, 5], device=device, dtype=q.dtype)
        actual = VisionAiterAttention()(
            q,
            k,
            v,
            cu_seqlens=bounds,
            bsz=1,
            seq_len=292,
            forward_metadata=metadata,
            window_size=(64, 64),
            s_aux=sinks,
        )

        # Zero QK scores give each visible value unit weight and the sink exp(s).
        i = torch.arange(256, device=device)
        lo, hi = (i - 64).clamp_min(0), (i + 64).clamp_max(255)
        count = torch.cat([i.new_full((36,), 36), hi - lo + 1]).float()
        mean = torch.cat([q.new_full((36,), -1), (lo + hi) / 512])
        expected = (mean * count)[:, None] / (count[:, None] + sinks.float().exp())
        torch.testing.assert_close(
            actual.float(), expected[:, :, None].expand_as(actual), atol=0.01, rtol=0.01
        )


if __name__ == "__main__":
    unittest.main()
