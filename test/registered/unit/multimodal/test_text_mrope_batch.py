import unittest
from types import SimpleNamespace

import torch

from sglang.srt.multimodal.mrope_rope_index import (
    get_rope_index,
    get_rope_index_ernie45,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(2, "base-a-test-cpu")


class TestTextMropeBatch(CustomTestCase):
    def test_one_position_row_per_prompt(self):
        cfg = SimpleNamespace(
            im_patch_id=10,
            video_start_token_id=11,
            video_end_token_id=12,
            spatial_conv_size=2,
            temporal_conv_size=2,
        )
        for model in ("qwen2_5_vl", "qwen3_omni_moe", "ernie45"):
            for batch in (1, 3):
                with self.subTest(model=model, batch=batch):
                    tokens = torch.arange(5).repeat(batch, 1)
                    if model == "ernie45":
                        positions, deltas = get_rope_index_ernie45(
                            tokens, cfg, None, None
                        )
                    else:
                        positions, deltas = get_rope_index(
                            2,
                            10,
                            11,
                            12,
                            model,
                            input_ids=tokens,
                            audio_token_id=13,
                            audio_start_token_id=14,
                            position_id_per_seconds=25,
                        )
                    torch.testing.assert_close(
                        positions, tokens.unsqueeze(0).expand(3, -1, -1)
                    )
                    torch.testing.assert_close(
                        deltas, torch.zeros((batch, 1), dtype=torch.long)
                    )


if __name__ == "__main__":
    unittest.main()
