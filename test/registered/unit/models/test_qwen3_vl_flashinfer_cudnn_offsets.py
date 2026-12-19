"""Regression tests for Qwen3-VL FlashInfer cuDNN packed element offsets under DP attention."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from sglang.srt.configs.qwen3_vl import Qwen3VLVisionConfig
from sglang.srt.layers.attention.vision import BATCH_BUCKETS
from sglang.srt.layers.dp_attention import initialize_dp_attention_flags
from sglang.srt.models.qwen3_vl import Qwen3VLMoeVisionModel
from sglang.srt.runtime_context import SpawnRanks, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import parallel_scope, publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class _IdentityMerger(nn.Module):
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return hidden.squeeze(1)


class _RecordingVisionBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.captured_metadata = None

    def forward(
        self,
        x: torch.Tensor,
        cu_seqlens: torch.Tensor,
        rotary_pos_emb_cos: torch.Tensor,
        rotary_pos_emb_sin: torch.Tensor,
        forward_metadata=None,
    ) -> torch.Tensor:
        self.captured_metadata = forward_metadata
        return x


class TestQwen3VLFlashInferCudnnOffsets(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    @staticmethod
    def _vision_config(hidden_size: int = 32) -> Qwen3VLVisionConfig:
        return Qwen3VLVisionConfig(
            depth=1,
            hidden_size=hidden_size,
            intermediate_size=hidden_size * 2,
            num_heads=4,
            in_channels=3,
            patch_size=2,
            spatial_merge_size=2,
            temporal_patch_size=1,
            out_hidden_size=hidden_size,
            num_position_embeddings=16,
            deepstack_visual_indexes=[],
        )

    def _build_vision_model(
        self,
        *,
        tp_size: int,
        attn_dp_size: int,
        use_data_parallel: bool,
        hidden_size: int = 32,
    ) -> Qwen3VLMoeVisionModel:
        reset_context()
        server = ServerArgs(
            model_path="dummy",
            device="cpu",
            tp_size=tp_size,
            attn_dp_size=attn_dp_size,
            mm_attention_backend="sdpa",
        )
        publish(server, role="test", ranks=SpawnRanks(world_rank=0))
        initialize_dp_attention_flags(server)
        pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        with parallel_scope(pp_group=pp_group):
            return Qwen3VLMoeVisionModel(
                self._vision_config(hidden_size=hidden_size),
                use_data_parallel=use_data_parallel,
            )

    def test_vision_model_tp_size_matches_attn_tp_size(self):
        cases = [
            # (tp_size, attn_dp_size, use_data_parallel, expected_attn_tp_size)
            (2, 2, False, 1),
            (4, 2, False, 2),
            (2, 1, False, 2),
            (2, 2, True, 1),
        ]
        for tp_size, attn_dp_size, use_data_parallel, expected_attn_tp in cases:
            with self.subTest(
                tp_size=tp_size,
                attn_dp_size=attn_dp_size,
                use_data_parallel=use_data_parallel,
            ):
                model = self._build_vision_model(
                    tp_size=tp_size,
                    attn_dp_size=attn_dp_size,
                    use_data_parallel=use_data_parallel,
                )
                self.assertEqual(model.tp_size, expected_attn_tp)

    def test_flashinfer_cudnn_packed_indptrs_use_attn_tp_size_for_multi_image(self):
        hidden_size = 32
        # Two images with 16 and 24 patches respectively -> token_cu_seqlens = [0, 16, 40].
        grid_thw = torch.tensor([[1, 4, 4], [1, 4, 6]], dtype=torch.int32)
        num_tokens = 40
        patch_dim = 3 * 1 * 2 * 2  # in_channels * temporal_patch_size * patch_size**2
        pixel_values = torch.zeros(num_tokens, patch_dim, dtype=torch.float32)

        padded_batch = next(b for b in BATCH_BUCKETS if b >= 2)
        cases = [
            # (tp_size, attn_dp_size, use_data_parallel, expected_attn_tp_size)
            (2, 2, False, 1),
            (4, 2, False, 2),
            (2, 1, False, 2),
            (2, 2, True, 1),
        ]

        for tp_size, attn_dp_size, use_data_parallel, expected_attn_tp in cases:
            with self.subTest(
                tp_size=tp_size,
                attn_dp_size=attn_dp_size,
                use_data_parallel=use_data_parallel,
            ):
                model = self._build_vision_model(
                    tp_size=tp_size,
                    attn_dp_size=attn_dp_size,
                    use_data_parallel=use_data_parallel,
                    hidden_size=hidden_size,
                )
                recorder = _RecordingVisionBlock()
                model.blocks = nn.ModuleList([recorder])
                model.merger = _IdentityMerger()

                expected_elem_per_token = hidden_size // expected_attn_tp
                expected_indptr = torch.tensor(
                    [
                        0,
                        16 * expected_elem_per_token,
                        40 * expected_elem_per_token,
                    ]
                    + [40 * expected_elem_per_token] * (padded_batch - 2),
                    dtype=torch.int32,
                )
                expected_packed = expected_indptr.repeat(3)

                with (
                    patch.object(
                        model,
                        "fast_pos_embed_interpolate_from_list",
                        return_value=torch.zeros(num_tokens, hidden_size),
                    ),
                    patch(
                        "sglang.srt.models.qwen3_vl.get_mm",
                        return_value=SimpleNamespace(
                            mm_attention_backend="flashinfer_cudnn"
                        ),
                    ),
                ):
                    model(pixel_values, grid_thw)

                metadata = recorder.captured_metadata
                self.assertIsNotNone(metadata)
                self.assertIsNotNone(metadata.packed_indptrs)
                torch.testing.assert_close(
                    metadata.packed_indptrs,
                    expected_packed,
                    rtol=0,
                    atol=0,
                )

                # Verify adjacent real image offsets do not overlap on this attn-TP rank.
                qk_indptr = metadata.packed_indptrs[: padded_batch + 1]
                self.assertEqual(
                    int(qk_indptr[1] - qk_indptr[0]), 16 * expected_elem_per_token
                )
                self.assertEqual(
                    int(qk_indptr[2] - qk_indptr[1]), 24 * expected_elem_per_token
                )


if __name__ == "__main__":
    unittest.main()
