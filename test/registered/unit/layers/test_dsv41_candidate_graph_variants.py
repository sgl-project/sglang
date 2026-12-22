"""DeepSeek-V4.1 candidate graph variants are admitted on ROCm and bound every HIP verify position."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.graph_variants import (
    DSV41_CANDIDATE_FILTERED,
    DSV41_CANDIDATE_UNFILTERED,
    create_dsv41_candidate_graph_variants,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class TestVerifyCandidateGraph(CustomTestCase):
    def test_hip_verify_shortcut_bounds_all_draft_positions(self):
        """A verify row whose last draft position passes the candidate span must not take the shortcut."""
        from sglang.srt.layers.attention.dsv4.low_ratio_backend_hip import (
            low_ratio_decode_rows_fit_candidate_span,
        )

        backend = SimpleNamespace(
            low_ratio_candidate_span=16384, speculative_num_draft_tokens=6
        )
        for length, expected in ((16378, True), (16379, False)):
            batch = SimpleNamespace(
                forward_mode=ForwardMode.TARGET_VERIFY,
                seq_lens_cpu=torch.tensor([length]),
            )
            self.assertEqual(
                low_ratio_decode_rows_fit_candidate_span(backend, batch), expected
            )
        batch.seq_lens_cpu = None
        self.assertFalse(low_ratio_decode_rows_fit_candidate_span(backend, batch))

    def test_attention_dp_captures_one_variant_for_every_rank(self):
        """Attention-DP ranks must not pick different candidate graphs from local lengths."""

        def runner(*, dspark: bool):
            text_config = SimpleNamespace(
                model_type="deepseek_v41",
                candidate_source_layer_id=0,
                candidate_topk_blocks=8,
                candidate_block_size=16,
                compress_ratios=[1, 2],
                index_topk=128,
            )
            return SimpleNamespace(
                model_config=SimpleNamespace(hf_text_config=text_config),
                spec_algorithm=SimpleNamespace(is_dspark=lambda: dspark),
                is_draft_worker=False,
                device="cuda",
                gpu_id=0,
            )

        with patch("torch.cuda.get_device_capability", return_value=(10, 0)):
            with get_parallel().override(attn_dp_enabled=False):
                per_rank_decode = create_dsv41_candidate_graph_variants(
                    runner(dspark=False), ForwardMode.DECODE
                )
                per_rank_verify = create_dsv41_candidate_graph_variants(
                    runner(dspark=True), ForwardMode.TARGET_VERIFY, 6
                )
            self.assertEqual(
                per_rank_decode.capture_labels,
                ("candidate_all", DSV41_CANDIDATE_FILTERED),
            )
            self.assertEqual(
                per_rank_decode.select_for_max_seq_len(16), "candidate_all"
            )
            self.assertEqual(
                per_rank_decode.select_for_max_seq_len(4096),
                DSV41_CANDIDATE_FILTERED,
            )
            self.assertEqual(
                per_rank_verify.capture_labels,
                (DSV41_CANDIDATE_UNFILTERED, DSV41_CANDIDATE_FILTERED),
            )
            self.assertEqual(per_rank_verify.verify_extra_tokens, 6)

            for dspark, mode, width in (
                (False, ForwardMode.DECODE, 0),
                (True, ForwardMode.TARGET_VERIFY, 6),
            ):
                with self.subTest(dspark=dspark):
                    with get_parallel().override(attn_dp_enabled=True):
                        variants = create_dsv41_candidate_graph_variants(
                            runner(dspark=dspark), mode, width
                        )
                    self.assertEqual(
                        variants.capture_labels,
                        (DSV41_CANDIDATE_FILTERED,),
                    )
                    self.assertEqual(variants.graph_limits, ())
                    self.assertEqual(variants.verify_extra_tokens, width)
                    for lengths in (
                        torch.tensor([16]),
                        torch.tensor([4096]),
                        None,
                    ):
                        batch = SimpleNamespace(
                            seq_lens_cpu=lengths,
                            spec_info=None,
                        )
                        self.assertEqual(
                            variants.select(batch), DSV41_CANDIDATE_FILTERED
                        )


if __name__ == "__main__":
    unittest.main()
