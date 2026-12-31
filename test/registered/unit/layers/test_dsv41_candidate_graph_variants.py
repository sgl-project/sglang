"""DeepSeek-V4.1 candidate graph variants are admitted on ROCm and bound every HIP verify position."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_amd_ci, register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")
register_amd_ci(est_time=6, stage="base-b", runner_config="1-gpu-small-amd")


class TestVerifyCandidateGraph(CustomTestCase):
    def test_compact_verify_does_not_count_the_window_twice(self):
        from sglang.srt.layers.attention.graph_variants import (
            DSV41_CANDIDATE_FILTERED,
            Dsv41CandidateGraphVariants,
        )
        from sglang.srt.speculative.dspark_components.dspark_verify import (
            TargetVerifyExecutor,
        )
        from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout

        variants = Dsv41CandidateGraphVariants(
            graph_limits=(("candidate_unfiltered", 64),),
            capture_labels=("candidate_unfiltered", DSV41_CANDIDATE_FILTERED),
            verify_extra_tokens=6,
        )
        # A DeepSeek backend adds the verify rows itself.
        model_runner = SimpleNamespace(
            attn_backend=SimpleNamespace(make_forward_metadata_from_raw_verify=None),
            model_config=SimpleNamespace(
                hf_text_config=SimpleNamespace(model_type="deepseek_v41")
            ),
        )
        executor = TargetVerifyExecutor(
            target_worker=SimpleNamespace(model_runner=model_runner),
            gamma=5,
            verify_num_draft_tokens=6,
            model_runner=model_runner,
            tp_sync=SimpleNamespace(enabled=lambda site: False),
        )
        batch = SimpleNamespace(seq_lens_cpu=torch.tensor([58, 10]), seq_lens_sum=68)
        layout = RaggedVerifyLayout.from_verify_lens(
            verify_lens_cpu=[6, 3], device="cpu", grid=[6, 12]
        )
        packed = torch.zeros(9, dtype=torch.int64)
        window = SimpleNamespace(
            verify_ids=packed,
            positions=packed,
            verify_cache_loc=packed,
            window_index=None,
        )

        def select_graph(*, batch, **kwargs):
            return variants.select(batch), batch.seq_lens_sum

        with patch.object(
            executor, "_forward_prepared_verify", side_effect=select_graph
        ):
            selected = executor._run_ragged(
                batch=batch, layout=layout, ragged_window=window, iteration_ids=None
            )

        self.assertEqual(selected, ("candidate_unfiltered", 68))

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


if __name__ == "__main__":
    unittest.main()
