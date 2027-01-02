"""DeepSeek-V4.1 candidate graph variants are admitted on ROCm and bound every HIP verify position."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.graph_variants import (
    DSV41_CANDIDATE_FILTERED,
    DSV41_UNKNOWN_MAX_SEQ_LEN,
    Dsv41CandidateGraphVariants,
)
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
        batch = SimpleNamespace(
            seq_lens_cpu=torch.tensor([58, 10]),
            seq_lens_sum=68,
            dp_graph_max_seq_len=None,
        )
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


def _variants(verify_extra_tokens: int) -> Dsv41CandidateGraphVariants:
    graph_limits = (("candidate_all", 2048), ("candidate_unfiltered", 16384))
    if verify_extra_tokens:
        graph_limits = graph_limits[1:]
    return Dsv41CandidateGraphVariants(
        graph_limits=graph_limits,
        capture_labels=tuple(v for v, _ in graph_limits) + (DSV41_CANDIDATE_FILTERED,),
        verify_extra_tokens=verify_extra_tokens,
    )


def _batch(seq_lens, dp_graph_max_seq_len=None, spec_bound=None):
    return SimpleNamespace(
        seq_lens_cpu=None if seq_lens is None else torch.tensor(seq_lens),
        spec_info=SimpleNamespace(candidate_max_seq_len_upper_bound=spec_bound),
        dp_graph_max_seq_len=dp_graph_max_seq_len,
    )


class TestAttentionDpUniformVariant(CustomTestCase):
    def test_idle_and_busy_ranks_select_the_same_variant(self):
        """Under attention DP an idle rank (no lengths) and a busy one select from the
        gathered bound, so both replay the same graph in decode and in verify."""
        for extra, bound in ((0, 100), (6, 100), (0, 3000), (6, 20000)):
            variants = _variants(extra)
            idle = variants.select(_batch([], dp_graph_max_seq_len=bound))
            busy = variants.select(_batch([10, 20], dp_graph_max_seq_len=bound))
            verify_idle = variants.select(
                _batch(None, dp_graph_max_seq_len=bound, spec_bound=None)
            )
            self.assertEqual(idle, busy, (extra, bound))
            self.assertEqual(idle, verify_idle, (extra, bound))
            self.assertEqual(idle, variants.select_for_max_seq_len(bound))

    def test_unknown_bound_takes_the_fallback(self):
        for extra in (0, 6):
            self.assertEqual(
                _variants(extra).select(
                    _batch([10], dp_graph_max_seq_len=DSV41_UNKNOWN_MAX_SEQ_LEN)
                ),
                DSV41_CANDIDATE_FILTERED,
            )

    def test_without_the_bound_selection_is_local(self):
        decode = _variants(0)
        self.assertEqual(decode.select(_batch([10])), "candidate_all")
        self.assertEqual(decode.select(_batch([3000])), "candidate_unfiltered")
        self.assertEqual(decode.select(_batch([])), DSV41_CANDIDATE_FILTERED)
        verify = _variants(6)
        self.assertEqual(
            verify.select(_batch(None, spec_bound=100)), "candidate_unfiltered"
        )
        self.assertEqual(verify.select(_batch(None)), DSV41_CANDIDATE_FILTERED)
        self.assertEqual(verify.select(_batch([16379])), DSV41_CANDIDATE_FILTERED)


if __name__ == "__main__":
    unittest.main()
