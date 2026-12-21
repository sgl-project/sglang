"""Steps without a host length mirror or a ``step_lens`` span are labelled from a host bound.

Spec-v2 drops ``seq_lens_cpu`` for attention backends with
``needs_cpu_seq_lens = False``. Generation steps that run through
``ModelRunner.forward`` get their sums from a ``step_lens`` span; the draft
extend and the steps labelled without a ``forward_id`` do not, so their label
takes ``seq_lens_cpu_upper_bound``.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.environ import envs
from sglang.srt.managers.overlap_utils import FutureMap, seq_lens_cpu_upper_bound
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.step_span_utils import set_detailed_annotations_enabled
from sglang.srt.observability.profile_utils import build_step_span_name
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_OVERLAP = "sglang.srt.managers.overlap_utils"
_STAGE = "sglang.srt.observability.profile_utils.stage_generation_seq_lens"


def _fb(forward_mode, *, batch_size=2, num_tokens_per_req=None, **lens):
    """Forward batch with only the fields the step span reads.

    ``lens`` sets any of the host mirrors (``seq_lens_cpu``, ``extend_seq_lens_cpu``,
    ``extend_prefix_lens_cpu``) or the host bound (``seq_lens_cpu_upper_bound``);
    the rest are None, as on a batch that lacks them.
    """
    fields = dict(
        extend_num_tokens=None,
        seq_lens_cpu=None,
        seq_lens_cpu_upper_bound=None,
        extend_seq_lens_cpu=None,
        extend_prefix_lens_cpu=None,
        # Not on an accelerator, so nothing can be staged for a step_lens span.
        seq_lens=torch.zeros(batch_size, dtype=torch.int64),
    )
    fields.update(lens)
    spec_info = (
        None
        if num_tokens_per_req is None
        else SimpleNamespace(num_tokens_per_req=num_tokens_per_req)
    )
    return SimpleNamespace(
        forward_mode=forward_mode, batch_size=batch_size, spec_info=spec_info, **fields
    )


def _name(fb, **kwargs):
    return build_step_span_name(fb, detailed_annotations=True, **kwargs)


class TestStepSpanHostUpperBound(CustomTestCase):
    def test_draft_extend_takes_the_window_off_the_post_write_bound(self):
        # prepare_for_draft_extend's gpu-only path: the extend widths are a host
        # list, there is no host prefix, and the bound is the post-write length.
        # (nq, nkv) = (3, 13), (3, 23): sqsq=9+9, sqsk=39+69.
        fb = _fb(
            ForwardMode.DRAFT_EXTEND_V2,
            extend_seq_lens_cpu=[3, 3],
            seq_lens_cpu_upper_bound=[13, 23],
        )
        self.assertEqual(
            _name(fb, is_draft_worker=True, forward_id=5),
            "step[DRAFT bs=2 c_sq=6 c_sqsq=18 c_sqsk=108 c_sk=36 "
            "ext=[3,3] prefix=[10,20] forward_id=5]",
        )

    def test_draft_extend_window_longer_than_the_sequence(self):
        # A widened window can reach below the start; the prefix clamps at 0.
        fb = _fb(
            ForwardMode.DRAFT_EXTEND_V2,
            batch_size=1,
            extend_seq_lens_cpu=[6],
            seq_lens_cpu_upper_bound=[5],
        )
        self.assertEqual(
            _name(fb, is_draft_worker=True),
            "step[DRAFT bs=1 c_sq=6 c_sqsq=36 c_sqsk=36 c_sk=6 ext=[6] prefix=[0]]",
        )

    def test_generation_step_with_a_step_lens_span_keeps_a_bare_label(self):
        # The step_lens span carries the exact sums; the label must not add a
        # second, higher set.
        fb = _fb(
            ForwardMode.TARGET_VERIFY,
            seq_lens_cpu_upper_bound=[10, 20],
            num_tokens_per_req=3,
        )
        with mock.patch(_STAGE, return_value=True) as stage:
            self.assertEqual(_name(fb, forward_id=9), "step[VERIFY bs=2 forward_id=9]")
        stage.assert_called_once_with(fb, "VERIFY", 9)

    def test_generation_step_without_a_step_lens_span_uses_the_bound(self):
        # nq=3 per req: sq=6, sqsq=9+9, sqsk=3*10+3*20.
        fb = _fb(
            ForwardMode.TARGET_VERIFY,
            seq_lens_cpu_upper_bound=[10, 20],
            num_tokens_per_req=3,
        )
        self.assertEqual(
            _name(fb, forward_id=9),
            "step[VERIFY bs=2 g_sq=6 g_sqsq=18 g_sqsk=90 g_sk=30 forward_id=9]",
        )

    def test_step_without_a_forward_id_uses_the_bound(self):
        # A span emitted outside ModelRunner.forward has no forward_id to join
        # a step_lens span on.
        fb = _fb(
            ForwardMode.DECODE, seq_lens_cpu_upper_bound=[10, 20], num_tokens_per_req=1
        )
        with mock.patch(_STAGE, return_value=True) as stage:
            self.assertEqual(
                _name(fb, is_draft_worker=True),
                "step[DRAFT bs=2 g_sq=2 g_sqsq=2 g_sqsk=30 g_sk=30]",
            )
        stage.assert_not_called()

    def test_host_mirror_wins_over_the_bound(self):
        fb = _fb(
            ForwardMode.DECODE,
            seq_lens_cpu=torch.tensor([10, 20]),
            seq_lens_cpu_upper_bound=[999, 999],
        )
        self.assertEqual(
            _name(fb), "step[DECODE bs=2 g_sq=2 g_sqsq=2 g_sqsk=30 g_sk=30]"
        )

    def test_host_prefix_wins_over_the_bound(self):
        fb = _fb(
            ForwardMode.DRAFT_EXTEND_V2,
            extend_seq_lens_cpu=[3, 3],
            extend_prefix_lens_cpu=[10, 20],
            seq_lens_cpu_upper_bound=[999, 999],
        )
        self.assertEqual(
            _name(fb, is_draft_worker=True),
            "step[DRAFT bs=2 c_sq=6 c_sqsq=18 c_sqsk=108 c_sk=36 "
            "ext=[3,3] prefix=[10,20]]",
        )

    def test_no_lengths_keeps_the_base_label(self):
        self.assertEqual(_name(_fb(ForwardMode.TARGET_VERIFY)), "step[VERIFY bs=2]")
        self.assertEqual(
            _name(_fb(ForwardMode.DRAFT_EXTEND_V2, extend_seq_lens_cpu=[3, 3])),
            "step[DRAFT_EXTEND_V2 bs=2]",
        )


def _req(prompt_len, num_output, inflight_steps):
    return SimpleNamespace(
        output_ids=[0] * num_output,
        seqlen=prompt_len + num_output,
        inflight_steps=inflight_steps,
    )


def _decode_batch(reqs, future_indices=None):
    if future_indices is None:
        future_indices = torch.arange(len(reqs), dtype=torch.int64)
    return SimpleNamespace(
        reqs=reqs,
        seq_lens=torch.zeros(len(future_indices), dtype=torch.int64),
        spec_info=SimpleNamespace(future_indices=future_indices),
        seq_lens_cpu=torch.zeros(len(future_indices), dtype=torch.int64),
        seq_lens_sum=0,
        seq_lens_cpu_upper_bound=None,
    )


@mock.patch(_OVERLAP + ".max_speculative_num_draft_tokens", new=lambda: 4)
class TestSeqLensCpuUpperBound(CustomTestCase):
    """``inflight_steps`` counts the batch's own launch, as in run_batch."""

    def test_exact_once_every_result_is_processed(self):
        # 25-token prompt, 6 outputs; the last output is the pending bonus token.
        batch = _decode_batch([_req(25, 6, inflight_steps=1)])
        self.assertEqual(seq_lens_cpu_upper_bound(batch), [30])

    def test_an_in_flight_step_is_assumed_to_accept_every_draft(self):
        batch = _decode_batch([_req(25, 6, inflight_steps=2)])
        self.assertEqual(seq_lens_cpu_upper_bound(batch), [34])

    def test_exact_while_the_prefill_is_in_flight(self):
        batch = _decode_batch([_req(25, 0, inflight_steps=2)])
        self.assertEqual(seq_lens_cpu_upper_bound(batch), [25])

    def test_rows_are_bound_per_request(self):
        batch = _decode_batch(
            [
                _req(25, 6, inflight_steps=1),
                _req(40, 2, inflight_steps=2),
                _req(7, 0, inflight_steps=2),
            ]
        )
        self.assertEqual(seq_lens_cpu_upper_bound(batch), [30, 45, 7])

    def test_rows_not_matching_the_requests_have_no_bound(self):
        batch = _decode_batch(
            [_req(25, 6, inflight_steps=1)], future_indices=torch.tensor([1, 2])
        )
        self.assertIsNone(seq_lens_cpu_upper_bound(batch))


class TestFutureMapPublishesTheBound(CustomTestCase):
    def setUp(self):
        # A CPU FutureMap: no pinned mirror, no private stream, no CI poisoning.
        for name, value in (
            ("max_speculative_num_draft_tokens", lambda: 4),
            ("_DEBUG_ASSERT", False),
            ("_is_cuda", False),
            ("_is_npu", False),
        ):
            patcher = mock.patch(f"{_OVERLAP}.{name}", new=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        pool = SimpleNamespace(req_to_token=torch.empty((4, 1), dtype=torch.int64))
        with envs.SGLANG_OPT_SPEC_RELAY_IN_PLACE.override(False):
            self.future_map = FutureMap(
                torch.device("cpu"),
                SpeculativeAlgorithm.EAGLE,
                pool,
                needs_cpu_seq_lens=False,
            )
        # Committed lengths of pool rows 1 and 2: the second request's in-flight
        # step accepted 2 of its 4 tokens.
        self.future_map.new_seq_lens_buf[:] = torch.tensor([0, 30, 43, 0])
        self.batch = _decode_batch(
            [_req(25, 6, inflight_steps=1), _req(40, 2, inflight_steps=2)],
            future_indices=torch.tensor([1, 2]),
        )

    def tearDown(self):
        set_detailed_annotations_enabled(False)

    def test_gpu_only_lengths_get_a_host_bound_while_annotating(self):
        set_detailed_annotations_enabled(True)
        self.future_map.resolve_seq_lens_cpu(self.batch)
        self.assertIsNone(self.batch.seq_lens_cpu)
        self.assertEqual(self.batch.seq_lens.tolist(), [30, 43])
        self.assertEqual(self.batch.seq_lens_cpu_upper_bound, [30, 45])

    def test_no_bound_when_annotations_are_off(self):
        self.batch.seq_lens_cpu_upper_bound = [1, 2]  # stale, from an earlier step
        self.future_map.resolve_seq_lens_cpu(self.batch)
        self.assertIsNone(self.batch.seq_lens_cpu)
        self.assertIsNone(self.batch.seq_lens_cpu_upper_bound)

    def test_a_host_mirror_needs_no_bound(self):
        set_detailed_annotations_enabled(True)
        self.future_map.needs_cpu_seq_lens = True
        self.future_map.resolve_seq_lens_cpu(self.batch)
        self.assertEqual(self.batch.seq_lens_cpu.tolist(), [30, 43])
        self.assertIsNone(self.batch.seq_lens_cpu_upper_bound)


if __name__ == "__main__":
    unittest.main()
