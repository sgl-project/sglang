import contextlib
import types
import unittest
from unittest.mock import Mock, patch

import torch

from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.mode import DisaggregationMode  # noqa: E402
from sglang.srt.managers import overlap_utils  # noqa: E402
from sglang.srt.managers.overlap_utils import FutureMap, RelayPayload  # noqa: E402
from sglang.srt.managers.schedule_batch import ScheduleBatch  # noqa: E402
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.managers.utils import GenerationBatchResult  # noqa: E402
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def _make_req():
    return types.SimpleNamespace(
        decode_batch_idx=0,
        kv=types.SimpleNamespace(kv_committed_len=3, kv_allocated_len=3),
        beam_group=None,
    )


def _make_decode_batch():
    batch = ScheduleBatch(reqs=[_make_req(), _make_req()])
    batch.device = "cpu"
    batch.model_config = types.SimpleNamespace(is_encoder_decoder=False)
    batch.enable_overlap = False
    batch.spec_algorithm = types.SimpleNamespace(is_none=lambda: True)
    batch.hisparse_coordinator = None
    batch.seq_lens = torch.tensor([3, 5], dtype=torch.int64)
    batch.seq_lens_cpu = torch.tensor([3, 5], dtype=torch.int64)
    batch.orig_seq_lens = torch.tensor([3, 5], dtype=torch.int32)
    return batch


class TestPrepareForDecodeSeqLensOwnership(CustomTestCase):
    def test_decode_seq_lens_bump_is_out_of_place(self):
        """Each prepare_for_decode call rebinds seq-lens tensors to new +1 objects without mutating the old ones."""
        batch = _make_decode_batch()

        # The mamba-extra-buffer predicate reads the published bags, so the
        # fixture publishes a config with the strategy off.
        override = get_context().override_server_args(
            mamba_radix_cache_strategy="no_buffer"
        )
        override.install()
        self.addCleanup(override.restore)
        with patch(
            "sglang.srt.managers.schedule_batch.alloc_for_decode",
            return_value=torch.tensor([6, 7], dtype=torch.int64),
        ):
            for step in range(1, 3):
                prev_seq_lens = batch.seq_lens
                prev_seq_lens_cpu = batch.seq_lens_cpu
                prev_orig_seq_lens = batch.orig_seq_lens
                prev_values = (
                    prev_seq_lens.clone(),
                    prev_seq_lens_cpu.clone(),
                    prev_orig_seq_lens.clone(),
                )

                batch.prepare_for_decode()

                self.assertIsNot(batch.seq_lens, prev_seq_lens)
                self.assertIsNot(batch.seq_lens_cpu, prev_seq_lens_cpu)
                self.assertIsNot(batch.orig_seq_lens, prev_orig_seq_lens)
                expected = torch.tensor([3 + step, 5 + step], dtype=torch.int64)
                self.assertTrue(torch.equal(batch.seq_lens, expected))
                self.assertTrue(torch.equal(batch.seq_lens_cpu, expected))
                self.assertTrue(
                    torch.equal(batch.orig_seq_lens, expected.to(torch.int32))
                )
                self.assertTrue(torch.equal(prev_seq_lens, prev_values[0]))
                self.assertTrue(torch.equal(prev_seq_lens_cpu, prev_values[1]))
                self.assertTrue(torch.equal(prev_orig_seq_lens, prev_values[2]))


class TestNonSpecOverlapSeqLensOwnership(CustomTestCase):
    """Non-spec lengths belong to the batch; only sampled tokens need the relay.

    Poisoning the length relay makes an accidental reader visible in the worker's
    output. Keeping it poisoned also guards reintroducing the unused GPU scatter.
    """

    def setUp(self):
        super().setUp()
        override = get_context().override_server_args(
            mamba_radix_cache_strategy="no_buffer"
        )
        override.install()
        self.addCleanup(override.restore)
        # Real batch preparation, input resolution and relay run on CPU tensors;
        # model/device I/O and unrelated scheduler bookkeeping are stand-ins.
        for name in ("_is_cuda", "_is_hip", "_DEBUG_ASSERT"):
            patcher = patch.object(overlap_utils, name, False)
            patcher.start()
            self.addCleanup(patcher.stop)
        pool = types.SimpleNamespace(req_to_token=torch.zeros((4, 16)))
        self.future_map = FutureMap(
            torch.device("cpu"), SpeculativeAlgorithm.NONE, pool
        )
        self.future_map.new_seq_lens_buf.fill_(-1234)
        self.future_map.output_tokens_buf.fill_(-1)
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.scheduler_stage_metrics = None
        scheduler._on_step_launch = Mock(return_value=None)
        scheduler._set_sampling_step_state = Mock()
        scheduler._maybe_report_active_ranks = Mock()
        scheduler._copy_result_to_cpu = Mock()
        scheduler.forward_sleep_time = None
        scheduler.disaggregation_mode = DisaggregationMode.NULL
        scheduler.is_generation = True
        scheduler.enable_overlap = True
        scheduler.enable_unified_memory = False
        scheduler.enable_unified_cache_external_linker = False
        scheduler._confidence_budget_prepare = None
        scheduler.forward_stream_ctx = contextlib.nullcontext()
        scheduler.forward_stream = Mock()
        scheduler.schedule_stream = Mock()
        scheduler.device_module = types.SimpleNamespace(Event=Mock)
        scheduler.future_map = self.future_map
        scheduler.uocr_runtime = None
        scheduler.batch_record_ct = 0
        scheduler.batch_record_buf = [None, None]
        scheduler.spec_algorithm = SpeculativeAlgorithm.NONE
        scheduler.beam_coordinator = Mock()
        scheduler.chunked_reqs = []
        scheduler.model_worker = types.SimpleNamespace(
            forward_batch_generation=self._forward
        )
        self.scheduler = scheduler

    @staticmethod
    def _forward(batch):
        # A deterministic model boundary that exposes both token and length input.
        if batch.forward_mode.is_extend():
            last = torch.tensor(batch.extend_lens).cumsum(0) - 1
            tokens = batch.input_ids[last]
        else:
            tokens = batch.input_ids
        return GenerationBatchResult(next_token_ids=tokens + batch.seq_lens)

    def _batch(self):
        batch = _make_decode_batch()
        batch.enable_overlap = True
        batch.spec_algorithm = SpeculativeAlgorithm.NONE
        batch.req_pool_indices = torch.tensor([1, 2])
        batch.req_pool_indices_cpu = batch.req_pool_indices.clone()
        return batch

    def _run(self, batch, expected_tokens, expected_lens):
        result = self.scheduler.run_batch(batch)
        self.assertEqual(result.next_token_ids.tolist(), expected_tokens)
        self.assertEqual(batch.seq_lens.tolist(), expected_lens)
        self.assertEqual(batch.seq_lens_cpu.tolist(), expected_lens)
        self.assertIsNone(batch.input_ids)
        self.assertEqual(self.future_map.new_seq_lens_buf.tolist(), [-1234] * 4)
        self.assertIsNone(self.future_map.publish_ready)

    def test_decode_and_reused_prefill_rows_keep_batch_owned_lengths(self):
        batch = self._batch()
        self.future_map.stash(
            batch.req_pool_indices, RelayPayload(bonus_tokens=torch.tensor([40, 60]))
        )
        with patch(
            "sglang.srt.managers.schedule_batch.alloc_for_decode",
            return_value=torch.tensor([6, 7]),
        ):
            batch.prepare_for_decode()
            self._run(batch, [44, 66], [4, 6])
            batch.prepare_for_decode()
            self._run(batch, [49, 73], [5, 7])

            # Fresh requests reuse both pool rows. Prefill seeds new tokens and
            # supplies its own lengths, not the previous occupants' lengths.
            fresh = self._batch()
            fresh.forward_mode = ForwardMode.EXTEND
            fresh.prefill_input_ids_cpu = torch.tensor([5, 8])
            fresh.extend_lens = [1, 1]
            fresh.seq_lens = torch.tensor([2, 9])
            fresh.seq_lens_cpu = fresh.seq_lens.clone()
            self._run(fresh, [7, 17], [2, 9])
            fresh.prepare_for_decode()
            self._run(fresh, [10, 27], [3, 10])

    def test_mixed_prefill_reads_tokens_but_not_the_length_relay(self):
        batch = self._batch()
        self.future_map.stash(
            torch.tensor([2]), RelayPayload(bonus_tokens=torch.tensor([60]))
        )
        batch.forward_mode = ForwardMode.MIXED
        batch.prefill_input_ids_cpu = torch.tensor([10, 20])
        batch.mix_running_indices = torch.tensor([2])
        batch.mix_running_indices_cpu = torch.tensor([2])
        batch.extend_lens = [2, 1]
        self._run(batch, [23, 65], [3, 5])
        self.assertIsNone(batch.prefill_input_ids_cpu)
        self.assertIsNone(batch.mix_running_indices)
        self.assertEqual(
            self.future_map.output_tokens_buf[batch.req_pool_indices].tolist(), [23, 65]
        )


if __name__ == "__main__":
    unittest.main()
