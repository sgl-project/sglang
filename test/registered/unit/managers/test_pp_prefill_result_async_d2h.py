"""PD prefill under PP copies a result's sampled ids and EAGLE draft rows to the host
on the copy stream (SGLANG_ENABLE_PP_PREFILL_RESULT_ASYNC_D2H).

The result event that the loop synchronizes on must follow the copies, and the
result processing must read only those host copies, so that decode receives the
same draft rows as with the synchronous copies.
"""

import itertools
import unittest
from collections import deque
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.disaggregation.prefill import (  # noqa: E402
    SchedulerDisaggregationPrefillMixin,
)
from sglang.srt.disaggregation.utils import MetadataBuffers  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers import scheduler_pp_mixin as pp_mod  # noqa: E402
from sglang.srt.managers import utils as managers_utils  # noqa: E402
from sglang.srt.managers.req import Req  # noqa: E402
from sglang.srt.managers.scheduler_components.request_list import (  # noqa: E402
    IndexedReqList,
    KeyedReqList,
    ListKind,
)
from sglang.srt.managers.scheduler_pp_mixin import (  # noqa: E402
    PPBatchMetadata,
    SchedulerPPMixin,
)
from sglang.srt.managers.utils import (  # noqa: E402
    GenerationBatchResult,
    PrefillDraftHostRows,
    copy_pp_prefill_result_to_host,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from sglang.srt.speculative.eagle_info import EagleDraftInput  # noqa: E402
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm  # noqa: E402

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

HIDDEN = 8
DSA_TOPK = 4


def _draft_rows(bs, *, dsa=True):
    gen = torch.Generator().manual_seed(bs)
    return SimpleNamespace(
        topk_p=torch.rand(bs, 1, generator=gen),
        topk_index=torch.randint(0, 1000, (bs, 1), generator=gen),
        hidden_states=torch.randn(bs, HIDDEN, generator=gen),
        dsa_topk_indices=(
            torch.randint(0, 1000, (bs, DSA_TOPK), generator=gen, dtype=torch.int32)
            if dsa
            else None
        ),
    )


class _DeviceOnly:
    """A draft tensor the host must not read when host copies exist."""

    def __getattr__(self, name):
        raise AssertionError(f"device draft tensor read on the host ({name})")

    def __getitem__(self, index):
        raise AssertionError("device draft tensor indexed on the host")


def _output_recv_ops(*, async_d2h):
    """What one output receive does on a middle PP rank, in order."""
    ops = []
    scheduler = SchedulerPPMixin()
    scheduler._pp_prefill_result_async_d2h = async_d2h
    scheduler.pp_group = SimpleNamespace(is_first_rank=False, is_last_rank=False)
    scheduler.pp_comm_stream_ctx = nullcontext()
    scheduler.schedule_stream = object()
    recv_event = object()

    def wait_stream(stream):
        assert stream is scheduler.schedule_stream
        ops.append("wait for scheduler stream")

    def wait_event(event):
        assert event is recv_event
        ops.append("wait for output receive")

    scheduler.copy_stream = SimpleNamespace(
        wait_stream=wait_stream, wait_event=wait_event
    )

    @contextmanager
    def copy_stream_ctx():
        ops.append("enter copy stream")
        yield
        ops.append("exit copy stream")

    scheduler.copy_stream_ctx = copy_stream_ctx()
    result = SimpleNamespace(logits_output=None)

    def prep(*args):
        ops.append("prep result")
        return result

    def done_event(*args, **kwargs):
        ops.append("record result event")
        return object()

    scheduler._pp_prep_batch_result = prep
    scheduler._pp_result_done_event = done_event
    scheduler._pp_send_output_to_next_stage = lambda *args: []
    scheduler._pp_recv_dict_from_prev_stage = lambda: ({}, recv_event)
    target = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        reqs=[object()],
        contains_last_prefill_chunk=True,
        return_logprob=False,
    )

    def host_copy(copied):
        assert copied is result
        ops.append("host copies")

    with (
        patch.object(pp_mod, "copy_pp_prefill_result_to_host", side_effect=host_copy),
        published_topology(role="scheduler", ranks={"world_rank": 1}, pp_size=3),
    ):
        scheduler._pp_send_recv_and_preprocess_output_tensors(
            0,
            1,
            [None, target],
            [None, PPBatchMetadata(can_run_cuda_graph=False)],
            deque(),
            None,
        )
    return ops


class TestResultEventCoversHostCopies(CustomTestCase):
    def test_host_copies_follow_the_receive_and_precede_the_result_event(self):
        self.assertEqual(
            _output_recv_ops(async_d2h=True),
            [
                "enter copy stream",
                "wait for scheduler stream",
                "wait for output receive",
                "prep result",
                "host copies",
                "record result event",
                "exit copy stream",
            ],
        )

    def test_flag_off_takes_no_host_copies(self):
        self.assertNotIn("host copies", _output_recv_ops(async_d2h=False))


class TestHostCopiesGate(CustomTestCase):
    def _engaged(self, mode, pp_size, device, enabled):
        scheduler = SchedulerPPMixin()
        scheduler.spec_algorithm = SpeculativeAlgorithm.NONE
        scheduler.device = device
        scheduler.token_to_kv_pool_allocator = None
        with (
            envs.SGLANG_ENABLE_PP_PREFILL_RESULT_ASYNC_D2H.override(enabled),
            published_topology(
                role="scheduler", pp_size=pp_size, disaggregation_mode=mode
            ),
        ):
            scheduler.init_pp_loop_state()
        return scheduler._pp_prefill_result_async_d2h

    def test_only_pd_prefill_with_pp_on_cuda_takes_host_copies(self):
        combos = itertools.product(
            ("prefill", "decode", "null"), (1, 2), ("cuda", "cpu"), (True, False)
        )
        self.assertEqual(
            {combo for combo in combos if self._engaged(*combo)},
            {("prefill", 2, "cuda", True)},
        )


class TestCopyPPPrefillResultToHost(CustomTestCase):
    def _copy(self, result):
        copied = []

        def fake_d2h(tensor):
            copied.append(tensor)
            return tensor.clone()

        with patch.object(managers_utils, "_async_d2h", side_effect=fake_d2h):
            copy_pp_prefill_result_to_host(result)
        return copied

    def test_every_draft_row_and_the_sampled_ids_are_copied(self):
        for dsa in (True, False):
            with self.subTest(dsa=dsa):
                rows = _draft_rows(3, dsa=dsa)
                ids = torch.tensor([5, 6, 7], dtype=torch.int32)
                draft = EagleDraftInput(
                    topk_p=rows.topk_p,
                    topk_index=rows.topk_index,
                    hidden_states=rows.hidden_states,
                    bonus_tokens=ids,
                    num_tokens_per_req=1,
                    num_tokens_for_logprob_per_req=1,
                    dsa_topk_indices=rows.dsa_topk_indices,
                )
                result = GenerationBatchResult(
                    next_token_ids=ids, next_draft_input=draft
                )
                copied = self._copy(result)

                sources = [ids, rows.hidden_states, rows.topk_p, rows.topk_index]
                if dsa:
                    sources.append(rows.dsa_topk_indices)
                self.assertEqual(len(copied), len(sources))
                for src in sources:
                    self.assertTrue(any(c is src for c in copied))
                host = result.prefill_draft_host
                self.assertIsInstance(host, PrefillDraftHostRows)
                self.assertIsNot(result.next_token_ids, ids)
                self.assertTrue(torch.equal(result.next_token_ids, ids))
                for got, want in (
                    (host.hidden_states, rows.hidden_states),
                    (host.topk_p, rows.topk_p),
                    (host.topk_index, rows.topk_index),
                ):
                    self.assertTrue(torch.equal(got, want))
                if dsa:
                    self.assertTrue(
                        torch.equal(host.dsa_topk_indices, rows.dsa_topk_indices)
                    )
                else:
                    self.assertIsNone(host.dsa_topk_indices)
                # The ring and the future map keep the device draft input.
                self.assertIs(result.next_draft_input, draft)
                self.assertIs(draft.hidden_states, rows.hidden_states)

    def test_result_without_eagle_draft_copies_only_the_sampled_ids(self):
        ids = torch.tensor([1, 2], dtype=torch.int32)
        result = GenerationBatchResult(next_token_ids=ids, next_draft_input=None)
        self.assertEqual(len(self._copy(result)), 1)
        self.assertIsNone(result.prefill_draft_host)
        self.assertTrue(torch.equal(result.next_token_ids, ids))


class TestPrefillResultReadsHostRows(CustomTestCase):
    """The rows a finished request carries to decode (metadata buffer) are the
    same whether they come from the host copies or from synchronous copies."""

    def _process(self, *, draft_input, draft_host):
        reqs = [Req(f"r{i}", "", list(range(12)), SamplingParams()) for i in range(2)]
        for i, req in enumerate(reqs):
            req.pending_bootstrap = False
            req.metadata_buffer_index = i
        batch = SimpleNamespace(
            reqs=reqs,
            chunked_req=None,
            spec_info=draft_input,
            prefill_stats=None,
            dp_cooperation_info=None,
        )
        result = GenerationBatchResult(
            logits_output=None,
            next_token_ids=torch.tensor([11, 12], dtype=torch.int32),
            next_draft_input=draft_input,
            copy_done=None,
            prefill_draft_host=draft_host,
        )
        scheduler = SimpleNamespace(
            chunked_req=None,
            batch_result_processor=SimpleNamespace(
                snapshot_auxiliary_output_starts=Mock(return_value=[]),
                move_logprobs_to_cpu=Mock(),
                consume_auxiliary_output=Mock(),
                _maybe_collect_customized_info=Mock(),
            ),
            spec_algorithm=SimpleNamespace(is_eagle=lambda: True),
            checkpoint_disagg_prefill=Mock(),
            disagg_prefill_early_send_on=False,
            disagg_prefill_transfer_queue=IndexedReqList(ListKind.PD_SENDING),
            prefill_launched_reqs=KeyedReqList(ListKind.PREFILL_LAUNCHED),
            send_kv=Mock(),
            metrics_reporter=SimpleNamespace(report_prefill_stats=Mock()),
            maybe_send_health_check_signal=Mock(),
        )
        SchedulerDisaggregationPrefillMixin.process_batch_result_disagg_prefill(
            scheduler, batch, result
        )
        self.assertEqual(scheduler.send_kv.call_count, len(reqs))
        buffers = MetadataBuffers(
            2,
            hidden_size=HIDDEN,
            hidden_states_dtype=torch.float32,
            max_sampling_mask_tokens=0,
            output_dsa_topk_indices_dim=DSA_TOPK,
        )
        for req in reqs:
            buffers.set_buf(req)
        return reqs, buffers

    def test_host_rows_reach_decode_unchanged(self):
        for dsa in (True, False):
            with self.subTest(dsa=dsa), published_topology(role="scheduler"):
                rows = _draft_rows(2, dsa=dsa)
                ref_reqs, ref_buf = self._process(draft_input=rows, draft_host=None)
                device_only = SimpleNamespace(
                    topk_p=_DeviceOnly(),
                    topk_index=_DeviceOnly(),
                    hidden_states=_DeviceOnly(),
                    dsa_topk_indices=_DeviceOnly(),
                )
                host = PrefillDraftHostRows(
                    hidden_states=rows.hidden_states.clone(),
                    topk_p=rows.topk_p.clone(),
                    topk_index=rows.topk_index.clone(),
                    dsa_topk_indices=(
                        None if not dsa else rows.dsa_topk_indices.clone()
                    ),
                )
                reqs, buf = self._process(draft_input=device_only, draft_host=host)

                for ref, req in zip(ref_reqs, reqs):
                    self.assertEqual(req.output_ids, ref.output_ids)
                    for got, want in (
                        (req.hidden_states_tensor, ref.hidden_states_tensor),
                        (req.output_topk_p, ref.output_topk_p),
                        (req.output_topk_index, ref.output_topk_index),
                    ):
                        self.assertTrue(torch.equal(got, want))
                    if dsa:
                        self.assertTrue(
                            torch.equal(
                                req.output_dsa_topk_indices,
                                ref.output_dsa_topk_indices,
                            )
                        )
                    else:
                        self.assertIsNone(req.output_dsa_topk_indices)
                for got, want in (
                    (buf.output_ids, ref_buf.output_ids),
                    (buf.output_topk_p, ref_buf.output_topk_p),
                    (buf.output_topk_index, ref_buf.output_topk_index),
                    (buf.output_hidden_states, ref_buf.output_hidden_states),
                    (buf.output_dsa_topk_indices, ref_buf.output_dsa_topk_indices),
                ):
                    self.assertTrue(torch.equal(got, want))


if __name__ == "__main__":
    unittest.main()
