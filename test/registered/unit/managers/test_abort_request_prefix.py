"""Unit tests for abort-by-rid-prefix on the tokenizer side.

With prefix=True, the rid is treated as a prefix — the early-return gate
matches any tracked rid starting with it, matching tokenizer-held (not yet
dispatched) requests are resolved locally, and the AbortReq is forwarded with
prefix=True. Scheduler-side matching is always ``rid.startswith``
(``AbortReq.matches``).
"""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, Mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.io_struct import AbortReq
from sglang.srt.managers.tokenizer_manager import ReqState, TokenizerManager
from sglang.srt.runtime_context import get_context

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_tokenizer_manager(case, rids=(), tokenizer_worker_num=1) -> TokenizerManager:
    """Create a TokenizerManager with mocked dependencies, bypassing __init__."""
    override = get_context().override_server_args(
        tokenizer_worker_num=tokenizer_worker_num
    )
    override.install()
    case.addCleanup(override.restore)
    tm = TokenizerManager.__new__(TokenizerManager)
    tm.server_args = MagicMock()
    tm.enable_metrics = False
    tm.enable_lora = False
    tm.rid_to_state = {rid: Mock(abort_sent=False) for rid in rids}
    tm.send_to_scheduler = MagicMock()
    tm.tokenizer_ipc_name = None
    # The IPC boundary: sock_send's wire format varies (pickle/msgpack), so
    # tests observe dispatched objects here instead of on the zmq socket.
    tm._dispatch_to_scheduler = MagicMock()
    tm.encoder_dispatch_ready = {}
    tm.canary_info_hook = None
    tm.cuda_vmm_feature_transport = Mock()
    tm.cuda_vmm_feature_transport.prepare_for_dispatch_async = AsyncMock(
        return_value=[]
    )
    tm.positional_embeds_transport = Mock()
    tm.mm_processor = None
    return tm


def _sent_req(tm) -> AbortReq:
    tm._dispatch_to_scheduler.assert_called_once()
    return tm._dispatch_to_scheduler.call_args.args[0]


class TestAbortRequestPrefix(CustomTestCase):
    def test_prefix_match_sends_abort(self):
        tm = _make_tokenizer_manager(self, rids=["job-1-seq-0", "job-1-seq-1", "other"])
        tm.abort_request(rid="job-1", prefix=True)

        req = _sent_req(tm)
        self.assertEqual(req.rid, "job-1")
        self.assertTrue(req.prefix)
        self.assertFalse(req.abort_all)

    def test_prefix_without_match_is_ignored(self):
        tm = _make_tokenizer_manager(self, rids=["other-1", "other-2"])
        tm.abort_request(rid="job-1", prefix=True)

        tm._dispatch_to_scheduler.assert_not_called()

    def test_prefix_requires_full_prefix_not_substring(self):
        tm = _make_tokenizer_manager(self, rids=["seq-job-1"])
        tm.abort_request(rid="job-1", prefix=True)

        tm._dispatch_to_scheduler.assert_not_called()

    def test_exact_match_still_works_without_prefix(self):
        tm = _make_tokenizer_manager(self, rids=["job-1"])
        tm.abort_request(rid="job-1")

        req = _sent_req(tm)
        self.assertEqual(req.rid, "job-1")
        self.assertFalse(req.prefix)

    def test_exact_mode_does_not_prefix_match(self):
        # rid is only a prefix of a tracked request; exact mode must ignore it.
        tm = _make_tokenizer_manager(self, rids=["job-1-seq-0"])
        tm.abort_request(rid="job-1")

        tm._dispatch_to_scheduler.assert_not_called()

    def test_empty_rid_is_ignored(self):
        # An empty rid would prefix-match every request on the scheduler.
        tm = _make_tokenizer_manager(self, rids=["job-1"])
        tm.abort_request(rid="", prefix=True)

        tm._dispatch_to_scheduler.assert_not_called()

    def test_multi_tokenizer_worker_skips_local_check(self):
        # With >1 tokenizer workers, rid_to_state is not authoritative; the
        # abort must be forwarded even if this worker tracks no matching rid.
        tm = _make_tokenizer_manager(self, rids=[], tokenizer_worker_num=2)
        tm.abort_request(rid="job-1", prefix=True)

        req = _sent_req(tm)
        self.assertEqual(req.rid, "job-1")
        self.assertTrue(req.prefix)


def _make_state(rid: str) -> ReqState:
    # lora_path / lora_id model the real input-struct contract: always present,
    # None = base model (the lease finalizer does plain None checks on them).
    obj = SimpleNamespace(
        rid=rid, stream=False, return_logprob=False, lora_path=None, lora_id=None
    )
    return ReqState([], False, asyncio.Event(), obj, MagicMock())


def _make_tokenizer_manager_with_states(case, rids) -> TokenizerManager:
    tm = _make_tokenizer_manager(case)
    tm.rid_to_state = {rid: _make_state(rid) for rid in rids}
    return tm


class TestAbortTokenizerHeldRequests(CustomTestCase):
    """A prefix abort must also cover requests admitted to the tokenizer
    (rid_to_state populated in _init_req_state) but not yet dispatched to the
    scheduler, e.g. parked at the pause gate during a weight update. The
    scheduler cannot match those rids, so abort_request marks them abort_sent,
    the dispatch path skips them and their waiter finishes them as aborted."""

    def test_prefix_abort_flags_matching_states(self):
        tm = _make_tokenizer_manager_with_states(
            self, ["job-1-seq-0", "job-1-seq-1", "other"]
        )
        tm.abort_request(rid="job-1", prefix=True)

        self.assertTrue(tm.rid_to_state["job-1-seq-0"].abort_sent)
        self.assertTrue(tm.rid_to_state["job-1-seq-1"].abort_sent)
        self.assertFalse(tm.rid_to_state["other"].abort_sent)
        # The AbortReq is still forwarded for already-dispatched requests.
        self.assertEqual(_sent_req(tm).rid, "job-1")

    def test_exact_abort_flags_only_exact_state(self):
        tm = _make_tokenizer_manager_with_states(self, ["job-1", "job-1-seq-0"])
        tm.abort_request(rid="job-1")

        self.assertTrue(tm.rid_to_state["job-1"].abort_sent)
        self.assertFalse(tm.rid_to_state["job-1-seq-0"].abort_sent)

    def test_dispatch_resolves_flagged_request_locally(self):
        tm = _make_tokenizer_manager_with_states(self, ["job-1-seq-0"])
        state = tm.rid_to_state["job-1-seq-0"]
        tm.abort_request(rid="job-1", prefix=True)
        tm._dispatch_to_scheduler.reset_mock()

        asyncio.run(
            tm._send_one_request(SimpleNamespace(rid="job-1-seq-0", mm_inputs=None))
        )
        # Building the waiter finishes the skipped request.
        tm._wait_one_response(state.obj)

        tm._dispatch_to_scheduler.assert_not_called()
        self.assertTrue(state.finished)
        self.assertNotIn("job-1-seq-0", tm.rid_to_state)
        finish_reason = state.out_list[-1]["meta_info"]["finish_reason"]
        self.assertEqual(finish_reason["type"], "abort")

    def test_dispatch_sends_unflagged_request(self):
        tm = _make_tokenizer_manager_with_states(self, ["job-1", "other"])
        tm.abort_request(rid="job-1")
        tm._dispatch_to_scheduler.reset_mock()

        tokenized_obj = MagicMock()
        tokenized_obj.rid = "other"
        with unittest.mock.patch(
            "sglang.srt.managers.tokenizer_manager.wrap_shm_features",
            side_effect=lambda obj: obj,
        ):
            asyncio.run(tm._send_one_request(tokenized_obj))

        tm._dispatch_to_scheduler.assert_called_once_with(tokenized_obj)
        self.assertIn("other", tm.rid_to_state)

    def test_batch_dispatch_filters_flagged_requests(self):
        rids = ["job-1-seq-0", "job-1-seq-1"]
        tm = _make_tokenizer_manager_with_states(self, rids)
        states = [tm.rid_to_state[rid] for rid in rids]
        tm.abort_request(rid="job-1", prefix=True)
        tm._dispatch_to_scheduler.reset_mock()

        asyncio.run(
            tm._send_batch_request(
                [SimpleNamespace(rid=rid, mm_inputs=None) for rid in rids]
            )
        )
        for state in states:
            tm._wait_one_response(state.obj)

        tm._dispatch_to_scheduler.assert_not_called()
        self.assertEqual(tm.rid_to_state, {})
        for state in states:
            finish_reason = state.out_list[-1]["meta_info"]["finish_reason"]
            self.assertEqual(finish_reason["type"], "abort")


if __name__ == "__main__":
    unittest.main(verbosity=2)
