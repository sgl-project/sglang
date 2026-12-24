"""Exercise cancellation receipt HTTP/IPC consumers without launching a model.

Most cases inject scheduler replies; the integration case uses the actual
scheduler, retirer and CPU row/token pools. Model/device startup is bypassed;
the route, cancellation methods, registry and IPC codecs are real. These tests
do not establish GPU completion.
"""

import asyncio
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

import httpx
import zmq
import zmq.asyncio
from fastapi import FastAPI

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE  # noqa: E402
from sglang.srt.entrypoints import http_server  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.srt.managers.cancellation_retirement import (  # noqa: E402
    CancellationRetirementRegistry,
)
from sglang.srt.managers.io_struct import (  # noqa: E402
    AbortReq,
    CancellationRetirementOutput,
    CancellationRetirementReq,
    GenerateReqInput,
    TokenizedGenerateReqInput,
    async_sock_recv,
    msgpack_decode,
    msgpack_encode,
)
from sglang.srt.managers.scheduler_components.output_sender import (  # noqa: E402
    SenderWrapper,
)
from sglang.srt.managers.scheduler_components.request_list import move  # noqa: E402
from sglang.srt.managers.tokenizer_manager import (  # noqa: E402
    ReqState,
    TokenizerManager,
)
from sglang.srt.observability.req_time_stats import APIServerReqTimeStats  # noqa: E402
from sglang.srt.runtime_context import (  # noqa: E402
    SpawnRanks,
    create_context,
    get_exec,
    get_serving,
    use_context,
)
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402
from sglang.srt.server_args import ServerArgs  # noqa: E402

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class TestCancelRetirementFrontend(unittest.IsolatedAsyncioTestCase, CustomTestCase):
    async def asyncSetUp(self):
        self.tasks = []
        self.args = ServerArgs(
            model_path="dummy", device="cpu", page_size=1, skip_tokenizer_init=True
        )
        self.scope = use_context(
            create_context(self.args, role="tokenizer", ranks=SpawnRanks(world_rank=0))
        )
        self.scope.__enter__()
        self.addCleanup(self.scope.__exit__, None, None, None)
        self.feature = envs.SGLANG_ENABLE_CANCEL_RETIREMENT_RECEIPTS.override(True)
        self.feature.__enter__()
        self.addCleanup(self.feature.__exit__, None, None, None)

        self.context = zmq.asyncio.Context()
        self.addCleanup(self.context.term)
        self.scheduler_input = self.context.socket(zmq.PULL)
        self.addCleanup(self.scheduler_input.close, linger=0)
        self.scheduler_input.bind("inproc://cancel-retirement-frontend")
        self.sender = zmq.Socket(self.context, zmq.PUSH)
        self.addCleanup(self.sender.close, linger=0)
        self.sender.connect("inproc://cancel-retirement-frontend")

        def init_ipc(manager, port_args):
            manager.tokenizer_ipc_name = None
            manager.send_to_scheduler = self.sender

        # Use the constructor's registry, dispatch table and feature snapshot.
        with (
            patch(
                "sglang.srt.managers.tokenizer_manager.ModelConfig.from_server_args",
                return_value=SimpleNamespace(
                    is_generation=True,
                    is_multimodal=False,
                    hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
                ),
            ),
            patch.object(TokenizerManager, "init_ipc_channels", init_ipc),
            patch.object(TokenizerManager, "init_metric_collector_watchdog"),
        ):
            self.tm = TokenizerManager(self.args, port_args=None)

        self.prior_state = http_server.get_global_state()
        http_server.set_global_state(SimpleNamespace(tokenizer_manager=self.tm))
        self.addCleanup(http_server.set_global_state, self.prior_state)
        app = FastAPI()
        app.add_api_route("/abort_request", http_server.abort_request, methods=["POST"])
        self.client = httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        )
        self.addAsyncCleanup(self.client.aclose)
        self.addAsyncCleanup(self._cancel_tasks)

    async def _cancel_tasks(self):
        for task in self.tasks:
            if not task.done():
                task.cancel()
        await asyncio.gather(*self.tasks, return_exceptions=True)

    def _state(self, rid="request", instance="instance-a", **request_fields):
        obj = GenerateReqInput(rid=rid, text="hello", **request_fields)
        obj.normalize_batch_and_arguments()
        state = ReqState(
            out_list=[],
            finished=False,
            event=asyncio.Event(),
            obj=obj,
            time_stats=APIServerReqTimeStats(),
            dispatched=True,
            request_instance_id=instance,
        )
        self.tm.rid_to_state[rid] = state
        return state

    def _tokenized(self, state):
        return TokenizedGenerateReqInput(
            rid=state.obj.rid,
            input_text="",
            input_ids=array("q", [1]),
            input_embeds=None,
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=1),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            time_stats=APIServerReqTimeStats(),
        )

    async def _cancel(self, cancellation_id="cancel", rid="request", timeout=0):
        return await self.client.post(
            "/abort_request",
            json={
                "rid": rid,
                "wait_for_retirement": True,
                "cancellation_id": cancellation_id,
                "timeout_seconds": timeout,
            },
        )

    async def _next_request(self):
        return await asyncio.wait_for(async_sock_recv(self.scheduler_input), 1)

    async def _no_request(self):
        with self.assertRaises(zmq.Again):
            await self.scheduler_input.recv(flags=zmq.NOBLOCK)

    def _receipt(self, request, *, instance=None, status="retired", reason=""):
        output = CancellationRetirementOutput(
            rid=request.rid,
            cancellation_id=request.cancellation_id,
            request_instance_id=instance or request.request_instance_id,
            status=status,
            reason=reason,
        )
        output = msgpack_decode(msgpack_encode(output))
        self.assertIsInstance(output, CancellationRetirementOutput)
        self.tm._result_dispatcher(output)

    async def test_default_abort_keeps_empty_200_and_legacy_dispatch(self):
        self._state()
        with envs.SGLANG_ENABLE_CANCEL_RETIREMENT_RECEIPTS.override(False):
            response = await self.client.post("/abort_request", json={"rid": "request"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.content, b"")
        request = await self._next_request()
        self.assertIsInstance(request, AbortReq)
        self.assertEqual(request.rid, "request")
        self.assertFalse(hasattr(request, "wait_for_retirement"))

    async def test_predispatch_wait_fences_non_admission_without_scheduler_ipc(self):
        state = self._state()
        state.dispatched = False
        self.tm.enable_metrics = True
        self.tm.metrics_collector = Mock()
        predecessor = self._state("previous", instance="previous-instance")
        predecessor.dispatched = False
        waiting = asyncio.create_task(
            self.tm._wait_for_predecessor_dispatch(predecessor.obj.rid, state.obj.rid)
        )
        self.tasks.append(waiting)
        await asyncio.sleep(0)
        self.assertFalse(waiting.done())

        response = await self._cancel()

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "retired")
        self.assertFalse(await asyncio.wait_for(waiting, timeout=1))
        self.assertFalse(predecessor.abort_sent)
        self.assertTrue(state.abort_sent)
        self.tm.metrics_collector.observe_one_aborted_request.assert_called_once()
        await self._no_request()

        # A later disconnect must reuse the fence, not send a legacy abort too.
        self.tm.abort_request(state.obj.rid)
        self.tm.metrics_collector.observe_one_aborted_request.assert_called_once()
        await self._no_request()

    async def test_pending_generation_send_requires_scheduler_retirement(self):
        state = self._state()
        state.dispatched = False
        tokenized = self._tokenized(state)
        loop = asyncio.get_running_loop()
        generation_send = loop.create_future()
        generation_started = asyncio.Event()
        dispatched = []

        def dispatch(obj):
            dispatched.append(obj)
            if isinstance(obj, TokenizedGenerateReqInput):
                generation_started.set()
                return generation_send
            future = loop.create_future()
            future.set_result(None)
            return future

        with patch.object(self.tm, "_dispatch_to_scheduler", side_effect=dispatch):
            generation_task = asyncio.create_task(self.tm._send_one_request(tokenized))
            self.tasks.append(generation_task)
            await asyncio.wait_for(generation_started.wait(), 1)
            self.assertFalse(state.dispatched)

            pending = await self._cancel()
            self.assertEqual(pending.status_code, 202)
            self.assertEqual(pending.json()["status"], "pending")
            self.assertEqual(len(dispatched), 2)
            self.assertIsInstance(dispatched[0], TokenizedGenerateReqInput)
            control = dispatched[1]
            self.assertIsInstance(control, CancellationRetirementReq)

            generation_send.set_result(None)
            await generation_task
            self.assertTrue(state.dispatched)
            retry = await self._cancel()
            self.assertEqual(retry.status_code, 202)

            self._receipt(control, status="retired")
            confirmed = await self._cancel()
            self.assertEqual(confirmed.status_code, 200)
            self.assertEqual(confirmed.json()["status"], "retired")

    async def test_completed_generation_send_skips_enqueue_marker(self):
        """A send already complete on return needs no enqueue table mutation."""
        state = self._state()
        tokenized = self._tokenized(state)
        loop = asyncio.get_running_loop()

        class NoEnqueueWrites(dict):
            def __setitem__(self, key, value):
                raise AssertionError("completed send wrote an enqueue marker")

        self.tm._cancel_retirement_enqueues = NoEnqueueWrites()

        def dispatch(_):
            future = loop.create_future()
            future.set_result(None)
            return future

        with patch.object(self.tm, "_dispatch_to_scheduler", side_effect=dispatch):
            await self.tm._send_one_request(tokenized)
        self.assertTrue(state.dispatched)

    async def test_repeated_abort_uses_instance_identity_not_other_states_marks(self):
        """A later disconnect must not scan or claim another instance's wait."""
        state = self._state()
        other = self._state(rid="other", instance="instance-b")
        self.tm._cancel_retirement_abort_marks["other-wait"] = other
        self.tm._cancel_retirement_wait_instance_ids[other.request_instance_id] = (
            "other-wait"
        )

        class NoValueScans(dict):
            @property
            def values(self):
                raise AssertionError("abort must not scan wait-owned states")

        self.tm._cancel_retirement_wait_instance_ids = NoValueScans(
            self.tm._cancel_retirement_wait_instance_ids
        )
        self.tm._cancel_retirement_abort_marks = NoValueScans(
            self.tm._cancel_retirement_abort_marks
        )
        state.abort_sent = True
        self.tm.abort_request(state.obj.rid)
        await self._no_request()
        self.assertIs(self.tm._cancel_retirement_abort_marks["other-wait"], other)

        # A repeat abort during a wait releases the wait and sends AbortReq immediately.
        self.tm._cancel_retirement_abort_marks["current-wait"] = state
        self.tm._cancel_retirement_wait_instance_ids[state.request_instance_id] = (
            "current-wait"
        )
        self.tm.abort_request(state.obj.rid)
        abort_req = await self._next_request()
        self.assertIsInstance(abort_req, AbortReq)
        self.assertEqual(abort_req.rid, state.obj.rid)
        self.assertNotIn(
            state.request_instance_id,
            self.tm._cancel_retirement_wait_instance_ids,
        )
        self.assertNotIn("current-wait", self.tm._cancel_retirement_abort_marks)

        # The wait was already released above, so the receipt is a no-op.
        self._receipt(
            CancellationRetirementReq(
                rid=state.obj.rid,
                cancellation_id="current-wait",
                request_instance_id=state.request_instance_id,
            )
        )
        self.assertNotIn(
            state.request_instance_id, self.tm._cancel_retirement_wait_instance_ids
        )

        state.request_instance_id = None
        self.tm.abort_request(state.obj.rid)
        await self._no_request()

    async def test_dispatched_wait_marks_abort_once_and_deduplicates_disconnect(self):
        state = self._state()
        self.tm.enable_metrics = True
        self.tm.metrics_collector = Mock()

        response = await self._cancel()
        control = await self._next_request()

        self.assertEqual(response.status_code, 202)
        self.assertIsInstance(control, CancellationRetirementReq)
        self.assertTrue(state.abort_sent)
        self.tm.metrics_collector.observe_one_aborted_request.assert_called_once()
        # A repeat abort releases the wait and sends AbortReq immediately.
        self.tm.abort_request(state.obj.rid)
        self.tm.metrics_collector.observe_one_aborted_request.assert_called_once()
        abort_req = await self._next_request()
        self.assertIsInstance(abort_req, AbortReq)

        self._receipt(control)
        await asyncio.sleep(0)
        self.assertNotIn(
            state.request_instance_id, self.tm._cancel_retirement_wait_instance_ids
        )
        await self._no_request()

    async def test_ordinary_prefix_abort_is_not_absorbed_by_exact_wait(self):
        """An exact retirement must not swallow an ordinary RID-prefix fan-out."""
        state = self._state(rid="job")
        self._state(rid="job-child", instance="instance-child")
        pending = await self._cancel(rid="job")
        self.assertEqual(pending.status_code, 202)
        control = await self._next_request()

        states = Mock(wraps=self.tm.rid_to_state)
        states.values.side_effect = AssertionError("repeat abort scanned live requests")
        with patch.object(self.tm, "rid_to_state", states):
            self.tm.abort_request("job")
        ordinary = await self._next_request()
        self.assertIsInstance(ordinary, AbortReq)
        self.assertTrue(ordinary.matches("job"))
        self.assertTrue(ordinary.matches("job-child"))
        # A successful exact wait keeps the ordinary abort marked as sent.
        self._receipt(control)
        await asyncio.sleep(0)
        self.assertTrue(state.abort_sent)
        await self._no_request()
        self.tm.abort_request("job")
        await self._no_request()

    async def test_unknown_capacity_restores_plain_abort_for_same_instance(self):
        """A full scheduler table must not leave an aborted client running."""
        state = self._state()
        self.tm.enable_metrics = True
        self.tm.metrics_collector = Mock()

        pending = await self._cancel()
        self.assertEqual(pending.status_code, 202)
        control = await self._next_request()
        self.tm._release_req_states_on_failure({state.obj.rid: state})
        ordinary = await self._next_request()
        self.assertIsInstance(ordinary, AbortReq)
        self.assertEqual(ordinary.rid, state.obj.rid)
        self._receipt(control, status="unknown", reason="receipt_capacity")
        capacity = await self._cancel()
        self.assertEqual(capacity.status_code, 429)
        self.assertEqual(capacity.json()["status"], "unknown")
        self.assertEqual(capacity.json()["reason"], "receipt_capacity")
        await self._no_request()
        self.tm.metrics_collector.observe_one_aborted_request.assert_called_once()
        self.assertFalse(self.tm._cancel_retirement_abort_marks)
        self.assertNotIn(
            state.request_instance_id, self.tm._cancel_retirement_wait_instance_ids
        )

    async def test_forwarded_abort_for_remote_worker_restores_dispatch_metric(self):
        self.tm.enable_metrics = True
        self.tm.metrics_collector = Mock()
        with get_serving().override(tokenizer_worker_num=2):
            self.tm.abort_request("remote-rid")
        self.tm.metrics_collector.observe_one_aborted_request.assert_called_once()
        request = await self._next_request()
        self.assertIsInstance(request, AbortReq)
        self.assertEqual(request.rid, "remote-rid")
        await self._no_request()

    async def test_refused_wait_does_not_double_count_a_manual_abort(self):
        state = self._state()
        self.tm.enable_metrics = True
        self.tm.metrics_collector = Mock()
        await self._cancel()
        control = await self._next_request()
        self.tm.metrics_collector.observe_one_aborted_request.assert_called_once()

        self._receipt(control, status="unsupported", reason="unsupported_request_queue")
        self.tm.abort_request(state.obj.rid)
        self.tm.metrics_collector.observe_one_aborted_request.assert_called_once()
        request = await self._next_request()
        self.assertIsInstance(request, AbortReq)
        await self._no_request()

    async def test_static_support_is_snapshotted_at_startup(self):
        with patch.object(
            self.tm,
            "_cancel_retirement_static_support_reason",
            wraps=self.tm._cancel_retirement_static_support_reason,
        ) as support:
            self.tm.init_cancel_retirement_static_support()
            support.assert_called_once()
            self.tm._cancel_retirement_static_support_error = "configured unsupported"
            response = await self._cancel()
            self.assertEqual(response.status_code, 422)
            support.assert_called_once()

    async def test_scheduler_rejection_restores_plain_abort_for_same_instance(self):
        state = self._state()
        pending = await self._cancel()
        self.assertEqual(pending.status_code, 202)
        control = await self._next_request()
        self.assertTrue(state.abort_sent)

        self._receipt(control, status="unsupported", reason="unsupported_request_queue")
        rejected = await self._cancel()
        self.assertEqual(rejected.status_code, 422)
        self.assertFalse(state.abort_sent)

        self.tm.abort_request(state.obj.rid)
        ordinary = await self._next_request()
        self.assertIsInstance(ordinary, AbortReq)
        self.assertEqual(ordinary.rid, state.obj.rid)

    async def test_scheduler_rejection_does_not_clear_reused_rid_abort(self):
        old_state = self._state(instance="instance-a")
        pending = await self._cancel()
        self.assertEqual(pending.status_code, 202)
        control = await self._next_request()
        new_state = self._state(instance="instance-b")
        new_state.abort_sent = True

        self._receipt(control, status="unsupported", reason="unsupported_request_queue")
        rejected = await self._cancel()
        self.assertEqual(rejected.status_code, 422)
        self.assertTrue(old_state.abort_sent)
        self.assertTrue(new_state.abort_sent)
        self.tm.abort_request(new_state.obj.rid)
        await self._no_request()

    async def test_scheduler_capacity_does_not_clear_reused_rid_abort(self):
        old_state = self._state(instance="instance-a")
        pending = await self._cancel()
        self.assertEqual(pending.status_code, 202)
        control = await self._next_request()
        new_state = self._state(instance="instance-b")
        new_state.abort_sent = True

        self._receipt(control, status="unknown", reason="receipt_capacity")
        capacity = await self._cancel()
        self.assertEqual(capacity.status_code, 429)
        self.assertEqual(capacity.json()["status"], "unknown")
        self.assertEqual(capacity.json()["reason"], "receipt_capacity")
        self.assertTrue(old_state.abort_sent)
        self.assertTrue(new_state.abort_sent)
        self.tm.abort_request(new_state.obj.rid)
        await self._no_request()

    async def test_disconnect_abort_is_sent_once_when_wait_is_rejected(self):
        state = self._state()
        pending = await self._cancel()
        self.assertEqual(pending.status_code, 202)
        control = await self._next_request()

        # Disconnect during the wait sends AbortReq immediately.
        self.tm._release_req_states_on_failure({state.obj.rid: state})
        abort_req = await self._next_request()
        self.assertIsInstance(abort_req, AbortReq)
        self.assertEqual(abort_req.rid, state.obj.rid)
        self._receipt(control, status="unsupported", reason="unsupported_request_queue")

        await self._no_request()
        rejected = await self._cancel()
        self.assertEqual(rejected.status_code, 422)

    async def test_rejected_wait_does_not_abort_reused_rid(self):
        old_state = self._state(instance="instance-a")
        pending = await self._cancel()
        self.assertEqual(pending.status_code, 202)
        control = await self._next_request()
        self.tm.abort_request(old_state.obj.rid)
        abort_req = await self._next_request()
        self.assertIsInstance(abort_req, AbortReq)

        new_state = self._state(instance="instance-b")
        self._receipt(control, status="unsupported", reason="unsupported_request_queue")
        await self._no_request()
        self.assertFalse(new_state.abort_sent)

    async def test_topology_is_rejected_before_an_unknown_rid_lookup(self):
        with get_serving().override(tokenizer_worker_num=2):
            self.tm.init_cancel_retirement_static_support()
            response = await self._cancel(rid="not-on-this-worker")
        self.assertEqual(response.status_code, 422)
        self.assertEqual(response.json()["status"], "unsupported")
        await self._no_request()

    async def test_abort_ipc_has_no_http_wait_fields(self):
        self.assertEqual(
            AbortReq.__struct_fields__,
            (
                "rid",
                "http_worker_ipc",
                "abort_all",
                "finished_reason",
                "abort_message",
                "weight_versions",
                "prefill_weight_versions",
                "from_non_owner",
            ),
        )

    async def test_send_one_request_reuses_the_state_lookup(self):
        state = self._state()
        tokenized = self._tokenized(state)

        class CountingStates(dict):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                self.get_calls = 0

            def get(self, *args, **kwargs):
                self.get_calls += 1
                return super().get(*args, **kwargs)

        states = CountingStates(self.tm.rid_to_state)
        self.tm.rid_to_state = states
        self.tm._skip_dispatch_if_aborted = Mock(return_value=True)
        await self.tm._send_one_request(tokenized)
        self.assertEqual(states.get_calls, 1)
        self.assertEqual(tokenized.request_instance_id, state.request_instance_id)

    async def test_init_req_state_uses_the_launch_flag_snapshot(self):
        self.tm.enable_cancel_retirement_receipts = False
        obj = GenerateReqInput(rid="feature-off", text="hello")
        obj.normalize_batch_and_arguments()
        with patch.object(
            envs.SGLANG_ENABLE_CANCEL_RETIREMENT_RECEIPTS,
            "get",
            side_effect=AssertionError("request path reread the environment"),
        ):
            self.tm._init_req_state(obj)
        self.assertIsNone(self.tm.rid_to_state[obj.rid].request_instance_id)

    async def test_timeout_retry_waits_for_receipt_not_ordinary_terminal(self):
        self._state()
        pending = await self._cancel()
        self.assertEqual(pending.status_code, 202)
        self.assertEqual(pending.json()["status"], "pending")
        self.assertEqual(pending.json()["completion_scope"], "scheduler_owned_request")
        request = await self._next_request()
        self.assertIsInstance(request, CancellationRetirementReq)

        self.tm._handle_abort_req(AbortReq(rid="request"))
        self.assertNotIn("request", self.tm.rid_to_state)
        retry = await self._cancel()
        self.assertEqual(retry.status_code, 202)
        self.assertEqual(retry.json()["status"], "pending")
        await self._no_request()

        self._receipt(request)
        retired = await self._cancel()
        self.assertEqual(retired.status_code, 200)
        self.assertEqual(retired.json()["status"], "retired")
        await self._no_request()

    async def test_reused_rid_does_not_rebind_retry_or_accept_old_receipt(self):
        self._state()
        self.assertEqual((await self._cancel("old-operation")).status_code, 202)
        old_request = await self._next_request()

        new_state = self._state(instance="instance-b")
        self.assertEqual((await self._cancel("new-operation")).status_code, 202)
        new_request = await self._next_request()
        self.assertNotEqual(
            old_request.request_instance_id, new_request.request_instance_id
        )

        self._receipt(new_request, instance=old_request.request_instance_id)
        self.assertEqual(
            self.tm._cancel_retirement_wait_instance_ids[new_state.request_instance_id],
            new_request.cancellation_id,
        )
        self._receipt(old_request)
        self.assertEqual((await self._cancel("old-operation")).status_code, 200)
        self.assertEqual((await self._cancel("new-operation")).status_code, 202)
        self.assertIs(self.tm.rid_to_state["request"], new_state)
        await self._no_request()

        self._receipt(new_request)
        self.assertEqual((await self._cancel("new-operation")).status_code, 200)
        conflict = await self._cancel("old-operation", rid="different-request")
        self.assertEqual(conflict.status_code, 400)
        self.assertIn("another request", conflict.text)
        await self._no_request()

    async def test_disconnected_http_waiter_does_not_cancel_shared_receipt(self):
        self._state()
        waiter = asyncio.create_task(self._cancel(timeout=30))
        self.tasks.append(waiter)
        request = await self._next_request()
        waiter.cancel()
        with self.assertRaises(asyncio.CancelledError):
            await waiter

        self._receipt(request)
        retry = await self._cancel()
        self.assertEqual(retry.status_code, 200)
        self.assertEqual(retry.json()["status"], "retired")
        await self._no_request()

    async def test_enqueue_failure_does_not_repeat_disconnect_abort(self):
        loop = asyncio.get_running_loop()
        state = self._state()
        enqueue_future = loop.create_future()
        original_dispatch = self.tm._dispatch_to_scheduler

        def dispatch(obj):
            if isinstance(obj, CancellationRetirementReq):
                return enqueue_future
            return original_dispatch(obj)

        with patch.object(self.tm, "_dispatch_to_scheduler", side_effect=dispatch):
            pending = await self._cancel("enqueue-failure-disconnect")
            self.assertEqual(pending.status_code, 202)
            # Disconnect during pending enqueue sends AbortReq immediately.
            self.tm._release_req_states_on_failure({state.obj.rid: state})
            abort_req = await self._next_request()
            self.assertIsInstance(abort_req, AbortReq)
            self.assertEqual(abort_req.rid, state.obj.rid)

            enqueue_future.set_exception(zmq.ZMQError("send failed"))
            await asyncio.sleep(0)
            await self._no_request()
            failed = await self._cancel("enqueue-failure-disconnect")
            self.assertEqual(failed.status_code, 409)
            self.assertTrue(state.abort_sent)
            self.assertNotIn(
                "enqueue-failure-disconnect",
                self.tm._cancel_retirement_abort_marks,
            )
            self.assertNotIn(
                state.request_instance_id,
                self.tm._cancel_retirement_wait_instance_ids,
            )
            self.tm.abort_request(state.obj.rid)
            await self._no_request()

    async def test_enqueue_failure_does_not_replay_into_reused_rid(self):
        loop = asyncio.get_running_loop()
        old_state = self._state(instance="instance-a")
        enqueue_future = loop.create_future()
        original_dispatch = self.tm._dispatch_to_scheduler

        def dispatch(obj):
            if isinstance(obj, CancellationRetirementReq):
                return enqueue_future
            return original_dispatch(obj)

        with patch.object(self.tm, "_dispatch_to_scheduler", side_effect=dispatch):
            pending = await self._cancel("enqueue-failure-reuse")
            self.assertEqual(pending.status_code, 202)
            self.tm.abort_request(old_state.obj.rid)
            abort_req = await self._next_request()
            self.assertIsInstance(abort_req, AbortReq)
            new_state = self._state(instance="instance-b")

            enqueue_future.set_exception(zmq.ZMQError("send failed"))
            for _ in range(10):
                if not self.tm._cancel_retirement_abort_marks:
                    break
                await asyncio.sleep(0)
            self.assertFalse(self.tm._cancel_retirement_abort_marks)
            await self._no_request()
            self.assertFalse(new_state.abort_sent)

    async def test_async_enqueue_failure_resolves_shared_receipt_without_http_waiter(
        self,
    ):
        loop = asyncio.get_running_loop()
        self._state()
        disconnected_future = loop.create_future()
        dispatched = []

        def fake_dispatch(obj):
            dispatched.append(obj)
            return disconnected_future if len(dispatched) == 1 else loop.create_future()

        with patch.object(self.tm, "_dispatch_to_scheduler", side_effect=fake_dispatch):
            waiter = asyncio.create_task(
                self._cancel(cancellation_id="async-disconnected", timeout=30)
            )
            self.tasks.append(waiter)
            await asyncio.sleep(0)
            waiter.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await waiter

            # Async zmq send failure arrives after the HTTP waiter disconnected.
            disconnected_future.set_exception(zmq.ZMQError("send failed"))
            await asyncio.sleep(0)

            retry = await self._cancel(cancellation_id="async-disconnected", timeout=0)
            self.assertEqual(retry.status_code, 409)
            self.assertEqual(retry.json()["status"], "unknown")
            self.assertIn("dispatch failed", retry.json()["reason"].lower())
            self.assertEqual(len(dispatched), 1)

            # Live waiter also wakes up immediately with unknown on async failure.
            attached_future = loop.create_future()
            fake_dispatch_second = lambda obj: dispatched.append(obj) or attached_future
            with patch.object(
                self.tm, "_dispatch_to_scheduler", side_effect=fake_dispatch_second
            ):
                attached = asyncio.create_task(
                    self._cancel(cancellation_id="async-attached", timeout=30)
                )
                self.tasks.append(attached)
                await asyncio.sleep(0)
                attached_future.set_exception(zmq.ZMQError("send failed"))
                response = await asyncio.wait_for(attached, 1)
                self.assertEqual(response.status_code, 409)
                self.assertEqual(response.json()["status"], "unknown")
                self.assertEqual(len(dispatched), 2)

    async def test_negative_results_remain_bound_after_rid_reuse(self):
        cases = (
            ("unknown", {}, 409),
            ("multimodal", {"image_data": "unused-image"}, 422),
            ("parallel", {"sampling_params": {"n": 2}}, 422),
        )
        for operation, fields, expected in cases:
            with self.subTest(operation=operation):
                rid = operation
                if fields:
                    self._state(rid=rid, **fields)
                first = await self._cancel(operation, rid=rid)
                self.assertEqual(first.status_code, expected, first.text)
                replacement = self._state(rid=rid, instance="replacement")
                retry = await self._cancel(operation, rid=rid)
                self.assertEqual(retry.status_code, expected, retry.text)
                self.assertEqual(retry.json(), first.json())
                self.assertIs(self.tm.rid_to_state[rid], replacement)
                await self._no_request()

        rid = "scheduler-rejected"
        self._state(rid=rid)
        self.assertEqual((await self._cancel(rid=rid)).status_code, 202)
        request = await self._next_request()
        self._receipt(request, status="unsupported")
        rejected = await self._cancel(rid=rid)
        self.assertEqual(rejected.status_code, 422)
        legacy = await self.client.post("/abort_request", json={"rid": rid})
        self.assertEqual(legacy.status_code, 200)
        # Scheduler rejection did not cancel the captured instance, so the
        # later plain abort remains eligible and reaches the scheduler.
        ordinary = await self._next_request()
        self.assertIsInstance(ordinary, AbortReq)
        self.assertEqual(ordinary.rid, rid)

    async def test_wait_requires_enabled_feature_exact_rid_and_bounded_timeout(self):
        self._state()
        with patch.object(self.tm, "enable_cancel_retirement_receipts", False):
            disabled = await self._cancel()
        self.assertEqual(disabled.status_code, 422)
        self.assertEqual(disabled.json()["status"], "unsupported")
        for fields in ({"abort_all": True}, {"rid": ""}, {"timeout_seconds": 31}):
            with self.subTest(fields=fields):
                response = await self.client.post(
                    "/abort_request",
                    json={
                        "rid": "request",
                        "wait_for_retirement": True,
                        "cancellation_id": "invalid",
                        **fields,
                    },
                )
                self.assertEqual(response.status_code, 400, response.text)
        await self._no_request()

    async def test_capacity_rejection_keeps_the_existing_waiter(self):
        self.tm._cancel_retirement_registry = CancellationRetirementRegistry(capacity=1)
        self._state()
        self.assertEqual((await self._cancel()).status_code, 202)
        request = await self._next_request()
        self._state(rid="other")
        full = await self._cancel("other-operation", rid="other")
        self.assertEqual(full.status_code, 429)
        self.assertIn("capacity", full.text.lower())
        await self._no_request()

        self._receipt(request)
        self.assertEqual((await self._cancel()).status_code, 200)

    async def test_completed_receipts_keep_their_binding_until_expiry(self):
        registry = CancellationRetirementRegistry(capacity=1)
        clock = SimpleNamespace(now=10.0)
        with patch(
            "sglang.srt.managers.cancellation_retirement.time",
            SimpleNamespace(monotonic=lambda: clock.now),
        ):
            completed = registry.create("done", "request", "instance")
            registry.resolve(
                CancellationRetirementOutput(
                    rid="request",
                    cancellation_id="done",
                    request_instance_id="instance",
                    status="retired",
                )
            )
            with self.assertRaisesRegex(ValueError, "capacity"):
                registry.create("other", "other-request", "other-instance")
            self.assertIs(registry.lookup("done", "request"), completed)
            self.assertEqual((await registry.wait(completed, 0)).status, "retired")
            clock.now += registry.ttl_seconds
            self.assertIsNone(registry.lookup("done", "request"))
            self.assertFalse(
                registry.create(
                    "other", "other-request", "other-instance"
                ).result.done()
            )

    async def test_unresolved_receipts_at_capacity_still_reject(self):
        registry = CancellationRetirementRegistry(capacity=256, ttl_seconds=300.0)
        for i in range(256):
            registry.create(f"pending-{i}", f"req-{i}", f"inst-{i}")
        with self.assertRaisesRegex(ValueError, "capacity"):
            registry.create("pending-256", "req-256", "inst-256")

    async def test_expiry_returns_unknown_to_a_waiting_http_caller(self):
        self.tm._cancel_retirement_registry = CancellationRetirementRegistry(
            capacity=1, ttl_seconds=0
        )
        self._state()
        waiter = asyncio.create_task(self._cancel(timeout=30))
        self.tasks.append(waiter)
        await self._next_request()
        other = await self._cancel("other-operation", rid="missing")
        self.assertEqual(other.status_code, 409)
        expired = await waiter
        self.assertEqual(expired.status_code, 409)
        self.assertEqual(expired.json()["status"], "unknown")
        self.assertIn("expired", expired.json()["reason"].lower())

    async def test_wait_expiry_does_not_repeat_disconnect_abort(self):
        self.tm._cancel_retirement_registry = CancellationRetirementRegistry(
            capacity=1, ttl_seconds=0
        )
        state = self._state()
        pending = await self._cancel()
        self.assertEqual(pending.status_code, 202)
        await self._next_request()
        self.tm._release_req_states_on_failure({state.obj.rid: state})
        abort_req = await self._next_request()
        self.assertIsInstance(abort_req, AbortReq)
        other = await self._cancel("other-operation", rid="missing")
        self.assertEqual(other.status_code, 409)
        await self._no_request()
        self.assertTrue(state.abort_metric_recorded)
        self.assertNotIn(
            state.request_instance_id, self.tm._cancel_retirement_wait_instance_ids
        )

    async def test_expiry_does_not_replay_into_reused_rid(self):
        self.tm._cancel_retirement_registry = CancellationRetirementRegistry(
            capacity=1, ttl_seconds=0
        )
        old_state = self._state(instance="instance-a")
        pending = await self._cancel()
        self.assertEqual(pending.status_code, 202)
        await self._next_request()
        self.tm.abort_request(old_state.obj.rid)
        abort_req = await self._next_request()
        self.assertIsInstance(abort_req, AbortReq)
        new_state = self._state(instance="instance-b")
        other = await self._cancel("other-operation", rid="missing")
        self.assertEqual(other.status_code, 409)
        self.assertIs(self.tm.rid_to_state[old_state.obj.rid], new_state)
        self.assertFalse(new_state.abort_sent)
        await self._no_request()

    async def test_registry_expiry_stops_at_the_oldest_live_receipt(self):
        registry = CancellationRetirementRegistry(ttl_seconds=10)
        clock = SimpleNamespace(now=0.0)
        with patch(
            "sglang.srt.managers.cancellation_retirement.time",
            SimpleNamespace(monotonic=lambda: clock.now),
        ):
            registry.create("oldest", "request", "instance")
            clock.now = 1.0
            registry.create("newer", "other", "other-instance")

            class UnexpectedExpiryCheck:
                def __rsub__(self, _):
                    raise AssertionError("scanned past the oldest live receipt")

            registry._receipts["newer"].created = UnexpectedExpiryCheck()
            clock.now = 2.0
            self.assertIsNotNone(registry.lookup("oldest", "request"))

    async def test_late_reply_expires_without_another_registry_operation(self):
        registry = CancellationRetirementRegistry()
        clock = SimpleNamespace(now=10.0)
        with patch(
            "sglang.srt.managers.cancellation_retirement.time",
            SimpleNamespace(monotonic=lambda: clock.now),
        ):
            receipt = registry.create("late-cancel", "request", "instance-a")
            waiter = asyncio.create_task(registry.wait(receipt, timeout_seconds=30))
            self.tasks.append(waiter)
            await asyncio.sleep(0)
            clock.now += registry.ttl_seconds
            # No lookup/create triggers expiry before this late scheduler reply.
            registry.resolve(
                CancellationRetirementOutput(
                    rid="request",
                    cancellation_id="late-cancel",
                    request_instance_id="instance-a",
                    status="retired",
                )
            )
            result = await asyncio.wait_for(waiter, 1)
            self.assertEqual(result.status, "unknown")
            self.assertIn("expired", result.reason.lower())
            self.assertIsNone(registry.lookup("late-cancel", "request"))

    async def test_native_cancel_waits_for_held_generation_not_control_rid(self):
        """A native cancel follows its held generation and replies on the control RID."""
        from test_scheduler_cancellation_retirement import make_cpu_scheduler

        outputs = []
        with get_exec().features.override(enable_memory_saver=True):
            scheduler = make_cpu_scheduler(lambda output, req: outputs.append(output))
        tags = scheduler.weight_updater.offload_tags
        tags.add(GPU_MEMORY_TYPE_KV_CACHE)
        generation = self._tokenized(self._state("internal", instance=None))
        control = CancellationRetirementReq(
            rid="control",
            target_rid=generation.rid,
            request_instance_id=generation.rid,
            cancellation_id="cancel",
        )
        scheduler.process_input_requests([generation, control])
        self.assertFalse(outputs)
        tags.remove(GPU_MEMORY_TYPE_KV_CACHE)
        scheduler.process_input_requests([])
        self.assertFalse(scheduler.waiting_queue)
        abort, receipt = outputs
        self.assertEqual(abort.rid, generation.rid)
        self.assertEqual((receipt.rid, receipt.status), ("control", "retired"))

    async def test_http_wait_for_generation_held_while_kv_is_released(self):
        from test_scheduler_cancellation_retirement import make_cpu_scheduler

        outputs = []
        with get_exec().features.override(enable_memory_saver=True):
            scheduler = make_cpu_scheduler(lambda output, req: outputs.append(output))
        tags = scheduler.weight_updater.offload_tags
        tags.add(GPU_MEMORY_TYPE_KV_CACHE)
        state = self._state()
        await self.tm._send_one_request(self._tokenized(state))
        generation = await self._next_request()
        generation.unwrap_pickle_fields()
        scheduler.process_input_requests([generation])
        self.assertFalse(scheduler.waiting_queue)

        pending = await self._cancel()
        self.assertEqual(pending.status_code, 202)
        control = await self._next_request()
        # A different instance sharing the RID must still get an immediate reply.
        stale = CancellationRetirementReq(
            rid=control.rid, request_instance_id="stale", cancellation_id="other"
        )
        scheduler.process_input_requests([control, stale])
        self.assertEqual([out.cancellation_id for out in outputs], ["other"])
        self.assertEqual(outputs.pop().status, "unknown")

        tags.remove(GPU_MEMORY_TYPE_KV_CACHE)
        scheduler.process_input_requests([])
        self.assertFalse(scheduler.waiting_queue)
        self.assertEqual(
            [type(output) for output in outputs],
            [AbortReq, CancellationRetirementOutput],
        )
        for output in outputs:
            self.tm._result_dispatcher(output)
        response = await self._cancel()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "retired")
        await self._no_request()

    async def test_http_retirement_follows_real_scheduler_cpu_resource_release(self):
        from test_scheduler_cancellation_retirement import (
            allocate_cpu_req,
            make_cpu_scheduler,
        )

        state = self._state()
        replies = self.context.socket(zmq.PULL)
        self.addCleanup(replies.close, linger=0)
        replies.bind("inproc://cancel-retirement-output")
        output_sender = zmq.Socket(self.context, zmq.PUSH)
        self.addCleanup(output_sender.close, linger=0)
        output_sender.connect("inproc://cancel-retirement-output")

        scheduler = make_cpu_scheduler(None)
        scheduler.ipc_channels.send_to_tokenizer = SenderWrapper(output_sender)
        target = allocate_cpu_req(
            scheduler, rid="request", instance=state.request_instance_id
        )
        neighbor = allocate_cpu_req(scheduler, rid="neighbor", instance="neighbor")
        move([target, neighbor], scheduler.waiting_queue)
        self.assertEqual(scheduler.req_to_token_pool.available_size(), 6)
        self.assertEqual(scheduler.token_to_kv_pool_allocator.available_size(), 26)

        waiter = asyncio.create_task(self._cancel(timeout=30))
        self.tasks.append(waiter)
        request = await self._next_request()
        self.assertIsInstance(request, CancellationRetirementReq)
        self.assertTrue(target.kv.holds_kv)
        self.assertFalse(waiter.done())
        scheduler.handle_cancellation_retirement(request)

        terminal = await asyncio.wait_for(async_sock_recv(replies), 1)
        self.assertIsInstance(terminal, AbortReq)
        self.tm._result_dispatcher(terminal)
        self.assertNotIn("request", self.tm.rid_to_state)
        self.assertFalse(waiter.done())

        receipt = await asyncio.wait_for(async_sock_recv(replies), 1)
        self.assertIsInstance(receipt, CancellationRetirementOutput)
        self.assertEqual(receipt.status, "retired")
        self.assertFalse(target.kv.holds_kv)
        self.assertTrue(target.kv.is_kv_released)
        self.assertEqual(scheduler.req_to_token_pool.available_size(), 7)
        self.assertEqual(scheduler.token_to_kv_pool_allocator.available_size(), 29)
        self.assertTrue(neighbor.kv.holds_kv)
        self.assertFalse(neighbor.finished())
        self.assertEqual(list(scheduler.waiting_queue), [neighbor])

        self.tm._result_dispatcher(receipt)
        response = await asyncio.wait_for(waiter, 1)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "retired")

    async def test_terminal_enqueue_failures_bind_unknown_receipt(self):
        self._state()

        def enqueue(req):
            if req.cancellation_id == "raise":
                raise OSError("enqueue failed")
            loop = asyncio.get_running_loop()
            future = loop.create_future()
            if req.cancellation_id == "already-failed":
                future.set_exception(OSError("enqueue failed"))
            else:
                loop.call_soon(future.cancel)
            return future

        with patch.object(
            self.tm, "_dispatch_to_scheduler", side_effect=enqueue
        ) as send:
            for key, timeout in (("raise", 0), ("already-failed", 0), ("cancelled", 1)):
                with self.subTest(cancellation_id=key):
                    answer = await self._cancel(key, timeout=timeout)
                    self.assertEqual(answer.status_code, 409)
                    self.assertEqual(answer.json()["status"], "unknown")
                    self.assertEqual(
                        answer.json()["reason"],
                        "Cancellation dispatch failed; retirement is unknown",
                    )
                    self.assertEqual((await self._cancel(key)).json(), answer.json())
            self.assertEqual(send.call_count, 3)


if __name__ == "__main__":
    unittest.main()
