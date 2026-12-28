"""Live max_queued_requests and max_prefill_tokens updates through
/set_internal_state, and the value types the endpoint lets through."""

import math
import unittest
from types import SimpleNamespace
from unittest import mock

import msgspec
from fastapi import FastAPI
from fastapi.testclient import TestClient

from sglang.srt import runtime_context as rc
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.io_struct import (
    SetInternalStateReq,
    SetInternalStateReqOutput,
)
from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

LAUNCH_PREFILL_TOKENS = 8192
CHUNK = 2048
LAUNCH_QUEUE = 8


def make_scheduler(**overrides):
    scheduler = SimpleNamespace(
        max_running_requests=64,
        max_queued_requests=LAUNCH_QUEUE,
        max_prefill_tokens=LAUNCH_PREFILL_TOKENS,
        chunked_prefill_size=CHUNK,
        dynamic_chunk_sizer=None,
        disaggregation_mode=DisaggregationMode.NULL,
        enable_priority_scheduling=False,
        running_batch=SimpleNamespace(batch_is_full=True),
        init_min_free_slots_delayer=mock.Mock(),
        metrics_reporter=SimpleNamespace(
            spec_total_num_accept_tokens=0, spec_total_num_forward_ct=0
        ),
        spec_algorithm=SimpleNamespace(
            is_none=lambda: False,
            is_dflash=lambda: False,
            is_dflash_family=lambda: True,
        ),
        draft_worker=mock.Mock(),
    )
    for key, value in overrides.items():
        setattr(scheduler, key, value)
    return scheduler


class InternalStateTestCase(CustomTestCase):
    def setUp(self):
        rc.reset_context()
        rc.publish(
            ServerArgs(
                model_path="dummy",
                max_prefill_tokens=LAUNCH_PREFILL_TOKENS,
                chunked_prefill_size=CHUNK,
                max_queued_requests=LAUNCH_QUEUE,
            ),
            role="test",
        )
        self.scheduler = make_scheduler()
        self.controller = SchedulerInternalStateController(
            scheduler=self.scheduler, record_step_time=False
        )

    def tearDown(self):
        rc.reset_context()

    def _set(self, **server_args) -> bool:
        req = SetInternalStateReq(server_args=server_args)
        return self.controller.set_internal_state(req).updated

    def _config(self, key):
        return rc.get_context().resolved_server_args_dict()[key]


class TestLiveQueueAndPrefillLimits(InternalStateTestCase):
    def test_max_queued_requests_updates_scheduler_and_readback(self):
        self.assertTrue(self._set(max_queued_requests=3))
        self.assertEqual(self.scheduler.max_queued_requests, 3)
        self.assertEqual(self._config("max_queued_requests"), 3)
        # Raising it again has no launch ceiling: nothing was sized from it.
        self.assertTrue(self._set(max_queued_requests=10_000))
        self.assertEqual(self.scheduler.max_queued_requests, 10_000)

    def test_null_lifts_the_queue_limit(self):
        self.assertTrue(self._set(max_queued_requests=None))
        self.assertIsNone(self.scheduler.max_queued_requests)
        self.assertIsNone(self._config("max_queued_requests"))

    def test_zero_queue_limit_is_refused_only_under_priority_scheduling(self):
        self.assertTrue(self._set(max_queued_requests=0))
        self.assertEqual(self.scheduler.max_queued_requests, 0)

        self.scheduler.max_queued_requests = LAUNCH_QUEUE
        self.scheduler.enable_priority_scheduling = True
        self.assertFalse(self._set(max_queued_requests=0))
        self.assertEqual(self.scheduler.max_queued_requests, LAUNCH_QUEUE)
        self.assertTrue(self._set(max_queued_requests=1))

    def test_queue_limit_is_refused_in_disaggregation_mode(self):
        for mode in (DisaggregationMode.PREFILL, DisaggregationMode.DECODE):
            with self.subTest(mode=mode):
                self.scheduler.disaggregation_mode = mode
                self.assertFalse(self._set(max_queued_requests=3))
                self.assertEqual(self.scheduler.max_queued_requests, LAUNCH_QUEUE)

    def test_max_prefill_tokens_lowers_the_scheduler_budget_only(self):
        self.assertTrue(self._set(max_prefill_tokens=4096))
        self.assertEqual(self.scheduler.max_prefill_tokens, 4096)
        # Buffers were sized from the config value, so it keeps the launch value.
        self.assertEqual(rc.get_schedule().max_prefill_tokens, LAUNCH_PREFILL_TOKENS)
        # Back up to the launch value is allowed.
        self.assertTrue(self._set(max_prefill_tokens=LAUNCH_PREFILL_TOKENS))
        self.assertEqual(self.scheduler.max_prefill_tokens, LAUNCH_PREFILL_TOKENS)

    def test_max_prefill_tokens_range_is_chunk_size_to_launch_value(self):
        self.assertTrue(self._set(max_prefill_tokens=CHUNK))
        for value in (CHUNK - 1, LAUNCH_PREFILL_TOKENS + 1, 0, -1):
            with self.subTest(value=value):
                self.assertFalse(self._set(max_prefill_tokens=value))
                self.assertEqual(self.scheduler.max_prefill_tokens, CHUNK)

    def test_max_prefill_tokens_floor_is_one_without_chunked_prefill(self):
        self.scheduler.chunked_prefill_size = None
        self.assertTrue(self._set(max_prefill_tokens=1))
        self.assertFalse(self._set(max_prefill_tokens=0))

    def test_max_prefill_tokens_is_refused_with_dynamic_chunking(self):
        self.scheduler.dynamic_chunk_sizer = object()
        self.assertFalse(self._set(max_prefill_tokens=4096))
        self.assertEqual(self.scheduler.max_prefill_tokens, LAUNCH_PREFILL_TOKENS)

    def test_readback_reports_the_live_prefill_budget(self):
        self.assertTrue(self._set(max_prefill_tokens=4096))
        self.scheduler.startup_time = 0.0
        self.scheduler.metrics_reporter.last_gen_throughput = 0.0
        state = {}
        self.controller._add_topology(state)
        self.assertEqual(state["effective_max_prefill_tokens"], 4096)

    def test_rejects_values_that_are_not_integers(self):
        for key in ("max_queued_requests", "max_prefill_tokens"):
            for value in (True, False, "4096", 4096.0, math.nan, math.inf, [4096]):
                with self.subTest(key=key, value=value):
                    self.assertFalse(self._set(**{key: value}))
        self.assertEqual(self.scheduler.max_queued_requests, LAUNCH_QUEUE)
        self.assertEqual(self.scheduler.max_prefill_tokens, LAUNCH_PREFILL_TOKENS)

    def test_null_prefill_budget_is_refused(self):
        self.assertFalse(self._set(max_prefill_tokens=None))
        self.assertEqual(self.scheduler.max_prefill_tokens, LAUNCH_PREFILL_TOKENS)

    def test_one_rejected_key_applies_nothing(self):
        for bad in ({"max_prefill_tokens": 1}, {"not_a_live_knob": 1}):
            for order in ("good_first", "bad_first"):
                with self.subTest(bad=bad, order=order):
                    good = {"max_queued_requests": 3}
                    args = {**good, **bad} if order == "good_first" else {**bad, **good}
                    self.assertFalse(self._set(**args))
                    self.assertEqual(self.scheduler.max_queued_requests, LAUNCH_QUEUE)
                    self.assertEqual(self._config("max_queued_requests"), LAUNCH_QUEUE)

    def test_numeric_keys_that_predate_this_change_refuse_bools_and_strings(self):
        for key in (
            "pp_max_micro_batch_size",
            "max_running_requests_cap",
            "speculative_accept_threshold_single",
            "speculative_accept_threshold_acc",
            "dspark_force_budget_frac",
        ):
            for value in (True, False, "1", "1.0", math.nan):
                with self.subTest(key=key, value=value):
                    self.assertFalse(self._set(**{key: value}))

    def test_boolean_worker_command_still_takes_a_bool(self):
        self.assertTrue(self._set(dspark_clear_info_records=True))
        self.scheduler.draft_worker.clear_info_records.assert_called_once()


class TestSetInternalStateOverHTTP(InternalStateTestCase):
    """Goes through the real route, request model and IPC encoding."""

    def setUp(self):
        super().setUp()
        from sglang.srt.entrypoints import http_server
        from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin

        self.received = []
        self.controllers = [
            self.controller,
            SchedulerInternalStateController(
                scheduler=make_scheduler(), record_step_time=False
            ),
        ]

        async def communicate(obj):
            # The struct a scheduler decodes off the socket.
            obj = msgspec.msgpack.decode(
                msgspec.msgpack.encode(obj), type=SetInternalStateReq
            )
            self.received.append(obj)
            return [c.set_internal_state(obj) for c in self.controllers]

        manager = SimpleNamespace(
            auto_create_handle_loop=mock.Mock(),
            set_internal_state_communicator=communicate,
            # No /dev/shm feature budget: a text model, or the budget is off.
            shm_feature_writer=None,
            record_config_updates=rc.get_context().override,
        )
        self.manager = manager

        async def set_internal_state(obj):
            return await TokenizerControlMixin.set_internal_state(manager, obj)

        manager.set_internal_state = set_internal_state
        patcher = mock.patch.object(
            http_server, "_global_state", SimpleNamespace(tokenizer_manager=manager)
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        app = FastAPI()
        app.add_api_route(
            "/set_internal_state",
            http_server.set_internal_state,
            methods=["POST", "PUT"],
        )
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def _post(self, body: str):
        return self.client.post(
            "/set_internal_state",
            content=body,
            headers={"content-type": "application/json"},
        )

    def _assert_unchanged(self):
        for controller in self.controllers:
            self.assertEqual(controller.scheduler.max_queued_requests, LAUNCH_QUEUE)
            self.assertEqual(
                controller.scheduler.max_prefill_tokens, LAUNCH_PREFILL_TOKENS
            )

    def test_update_reaches_every_scheduler(self):
        for method in (self.client.post, self.client.put):
            with self.subTest(method=method.__name__):
                response = method(
                    "/set_internal_state",
                    json={
                        "server_args": {
                            "max_queued_requests": 4,
                            "max_prefill_tokens": 4096,
                        }
                    },
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), [True, True])
                for controller in self.controllers:
                    self.assertEqual(controller.scheduler.max_queued_requests, 4)
                    self.assertEqual(controller.scheduler.max_prefill_tokens, 4096)

    def test_json_booleans_arrive_as_bools_and_are_refused(self):
        for key in (
            "max_queued_requests",
            "max_prefill_tokens",
            "pp_max_micro_batch_size",
            "max_running_requests_cap",
        ):
            for value in ("true", "false"):
                with self.subTest(key=key, value=value):
                    response = self._post(
                        '{"server_args": {"max_queued_requests": 3, '
                        f'"{key}": {value}}}}}'
                    )
                    self.assertEqual(response.status_code, 200)
                    self.assertEqual(response.json(), [False, False])
                    # Not coerced to 1 or 0 on the way in.
                    self.assertIs(self.received[-1].server_args[key], value == "true")
                    self._assert_unchanged()

    def test_strings_and_structured_values_are_refused_before_ipc(self):
        for value in ('"4"', '"1.0"', '"true"', '"4096"', "[]", "{}"):
            with self.subTest(value=value):
                response = self._post(
                    '{"server_args": {"max_queued_requests": 3, '
                    f'"max_prefill_tokens": {value}}}}}'
                )
                self.assertEqual(response.status_code, 422)
        self.assertEqual(self.received, [])
        self._assert_unchanged()

    def test_invalid_numbers_apply_nothing(self):
        for value in ("1.0", "4096.0", "1", "8193", "-1", "NaN", "Infinity"):
            with self.subTest(value=value):
                response = self._post(
                    '{"server_args": {"max_queued_requests": 3, '
                    f'"max_prefill_tokens": {value}}}}}'
                )
                self.assertEqual(response.status_code, 200)
                self.assertEqual(response.json(), [False, False])
                self._assert_unchanged()

    def test_null_lifts_the_queue_limit(self):
        response = self._post('{"server_args": {"max_queued_requests": null}}')
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), [True, True])
        for controller in self.controllers:
            self.assertIsNone(controller.scheduler.max_queued_requests)

    def _other_process_schedulers(self, *updated: bool):
        # Schedulers publish their own context, so an update they take leaves
        # the tokenizer's config as it was.
        async def communicate(obj):
            self.received.append(obj)
            return [SetInternalStateReqOutput(updated=u) for u in updated]

        self.manager.set_internal_state_communicator = communicate

    def test_tokenizer_with_a_shm_budget_follows_an_accepted_queue_limit(self):
        """A tokenizer that holds requests waiting for /dev/shm to the queue
        limit must use the limit the schedulers accepted, not the launch one."""
        self.manager.shm_feature_writer = object()
        self._other_process_schedulers(True, False)
        self._post('{"server_args": {"max_queued_requests": 4}}')
        self.assertEqual(rc.get_schedule().max_queued_requests, LAUNCH_QUEUE)

        self._other_process_schedulers(True, True)
        for body, value in (("4", 4), ("null", None)):
            with self.subTest(value=value):
                response = self._post(
                    f'{{"server_args": {{"max_queued_requests": {body}}}}}'
                )
                self.assertEqual(response.json(), [True, True])
                self.assertEqual(rc.get_schedule().max_queued_requests, value)

    def test_queue_limit_is_refused_when_several_tokenizer_workers_hold_it(self):
        """Only the worker that served the request hears the reply, so the
        update is refused before a scheduler applies it."""
        rc.get_context().override("test", tokenizer_worker_num=2)
        self._other_process_schedulers(True, True)
        # Without a /dev/shm budget no tokenizer worker reads the limit.
        response = self._post('{"server_args": {"max_queued_requests": 4}}')
        self.assertEqual(response.json(), [True, True])
        self.assertEqual(rc.get_schedule().max_queued_requests, LAUNCH_QUEUE)

        self.manager.shm_feature_writer = object()
        self.received.clear()
        response = self._post(
            '{"server_args": {"max_queued_requests": 4, "max_prefill_tokens": 4096}}'
        )
        self.assertEqual(response.json(), [False])
        self.assertEqual(self.received, [])
        self.assertEqual(rc.get_schedule().max_queued_requests, LAUNCH_QUEUE)

    def test_boolean_worker_command_and_null_reset_still_work(self):
        response = self._post(
            '{"server_args": {"dspark_clear_info_records": true, '
            '"dspark_force_budget_frac": null}}'
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json(), [True, True])
        for controller in self.controllers:
            worker = controller.scheduler.draft_worker
            worker.clear_info_records.assert_called_once()
            worker.set_dspark_forced_budget_frac.assert_called_with(None)


if __name__ == "__main__":
    unittest.main()
