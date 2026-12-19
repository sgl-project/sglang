# Copyright 2023-2024 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""LoRA unloads in the tokenizer manager and the scheduler. Evicting the wrong
adapter, a pinned one, or none at all leaves the registry and the ranks
disagreeing about which adapters are resident, with no error; an unload that
reaches the ranks while a request still holds the adapter, or before a launched
step that ran it is done, frees weights that request is reading."""

import asyncio
import unittest
from collections import defaultdict, deque
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.lora.lora_registry import LoRARegistry
from sglang.srt.managers.io_struct import (
    LoadLoRAAdapterFromTensorsReqInput,
    LoadLoRAAdapterReqInput,
    LoRAUpdateOutput,
    PauseGenerationReqInput,
    UnloadLoRAAdapterReqInput,
)
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.pause_state import PauseState
from sglang.srt.managers.scheduler_pp_mixin import SchedulerPPMixin
from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

MAX_HOST_LORAS = 2
# Upper bound for steps that finish at once when correct; a broken counter or
# notification fails here instead of hanging the CPU job.
STEP_TIMEOUT_S = 5


class _Ranks:
    """Stands in for the scheduler fan-out: holds the adapter table the ranks
    would hold and answers every load or unload with it, as they do."""

    def __init__(self):
        self.adapters = {}
        self.unloaded = []
        self.unloaded_ids = []

    async def __call__(self, obj):
        if isinstance(obj, UnloadLoRAAdapterReqInput):
            del self.adapters[obj.lora_name]
            self.unloaded.append(obj.lora_name)
            self.unloaded_ids.append(obj.lora_id)
        else:
            self.adapters[obj.lora_name] = getattr(obj, "lora_path", "__tensor__")
        return [LoRAUpdateOutput(success=True, loaded_adapters=dict(self.adapters))]


def _manager(ranks):
    manager = TokenizerControlMixin()
    manager.auto_create_handle_loop = Mock()
    manager.lora_update_lock = asyncio.Lock()
    manager.lora_registry = LoRARegistry([])
    manager.pending_lora_unloads = {}
    manager.lora_ref_cache = {}
    manager.update_lora_adapter_communicator = ranks
    return manager


async def _load(manager, name, from_tensors, pinned=False):
    if from_tensors:
        request = LoadLoRAAdapterFromTensorsReqInput(
            lora_name=name,
            config_dict={},
            serialized_named_tensors=[b""],
            pinned=pinned,
        )
        return await manager.load_lora_adapter_from_tensors(request)
    request = LoadLoRAAdapterReqInput(
        lora_name=name, lora_path=f"/{name}", pinned=pinned
    )
    return await manager.load_lora_adapter(request)


class TestLoRALRUUnload(CustomTestCase):
    def _run(self, scenario):
        with get_context().override_server_args(
            enable_lora=True, dp_size=1, max_host_loras=MAX_HOST_LORAS
        ):
            for from_tensors in (False, True):
                with self.subTest(from_tensors=from_tensors):
                    asyncio.run(scenario(from_tensors))

    def test_least_recently_used_adapter_is_unloaded(self):
        async def scenario(from_tensors):
            ranks = _Ranks()
            manager = _manager(ranks)
            for name in ("a", "b"):
                self.assertTrue((await _load(manager, name, from_tensors)).success)
            # At the limit, not over it: nothing is unloaded yet.
            self.assertEqual(ranks.unloaded, [])
            # A request on "a" makes "b" the least recently used adapter.
            await manager.lora_registry.release(
                await manager.lora_registry.acquire("a")
            )

            result = await _load(manager, "c", from_tensors)

            self.assertTrue(result.success, result.error_message)
            self.assertEqual(ranks.unloaded, ["b"])
            self.assertEqual(set(manager.lora_registry.get_all_adapters()), {"a", "c"})
            self.assertEqual(set(result.loaded_adapters), {"a", "c"})
            self.assertEqual(manager.pending_lora_unloads, {})

        self._run(scenario)

    def test_pinned_adapter_is_skipped(self):
        async def scenario(from_tensors):
            ranks = _Ranks()
            manager = _manager(ranks)
            self.assertTrue(
                (await _load(manager, "a", from_tensors, pinned=True)).success
            )
            self.assertTrue((await _load(manager, "b", from_tensors)).success)

            result = await _load(manager, "c", from_tensors)

            self.assertTrue(result.success, result.error_message)
            self.assertEqual(ranks.unloaded, ["b"])
            self.assertEqual(set(manager.lora_registry.get_all_adapters()), {"a", "c"})

        self._run(scenario)

    def test_unload_waits_for_active_requests(self):
        """The unload parks until the last request holding the adapter releases
        it, then sends the ranks the ID those requests acquired."""

        async def scenario(from_tensors):
            ranks = _Ranks()
            manager = _manager(ranks)
            registry = manager.lora_registry
            self.assertTrue((await _load(manager, "a", from_tensors)).success)
            # Two requests hold "a".
            lora_id = await registry.acquire("a")
            self.assertEqual(await registry.acquire("a"), lora_id)

            waiting = asyncio.Event()
            wait_for_unload = registry.wait_for_unload

            async def spy(waited_id):
                waiting.set()
                await wait_for_unload(waited_id)

            registry.wait_for_unload = spy
            unload = asyncio.create_task(
                manager.unload_lora_adapter(UnloadLoRAAdapterReqInput(lora_name="a"))
            )
            waited = asyncio.create_task(waiting.wait())
            try:
                # Resume once the unload starts waiting or, if it never waits, ends.
                await asyncio.wait(
                    {unload, waited},
                    timeout=STEP_TIMEOUT_S,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                self.assertTrue(waiting.is_set(), "the unload never waited")
                # The fan-out stub never yields, so an unload that did not block on
                # the requests would have finished before this coroutine resumed.
                self.assertFalse(unload.done())

                await registry.release(lora_id)
                # Event-loop turns, not wall time: the woken unload re-checks the
                # count and must park again behind the second request.
                for _ in range(5):
                    await asyncio.sleep(0)
                self.assertFalse(unload.done(), "unloaded while a request held it")
                self.assertEqual(ranks.unloaded_ids, [])

                await registry.release(lora_id)
                result = await asyncio.wait_for(unload, STEP_TIMEOUT_S)
            finally:
                for task in (unload, waited):
                    task.cancel()
                await asyncio.gather(unload, waited, return_exceptions=True)

            self.assertTrue(result.success, result.error_message)
            self.assertEqual(ranks.unloaded_ids, [lora_id])
            self.assertEqual(manager.pending_lora_unloads, {})

        self._run(scenario)


class TestSchedulerLoRAUnload(CustomTestCase):
    def test_overlap_unload_waits_for_launched_forward(self):
        events = []
        scheduler = Scheduler.__new__(Scheduler)
        scheduler.forward_stream = object()
        scheduler.schedule_stream = Mock()
        scheduler.schedule_stream.wait_stream.side_effect = lambda stream: (
            events.append(("wait_stream", stream))
        )
        scheduler.tp_worker = Mock()

        def unload(req):
            events.append(("unload", req))
            return LoRAUpdateOutput(success=True)

        scheduler.tp_worker.unload_lora_adapter.side_effect = unload
        request = UnloadLoRAAdapterReqInput(lora_name="a", lora_id="a-id")

        with patch(
            "sglang.srt.managers.scheduler.control_request_all_gather_object",
            side_effect=lambda result: [result],
        ):
            scheduler.unload_lora_adapter(request)

        self.assertEqual(
            events,
            [("wait_stream", scheduler.forward_stream), ("unload", request)],
        )


class _PPStageDouble:
    """Binds real Scheduler/SchedulerPPMixin LoRA & PP verdict methods over an
    in-memory tagged channel without bypassing Scheduler.__init__."""

    _run_lora_update = Scheduler._run_lora_update
    load_lora_adapter = Scheduler.load_lora_adapter
    load_lora_adapter_from_tensors = Scheduler.load_lora_adapter_from_tensors
    unload_lora_adapter = Scheduler.unload_lora_adapter
    _pp_recv_stage0_verdict = SchedulerPPMixin._pp_recv_stage0_verdict
    _pp_send_stage0_verdict = SchedulerPPMixin._pp_send_stage0_verdict
    _pp_send_reqs_to_next_stage = SchedulerPPMixin._pp_send_reqs_to_next_stage

    def __init__(self, rank: int, pp_size: int, channels: dict, tp_worker):
        self.rank = rank
        self.pp_size = pp_size
        self.channels = channels
        self.pp_group = SimpleNamespace(
            is_first_rank=(rank == 0),
            is_last_rank=(rank == pp_size - 1),
        )
        self.tp_worker = tp_worker
        self.kv_event_lora_names = Mock()
        self._pp_verdict_send_work = []

    def wait_for_launched_forward(self):
        pass

    def _pp_send_pyobj_to_next_stage(
        self, data, async_send: bool = False, tag: int = 0
    ):
        next_rank = (self.rank + 1) % self.pp_size
        self.channels[(self.rank, next_rank, tag)].append(data)
        return [(self.rank, next_rank, tag)]

    def _pp_recv_pyobj_from_prev_stage(self, tag: int = 0):
        prev_rank = (self.rank - 1) % self.pp_size
        return self.channels[(prev_rank, self.rank, tag)].popleft()


class TestSchedulerLoRAUpdatePP(CustomTestCase):
    def _make_stages(self, workers):
        channels = defaultdict(deque)
        pp_size = len(workers)
        stages = [
            _PPStageDouble(rank, pp_size, channels, worker)
            for rank, worker in enumerate(workers)
        ]
        return stages, channels

    @staticmethod
    def _dispatch(stage, req):
        if isinstance(req, LoadLoRAAdapterReqInput):
            return stage.load_lora_adapter(req)
        if isinstance(req, LoadLoRAAdapterFromTensorsReqInput):
            return stage.load_lora_adapter_from_tensors(req)
        if isinstance(req, UnloadLoRAAdapterReqInput):
            return stage.unload_lora_adapter(req)
        raise AssertionError(f"Unexpected request: {req!r}")

    @staticmethod
    def _make_requests():
        return [
            (
                "load",
                LoadLoRAAdapterReqInput(
                    lora_name="a", lora_path="/missing", lora_id="a-id"
                ),
                "load_lora_adapter",
            ),
            (
                "load_from_tensors",
                LoadLoRAAdapterFromTensorsReqInput(
                    lora_name="a",
                    config_dict={},
                    serialized_named_tensors=[b""],
                    lora_id="a-id",
                ),
                "load_lora_adapter_from_tensors",
            ),
            (
                "unload",
                UnloadLoRAAdapterReqInput(lora_name="a", lora_id="a-id"),
                "unload_lora_adapter",
            ),
        ]

    def test_pp_stage0_failure_skips_later_stages_without_crashing(self):
        """A clean stage-0 failure must not crash later PP stages when the
        request is relayed, and later stages must not mutate adapter state."""
        for label, req, worker_method in self._make_requests():
            for raise_exc in (False, True):
                with self.subTest(op=label, raise_exc=raise_exc):
                    workers = [Mock() for _ in range(3)]
                    if raise_exc:
                        getattr(workers[0], worker_method).side_effect = ValueError(
                            "bad adapter"
                        )
                    else:
                        getattr(
                            workers[0], worker_method
                        ).return_value = LoRAUpdateOutput(
                            success=False, error_message="bad adapter"
                        )
                    # Even if later stages would fail (symmetric) or succeed,
                    # they must skip the update once stage 0 failed.
                    for w in workers[1:]:
                        getattr(w, worker_method).return_value = LoRAUpdateOutput(
                            success=False, error_message="bad adapter"
                        )

                    stages, channels = self._make_stages(workers)
                    with patch(
                        "sglang.srt.managers.scheduler.control_request_all_gather_object",
                        side_effect=lambda result: [result],
                    ):
                        outputs = []
                        for stage in stages:
                            outputs.append(self._dispatch(stage, req))
                            if not stage.pp_group.is_last_rank:
                                work = stage._pp_send_reqs_to_next_stage([req])
                                self.assertEqual(len(work), 2)
                                self.assertEqual(stage._pp_verdict_send_work, [])

                    self.assertFalse(outputs[0].success)
                    self.assertEqual(outputs[0].error_message, "bad adapter")
                    self.assertFalse(outputs[1].success)
                    self.assertFalse(outputs[2].success)
                    getattr(workers[0], worker_method).assert_called_once_with(req)
                    getattr(workers[1], worker_method).assert_not_called()
                    getattr(workers[2], worker_method).assert_not_called()
                    for stage in stages:
                        stage.kv_event_lora_names.register.assert_not_called()
                    # Only the tag=0 request relays remain unread; all verdicts consumed.
                    self.assertEqual(len(channels[(0, 1, 1)]), 0)
                    self.assertEqual(len(channels[(1, 2, 1)]), 0)

    def test_pp_asymmetric_later_stage_failure_raises(self):
        """If stage 0 succeeded and replied OK, a later stage failure would go
        unreported and must still raise RuntimeError."""
        req = LoadLoRAAdapterReqInput(
            lora_name="a", lora_path="/node0-only", lora_id="a-id"
        )
        for raise_exc in (False, True):
            with self.subTest(raise_exc=raise_exc):
                worker0 = Mock()
                worker0.load_lora_adapter.return_value = LoRAUpdateOutput(
                    success=True, loaded_adapters={"a": "/node0-only"}
                )
                worker1 = Mock()
                if raise_exc:
                    worker1.load_lora_adapter.side_effect = FileNotFoundError(
                        "missing on stage 1"
                    )
                else:
                    worker1.load_lora_adapter.return_value = LoRAUpdateOutput(
                        success=False, error_message="missing on stage 1"
                    )
                stages, _ = self._make_stages([worker0, worker1])
                with patch(
                    "sglang.srt.managers.scheduler.control_request_all_gather_object",
                    side_effect=lambda result: [result],
                ):
                    out0 = stages[0].load_lora_adapter(req)
                    self.assertTrue(out0.success)
                    stages[0]._pp_send_reqs_to_next_stage([req])
                    with self.assertRaisesRegex(
                        RuntimeError,
                        "LoadLoRAAdapterReqInput failed on a later PP stage: missing on stage 1",
                    ):
                        stages[1].load_lora_adapter(req)

    def test_pp_success_runs_all_stages(self):
        for label, req, worker_method in self._make_requests():
            with self.subTest(op=label):
                workers = [Mock() for _ in range(3)]
                for w in workers:
                    getattr(w, worker_method).return_value = LoRAUpdateOutput(
                        success=True, loaded_adapters={"a": "/ok"}
                    )
                stages, channels = self._make_stages(workers)
                with patch(
                    "sglang.srt.managers.scheduler.control_request_all_gather_object",
                    side_effect=lambda result: [result],
                ):
                    for stage in stages:
                        out = self._dispatch(stage, req)
                        self.assertTrue(out.success)
                        if not stage.pp_group.is_last_rank:
                            stage._pp_send_reqs_to_next_stage([req])

                for w in workers:
                    getattr(w, worker_method).assert_called_once_with(req)
                if label != "unload":
                    for stage in stages:
                        stage.kv_event_lora_names.register.assert_called_once_with(
                            lora_id="a-id", lora_name="a"
                        )
                self.assertEqual(len(channels[(0, 1, 1)]), 0)
                self.assertEqual(len(channels[(1, 2, 1)]), 0)

    def test_pp_held_behind_pause_propagates_verdict_on_release_step(self):
        """A LoRA request held behind PauseGenerationReqInput is relayed before
        dispatch; its verdict must travel on the later step that dispatches it."""
        worker0 = Mock()
        worker0.load_lora_adapter.return_value = LoRAUpdateOutput(
            success=False, error_message="bad path"
        )
        worker1 = Mock()
        worker1.load_lora_adapter.return_value = LoRAUpdateOutput(
            success=False, error_message="bad path"
        )
        stages, channels = self._make_stages([worker0, worker1])
        pause0, pause1 = PauseState(), PauseState()
        pause_req = PauseGenerationReqInput()
        bad_req = LoadLoRAAdapterReqInput(
            lora_name="bad", lora_path="/missing", lora_id="bad-id"
        )

        with patch(
            "sglang.srt.managers.scheduler.control_request_all_gather_object",
            side_effect=lambda result: [result],
        ):
            # Step 1: busy pipeline holds pause + LoRA request on both stages.
            received0 = [pause_req, bad_req]
            self.assertEqual(pause0.take_inputs(received0, stop_at_pause=True), [])
            stages[0]._pp_send_reqs_to_next_stage(received0)
            self.assertEqual(len(channels[(0, 1, 1)]), 0)

            received1 = channels[(0, 1, 0)].popleft()
            self.assertEqual(pause1.take_inputs(received1, stop_at_pause=True), [])
            worker0.load_lora_adapter.assert_not_called()
            worker1.load_lora_adapter.assert_not_called()

            # Step 2: pipeline drains, releasing held inputs on both stages.
            dispatched0 = pause0.take_inputs([], stop_at_pause=False)
            self.assertEqual(dispatched0, [pause_req, bad_req])
            out0 = stages[0].load_lora_adapter(dispatched0[1])
            self.assertFalse(out0.success)
            stages[0]._pp_send_reqs_to_next_stage([])

            received1_step2 = channels[(0, 1, 0)].popleft()
            dispatched1 = pause1.take_inputs(received1_step2, stop_at_pause=False)
            self.assertEqual(dispatched1, [pause_req, bad_req])
            out1 = stages[1].load_lora_adapter(dispatched1[1])
            self.assertFalse(out1.success)
            worker0.load_lora_adapter.assert_called_once_with(bad_req)
            worker1.load_lora_adapter.assert_not_called()


if __name__ == "__main__":
    unittest.main()
