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

"""LoRA overlap bookkeeping with device operations mocked out. Load events
protect pending copies from use or eviction, and queued forwards protect the
slots they still read."""

import unittest
from collections import deque
from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock, call, patch

import torch
from torch.cuda import Event as CudaEvent
from torch.cuda import Stream as CudaStream

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.lora.eviction_policy import get_eviction_policy
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.lora.lora_overlap_loader import LoRAOverlapLoader
from sglang.srt.lora.mem_pool import EMPTY_SLOT, LoRAMemoryPool
from sglang.srt.managers.io_struct import (
    UnloadLoRAAdapterReqInput,
    UnloadLoRAAdapterReqOutput,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.schedule_policy import AddReqResult, SchedulePolicy
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.srt.runtime_context import get_context
from sglang.test.scheduler_test_utils import FakeReq

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# Only ever handed to the patched torch (loader) or torch.device() (manager);
# no accelerator is touched.
DEVICE = "cuda:0"


class TestLoRAOverlapLoader(CustomTestCase):
    mock_lora_manager: MagicMock
    mock_stream: MagicMock
    mock_stream_context: MagicMock
    mock_device_module: MagicMock
    mock_torch: MagicMock

    def setUp(self):
        self.torch_patcher = patch("sglang.srt.lora.lora_overlap_loader.torch")
        self.mock_torch = self.torch_patcher.start()

        self.mock_device_module = MagicMock()
        self.mock_stream = MagicMock(spec=CudaStream)
        self.mock_stream_context = MagicMock()
        self.mock_event = MagicMock(spec=CudaEvent)
        # Default to an in-flight copy; cases needing completion flip query().
        self.mock_event.query.return_value = False

        self.mock_device_module.Stream.return_value = self.mock_stream
        self.mock_device_module.stream.return_value = self.mock_stream_context
        self.mock_device_module.Event.return_value = self.mock_event
        self.mock_torch.get_device_module.return_value = self.mock_device_module
        self.mock_torch.cuda.current_stream.return_value = MagicMock(spec=CudaStream)

        self.mock_lora_manager = MagicMock(spec=LoRAManager)
        self.mock_lora_manager.device = DEVICE
        self.mock_lora_manager.memory_pool = MagicMock()
        self.mock_lora_manager.memory_pool.uid_to_buffer_id = {}
        self.mock_lora_manager.validate_lora_batch.return_value = True
        self.mock_lora_manager.fetch_new_loras.side_effect = self._mark_loras_loaded
        self.mock_lora_manager.pending_lora_load_events = {}

    def tearDown(self):
        self.torch_patcher.stop()

    def _create_loader(self) -> LoRAOverlapLoader:
        return LoRAOverlapLoader(cast(LoRAManager, self.mock_lora_manager))

    def _mark_loras_loaded(self, new_loras, _loras_to_be_loaded):
        for lora_id in new_loras:
            self.mock_lora_manager.memory_pool.uid_to_buffer_id[lora_id] = len(
                self.mock_lora_manager.memory_pool.uid_to_buffer_id
            )

    def _create_mock_event(self, query_return: bool = False) -> MagicMock:
        event = MagicMock(spec=CudaEvent)
        event.query.return_value = query_return
        return event

    def _create_loader_with_resident_loras(self, slots, *resident_loras):
        # Run the real slot assignment and eviction logic without copying weights.
        pool = LoRAMemoryPool.__new__(LoRAMemoryPool)
        pool.max_loras_per_batch = slots
        pool.uid_to_buffer_id = {}
        pool.buffer_id_to_uid = [EMPTY_SLOT] * slots
        pool.eviction_policy = get_eviction_policy("lru")
        pool.load_lora_weight_to_buffer = MagicMock()

        manager = LoRAManager.__new__(LoRAManager)
        manager.device = torch.device(DEVICE)
        manager.memory_pool = pool
        manager.max_loras_per_batch = slots
        manager.num_pinned_loras = 0
        manager.pending_lora_load_events = {}
        manager.loras = {}
        manager.lora_refs = {}
        manager.lora_modules = []
        manager.embed_tokens_module = None
        manager.lm_head_module = None
        for lora_id in resident_loras:
            manager.fetch_new_loras({lora_id})

        return LoRAOverlapLoader(manager)

    def test_resident_in_flight_lora_blocks_load_in_single_slot_pool(self):
        """Loading B would overwrite the slot a queued forward still needs."""
        for resident_lora in ("lora_A", None):
            with self.subTest(resident_lora=resident_lora):
                loader = self._create_loader_with_resident_loras(1, resident_lora)
                manager = loader.lora_manager
                with patch.object(
                    manager, "fetch_new_loras", wraps=manager.fetch_new_loras
                ) as fetch:
                    self.assertFalse(
                        loader.try_overlap_load_lora(
                            "lora_B", set(), in_flight_loras={resident_lora}
                        )
                    )

                fetch.assert_not_called()
                self.assertEqual(
                    manager.memory_pool.uid_to_buffer_id, {resident_lora: 0}
                )
                self.assertEqual(loader.lora_to_overlap_load_event, {})

    def test_overlap_load_evicts_only_the_slot_unused_by_in_flight_forward(self):
        """With A still in use, B can replace C even though A is older than C."""
        loader = self._create_loader_with_resident_loras(2, "lora_A", "lora_C")
        manager = loader.lora_manager
        with patch.object(
            manager, "fetch_new_loras", wraps=manager.fetch_new_loras
        ) as fetch:
            self.assertFalse(
                loader.try_overlap_load_lora(
                    "lora_B", set(), in_flight_loras={"lora_A"}
                )
            )

        fetch.assert_called_once_with({"lora_B"}, {"lora_A"})
        self.assertEqual(
            manager.memory_pool.uid_to_buffer_id, {"lora_A": 0, "lora_B": 1}
        )
        self.assertEqual(loader.lora_to_overlap_load_event, {"lora_B": self.mock_event})
        self.mock_event.record.assert_called_once_with(loader.load_stream)
        self.mock_stream.wait_stream.assert_not_called()

    def test_unloaded_in_flight_lora_does_not_count_toward_capacity(self):
        """A stale request cannot consume the only free slot or reload its adapter."""
        loader = self._create_loader_with_resident_loras(2, "lora_A")
        manager = loader.lora_manager
        with (
            patch.object(
                manager, "validate_lora_batch", wraps=manager.validate_lora_batch
            ) as validate,
            patch.object(
                manager, "fetch_new_loras", wraps=manager.fetch_new_loras
            ) as fetch,
        ):
            self.assertFalse(
                loader.try_overlap_load_lora(
                    "lora_B", set(), in_flight_loras={"lora_A", "unloaded"}
                )
            )

        validate.assert_called_once_with({"lora_A", "lora_B"})
        fetch.assert_called_once_with({"lora_B"}, {"lora_A"})
        self.assertEqual(
            manager.memory_pool.uid_to_buffer_id, {"lora_A": 0, "lora_B": 1}
        )
        self.assertEqual(loader.lora_to_overlap_load_event, {"lora_B": self.mock_event})

    def test_prefill_load_protects_loras_from_all_queued_forwards(self):
        """A finished request can be gone from decode while its forward still reads LoRA."""
        loader = self._create_loader_with_resident_loras(2, "lora_A", "lora_C")
        scheduler = Scheduler.__new__(Scheduler)
        waiting_req = FakeReq(lora_id="lora_B")
        waiting_queue = IndexedReqList(ListKind.WAITING)
        move([waiting_req], waiting_queue)
        adder = SimpleNamespace(
            can_run_list=[], preempt_list=[], budget_state=lambda: AddReqResult.CONTINUE
        )
        scheduler.__dict__.update(
            waiting_queue=waiting_queue,
            result_queue=deque(
                (
                    ScheduleBatch(reqs=[FakeReq(lora_id=uid, finished=lambda: True)]),
                    object(),
                )
                for uid in ("lora_A", "lora_C")
            ),
            enable_lora=True,
            enable_lora_overlap_loading=True,
            enable_overlap=True,
            lora_drainer=None,
            lora_overlap_loader=loader,
            prefill_delayer=None,
            enable_priority_preemption=False,
            is_hybrid_swa=False,
            chunked_reqs=IndexedReqList(ListKind.CHUNKED),
            min_free_slots_delayer=None,
            is_mixed_chunk=False,
            dllm_config=None,
            grammar_manager=SimpleNamespace(has_waiting_grammars=lambda: False),
            policy=MagicMock(
                spec=SchedulePolicy,
                _bounded_active=False,
                calc_priority=MagicMock(return_value=[waiting_req]),
                prefill_token_budget=MagicMock(return_value=None),
            ),
            processed_tokens_counter=0,
            disagg_prefill_bootstrap_queue=None,
            disagg_prefill_transfer_queue=None,
            get_num_allocatable_reqs=MagicMock(return_value=1),
            get_prefill_adder_class=lambda: MagicMock(return_value=adder),
            request_retirer=None,
            page_size=1,
            truncation_align_size=None,
            tree_cache=SimpleNamespace(buffer_pipeline=None),
            token_to_kv_pool_allocator=SimpleNamespace(state_slots=None),
            new_token_ratio_tracker=SimpleNamespace(current=1),
            max_prefill_tokens=1,
            chunked_prefill_size=1,
            priority_scheduling_preemption_threshold=0,
            max_prefill_bs=1,
            max_running_requests=2,
            log_schedule_decisions=False,
            tp_worker=SimpleNamespace(
                model_runner=SimpleNamespace(attn_backend=SimpleNamespace())
            ),
        )
        running_batch = ScheduleBatch(reqs=[])
        pool = loader.lora_manager.memory_pool

        with get_context().override_server_args(pp_size=1):
            self.assertIsNone(
                scheduler.get_new_batch_prefill(running_batch).batch_to_run
            )
            self.assertEqual(pool.uid_to_buffer_id, {"lora_A": 0, "lora_C": 1})
            self.assertEqual(loader.lora_to_overlap_load_event, {})

            scheduler.result_queue.popleft()
            self.assertIsNone(
                scheduler.get_new_batch_prefill(running_batch).batch_to_run
            )
            self.assertEqual(pool.uid_to_buffer_id, {"lora_B": 0, "lora_C": 1})
            self.assertEqual(
                loader.lora_to_overlap_load_event, {"lora_B": self.mock_event}
            )

    def test_finished_loads_drain_before_capacity_validation(self):
        """A finished copy still listed as in flight must be drained before the
        capacity check: with one slot, lora_B only fits once lora_A's stale
        event is gone."""
        loader = self._create_loader()
        self.mock_lora_manager.memory_pool = MagicMock()
        self.mock_lora_manager.memory_pool.uid_to_buffer_id = {}
        events = [
            self._create_mock_event(query_return=True),
            self._create_mock_event(query_return=False),
        ]
        self.mock_device_module.Event.side_effect = events
        self.mock_lora_manager.validate_lora_batch.side_effect = lambda lora_ids: (
            len(lora_ids) <= 1
        )

        self.assertTrue(loader._try_start_overlap_load("lora_A", running_loras=set()))
        self.assertIn("lora_A", loader.lora_to_overlap_load_event)

        self.mock_lora_manager.fetch_new_loras.reset_mock()
        self.assertFalse(loader.try_overlap_load_lora("lora_B", running_loras=set()))
        self.assertNotIn("lora_A", loader.lora_to_overlap_load_event)
        self.assertIn("lora_B", loader.lora_to_overlap_load_event)
        self.mock_lora_manager.fetch_new_loras.assert_called_once_with(
            {"lora_B"}, set()
        )

    def test_already_finished_copy_is_reported_loaded_by_the_call_that_started_it(
        self,
    ):
        """A copy whose event has completed by the time it is recorded must
        come back LOADED from the call that started it, with the event gone;
        reported as LOADING, a sibling's load could evict the adapter before
        it is ever scheduled."""
        loader = self._create_loader()
        self.mock_event.query.return_value = True

        self.assertTrue(loader.try_overlap_load_lora("lora_A", running_loras=set()))
        self.assertNotIn("lora_A", loader.lora_to_overlap_load_event)
        self.mock_lora_manager.fetch_new_loras.assert_called_once_with(
            {"lora_A"}, set()
        )

    def test_unload_orders_slot_clear_before_overlap_reuse(self):
        """A new copy into a freed slot must wait for its last reader and clear."""
        request = UnloadLoRAAdapterReqInput(lora_name="lora_A", lora_id="lora_A")
        for overlap_enabled, success in ((True, True), (True, False), (False, True)):
            with self.subTest(overlap_enabled=overlap_enabled, success=success):
                calls = MagicMock()
                scheduler = Scheduler.__new__(Scheduler)
                scheduler.enable_lora_overlap_loading = overlap_enabled
                scheduler.schedule_stream = calls.schedule_stream
                scheduler.forward_stream = MagicMock(spec=CudaStream)
                scheduler.tp_worker = calls.tp_worker
                scheduler.device_module = calls.device_module
                scheduler.device_module.current_stream.return_value = (
                    scheduler.schedule_stream
                )
                if overlap_enabled:
                    scheduler.lora_overlap_loader = SimpleNamespace(
                        load_stream=calls.load_stream
                    )
                result = UnloadLoRAAdapterReqOutput(success=success)
                scheduler.tp_worker.unload_lora_adapter.return_value = result

                self.assertIs(scheduler.unload_lora_adapter(request), result)

                expected_calls = [
                    call.schedule_stream.wait_stream(scheduler.forward_stream),
                    call.tp_worker.unload_lora_adapter(request),
                ]
                if overlap_enabled and success:
                    expected_calls.extend(
                        [
                            call.device_module.current_stream(),
                            call.load_stream.wait_stream(scheduler.schedule_stream),
                        ]
                    )
                self.assertEqual(calls.mock_calls, expected_calls)

    def test_pending_load_is_synchronized_before_unload(self):
        manager = LoRAManager.__new__(LoRAManager)
        manager.device = torch.device(DEVICE)
        manager.pending_lora_load_events = {}
        manager.memory_pool = MagicMock()
        manager.configs = {"lora_A": object()}
        manager.loras = {"lora_A": object()}
        lora_ref = MagicMock()
        lora_ref.lora_id = "lora_A"
        lora_ref.lora_name = "lora_A"
        lora_ref.lora_path = "/tmp/lora_A"
        lora_ref.pinned = False
        manager.lora_refs = {"lora_A": lora_ref}
        manager.num_pinned_loras = 0
        manager.lora_modules = []

        order = []
        event = self._create_mock_event(False)
        event.synchronize.side_effect = lambda: order.append("synchronize")
        manager.memory_pool.remove_lora.side_effect = lambda _uid: (
            order.append("remove") or 0
        )
        loader = LoRAOverlapLoader(manager)
        loader.lora_to_overlap_load_event["lora_A"] = event

        # The unload logs free device memory around the removal; no accelerator here.
        with patch(
            "sglang.srt.lora.lora_manager.get_available_gpu_memory", return_value=0.0
        ):
            result = manager.unload_lora_adapter(lora_ref)

        self.assertTrue(result.success)
        self.assertEqual(order, ["synchronize", "remove"])
        event.synchronize.assert_called_once_with()
        self.assertNotIn("lora_A", manager.pending_lora_load_events)


if __name__ == "__main__":
    unittest.main()
