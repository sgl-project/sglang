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

"""LoRAOverlapLoader bookkeeping with the device module mocked out. A stale
in-flight event, a dropped pending load, a finished copy still counted as in
flight, or a capacity check that omits pending and running adapters would
schedule a request on partially copied weights, or evict an adapter before
it is scheduled, with no error."""

import unittest
from typing import cast
from unittest.mock import MagicMock, patch

import torch
from torch.cuda import Event as CudaEvent
from torch.cuda import Stream as CudaStream

from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.lora.lora_overlap_loader import LoRAOverlapLoader
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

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
        self.enterContext(get_parallel().override(tp_size=1, pp_size=1))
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

    def _mark_loras_loaded(self, new_loras, _loras_to_be_loaded=None):
        resident = self.mock_lora_manager.memory_pool.uid_to_buffer_id
        for lora_id in new_loras:
            resident.setdefault(lora_id, len(resident))

    def _create_mock_event(self, query_return: bool = False) -> MagicMock:
        event = MagicMock(spec=CudaEvent)
        event.query.return_value = query_return
        return event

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

    def test_distributed_admission_only_loads_selected_adapters(self):
        """TP ranks and PP stages must agree before any local copy completes.
        A candidate skipped later in the scan must not evict another adapter."""
        resident = self.mock_lora_manager.memory_pool.uid_to_buffer_id
        self.mock_lora_manager.validate_lora_batch.side_effect = lambda ids: (
            len(ids) <= 2
        )
        for tp, pp in ((2, 1), (1, 2)):
            with (
                self.subTest(tp=tp, pp=pp),
                get_parallel().override(tp_size=tp, pp_size=pp),
            ):
                loader = self._create_loader()
                resident.clear()
                resident[None] = 0
                self.assertTrue(loader.try_overlap_load_lora("skipped", {None}))
                self.assertTrue(loader.try_overlap_load_lora("selected", {None}))
                self.assertEqual(resident, {None: 0})
                self.assertFalse(
                    loader.try_overlap_load_lora("skipped", {None, "selected"})
                )

                loader.load_admitted_loras({None, "selected"})
                self.assertEqual(resident, {None: 0, "selected": 1})
                self.assertFalse(loader.lora_to_overlap_load_event)
                stream = self.mock_device_module.current_stream.return_value
                stream.wait_stream.assert_called_once_with(loader.load_stream)
                stream.wait_stream.reset_mock()
                loader.load_admitted_loras({None, "selected"})
                stream.wait_stream.assert_not_called()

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
