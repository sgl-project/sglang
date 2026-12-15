import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_WINDOW = 128
_PAGE_SIZE = 16


def _static_storage(events, window_pools=("swa",)):
    """A static pool (with a window pool unless ``window_pools`` is empty) whose
    segment frees, window-mapping writes and stream waits land in ``events``."""
    req_to_token_pool = SimpleNamespace(req_to_token=torch.arange(1024).reshape(1, -1))
    allocator = Mock(
        spec=[
            "free_swa_segment",
            "free_segment",
            "free_full_segment",
            "page_size",
            "storage",
            "window_pool_names",
            "translate_swa_indices_for_transfer",
            "clear_full_to_swa_mapping",
            "set_full_to_swa_mapping",
        ]
    )
    allocator.page_size = _PAGE_SIZE
    allocator.storage = None
    allocator.window_pool_names.return_value = window_pools
    allocator.translate_swa_indices_for_transfer.side_effect = lambda ids: ids + 500
    allocator.clear_full_to_swa_mapping.side_effect = lambda ids: events.append(
        ("clear_mapping", ids.clone())
    )
    allocator.set_full_to_swa_mapping.side_effect = lambda ids, window: events.append(
        ("set_mapping", ids.clone(), window.clone())
    )
    allocator.free_full_segment.side_effect = lambda ids, start_pos: events.append(
        ("free_owner", ids.clone(), start_pos)
    )
    allocator.free_swa_segment.side_effect = lambda ids, start_pos: events.append(
        ("free", ids.clone(), start_pos)
    )
    allocator.free_segment.side_effect = lambda ids, start_pos: events.append(
        ("free_rows", ids.clone(), start_pos)
    )
    return kv_storage_of(req_to_token_pool, allocator)


def _current_stream_recording(events):
    current = Mock()
    current.wait_stream.side_effect = lambda stream: events.append(("wait", stream))
    return patch(
        "sglang.srt.mem_cache.static_kv_storage.torch.get_device_module",
        return_value=SimpleNamespace(current_stream=lambda: current),
    )


def _retire(storage, req, frontier):
    storage.advance(req, frontier, window=_WINDOW, window_sub_pool="swa")


def _running_req():
    return SimpleNamespace(kv=ReqKvInfo(req_pool_idx=0, cache_protected_len=0))


class TestStaticKVFreeFence(unittest.TestCase):
    def test_bound_fence_orders_the_free_after_the_forward_stream(self):
        """A retirement that frees rows first makes the current stream wait for
        the bound forward stream, then frees exactly the rows behind the window."""
        events = []
        storage = _static_storage(events)
        forward_stream = object()
        storage.bind_free_fence(forward_stream)
        with _current_stream_recording(events):
            _retire(storage, _running_req(), 400)

        self.assertEqual([event[0] for event in events], ["wait", "free"])
        self.assertIs(events[0][1], forward_stream)
        self.assertTrue(torch.equal(events[1][1], torch.arange(0, 272)))
        self.assertEqual(events[1][2], 0)

    def test_no_fence_without_a_binding_or_without_rows_to_free(self):
        """Unbound storage frees as before; a bound one waits only when rows go."""
        events = []
        storage = _static_storage(events)
        with _current_stream_recording(events):
            _retire(storage, _running_req(), 400)
        self.assertEqual([event[0] for event in events], ["free"])

        events.clear()
        storage.bind_free_fence(object())
        with _current_stream_recording(events):
            # The whole sequence is still inside the window.
            _retire(storage, _running_req(), _WINDOW)
        self.assertEqual(events, [])

    def test_bound_fence_orders_the_tree_duplicate_free_after_the_forward(self):
        """Rows the prefix tree replaced by its own copy are freed after the wait
        when bound, and freed directly when not."""
        events = []
        storage = _static_storage(events)
        rows = torch.arange(32, 48)
        with _current_stream_recording(events):
            storage.free_token_rows(rows)
        self.assertEqual([event[0] for event in events], ["free_rows"])

        events.clear()
        forward_stream = object()
        storage.bind_free_fence(forward_stream)
        with _current_stream_recording(events):
            storage.free_token_rows(rows)
        self.assertEqual([event[0] for event in events], ["wait", "free_rows"])
        self.assertIs(events[0][1], forward_stream)
        self.assertTrue(torch.equal(events[1][1], rows))
        self.assertEqual(events[1][2], 0)

    def test_bound_fence_orders_the_window_rehome_after_the_forward(self):
        """A prefix-tree recovery that moves window rows to the kept tokens (a
        locked FULL component whose SWA part was evicted) rewrites the window
        mapping the launched forward resolves its window writes through: the wait
        comes before the mapping changes, and the incoming owner rows are freed
        after it."""
        events = []
        storage = _static_storage(events)
        forward_stream = object()
        storage.bind_free_fence(forward_stream)
        kept, incoming = torch.arange(0, 16), torch.arange(64, 80)
        with _current_stream_recording(events):
            window_ids = storage.rehome_window("swa", kept, incoming)
            storage.release_rehomed_owner_rows(incoming)

        self.assertEqual(
            [event[0] for event in events],
            ["wait", "clear_mapping", "set_mapping", "free_owner"],
        )
        self.assertIs(events[0][1], forward_stream)
        self.assertTrue(torch.equal(window_ids, incoming + 500))
        self.assertTrue(torch.equal(events[2][1], kept))

    def test_bound_fence_orders_the_tree_window_eviction_after_the_forward(self):
        """Window rows the prefix tree evicts (SWA eviction under pool pressure) may
        still be read by a chunk in flight: their free waits for the forward."""
        events = []
        storage = _static_storage(events)
        forward_stream = object()
        storage.bind_free_fence(forward_stream)
        rows = torch.arange(128, 192)
        with _current_stream_recording(events):
            storage.free_units("swa", rows)
        self.assertEqual([event[0] for event in events], ["wait", "free"])
        self.assertIs(events[0][1], forward_stream)
        self.assertTrue(torch.equal(events[1][1], rows))

    def test_pool_without_a_window_pool_binds_no_fence(self):
        """A FULL-only pool keeps main's path: its frees rewrite no row mapping the
        launched forward reads, so binding the fence does not make them wait."""
        events = []
        storage = _static_storage(events, window_pools=())
        storage.bind_free_fence(object())
        with _current_stream_recording(events):
            storage.free_token_rows(torch.arange(32, 48))
        self.assertEqual([event[0] for event in events], ["free_rows"])

    def test_storage_over_a_new_request_table_keeps_the_fence(self):
        """The storage rebuilt for another request table still waits before frees."""
        events = []
        storage = _static_storage(events)
        forward_stream = object()
        storage.bind_free_fence(forward_stream)
        new_pool = SimpleNamespace(req_to_token=torch.arange(1024).reshape(1, -1))
        rebuilt = kv_storage_of(new_pool, storage._allocator)
        self.assertIsNot(rebuilt, storage)
        with _current_stream_recording(events):
            _retire(rebuilt, _running_req(), 400)
        self.assertEqual([event[0] for event in events], ["wait", "free"])
        self.assertIs(events[0][1], forward_stream)


class TestRowFreesRaceForwards(unittest.TestCase):
    def test_only_a_rocm_scheduler_running_ahead_without_the_barrier(self):
        """The fence is bound only on ROCm, with a separate schedule stream and
        the WAR barrier off; CUDA (barrier on) and other devices keep main's path."""
        forward_stream = object()
        cases = [
            # (is_hip, schedule stream, WAR barrier, expected)
            (True, object(), False, True),
            (True, forward_stream, False, False),
            (True, object(), True, False),
            (False, object(), False, False),
        ]
        for is_hip, schedule_stream, barrier, expected in cases:
            scheduler = SimpleNamespace(
                forward_stream=forward_stream,
                schedule_stream=schedule_stream,
                _war_barrier_enabled=barrier,
            )
            with (
                self.subTest(is_hip=is_hip, barrier=barrier),
                patch("sglang.srt.managers.scheduler._is_hip", is_hip),
            ):
                self.assertEqual(
                    Scheduler._row_frees_race_forwards(scheduler), expected
                )


if __name__ == "__main__":
    unittest.main()
