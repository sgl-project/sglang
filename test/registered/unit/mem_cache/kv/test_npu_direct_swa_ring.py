"""Decode/Verify may read and write the persistent SWA ring in place.

``RING`` pools address the request's persistent ring rows directly, so a step
never gathers history into the workspace nor scatters the new rows back. The
staged pool keeps the historical contract and must produce the same values.
"""

import unittest
from types import SimpleNamespace

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import NPUDSV4KVLayout
from sglang.srt.hardware_backend.npu.dsv4.npu_request_window import (
    NPURingWindowLayout,
    NPURequestWindowController,
    NPURequestWindowMemory,
    WindowAddressMode,
)
from sglang.srt.mem_cache.dsv41_request_window import RequestWindowSpec
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _RecordOperations(TorchDispatchMode):
    def __init__(self):
        super().__init__()
        self.operations = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        self.operations.append(func)
        return func(*args, **(kwargs or {}))


def make_window(capacity=256, *, dtype=torch.uint8, mode=WindowAddressMode.STAGED):
    spec = RequestWindowSpec.create(
        num_slots=4,
        layers=2,
        page_size=128,
        capacity=capacity,
        workspace_rows=512,
        kv_layout=NPUDSV4KVLayout.V41_SWA_FP8,
        flat_row_bytes=528 * dtype.itemsize,
    )
    return NPURequestWindowMemory(
        spec, dtype=dtype, device="cpu", address_mode=mode
    ).view


def make_controller(window, *, ring_supported=True):
    return NPURequestWindowController(
        window=window,
        page_size=window.page_size,
        sliding_window=128,
        device=window.tags.device,
        graph_metadata=lambda: {"swa_page_table": torch.empty(3, 2)},
        graph_tokens_per_req=4,
        ring_supported=ring_supported,
    )


def _batch(*, decode, width, slots, first, live):
    return SimpleNamespace(
        batch_size=len(slots),
        forward_mode=SimpleNamespace(
            is_decode=lambda: decode, is_target_verify=lambda: not decode
        ),
        req_pool_indices=torch.tensor(slots),
        positions=(torch.tensor(first)[:, None] + torch.arange(width)).flatten(),
        out_cache_loc=torch.tensor([128] * live + [0] * (len(slots) * width - live)),
    )


class TestNPUDirectSWARing(unittest.TestCase):
    def test_graph_replay_wrap_padding_reject_and_slot_reuse(self):
        control = make_window()
        direct = make_window(mode=WindowAddressMode.RING)
        original = make_controller(control)
        candidate = make_controller(direct)
        self.assertIs(candidate.address_mode, WindowAddressMode.RING)
        mode = SimpleNamespace(is_decode=lambda: False, is_target_verify=lambda: True)
        offsets = torch.arange(4)
        batch = SimpleNamespace(
            batch_size=3,
            forward_mode=mode,
            req_pool_indices=torch.tensor([1, 2, -1]),
            positions=(torch.tensor([254, 0, 0])[:, None] + offsets).flatten(),
            out_cache_loc=torch.tensor([128] * 8 + [0] * 4),
        )
        generator = torch.Generator().manual_seed(13)
        history_pos = torch.arange(127, 254)
        history_rows = control.row_loc(1, history_pos)
        for layer in range(control.spec.layers):
            control._state_bytes[layer][history_rows] = torch.randint(
                256,
                (history_rows.numel(), 528),
                dtype=torch.uint8,
                generator=generator,
            )
            control.tags[layer, history_rows] = history_pos
        direct._state_bytes[0].copy_(control._state_bytes[0])
        direct._state_bytes[1].copy_(control._state_bytes[1])
        direct.tags.copy_(control.tags)
        a, b = SimpleNamespace(), SimpleNamespace()
        original.init_graph_metadata(a, batch)
        candidate.init_graph_metadata(b, batch)
        self.assertIsInstance(b.request_window_layout, NPURingWindowLayout)
        self.assertNotIsInstance(a.request_window_layout, NPURingWindowLayout)
        read_ptr = b.dsv41_win_sparse_indices.data_ptr()
        write_ptr = b.swa_loc.data_ptr()
        untouched_workspace = direct._workspace_bytes.clone()

        # Retain one token for slot 1 and two for slot 2, then reorder the
        # batch and reuse slot 2 for a new request with stale KV bytes.
        for slots, first, num_live, reset_slot in (
            ([1, 2, -1], [254, 0, 0], 8, None),
            ([2, 1, -1], [2, 255, 0], 8, None),
            ([1, 2, -1], [259, 0, 0], 8, 2),
            ([-1, -1, -1], [0, 0, 0], 0, None),
        ):
            if reset_slot is not None:
                rows = torch.tensor([reset_slot])
                control.reset(rows)
                direct.reset(rows)
            batch.req_pool_indices.copy_(torch.tensor(slots))
            batch.positions.copy_((torch.tensor(first)[:, None] + offsets).flatten())
            batch.out_cache_loc.zero_()
            batch.out_cache_loc[:num_live].fill_(128)
            original.refresh_graph_in_graph(a.request_window_layout, batch)
            candidate.refresh_graph_in_graph(b.request_window_layout, batch)
            self.assertEqual(b.dsv41_win_sparse_indices.data_ptr(), read_ptr)
            self.assertEqual(b.swa_loc.data_ptr(), write_ptr)
            torch.testing.assert_close(a.dsv41_win_topk_length, b.dsv41_win_topk_length)
            # The staged fallback keeps request-local window offsets and
            # resolves them through its page table; the ring layout addresses
            # physical rows directly. Both name the same ring rows.
            ref_local = a.dsv41_win_sparse_indices[:, 0]
            staged_tables = a.request_window_layout.page_table.repeat_interleave(
                4, dim=0
            )
            safe = ref_local.clamp_min(0)
            staged_pages = staged_tables.gather(1, safe // 128)
            ref_indices = torch.where(
                ref_local >= 0, staged_pages * 128 + safe % 128, -1
            )
            ring_indices = b.dsv41_win_sparse_indices[:, 0]
            self.assertTrue((ring_indices[num_live:] == -1).all())
            self.assertTrue((b.swa_loc[num_live:] == direct.sink_row).all())
            self.assertEqual(
                ref_indices.to(torch.int32).tolist(), ring_indices.tolist()
            )
            valid = (ref_indices >= 0) & (batch.out_cache_loc >= 128)[:, None]
            tags_before = direct.tags.clone()
            for layer in range(control.spec.layers):
                payload = torch.randint(
                    256, (12, 528), dtype=torch.uint8, generator=generator
                )
                staged = control.buffer(layer)
                ring = direct.buffer(layer)
                self.assertEqual(ring.data_ptr(), direct._state_bytes[layer].data_ptr())
                self.assertIs(direct.prepared, None)
                # Ignore the dead-row sink, which is never an attention input.
                staged.index_copy_(0, a.swa_loc[:num_live].long(), payload[:num_live])
                ring.index_copy_(0, b.swa_loc[:num_live].long(), payload[:num_live])
                torch.testing.assert_close(
                    staged[ref_indices[valid].long()], ring[ring_indices[valid].long()]
                )
                control.commit(layer)
                direct.commit(layer)
            torch.testing.assert_close(
                torch.stack(control._state_bytes)[:, : control.rows],
                torch.stack(direct._state_bytes)[:, : direct.rows],
            )
            # Ring commits never maintain the staged history tags.
            self.assertTrue(torch.equal(direct.tags, tags_before))
        # Nothing ever staged a row through the ring pool's workspace.
        torch.testing.assert_close(direct._workspace_bytes, untouched_workspace)

    def test_ring_steps_launch_no_staging_tensor_operations(self):
        window = make_window(mode=WindowAddressMode.RING)
        controller = make_controller(window)
        batch = _batch(decode=True, width=1, slots=[1], first=131, live=1)
        fm = SimpleNamespace()
        controller.init_graph_metadata(fm, batch)
        self.assertIsInstance(fm.request_window_layout, NPURingWindowLayout)
        with _RecordOperations() as recorded:
            window.buffer(0)
            window.commit(0)
        # Selecting the layer view is expected; nothing may gather history into
        # the workspace or scatter the step's rows after attention.
        staging = ("index_select", "index_copy", "index_put", "gather", "scatter")
        names = [func._schema.name for func in recorded.operations]
        self.assertEqual([n for n in names if any(k in n for k in staging)], [])

    def test_decode_and_verify_check_their_own_width(self):
        # A 128-row ring can serve a 128-token Decode window. A four-token
        # Verify would overwrite its oldest visible history on the same ring.
        for capacity, dtype, decode, mode, expected in (
            (128, torch.uint8, True, WindowAddressMode.RING, True),
            (128, torch.uint8, False, WindowAddressMode.RING, ValueError),
            (256, torch.uint8, False, WindowAddressMode.RING, True),
            (256, torch.uint8, True, WindowAddressMode.STAGED, False),
            (256, torch.bfloat16, True, WindowAddressMode.RING, False),
        ):
            with self.subTest(capacity=capacity, dtype=dtype, decode=decode):
                window = make_window(capacity, dtype=dtype, mode=mode)
                controller = make_controller(window)
                width = 1 if decode else 4
                batch = _batch(
                    decode=decode, width=width, slots=[1], first=131, live=width
                )
                fm = SimpleNamespace()
                if expected is ValueError:
                    # A staged direct layout cannot hold history plus the
                    # verify block in a ring that only fits the window.
                    with self.assertRaisesRegex(ValueError, "capacity"):
                        controller.init_graph_metadata(fm, batch)
                    continue
                controller.init_graph_metadata(fm, batch)
                self.assertEqual(
                    isinstance(fm.request_window_layout, NPURingWindowLayout),
                    expected,
                )
                if not expected:
                    continue
                # Slot 1 starts at capacity. Verify every visible offset
                # through wrap-around, then mask just the final query row.
                for row, pos in enumerate(batch.positions.tolist()):
                    physical = [
                        capacity + (pos - back) % capacity for back in range(128)
                    ]
                    self.assertEqual(
                        fm.dsv41_win_sparse_indices[row, 0].tolist(), physical
                    )
                    self.assertEqual(fm.swa_loc[row].item(), capacity + pos % capacity)
                batch.out_cache_loc[-1] = 0
                controller.refresh_graph_in_graph(fm.request_window_layout, batch)
                self.assertTrue((fm.dsv41_win_sparse_indices[-1] == -1).all())
                self.assertEqual(fm.dsv41_win_topk_length[-1].item(), 0)
                self.assertEqual(fm.swa_loc[-1].item(), controller.window.sink_row)

                # Capture may know the entire bucket is padding before
                # out_cache_loc has been cleared.
                batch.num_padding = batch.batch_size
                batch.out_cache_loc.fill_(128)
                controller.init_graph_metadata(fm, batch)
                self.assertTrue((fm.dsv41_win_sparse_indices == -1).all())
                self.assertTrue((fm.swa_loc == controller.window.sink_row).all())

    def test_backend_without_explicit_indices_downgrades(self):
        window = make_window(mode=WindowAddressMode.RING)
        controller = make_controller(window, ring_supported=False)
        self.assertIs(controller.address_mode, WindowAddressMode.STAGED)
        batch = _batch(decode=True, width=1, slots=[1], first=131, live=1)
        fm = SimpleNamespace()
        controller.init_graph_metadata(fm, batch)
        self.assertNotIsInstance(fm.request_window_layout, NPURingWindowLayout)

    def test_idle_rows_write_the_sink_and_read_the_zero_row(self):
        window = make_window(mode=WindowAddressMode.RING)
        make_controller(window)
        write_loc = window.activate_idle(3)
        layout = window.layout
        self.assertIsInstance(layout, NPURingWindowLayout)
        self.assertEqual(write_loc.tolist(), [window.sink_row] * 3)
        self.assertTrue((layout.indices == window.zero_row).all())
        self.assertTrue((layout.lengths == 1).all())
        self.assertEqual(window.buffer(0).data_ptr(), window._state_bytes[0].data_ptr())
        window.commit(0)

    def test_copy_rejects_a_layout_from_the_other_address_mode(self):
        control = make_window()
        direct = make_window(mode=WindowAddressMode.RING)
        batch = _batch(decode=True, width=1, slots=[1], first=131, live=1)
        staged_fm, ring_fm = SimpleNamespace(), SimpleNamespace()
        make_controller(control).init_graph_metadata(staged_fm, batch)
        make_controller(direct).init_graph_metadata(ring_fm, batch)
        # A staged layout's indices name workspace rows; a ring layout's name the
        # persistent ring. Crossing them would silently rebind the graph's rows.
        with self.assertRaises(AssertionError):
            staged_fm.request_window_layout.copy_(ring_fm.request_window_layout)
        with self.assertRaises(AssertionError):
            ring_fm.request_window_layout.copy_(staged_fm.request_window_layout)

    def test_staged_pool_keeps_its_staged_idle_rows(self):
        window = make_window()
        layout_rows = window.activate_idle(3)
        self.assertNotIsInstance(layout_rows, NPURingWindowLayout)
        self.assertNotIn(window.sink_row, layout_rows.tolist())


if __name__ == "__main__":
    unittest.main()
