"""A megakernel target build's rows beside a DeepSeek-V4 KV pool: the pool view its
prepare allocates from (PreparationView.dsv4), the bytes its declaration implies for
that pool and the check that it allocated no more, and the prefix_ready queue the
scheduler fills at the join points and the target forward drains."""

import types
import unittest
from types import SimpleNamespace
from unittest.mock import NonCallableMock, patch

import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.plugin_kernels.megakernel.spec import (
    KvSideRowQuery,
    SupportsKvSideRows,
    SupportsPrefixReady,
)
from sglang.srt.kernel_plugins.nvidia import binding
from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
    DeepSeekV4LayerItem,
    DeepSeekV4TokenToKVPool,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _SideRows:
    """Declares 512 B per SWA and compressed row of ratio-1/2 layers on a paged V4
    pool, as the uniform-E4M3 decode copy does."""

    def __init__(self, allocated=0):
        self.kv_side_bytes_allocated = allocated
        self.asked = []

    def kv_side_row_bytes(self, query: KvSideRowQuery) -> tuple[int, int]:
        self.asked.append(query)
        on = query.kv_layout == "V4" and query.paged_swa
        return (512, 512) if on and query.compress_ratio in (1, 2) else (0, 0)


def _pool(*, ring=None, layout=KVLayout.V4):
    # layers 4..7 of a stage: ratios 1, 2, 4, 0; the ratio-1/2 pools have one
    # source layer each. A DeepSeek-V4 pool by type with the state the view reads
    # and the pool's own layer and index helpers (its constructor allocates the KV).
    pool = NonCallableMock(spec=DeepSeekV4TokenToKVPool)
    for method in (
        DeepSeekV4TokenToKVPool.swa_layer_ids,
        DeepSeekV4TokenToKVPool._swa_local_layer_id,
        DeepSeekV4TokenToKVPool.translate_loc_from_full_to_swa,
    ):
        setattr(pool, method.__name__, types.MethodType(method, pool))
    pool.kv_layout = layout
    pool._unified_kv = False
    pool.uniform_fp8 = False
    pool.request_window = None
    pool.swa_req_ring_size = ring
    pool.sliding_window = 128
    pool._stage_start, pool.stage_layer_ids = 4, (4, 5, 6, 7)
    pool.compression_ratios = [0, 0, 0, 0, 1, 2, 4, 0]
    pool.swa_kv_pool = SimpleNamespace(
        page_size=64, kv_buffer=[torch.empty(3, 8) for _ in range(4)]
    )
    pool.kv_pools = {
        1: SimpleNamespace(page_size=32, kv_buffer=[torch.empty(5, 8)]),
        2: SimpleNamespace(page_size=16, kv_buffer=[torch.empty(7, 8)]),
        4: SimpleNamespace(page_size=16, kv_buffer=[torch.empty(9, 8)]),
    }
    pool.layer_mapping = [None] * 4 + [
        DeepSeekV4LayerItem(1, 0, pool.kv_pools[1]),
        DeepSeekV4LayerItem(2, 0, pool.kv_pools[2]),
        DeepSeekV4LayerItem(4, 0, pool.kv_pools[4]),
        DeepSeekV4LayerItem(0, 0, None),
    ]
    pool.full_to_swa_index_mapping = torch.arange(10) + 100
    return pool


class TestDsv4PoolView(CustomTestCase):
    def test_the_view_shows_the_pool_and_charges_the_declaration(self):
        built = _SideRows()
        self.assertIsInstance(built, SupportsKvSideRows)
        pool = _pool()
        view = binding._dsv4_pool_view(pool, built)
        self.assertEqual((view.kv_layout, view.paged_swa), ("V4", True))
        self.assertEqual((view.sliding_window, view.swa_page_size), (128, 64))
        self.assertEqual(sorted(view.swa_buffers), [4, 5, 6, 7])
        self.assertIs(view.swa_buffers[6], pool.swa_kv_pool.kv_buffer[2])
        self.assertEqual(dict(view.compressed_page_size), {1: 32, 2: 16, 4: 16})
        self.assertIs(view.compressed_buffers[2][0], pool.kv_pools[2].kv_buffer[0])
        self.assertEqual(
            dict(view.layer_source), {4: (1, 0), 5: (2, 0), 6: (4, 0), 7: None}
        )
        self.assertEqual(dict(view.compress_ratios), {4: 1, 5: 2, 6: 4, 7: 0})
        self.assertEqual(
            view.translate_full_to_swa(torch.tensor([1, 3])).tolist(), [101, 103]
        )
        # SWA rows of the ratio-1/2 layers, compressed rows of the ratio-1/2 pools
        swa_rows, c1_rows, c2_rows = 3 * 64, 5 * 32, 7 * 16
        self.assertEqual(
            view.side_bytes_charged, 512 * (2 * swa_rows + c1_rows + c2_rows)
        )
        self.assertEqual(
            {(q.pool, q.kv_layout, q.paged_swa) for q in built.asked},
            {("dsv4", "V4", True)},
        )

    def test_a_build_without_side_rows_is_charged_nothing(self):
        self.assertEqual(
            binding._dsv4_pool_view(_pool(), object()).side_bytes_charged, 0
        )
        self.assertIsNone(binding._dsv4_pool_view(SimpleNamespace(), _SideRows()))

    def test_a_pool_without_paged_swa_rows_says_so(self):
        view = binding._dsv4_pool_view(_pool(ring=8), _SideRows())
        self.assertFalse(view.paged_swa)
        self.assertEqual((dict(view.swa_buffers), view.swa_page_size), ({}, 0))
        self.assertEqual(view.side_bytes_charged, 0)
        self.assertEqual(
            binding._dsv4_pool_view(_pool(layout=KVLayout.V41), _SideRows()).kv_layout,
            "V41",
        )

    def test_allocating_more_than_declared_is_refused(self):
        view = binding.PreparationView(
            dsv4=binding._dsv4_pool_view(_pool(), _SideRows())
        )
        charged = view.dsv4.side_bytes_charged
        binding._check_kv_side_rows(_SideRows(allocated=charged), view)
        with self.assertRaisesRegex(ValueError, "more than the"):
            binding._check_kv_side_rows(_SideRows(allocated=charged + 1), view)
        with self.assertRaisesRegex(ValueError, "more than the 0"):
            binding._check_kv_side_rows(
                _SideRows(allocated=1), binding.PreparationView()
            )
        binding._check_kv_side_rows(object(), view)

    def test_prepare_hands_a_target_build_the_view(self):
        seen = []
        built = _SideRows()
        model = torch.nn.Module()
        model.__dict__["_megakernel"] = binding._InstalledMegakernel(
            built=built,
            binding=SimpleNamespace(
                preparation_view=lambda mr: binding.PreparationView()
            ),
            prepare=lambda b, view: seen.append(view),
        )
        runner = SimpleNamespace(
            model=model,
            is_draft_worker=False,
            token_to_kv_pool=_pool(),
            token_to_kv_pool_allocator=SimpleNamespace(state=SimpleNamespace()),
        )
        binding.prepare_megakernel(runner)
        (view,) = seen
        self.assertGreater(view.dsv4.side_bytes_charged, 0)
        # a draft runner's build gets no target pool view
        seen.clear()
        runner.is_draft_worker = True
        binding.prepare_megakernel(runner)
        self.assertIsNone(seen[0].dsv4)


class _Ready:
    def __init__(self):
        self.calls = []

    def prefix_ready(self, request_rows, kv_lens, req_to_token):
        self.calls.append((list(request_rows), list(kv_lens), req_to_token))


class TestPrefixReady(CustomTestCase):
    def _model(self, built):
        model = torch.nn.Module()
        model.__dict__["_megakernel"] = binding._InstalledMegakernel(
            built=built, binding=None, prepare=None
        )
        binding._note_installed_hooks(built)
        self.addCleanup(binding._reset_installed_hooks)
        return model

    @staticmethod
    def _scheduler(model):
        return SimpleNamespace(
            tp_worker=SimpleNamespace(model_runner=SimpleNamespace(model=model))
        )

    @staticmethod
    def _req(row, n_in, n_out):
        return SimpleNamespace(
            kv=SimpleNamespace(req_pool_idx=row),
            origin_input_ids=[0] * n_in,
            output_ids=[0] * n_out,
        )

    def test_noted_requests_reach_the_build_at_the_next_forward(self):
        built = _Ready()
        self.assertIsInstance(built, SupportsPrefixReady)
        model = self._model(built)
        scheduler = self._scheduler(model)
        table = torch.zeros(4, 8)
        runner = SimpleNamespace(
            model=model, req_to_token_pool=SimpleNamespace(req_to_token=table)
        )
        reqs = [self._req(2, 6, 1), self._req(None, 5, 0), self._req(3, 0, 0)]
        binding.note_prefix_ready(scheduler, reqs)
        binding.note_prefix_ready(scheduler, [self._req(1, 3, 1)])
        binding.note_prefix_ready(scheduler, [])
        binding.drain_prefix_ready(runner)
        # in order, the KV length = input + output; a row without a slot or KV is dropped
        self.assertEqual(built.calls, [([2, 1], [7, 4], table)])
        binding.drain_prefix_ready(runner)
        self.assertEqual(len(built.calls), 1)

    def test_native_sglang_hooks_read_nothing(self):
        # no installed build implements the protocols: the hooks return before reading
        # the scheduler, the requests, the runner or the model
        binding.note_prefix_ready(object(), [object()])
        binding.drain_prefix_ready(object())
        self.assertIsNone(binding.megakernel_kv_side_rows(object()))
        # a build without the protocol turns nothing on
        model = self._model(object())
        binding.note_prefix_ready(self._scheduler(model), [self._req(1, 3, 1)])
        self.assertFalse(model.__dict__["_megakernel"].prefix_ready_queue)
        binding.drain_prefix_ready(object())

    def test_installed_hooks_follow_the_protocols(self):
        self._model(_Ready())
        self.assertIsNone(binding.megakernel_kv_side_rows(object()))
        side = _SideRows(allocated=0)
        self.assertIs(binding.megakernel_kv_side_rows(self._model(side)), side)
        self.assertIsNone(binding.megakernel_kv_side_rows(self._model(_Ready())))

    def test_a_capturing_stream_leaves_the_queue(self):
        built = _Ready()
        model = self._model(built)
        runner = SimpleNamespace(
            model=model, req_to_token_pool=SimpleNamespace(req_to_token=None)
        )
        binding.note_prefix_ready(self._scheduler(model), [self._req(1, 3, 1)])
        with (
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=True),
        ):
            binding.drain_prefix_ready(runner)
        self.assertEqual(built.calls, [])
        binding.drain_prefix_ready(runner)
        self.assertEqual(len(built.calls), 1)

    def test_both_join_points_call_the_binding(self):
        from sglang.srt.disaggregation import decode as decode_module
        from sglang.srt.managers import scheduler as scheduler_module

        self.assertIs(scheduler_module.note_prefix_ready, binding.note_prefix_ready)
        self.assertIs(decode_module.note_prefix_ready, binding.note_prefix_ready)


if __name__ == "__main__":
    unittest.main()
