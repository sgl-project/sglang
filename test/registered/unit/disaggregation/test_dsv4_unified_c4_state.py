import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.srt.disaggregation.utils import (
    build_transfer_entry_pairs,
    state_indices_per_entry,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.static_kv_storage import _static_state_entries
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


def _pool(c4_layers, ring_size, unified=True):
    pool = DeepSeekV4TokenToKVPool.__new__(DeepSeekV4TokenToKVPool)
    pool._unified_kv = unified
    pool._unified_kv_fp8 = False
    pool.layer_router = SimpleNamespace(sub_pool=lambda _: None)
    pool.request_window = None
    pool.swa_kv_pool = None
    pool.compression_ratios = [4, 128, 4]
    pool.get_ring_size = lambda _: ring_size
    pool.unified_kv_pool = SimpleNamespace(
        swa_pages=2, kv_buffer=[torch.empty((4, 16), dtype=torch.bfloat16)]
    )
    for field, width in (
        ("compress_state_pools", 8),
        ("indexer_compress_state_pools", 4),
    ):
        states = [None] * 3
        for layer in c4_layers:
            states[layer] = SimpleNamespace(
                ratio=4,
                request_scoped=False,
                ring_size=ring_size,
                kv_score_buffer=SimpleNamespace(
                    kv_score=torch.zeros((8 * ring_size, width))
                ),
            )
        setattr(pool, field, states)
    return pool


class TestDSV4UnifiedC4State(CustomTestCase):
    def test_registration_pairs_stage_local_buffers_by_layer(self):
        src = _pool([2], 8)
        dst = _pool([0, 2], 16)
        empty = _pool([], 8)
        for pool in (src, dst, empty):
            self.assertEqual(pool.get_state_buf_infos(), ([], [], []))

        def register(pool):
            return _static_state_entries(
                pool, draft_token_to_kv_pool=None, total_kv_layers=3, state_pool=None
            )

        with patch("sglang.srt.mem_cache.static_kv_storage.is_npu", return_value=False):
            registrations = [register(pool) for pool in (src, dst, empty)]
        for registration in registrations:
            self.assertEqual(
                [entry.state_type for entry in registration.wire_entries],
                [StateType.SWA, StateType.DSV4_C4_STATE, StateType.SWA_RING],
            )
        local, full, absent = [r.regions["state1"] for r in registrations]
        self.assertEqual(local.layer_ids, (2, 2))
        self.assertEqual(local.item_lens, (32, 16))
        self.assertEqual(absent.ptrs, ())
        self.assertEqual(
            build_transfer_entry_pairs(
                list(local.layer_ids),
                list(full.layer_ids),
                len(local.ptrs),
                len(full.ptrs),
            ),
            [(0, 1), (1, 3)],
        )

    def test_live_rows_pair_across_request_slots_and_ring_sizes(self):
        src = _pool([2], 8)
        dst = _pool([2], 16)
        for length in (0, 1, 4, 7, 8, 13, 16, 17, 32, 33):
            with self.subTest(length=length):
                start = max(0, length - (4 + length % 4))
                values = torch.arange(start, length, dtype=torch.float32)
                source_rows = src.unified_c4_state_transfer_indices(2, length)
                dest_rows = dst.unified_c4_state_transfer_indices(5, length)
                source = src.compress_state_pools[2].kv_score_buffer.kv_score[:, 0]
                dest = dst.compress_state_pools[2].kv_score_buffer.kv_score[:, 0]
                dest.fill_(-1)
                source[source_rows] = values
                dest[dest_rows] = source[source_rows]
                torch.testing.assert_close(dest[dest_rows], values, atol=0, rtol=0)
                self.assertEqual(int((dest >= 0).sum()), len(values))

    def test_positional_transport_slices_both_c4_groups(self):
        manager = CommonKVManager.__new__(CommonKVManager)
        manager.kv_args = SimpleNamespace(
            prefill_start_layer=2,
            prefill_end_layer=3,
            mla_compression_ratios=[4, 128, 4],
        )
        self.assertEqual(
            manager.get_mla_kv_ptrs_with_pp(
                [1, 2], [11, 12, 21, 22], StateType.DSV4_C4_STATE
            ),
            ([1, 2], [12, 22], 2),
        )
        with self.assertRaisesRegex(ValueError, "C4 state buffer groups"):
            manager.get_mla_kv_ptrs_with_pp(
                [1, 2], [11, 12, 21], StateType.DSV4_C4_STATE
            )

    def test_absent_components_do_not_build_payload(self):
        def rejected():
            self.fail("Empty state invoked a payload")

        state_types = [StateType.SWA, StateType.DSV4_C4_STATE, StateType.SWA_RING]
        args = SimpleNamespace(
            state_sub_pools=[None] * 3, state_data_ptrs=[[], [], [1]]
        )
        self.assertEqual(
            state_indices_per_entry(
                args,
                state_types,
                {
                    StateType.SWA: rejected,
                    StateType.DSV4_C4_STATE: rejected,
                    StateType.SWA_RING: lambda: [5],
                },
                lambda _: self.fail("Empty state invoked its window payload"),
            ),
            [None, None, [5]],
        )

    def test_paged_c4_keeps_page_addressed_rows(self):
        pool = _pool([0], 8, unified=False)
        self.assertEqual(pool.get_state_buf_infos()[2], [8 * 32, 8 * 16])


if __name__ == "__main__":
    unittest.main()
