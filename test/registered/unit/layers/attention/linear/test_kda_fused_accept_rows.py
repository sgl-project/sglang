"""KDA fused-accept keeps its scratch and accept counts by scratch row.

The scratch and ``accept_count`` have one row per request-table row on the
static pool, and one per request unit on the unified pool, which keeps them in
request entries. Mamba slot ids are sized separately and can exceed them, and
request units differ from request rows.
"""

import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
from sglang.srt.layers.attention.mamba.mamba2_metadata import (
    ForwardMetadata,
    ForwardStateSlots,
)
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "mem_cache" / "kv"))
from test_declared_parts import _build  # noqa: E402

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

_HLA = "sglang.srt.layers.attention.hybrid_linear_attn_backend"
_DRAFT_TOKENS = 3
_REQUESTS = 3


def _static_pool():
    shape = Mamba2StateShape.create(
        tp_world_size=1,
        intermediate_size=64,
        n_groups=1,
        num_heads=4,
        head_dim=16,
        state_size=8,
        conv_kernel=4,
    )
    return HybridReqToTokenPool(
        size=_REQUESTS,
        mamba_size=16,
        mamba_spec_state_size=_REQUESTS,
        row_width=32,
        device="cpu",
        enable_memory_saver=False,
        cache_params=Mamba2CacheParams(shape=shape, layers=[0, 1]),
        mamba_layer_ids=[0, 1],
        enable_mamba_extra_buffer=False,
        speculative_num_draft_tokens=_DRAFT_TOKENS,
    )


class _FusedAcceptRound:
    """Three requests in rows 1..3 at scratch rows ``keys`` (the request rows
    on the static pool, request units on the unified one) with slots past
    them, plus an eager padded entry (row 0, padding scratch row, slot 0)."""

    def __init__(self, state_pool, high_slots, req_size, keys=None, request_ids=None):
        self.state_pool = state_pool
        spec = state_pool.get_speculative_mamba2_params_all_layers()
        self.scratch_rows = spec.intermediate_ssm.shape[1]
        self.padding_row = (
            int(request_ids.ids(torch.zeros(1, dtype=torch.int64))[0])
            if state_pool.verify_scratch_by_request_unit
            else 0
        )
        self.rows = torch.tensor([1, 2, 3, 0])
        self.keys = (
            self.rows
            if keys is None
            else torch.tensor([*keys, self.padding_row], dtype=torch.int32)
        )
        assert int(high_slots.min()) > int(self.keys.max()), (high_slots, keys)
        self.slots = torch.cat([high_slots.to(torch.int64), torch.tensor([0])])
        self.query_start_loc = torch.arange(
            0, (len(self.rows) + 1) * _DRAFT_TOKENS, _DRAFT_TOKENS, dtype=torch.int32
        )
        kda = self.kda = object.__new__(KDAAttnBackend)
        kda.state_pool = state_pool
        kda._request_ids = request_ids
        kda.accept_count = torch.full((req_size + 1,), 7, dtype=torch.int32)
        if state_pool.verify_scratch_by_request_unit:
            kda.accept_count = state_pool.accept_count
            kda.accept_count.fill_(7)
        self.hybrid = object.__new__(HybridLinearAttnBackend)
        self.hybrid.linear_attn_backend = kda

    def layer(self, layer_id):
        return self.state_pool.mamba2_layer_cache(layer_id)

    def stage_extend(self):
        for layer_id in (0, 1):
            cache = self.layer(layer_id)
            for slot in self.slots.tolist():
                cache.temporal[slot] = float(slot + 100 * layer_id)
        unit0_before = [self.layer(l).intermediate_ssm[0].clone() for l in (0, 1)]
        for layer_id in (0, 1):
            cache = self.layer(layer_id)
            self.kda._stage_fused_accept(
                scratch_rows=self.keys,
                cache_indices=self.slots,
                ssm_states=cache.temporal,
                intermediate_ssm=cache.intermediate_ssm,
            )
        return unit0_before

    def verify_indices(self):
        self.kda.forward_metadata = ForwardMetadata(
            query_start_loc=self.query_start_loc,
            mamba_cache_indices=self.slots,
            request_rows=self.rows,
            verify_scratch_rows=self.keys,
        )
        return self.kda._fused_accept_indices(
            cache_indices=self.slots,
            query_start_loc=self.query_start_loc,
            intermediate_state_cache=self.layer(0).intermediate_ssm,
            draft_token_num=_DRAFT_TOKENS,
        )

    def commit(self, last_correct_step_indices):
        with patch(f"{_HLA}.fused_conv_window_scatter_with_mask"):
            self.hybrid.update_mamba_state_after_mtp_verify(
                last_correct_step_indices=last_correct_step_indices,
                mamba_track_indices=None,
                mamba_steps_to_track=None,
                model=None,
                req_pool_indices=self.rows[:_REQUESTS],
                state_slots=ForwardStateSlots(
                    working=self.slots[:_REQUESTS], request_units=self.keys[:_REQUESTS]
                ),
            )


class TestKDAFusedAcceptRequestRows(CustomTestCase):
    def _check_round(
        self, state_pool, high_slots, req_size, keys=None, request_ids=None
    ):
        r = _FusedAcceptRound(state_pool, high_slots, req_size, keys, request_ids)
        real_rows, real_slots = r.keys[:_REQUESTS], r.slots[:_REQUESTS]
        if r.padding_row > 0:
            r.kda.accept_count[0] = 99

        unit0_before = r.stage_extend()
        for layer_id in (0, 1):
            cache = r.layer(layer_id)
            self.assertTrue(
                torch.equal(
                    cache.intermediate_ssm[real_rows, 0],
                    cache.temporal[real_slots].to(cache.intermediate_ssm.dtype),
                )
            )
            if r.padding_row > 0:
                self.assertTrue(
                    torch.equal(cache.intermediate_ssm[0], unit0_before[layer_id]),
                    "staging touched unit 0 (other sub-pools' sink)",
                )
        self.assertEqual(r.kda.accept_count[real_rows].tolist(), [0, 0, 0])
        if r.padding_row > 0:
            self.assertEqual(int(r.kda.accept_count[0]), 99)

        indices, nat = r.verify_indices()
        step = torch.arange(_DRAFT_TOKENS, dtype=torch.int32)
        scratch = r.layer(0).intermediate_ssm
        pitch = scratch.stride(0) // scratch.stride(1)
        expected = real_rows.to(torch.int32)[:, None] * pitch + step
        self.assertTrue(torch.equal(indices[:_REQUESTS], expected))
        flat_rows = (r.scratch_rows - 1) * pitch + scratch.shape[1]
        self.assertLess(int(indices.max()), flat_rows)
        self.assertTrue((indices[_REQUESTS] < 0).all(), "eager pad row is active")
        self.assertEqual(nat[:_REQUESTS].tolist(), [1, 1, 1])
        if r.padding_row > 0:
            self.assertEqual(
                int(nat[_REQUESTS]),
                1,
                "inactive pad row read accept_count[0] instead of padding_row",
            )

        r.commit(torch.tensor([2, 0, 1]))
        _, nat = r.verify_indices()
        self.assertEqual(nat[:_REQUESTS].tolist(), [3, 1, 2])

    def test_static_pool_slots_past_scratch_rows(self):
        pool = _static_pool()
        slots = pool.mamba_allocator.alloc(16)
        self._check_round(pool.mamba_pool, slots[-_REQUESTS:], pool.size)

    def test_unified_pool_keys_on_request_units(self):
        storage, _, _ = _build(state=True, gamma=_DRAFT_TOKENS)
        alloc = storage.allocator
        alloc.state.bind_routes(alloc.get_kvcache().layer_router)
        pool = alloc.state.pool
        self.assertTrue(pool.verify_scratch_by_request_unit)
        scratch = pool.mamba2_layer_cache(pool.mamba_layer_ids[0]).intermediate_ssm
        self.assertGreater(scratch.stride(0), scratch.shape[1] * scratch.stride(1))
        slots = alloc.state_slots.alloc(14)
        (request_ids,) = alloc.request_id_spaces().values()
        padding = int(request_ids.ids(torch.zeros(1, dtype=torch.int64))[0])
        self.assertGreater(padding, 0)
        self._check_round(
            pool,
            slots[-_REQUESTS:],
            storage.requests.size,
            (padding + 3, padding + 1, padding + 2),
            request_ids,
        )

    def test_unified_stage_and_commit_keep_padded_entries_off_unit_zero_and_tail(self):
        """Under unified memory, negative slots in `_stage_fused_accept` and
        padded `-1` request units in `update_mamba_state_after_mtp_verify` must
        land on the request sub-pool's padding unit, never clobbering unit 0
        (other sub-pools' sink) or reading/writing index `-1`."""
        storage, _, _ = _build(state=True, gamma=_DRAFT_TOKENS)
        alloc = storage.allocator
        alloc.state.bind_routes(alloc.get_kvcache().layer_router)
        pool = alloc.state.pool
        slots = alloc.state_slots.alloc(14)
        (request_ids,) = alloc.request_id_spaces().values()
        padding = int(request_ids.ids(torch.zeros(1, dtype=torch.int64))[0])
        self.assertGreater(padding, 0)
        live_units = (padding + 3, padding + 1, padding + 2)
        r = _FusedAcceptRound(
            pool, slots[-_REQUESTS:], storage.requests.size, live_units, request_ids
        )

        cache = r.layer(0)
        cache.temporal[0].fill_(11.0)
        cache.temporal[int(slots[-1])].fill_(22.0)
        cache.temporal[-1].fill_(-777.0)
        cache.intermediate_ssm[0].fill_(999.0)
        r.kda.accept_count[0] = 99
        r.kda.accept_count[padding] = 7
        r.kda.accept_count[-1] = 42

        # Graph-padded slot (-1) during staging must not write unit 0 or read temporal[-1].
        r.kda._stage_fused_accept(
            scratch_rows=torch.tensor([live_units[0], padding], dtype=torch.int32),
            cache_indices=torch.tensor([int(slots[-1]), -1], dtype=torch.int64),
            ssm_states=cache.temporal,
            intermediate_ssm=cache.intermediate_ssm,
        )
        self.assertTrue(
            torch.equal(
                cache.intermediate_ssm[0],
                torch.full_like(cache.intermediate_ssm[0], 999.0),
            ),
            "_stage_fused_accept clobbered unit 0",
        )
        self.assertEqual(
            int(r.kda.accept_count[0]),
            99,
            "_stage_fused_accept clobbered accept_count[0]",
        )
        self.assertTrue(
            torch.equal(
                cache.intermediate_ssm[padding, 0],
                cache.temporal[0].to(cache.intermediate_ssm.dtype),
            ),
            "_stage_fused_accept read temporal[-1] instead of sink slot 0",
        )
        self.assertEqual(int(r.kda.accept_count[padding]), 0)
        self.assertEqual(int(r.kda.accept_count[live_units[0]]), 0)

        # Padded request unit (-1) during commit must not clobber accept_count[-1] or [0].
        with patch(f"{_HLA}.fused_conv_window_scatter_with_mask"):
            r.hybrid.update_mamba_state_after_mtp_verify(
                last_correct_step_indices=torch.tensor([2, 1], dtype=torch.int32),
                mamba_track_indices=None,
                mamba_steps_to_track=None,
                model=None,
                req_pool_indices=torch.tensor([1, 0], dtype=torch.int64),
                state_slots=ForwardStateSlots(
                    working=torch.tensor([int(slots[-1]), -1], dtype=torch.int64),
                    request_units=torch.tensor([live_units[0], -1], dtype=torch.int32),
                ),
            )
        self.assertEqual(int(r.kda.accept_count[live_units[0]]), 2)
        self.assertEqual(int(r.kda.accept_count[padding]), 1)
        self.assertEqual(
            int(r.kda.accept_count[-1]),
            42,
            "padded commit with request_unit=-1 clobbered accept_count[-1]",
        )
        self.assertEqual(int(r.kda.accept_count[0]), 99)


class TestFusedAcceptGraphRows(CustomTestCase):
    def test_each_graph_run_rebuilds_the_verify_rows(self):
        """A build cached at warmup would leave the build out of the captured
        graph, and every replay would read the warmup's rows."""
        state_pool = _static_pool().mamba_pool
        r = _FusedAcceptRound(state_pool, torch.tensor([13, 14, 15]), _REQUESTS)
        static_rows = torch.zeros(len(r.rows), dtype=torch.int64)
        r.kda.forward_metadata = ForwardMetadata(
            query_start_loc=r.query_start_loc,
            mamba_cache_indices=r.slots,
            request_rows=static_rows,
        )

        def build():
            r.kda.init_forward_metadata_in_graph(None)
            return r.kda._fused_accept_indices(
                cache_indices=r.slots,
                query_start_loc=r.query_start_loc,
                intermediate_state_cache=r.layer(0).intermediate_ssm,
                draft_token_num=_DRAFT_TOKENS,
            )

        warmup, _ = build()
        self.assertTrue((warmup < 0).all())
        static_rows.copy_(r.rows)  # replay preparation refreshes the rows
        captured, _ = build()
        steps = r.layer(0).intermediate_ssm.shape[1]
        step = torch.arange(_DRAFT_TOKENS, dtype=torch.int32)
        expected = r.rows[:_REQUESTS, None].to(torch.int32) * steps + step
        self.assertTrue(torch.equal(captured[:_REQUESTS], expected))

    def test_unified_graph_warmup_on_padding_unit_stays_inactive(self):
        """Under unified memory, warmup/capture fills verify_scratch_rows with
        the request sub-pool's padding unit (> 0) and slots with 0: all rows
        must stay inactive (< 0) until replay copies live units."""
        storage, _, _ = _build(state=True, gamma=_DRAFT_TOKENS)
        alloc = storage.allocator
        alloc.state.bind_routes(alloc.get_kvcache().layer_router)
        pool = alloc.state.pool
        slots = alloc.state_slots.alloc(14)
        (request_ids,) = alloc.request_id_spaces().values()
        padding = int(request_ids.ids(torch.zeros(1, dtype=torch.int64))[0])
        self.assertGreater(padding, 0)
        live_units = (padding + 3, padding + 1, padding + 2)
        r = _FusedAcceptRound(
            pool, slots[-_REQUESTS:], storage.requests.size, live_units, request_ids
        )
        static_scratch = torch.full((len(r.rows),), padding, dtype=torch.int32)
        warmup_slots = torch.zeros(len(r.rows), dtype=torch.int64)
        r.kda.forward_metadata = ForwardMetadata(
            query_start_loc=r.query_start_loc,
            mamba_cache_indices=warmup_slots,
            request_rows=torch.zeros(len(r.rows), dtype=torch.int64),
            verify_scratch_rows=static_scratch,
        )

        def build(cur_slots):
            r.kda.init_forward_metadata_in_graph(None)
            return r.kda._fused_accept_indices(
                cache_indices=cur_slots,
                query_start_loc=r.query_start_loc,
                intermediate_state_cache=r.layer(0).intermediate_ssm,
                draft_token_num=_DRAFT_TOKENS,
            )

        warmup, _ = build(warmup_slots)
        self.assertTrue((warmup < 0).all(), f"warmup rows activated: {warmup.tolist()}")

        static_scratch.copy_(r.keys)
        captured, _ = build(r.slots)
        scratch = r.layer(0).intermediate_ssm
        pitch = scratch.stride(0) // scratch.stride(1)
        step = torch.arange(_DRAFT_TOKENS, dtype=torch.int32)
        expected = r.keys[:_REQUESTS, None].to(torch.int32) * pitch + step
        self.assertTrue(torch.equal(captured[:_REQUESTS], expected))
        self.assertTrue((captured[_REQUESTS] < 0).all())


if __name__ == "__main__":
    unittest.main()
