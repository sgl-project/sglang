"""KDA fused-accept keeps its scratch and accept lengths by request-table row.

The speculative ``intermediate_ssm`` scratch and ``accept_lens_pool`` have one
row per request-table row (plus the padding row 0), on the static and the
unified pool alike. Mamba slot ids are sized separately: with
``--max-mamba-cache-size`` above the running-request count they exceed the
scratch rows. Keying fused-accept on the slot id then wrote past the scratch at
extend staging and built verify indices past it. The round cases give the
requests slot ids above the scratch rows and walk one extend -> verify ->
commit -> verify round through the backend; the graph cases check the rows a
captured verify reads.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from test_declared_parts import _build

from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
    MambaAttnBackendBase,
)
from sglang.srt.layers.attention.linear.kda_backend import KDAAttnBackend
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardMetadata
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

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
    """Three requests in rows 1..3 whose slots lie past the scratch rows, plus
    one eagerly padded batch entry (row 0, slot 0)."""

    def __init__(self, state_pool, high_slots, req_size):
        self.state_pool = state_pool
        spec = state_pool.get_speculative_mamba2_params_all_layers()
        self.scratch_rows = spec.intermediate_ssm.shape[1]
        assert int(high_slots.min()) >= self.scratch_rows, (high_slots, spec)
        self.rows = torch.tensor([1, 2, 3, 0])
        self.slots = torch.cat([high_slots.to(torch.int64), torch.tensor([0])])
        self.query_start_loc = torch.arange(
            0, (len(self.rows) + 1) * _DRAFT_TOKENS, _DRAFT_TOKENS, dtype=torch.int32
        )
        kda = self.kda = object.__new__(KDAAttnBackend)
        kda.state_pool = state_pool
        kda.accept_lens_pool = torch.full((req_size + 1,), 7, dtype=torch.int32)
        self.hybrid = object.__new__(HybridLinearAttnBackend)
        self.hybrid.linear_attn_backend = kda

    def layer(self, layer_id):
        return self.state_pool.mamba2_layer_cache(layer_id)

    def stage_extend(self):
        for layer_id in (0, 1):
            cache = self.layer(layer_id)
            for slot in self.slots.tolist():
                cache.temporal[slot] = float(slot + 100 * layer_id)
            self.kda._stage_fused_accept(
                request_rows=self.rows,
                cache_indices=self.slots,
                ssm_states=cache.temporal,
                intermediate_ssm=cache.intermediate_ssm,
            )

    def verify_indices(self):
        self.kda.forward_metadata = ForwardMetadata(
            query_start_loc=self.query_start_loc,
            mamba_cache_indices=self.slots,
            request_rows=self.rows,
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
            )


class TestKDAFusedAcceptRequestRows(CustomTestCase):
    def _check_round(self, state_pool, high_slots, req_size):
        r = _FusedAcceptRound(state_pool, high_slots, req_size)
        real_rows, real_slots = r.rows[:_REQUESTS], r.slots[:_REQUESTS]

        r.stage_extend()
        for layer_id in (0, 1):
            cache = r.layer(layer_id)
            self.assertTrue(
                torch.equal(
                    cache.intermediate_ssm[real_rows, 0],
                    cache.temporal[real_slots].to(cache.intermediate_ssm.dtype),
                )
            )
        self.assertEqual(r.kda.accept_lens_pool[real_rows].tolist(), [1, 1, 1])

        indices, nat = r.verify_indices()
        step = torch.arange(_DRAFT_TOKENS, dtype=torch.int32)
        expected = real_rows.to(torch.int32)[:, None] * _DRAFT_TOKENS + step
        self.assertTrue(torch.equal(indices[:_REQUESTS], expected))
        flat_rows = r.scratch_rows * r.layer(0).intermediate_ssm.shape[1]
        self.assertLess(int(indices.max()), flat_rows)
        self.assertTrue((indices[_REQUESTS] < 0).all(), "eager pad row is active")
        self.assertEqual(nat[:_REQUESTS].tolist(), [1, 1, 1])

        r.commit(torch.tensor([2, 0, 1]))
        _, nat = r.verify_indices()
        self.assertEqual(nat[:_REQUESTS].tolist(), [3, 1, 2])

    def test_static_pool_slots_past_scratch_rows(self):
        pool = _static_pool()
        slots = pool.mamba_allocator.alloc(16)
        self._check_round(pool.mamba_pool, slots[-_REQUESTS:], pool.size)

    def test_unified_pool_slots_past_scratch_rows(self):
        storage, _, _ = _build(state=True, gamma=_DRAFT_TOKENS)
        alloc = storage.allocator
        alloc.state.bind_routes(alloc.get_kvcache().layer_router)
        slots = alloc.state_slots.alloc(14)
        self._check_round(alloc.state.pool, slots[-_REQUESTS:], storage.requests.size)


class TestFusedAcceptGraphRows(CustomTestCase):
    """Under cuda graph the verify reads its request rows from a static buffer
    the backend refreshes during replay preparation: the capture must hold the
    buffer every replay refreshes, and padded entries must land on row 0."""

    def test_replay_refreshes_the_captured_rows(self):
        storage, _, _ = _build(state=True, gamma=_DRAFT_TOKENS)
        alloc = storage.allocator
        pool = alloc.get_kvcache()
        alloc.state.bind_routes(pool.layer_router)
        req = storage.requests
        slots = alloc.state_slots.alloc(_REQUESTS)
        req.req_index_to_mamba_index_mapping[1 : _REQUESTS + 1] = slots.to(
            req.req_index_to_mamba_index_mapping.dtype
        )
        reader = RunnerIds(
            req_to_token=req.req_to_token,
            token_to_kv_pool_allocator=alloc,
            token_to_kv_pool=pool,
            page_size=4,
            device="cpu",
        )
        backend = object.__new__(MambaAttnBackendBase)
        backend.device = "cpu"
        backend.topk = 1
        backend.pad_slot_id = -1
        backend.req_to_token_pool = req
        backend.token_to_kv_pool = pool
        backend.state_pool = alloc.state.pool
        backend.accept_lens_pool = torch.ones(req.size + 1, dtype=torch.int32)
        backend._state_ids = reader.state_ids(req.state_sub_pool)
        backend._fused_state_indices_ok = False
        backend._graph_seq_len_fill_value = 1
        backend.replayssm_write_pos_list = None
        for name in (
            "state_indices_list",
            "query_start_loc_list",
            "retrieve_next_token_list",
            "retrieve_next_sibling_list",
            "retrieve_parent_token_list",
        ):
            setattr(backend, name, [])
        bs = _REQUESTS
        backend.init_cuda_graph_state(bs, bs * _DRAFT_TOKENS)
        mode = ForwardMode.TARGET_VERIFY
        spec_info = SimpleNamespace(draft_token_num=_DRAFT_TOKENS, topk=1)
        graph_input = torch.zeros(bs, dtype=torch.int64)
        captured = backend._capture_metadata(bs, graph_input, mode, spec_info)

        graph_input.copy_(torch.tensor([3, 1, 2]))
        replayed = backend._replay_metadata(
            bs, graph_input, mode, spec_info, None, num_padding=1
        )
        self.assertEqual(
            replayed.request_rows.data_ptr(), captured.request_rows.data_ptr()
        )
        self.assertEqual(replayed.request_rows.tolist(), [3, 1, 0])

    def test_each_graph_run_rebuilds_the_verify_rows(self):
        """Warmup and capture run the forward on one metadata object. A build
        cached by the warmup would leave the build out of the captured graph:
        every replay would then read the warmup's rows (here, all padding) from
        tensors freed once the metadata is dropped."""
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


if __name__ == "__main__":
    unittest.main()
