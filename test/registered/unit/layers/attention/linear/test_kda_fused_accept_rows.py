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
    them, plus an eager padded entry (row 0, scratch row 0, slot 0)."""

    def __init__(self, state_pool, high_slots, req_size, keys=None):
        self.state_pool = state_pool
        spec = state_pool.get_speculative_mamba2_params_all_layers()
        self.scratch_rows = spec.intermediate_ssm.shape[1]
        self.rows = torch.tensor([1, 2, 3, 0])
        self.keys = self.rows if keys is None else torch.tensor([*keys, 0])
        assert int(high_slots.min()) > int(self.keys.max()), (high_slots, keys)
        self.slots = torch.cat([high_slots.to(torch.int64), torch.tensor([0])])
        self.query_start_loc = torch.arange(
            0, (len(self.rows) + 1) * _DRAFT_TOKENS, _DRAFT_TOKENS, dtype=torch.int32
        )
        kda = self.kda = object.__new__(KDAAttnBackend)
        kda.state_pool = state_pool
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
            self.kda._stage_fused_accept(
                scratch_rows=self.keys,
                cache_indices=self.slots,
                ssm_states=cache.temporal,
                intermediate_ssm=cache.intermediate_ssm,
            )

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
    def _check_round(self, state_pool, high_slots, req_size, keys=None):
        r = _FusedAcceptRound(state_pool, high_slots, req_size, keys)
        real_rows, real_slots = r.keys[:_REQUESTS], r.slots[:_REQUESTS]

        r.stage_extend()
        for layer_id in (0, 1):
            cache = r.layer(layer_id)
            self.assertTrue(
                torch.equal(
                    cache.intermediate_ssm[real_rows, 0],
                    cache.temporal[real_slots].to(cache.intermediate_ssm.dtype),
                )
            )
        self.assertEqual(r.kda.accept_count[real_rows].tolist(), [0, 0, 0])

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
        self._check_round(pool, slots[-_REQUESTS:], storage.requests.size, (3, 1, 2))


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

    def test_triton_indices_padding_and_graph_rebuild(self):
        state_pool = _static_pool().mamba_pool
        r = _FusedAcceptRound(state_pool, torch.tensor([13, 14, 15]), _REQUESTS)
        r.kda.accept_count[r.rows[:_REQUESTS]] = torch.tensor(
            [0, 2, 1], dtype=torch.int32
        )
        static_rows = torch.zeros(len(r.rows), dtype=torch.int64)
        static_slots = torch.tensor([13, -1, 15, 0], dtype=torch.int64)
        r.kda.forward_metadata = ForwardMetadata(
            query_start_loc=r.query_start_loc,
            mamba_cache_indices=static_slots,
            request_rows=static_rows,
        )

        def build():
            r.kda.init_forward_metadata_in_graph(None)
            return r.kda._fused_accept_triton_indices(
                cache_indices=static_slots,
                query_start_loc=r.query_start_loc,
                intermediate_state_cache=r.layer(0).intermediate_ssm,
            )

        w_init, w_write = build()
        self.assertTrue((w_init < 0).all() and (w_write < 0).all())
        static_rows.copy_(r.rows)
        init, write = build()
        steps = r.layer(0).intermediate_ssm.shape[1]
        # Row 0 (idx 3) and slot -1 (idx 1) must both map to -1.
        self.assertEqual(write.tolist(), [1, -1, 3, -1])
        self.assertEqual(init.tolist(), [1 * steps + 0, -1, 3 * steps + 1, -1])


class TestKDAFusedAcceptTritonAndPD(CustomTestCase):
    def test_pd_stage_and_retraction_flush_with_translation(self):
        pool = _static_pool()
        state_pool = pool.mamba_pool
        kda = object.__new__(KDAAttnBackend)
        kda.state_pool = state_pool
        kda.req_to_token_pool = pool
        kda.accept_count = torch.full(
            (pool.req_to_token.shape[0],), 2, dtype=torch.int32
        )
        # Non-identity virtual-to-physical mapping (virtual v -> physical v + 5).
        kda._translate_mamba_indices = lambda idx: torch.where(idx >= 0, idx + 5, idx)
        rows = torch.tensor([1, 2], dtype=torch.int64)
        pool.req_index_to_mamba_index_mapping[rows] = torch.tensor(
            [2, 4], dtype=torch.int32
        )
        spec = state_pool.get_speculative_mamba2_params_all_layers()
        spec.temporal.zero_()
        spec.intermediate_ssm.fill_(-99.0)
        for layer_idx in range(spec.temporal.shape[0]):
            spec.temporal[layer_idx, 7] = float(10 + layer_idx)
            spec.temporal[layer_idx, 9] = float(20 + layer_idx)

        kda.stage_fused_accept_requests(rows)
        self.assertEqual(kda.accept_count[rows].tolist(), [0, 0])
        self.assertEqual(int(kda.accept_count[3]), 2)  # unrelated row untouched
        for layer_idx in range(spec.temporal.shape[0]):
            self.assertTrue(
                torch.all(
                    spec.intermediate_ssm[layer_idx, 1, 0] == float(10 + layer_idx)
                )
            )
            self.assertTrue(
                torch.all(
                    spec.intermediate_ssm[layer_idx, 2, 0] == float(20 + layer_idx)
                )
            )
            self.assertTrue(torch.all(spec.intermediate_ssm[layer_idx, 3, 0] == -99.0))

        # Simulate decode progress in intermediate_ssm (step 2 for row 1, step 1 for row 2)
        # while temporal stays stale; retraction flush must materialize accepted step.
        kda.accept_count[rows] = torch.tensor([2, 1], dtype=torch.int32)
        for layer_idx in range(spec.temporal.shape[0]):
            spec.intermediate_ssm[layer_idx, 1, 2] = float(110 + layer_idx)
            spec.intermediate_ssm[layer_idx, 2, 1] = float(220 + layer_idx)
        kda.flush_fused_accept_requests(rows[:1])
        for layer_idx in range(spec.temporal.shape[0]):
            self.assertTrue(
                torch.all(spec.temporal[layer_idx, 7] == float(110 + layer_idx))
            )
            self.assertTrue(
                torch.all(spec.temporal[layer_idx, 9] == float(20 + layer_idx))
            )

    def test_capability_matrix_and_scratch_capacity(self):
        from types import SimpleNamespace

        from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend

        kda_mod = "sglang.srt.layers.attention.linear.kda_backend"

        def check(backend, **overrides):
            spec = SimpleNamespace(
                speculative_algorithm=overrides.get("spec_alg", "NEXTN"),
                speculative_eagle_topk=overrides.get("topk", 1),
                speculative_adaptive=overrides.get("adaptive", False),
            )
            mem = SimpleNamespace(disable_radix_cache=overrides.get("no_radix", True))
            exc = SimpleNamespace(
                mamba=SimpleNamespace(
                    enable_linear_replayssm_spec=overrides.get("replayssm", False)
                ),
                kernel=SimpleNamespace(
                    enable_nvidia_megakernel=overrides.get("megakernel", False)
                ),
            )
            sched = SimpleNamespace(enable_mixed_chunk=overrides.get("mixed", False))
            disagg = SimpleNamespace(
                disaggregation_mode=overrides.get("mode", "decode"),
                disaggregation_decode_enable_offload_kvcache=overrides.get(
                    "offload", False
                ),
                enable_pd_role_switch=overrides.get("role_switch", False),
            )
            with (
                patch(f"{kda_mod}.get_spec", return_value=spec),
                patch(f"{kda_mod}.get_memory", return_value=mem),
                patch(f"{kda_mod}.get_exec", return_value=exc),
                patch(f"{kda_mod}.get_schedule", return_value=sched),
                patch(f"{kda_mod}.get_disagg", return_value=disagg),
            ):
                return KDAAttnBackend._can_fuse_accept_state(backend)

        triton = LinearAttnKernelBackend.TRITON
        fi = LinearAttnKernelBackend.FLASHINFER
        cases = [
            (triton, {"mode": "null"}, True),
            (triton, {"mode": "decode"}, True),
            (fi, {"mode": "decode"}, True),
            (triton, {"mode": "prefill"}, False),
            (triton, {"mode": "decode", "offload": True}, False),
            (triton, {"mode": "decode", "role_switch": True}, False),
            (triton, {"topk": 2}, False),
            (triton, {"adaptive": True}, False),
            (fi, {"adaptive": True}, False),
            (triton, {"no_radix": False}, False),
            (triton, {"replayssm": True}, False),
            (triton, {"megakernel": True}, False),
            (triton, {"mixed": True}, False),
            (triton, {"spec_alg": None}, False),
        ]
        for backend, overrides, expected in cases:
            with self.subTest(backend=backend, overrides=overrides):
                self.assertEqual(check(backend, **overrides), expected)

        # Scratch capacity & non-speculative pool fallback.
        from sglang.srt.mem_cache.memory_pool import MambaPool

        pool = _static_pool()
        kda = object.__new__(KDAAttnBackend)
        kda.state_pool = pool.mamba_pool
        kda.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.empty((_REQUESTS + 1, 1))
        )
        self.assertEqual(kda._fused_accept_row_capacity(), _REQUESTS + 1)

        kda.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.empty((_REQUESTS + 5, 1))
        )
        with patch(
            f"{kda_mod}.get_disagg",
            return_value=SimpleNamespace(disaggregation_mode="decode"),
        ):
            self.assertIsNone(kda._fused_accept_row_capacity())

        kda.state_pool = SimpleNamespace(
            verify_scratch_by_request_unit=False,
            mamba_cache=MambaPool.State(conv=[], temporal=torch.empty(0)),
        )
        self.assertIsNone(kda._fused_accept_row_capacity())

    def test_overlap_retraction_defers_while_verify_inflight(self):
        from types import SimpleNamespace

        from sglang.srt.managers.scheduler import Scheduler

        req = SimpleNamespace(
            inflight_steps=1,
            beam_group=None,
            next_output_finishes_by_length=lambda: False,
        )
        batch = SimpleNamespace(
            reqs=[req],
            batch_is_full=True,
            batch_size=lambda: len(batch.reqs),
            filter_batch=lambda reqs_to_exclude=None: None,
            is_empty=lambda: len(batch.reqs) == 0,
            check_decode_mem=lambda: False,
        )
        sched = object.__new__(Scheduler)
        sched.enable_skip_finishing_decode = False
        sched.uocr_runtime = None
        sched.decode_offload_manager = None
        sched.forward_ct = 1
        sched.request_retirer = SimpleNamespace(
            before_retract_backup=lambda r: None,
        )
        with patch("sglang.srt.managers.scheduler.retract_decode") as retract_mock:
            out = sched.update_running_batch(batch)
        self.assertIsNone(out)
        self.assertFalse(batch.batch_is_full)
        retract_mock.assert_not_called()


if __name__ == "__main__":
    unittest.main()
