"""Verify and commit for Mamba2, LFM2 and Lightning on unified-memory state.

The unified pool keeps verify scratch in request entries: verify writes each
request's per-step scratch at its request unit (a padded entry at the request
sub-pool's padding unit), and the commit reads it back there. Request units differ from request rows
and from batch positions, and a captured graph replays with whatever units its
requests hold by then, as after the request band moved them. The committed
states must match what the same verify and commit produce on the static pools.
"""

import sys
import unittest
from pathlib import Path

import torch

from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.layers.attention.linear.utils import request_scratch_rows
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardStateSlots
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import (
    UnifiedGeometry,
    build_unified_bundle,
    setup_allocator_context,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_pp_spec_verify_scratch_rows import (  # noqa: E402
    _DRAFT_TOKENS,
    _HARNESSES,
    _LAST_STEPS,
    _LIVE,
    _SLOTS,
)

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd")


def _units(top):
    """Request units of the two live requests below unit ``top``, then the
    padded entry's -1; and the units a capture runs with before its requests
    move to the first ones."""
    return (top - 1, top - 4, -1), (top - 2, top - 3, -1)


def _unified_state(pool):
    """A unified pool's state with ``pool``'s layers and shapes: committed
    state in state entries, verify scratch in request entries."""
    cache = pool.mamba_cache
    layers = cache.temporal.shape[0]
    setup_allocator_context()
    bundle = build_unified_bundle(
        UnifiedGeometry(
            chain="full",
            full_layer_ids=(layers,),
            state_layer_ids=tuple(range(layers)),
            conv_shapes=tuple(tuple(c.shape[2:]) for c in cache.conv),
            conv_dtype=cache.conv[0].dtype,
            temporal_shape=tuple(cache.temporal.shape[2:]),
            temporal_dtype=cache.temporal.dtype,
            speculative_num_draft_tokens=_DRAFT_TOKENS,
            state_slots=8,
            max_num_reqs=8,
            device="cuda",
        )
    )
    allocator = bundle.token_to_kv_pool_allocator
    allocator.state.bind_routes(bundle.token_to_kv_pool.layer_router)
    state = allocator.state.pool
    assert state.verify_scratch_by_request_unit
    (request_ids,) = allocator.request_id_spaces().values()
    return state.mamba_cache, request_ids


def _unified(harness_cls):
    class Unified(harness_cls):
        """The harness with its pool's state swapped for unified state, and
        its forward's request units set past its committed slots."""

        def __init__(self, testcase):
            super().__init__(testcase)
            if not hasattr(self, "fixture"):  # LFM2 binds no fixture
                self._unify(self.pool)
                md = self.backend.forward_metadata
                md.request_units = self._units.clone()
                md.verify_scratch_rows = request_scratch_rows(
                    self._units, self.request_ids
                )

        def _bind_rows(self, fixture):
            self.pool = fixture.runner.req_to_token_pool.mamba_pool
            self._unify(self.pool)
            super()._bind_rows(fixture)
            # The static fixture's request units are its request rows, the same
            # tensor; give the forward its own.
            md = self.backend.forward_metadata
            md.request_units = self._units.clone()
            md.verify_scratch_rows = request_scratch_rows(self._units, self.request_ids)

        def _unify(self, pool):
            static = [pool.mamba_cache.temporal, *pool.mamba_cache.conv]
            pool.mamba_cache, self.request_ids = _unified_state(pool)
            self.padding_unit = int(
                self.request_ids.ids(torch.zeros(1, dtype=torch.int64, device="cuda"))[
                    0
                ]
            )
            committed = [pool.mamba_cache.temporal, *pool.mamba_cache.conv]
            for dst, src in zip(committed, static):
                dst[:, : src.shape[1]].copy_(src)
            pool.verify_scratch_by_request_unit = True
            # Bands share the arena from its first byte; the request units used
            # here sit past every committed slot the test fills.
            filled_end = max(
                (t.storage_offset() + s.shape[1] * t.stride(1)) * t.element_size()
                for t, s in zip(committed, static)
            )
            scratch = self.scratch()[0]
            unit_bytes = scratch.stride(1) * scratch.element_size()
            self.first_unit = -(-filled_end // unit_bytes)
            top = scratch.shape[1]
            assert top - self.first_unit >= 6, (self.first_unit, top)
            units, self.capture_units = _units(top)
            self.held = set(units) - {-1}
            self._units = torch.tensor(units, dtype=torch.int32, device="cuda")

        def fill_nan(self):
            for scratch in self.scratch():
                scratch[:, self.first_unit :].fill_(float("nan"))

        def set_units(self, units):
            md = self.backend.forward_metadata
            units = torch.tensor(units, dtype=torch.int32, device="cuda")
            md.request_units.copy_(units)
            md.verify_scratch_rows.copy_(request_scratch_rows(units, self.request_ids))

        def commit(self):
            hybrid = object.__new__(HybridLinearAttnBackend)
            hybrid.linear_attn_backend = self.backend
            self.backend._request_ids = self.request_ids
            slots = torch.tensor(_SLOTS[:_LIVE], dtype=torch.int64, device="cuda")
            hybrid.update_mamba_state_after_mtp_verify(
                last_correct_step_indices=torch.tensor(
                    _LAST_STEPS, dtype=torch.int64, device="cuda"
                ),
                mamba_track_indices=None,
                mamba_steps_to_track=None,
                model=None,
                req_pool_indices=self.req_pool_indices[:_LIVE],
                state_slots=ForwardStateSlots(
                    working=slots, request_units=self._units[:_LIVE]
                ),
            )

        def committed_at_slots(self):
            slots = torch.tensor(_SLOTS[:_LIVE], device="cuda")
            return [t[:, slots].clone() for t in self.committed()]

    return Unified


@unittest.skipIf(not torch.cuda.is_available(), "CUDA is required")
class TestUnifiedVerifyScratchUnits(CustomTestCase):
    def _reference(self, make):
        """The live requests' committed states on the static pools."""
        h = make(self)
        with torch.no_grad():
            h.verify()
            h.commit()
        slots = torch.tensor(_SLOTS[:_LIVE], device="cuda")
        return [t[:, slots].clone() for t in h.committed()]

    def _assert_units(self, h, reference):
        for scratch in h.scratch():
            for unit in range(h.first_unit, scratch.shape[1]):
                # The padded entry writes the padding unit, which no request holds.
                if unit not in h.held and unit != h.padding_unit:
                    self.assertTrue(
                        torch.isnan(scratch[:, unit]).all(),
                        f"verify wrote unit {unit}, which no live request holds",
                    )
        with torch.no_grad():
            h.commit()
        for actual, expected in zip(h.committed_at_slots(), reference):
            torch.testing.assert_close(actual, expected, atol=0, rtol=0)

    def test_eager_commit_reads_the_units_verify_wrote(self):
        for name, make in _HARNESSES.items():
            with self.subTest(writer=name):
                reference = self._reference(make)
                h = _unified(make)(self)
                h.fill_nan()
                with torch.no_grad():
                    h.verify()
                self._assert_units(h, reference)

    def test_graph_replay_writes_the_units_held_at_replay(self):
        for name, make in _HARNESSES.items():
            with self.subTest(writer=name):
                reference = self._reference(make)
                h = _unified(make)(self)
                initial = h.states()
                h.set_units(h.capture_units)
                graph = torch.cuda.CUDAGraph()
                with torch.no_grad():
                    stream = torch.cuda.Stream()
                    stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(stream):
                        h.verify()  # warmup
                    torch.cuda.current_stream().wait_stream(stream)
                    with torch.cuda.graph(graph):
                        h.verify()
                torch.cuda.synchronize()
                h.restore(initial)
                h.fill_nan()
                h.set_units(h._units.tolist())
                graph.replay()
                torch.cuda.synchronize()
                self._assert_units(h, reference)


if __name__ == "__main__":
    unittest.main()
