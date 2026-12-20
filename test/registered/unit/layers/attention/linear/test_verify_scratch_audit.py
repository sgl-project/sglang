"""The warmup audit of verify writers on request-unit verify scratch catches a
positional, a permuting, a missing and an out-of-bounds writer, and passes one
that writes each request at its unit. It touches only the arena's backed bytes,
and skips backends whose in-graph metadata prep would discard its maps."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
from sglang.srt.environ import envs
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    MambaAttnBackendBase,
)
from sglang.srt.layers.attention.linear import verify_scratch_audit as audit
from sglang.srt.layers.attention.linear.inkling_sconv_backend import (
    InklingShortConvAttnBackend,
)
from sglang.srt.mem_cache.kv.decl import StateGeometry
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import setup_allocator_context

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "mem_cache" / "kv"))
from test_declared_parts import _build  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_BS = 3


def _pool(geometry=None, full_tokens=512):
    storage, _, _ = _build(
        state=True, gamma=3, geometry=geometry, full_tokens=full_tokens
    )
    alloc = storage.allocator
    alloc.state.bind_routes(alloc.get_kvcache().layer_router)
    return alloc.state.pool


def _backend():
    return SimpleNamespace(
        request_units_list=[
            torch.full((i + 1,), -1, dtype=torch.int32) for i in range(_BS)
        ],
        verify_scratch_rows_list=[
            torch.zeros(i + 1, dtype=torch.int32) for i in range(_BS)
        ],
        forward_metadata=SimpleNamespace(
            mamba_cache_indices=torch.tensor([17, 18, 19], dtype=torch.int32)
        ),
    )


def _writer(pool, backend, place):
    """A step that writes request ``i``'s scratch, a value of ``i``, at the
    units ``place`` picks from the forward's verify scratch rows."""
    parts = audit._scratch_parts(pool)

    def run_once():
        rows = backend.verify_scratch_rows_list[_BS - 1]
        for i, unit in place(rows):
            for part in parts:
                part[:, unit] = float(i + 1)

    return run_once


def _at_units(rows):
    return [(i, int(u)) for i, u in enumerate(rows)]


class TestVerifyScratchAudit(CustomTestCase):
    def _audit(self, place):
        pool, backend = _pool(), _backend()
        audit.audit_request_scratch(
            [backend],
            pool,
            _BS,
            _writer(pool, backend, place),
            pool._arena.sink_bytes,
            pool._arena.accessible_bytes,
        )
        return pool, backend

    def test_a_writer_at_each_requests_unit_passes(self):
        pool, backend = self._audit(_at_units)
        # The static rows are restored and the audited units poisoned again.
        self.assertTrue((backend.request_units_list[_BS - 1] == -1).all())
        self.assertTrue((backend.verify_scratch_rows_list[_BS - 1] == 0).all())
        for part in audit._scratch_parts(pool):
            self.assertFalse(audit._written(part[:, 5:17]).any())

    def test_a_writer_that_rolls_its_committed_state_passes(self):
        """Verify rolls the committed conv window at its slots in place; the
        audit gives the requests their own zeroed slots for each run."""
        pool, backend = _pool(), _backend()
        parts = audit._scratch_parts(pool)
        conv = pool.mamba_cache.conv[0]
        state_slots = backend.forward_metadata.mamba_cache_indices

        def run_once():
            rows = backend.verify_scratch_rows_list[_BS - 1]
            slots = state_slots.long()
            self.assertEqual(len(set(slots.tolist())), _BS)
            conv[:, slots] += 1
            for i, unit in enumerate(rows.tolist()):
                for part in parts:
                    part[:, unit] = conv[:, slots[i]].flatten()[0] + i

        audit.audit_request_scratch(
            [backend],
            pool,
            _BS,
            run_once,
            pool._arena.sink_bytes,
            pool._arena.accessible_bytes,
        )
        self.assertEqual(state_slots.tolist(), [17, 18, 19])

    def test_faulty_writers_fail(self):
        cases = {
            "positional": (
                lambda rows: [(i, i + 1) for i in range(len(rows))],
                "not written",
            ),
            "permuting": (
                lambda rows: list(enumerate(sorted(int(u) for u in rows))),
                "differs between the two unit maps",
            ),
            "missing": (
                lambda rows: _at_units(rows)[:-1],
                "not written for requests \\[2\\]",
            ),
            "out of bounds": (
                lambda rows: _at_units(rows) + [(0, int(rows.max()) + 1)],
                "wrote guard units",
            ),
        }
        for name, (place, message) in cases.items():
            with self.subTest(name):
                with self.assertRaisesRegex(RuntimeError, message):
                    self._audit(place)

    def test_zero_element_scratch_parts_are_not_audited(self):
        """Lightning's state has no conv (kernel 1): its conv windows hold no
        element, so no writer writes them, and the audit checks only the
        per-step SSM states."""
        setup_allocator_context()
        shape = Mamba2StateShape.create(
            tp_world_size=1,
            intermediate_size=0,
            n_groups=0,
            num_heads=2,
            head_dim=8,
            state_size=8,
            conv_kernel=1,
        )
        geometry = StateGeometry.of(Mamba2CacheParams(shape=shape, layers=[1, 2]))
        # Enough arena to place the audited units past the state slots.
        pool = _pool(geometry, full_tokens=8192)
        cache = pool.mamba_cache
        self.assertTrue(all(w.numel() == 0 for w in cache.intermediate_conv_window))
        parts = audit._scratch_parts(pool)
        self.assertEqual(len(parts), 1)
        self.assertIs(parts[0], cache.intermediate_ssm)

        backend = _backend()
        audit.audit_request_scratch(
            [backend],
            pool,
            _BS,
            _writer(pool, backend, _at_units),
            pool._arena.sink_bytes,
            pool._arena.accessible_bytes,
        )
        missing = _backend()
        with self.assertRaisesRegex(RuntimeError, "not written for requests \\[2\\]"):
            audit.audit_request_scratch(
                [missing],
                pool,
                _BS,
                _writer(pool, missing, lambda rows: _at_units(rows)[:-1]),
                pool._arena.sink_bytes,
                pool._arena.accessible_bytes,
            )

    def test_only_backed_bytes_are_touched(self):
        """An arena backed after graph capture has only part of its reserved
        bytes backed at warmup: the audit's units and slots stay inside them,
        and it does not run when only the sink is backed."""
        pool = _pool(full_tokens=16384)
        arena = pool._arena
        raw = arena.raw
        backed = raw.numel() // 2
        raw[backed:].fill_(0x55)
        unbacked = raw[backed:].clone()
        backend = _backend()
        ran = []
        writer = _writer(pool, backend, _at_units)

        def run_once():
            ran.append(True)
            writer()

        audit.audit_request_scratch(
            [backend], pool, _BS, run_once, arena.sink_bytes, backed
        )
        self.assertEqual(len(ran), 2)
        self.assertTrue(torch.equal(raw[backed:], unbacked))

        audit.audit_request_scratch(
            [backend],
            pool,
            _BS,
            lambda: self.fail("audited past the backed sink"),
            arena.sink_bytes,
            arena.sink_bytes,
        )
        self.assertTrue(torch.equal(raw[backed:], unbacked))

    def test_backends_whose_prep_refills_the_maps_are_skipped(self):
        """Inkling's in-graph metadata prep refills its own request units,
        scratch rows and state slots from the batch: an audit map set before it
        would be discarded and a correct writer fail, so the audit skips it."""
        self.assertTrue(MambaAttnBackendBase.audits_verify_scratch_maps)
        self.assertFalse(InklingShortConvAttnBackend.audits_verify_scratch_maps)

        pool = SimpleNamespace(
            verify_scratch_by_request_unit=True,
            enable_linear_replayssm_spec=False,
            _arena=SimpleNamespace(sink_bytes=0, accessible_bytes=1 << 20),
        )

        def backend(cls):
            b = object.__new__(cls)
            b.__dict__.update(vars(_backend()), state_pool=pool, accept_count=None)
            return b

        for cls, audited in (
            (MambaAttnBackendBase, True),
            (InklingShortConvAttnBackend, False),
        ):
            with self.subTest(cls.__name__):
                b = backend(cls)
                with (
                    envs.SGLANG_DEBUG_POISON_POOL.override(True),
                    patch.object(audit, "linear_attn_backends", return_value=[b]),
                    patch.object(audit, "audit_request_scratch") as run,
                ):
                    audit.audit_verify_scratch_writers(object(), _BS, lambda: None)
                self.assertEqual(run.called, audited)

    def test_only_under_the_poison_pool(self):
        attn = SimpleNamespace()
        with patch.object(audit, "linear_attn_backends") as walk:
            audit.audit_verify_scratch_writers(attn, _BS, lambda: None)
        walk.assert_not_called()


if __name__ == "__main__":
    unittest.main()
