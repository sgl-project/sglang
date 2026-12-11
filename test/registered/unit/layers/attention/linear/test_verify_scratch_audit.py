"""The warmup audit of verify writers on request-unit verify scratch catches a
positional, a permuting, a missing and an out-of-bounds writer, and passes one
that writes each request at its unit."""

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.linear import verify_scratch_audit as audit
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "mem_cache" / "kv"))
from test_declared_parts import _build  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_BS = 3


def _pool():
    storage, _, _ = _build(state=True, gamma=3)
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
            # Slots whose bytes sit past the audited units and their guards.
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
            [backend], pool, _BS, _writer(pool, backend, place), pool._arena.sink_bytes
        )
        return pool, backend

    def test_a_writer_at_each_requests_unit_passes(self):
        pool, backend = self._audit(_at_units)
        # The static rows and the audited entries are restored.
        self.assertTrue((backend.request_units_list[_BS - 1] == -1).all())
        self.assertTrue((backend.verify_scratch_rows_list[_BS - 1] == 0).all())
        for part in audit._scratch_parts(pool):
            self.assertEqual(int(part.abs().sum()), 0)

    def test_a_writer_that_rolls_its_committed_state_passes(self):
        """Verify rolls the committed conv window in place; each run starts
        from the same committed state."""
        pool, backend = _pool(), _backend()
        parts = audit._scratch_parts(pool)
        conv = pool.mamba_cache.conv[0]
        slots = backend.forward_metadata.mamba_cache_indices.long()

        def run_once():
            rows = backend.verify_scratch_rows_list[_BS - 1]
            conv[:, slots] += 1
            for i, unit in enumerate(rows.tolist()):
                for part in parts:
                    part[:, unit] = conv[:, slots[i]].flatten()[0] + i

        before = conv[:, slots].clone()
        audit.audit_request_scratch(
            [backend], pool, _BS, run_once, pool._arena.sink_bytes
        )
        # Only the priming run's roll stays, as a warmup step's would.
        self.assertTrue(torch.equal(conv[:, slots], before + 1))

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

    def test_only_under_the_poison_pool(self):
        attn = SimpleNamespace()
        with patch.object(audit, "linear_attn_backends") as walk:
            audit.audit_verify_scratch_writers(attn, _BS, lambda: None)
        walk.assert_not_called()


if __name__ == "__main__":
    unittest.main()
