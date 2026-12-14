# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Ergo persistent experts (layers/moe/ergo_persistent_experts.py, ops/communication/ergo_persistent_experts.py):
the arch selection (sm_107 VR / sm_103 GB300, anything else the regular MoE path), the knob resolution into the
kernel's l2_ahead word, the JIT build per arch, and the unit-image weight layout each arch's kernel reads. Runs on CPU
with the device capability mocked."""

import contextlib
import unittest
from unittest import mock

import torch

import sglang.kernels.ops.communication.ergo_persistent_experts as pe_ops
import sglang.srt.layers.moe.ergo_persistent_experts as pe
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_SHAPES = dict(
    hidden_size=8192, intermediate_size=4096, num_experts=256, top_k=8, ep_size=8
)


@contextlib.contextmanager
def _device(capability):
    """torch.cuda as seen on a GPU of `capability` (None: no CUDA)."""
    with (
        mock.patch.object(
            torch.cuda, "is_available", return_value=capability is not None
        ),
        mock.patch.object(torch.cuda, "get_device_capability", return_value=capability),
    ):
        pe._L2_AHEAD = None
        try:
            yield
        finally:
            pe._L2_AHEAD = None


class TestKnobDefaults(CustomTestCase):
    def test_defaults(self):
        self.assertFalse(envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS.get())
        self.assertFalse(envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_FAST.get())
        self.assertEqual(envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_WINDOWS.get(), 2)
        self.assertEqual(envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_FAST_GROUP.get(), 4)
        self.assertEqual(envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_L2_AHEAD.get(), 4)
        self.assertEqual(
            envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_L2_AHEAD_SM107.get(), 0
        )
        self.assertEqual(envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_PDL.get(), 0)
        self.assertFalse(envs.SGLANG_OPT_ERGO_PE_PUSH_BOUNDARY.get())
        self.assertFalse(envs.SGLANG_OPT_ERGO_PE_RAW_TAIL.get())
        self.assertFalse(envs.SGLANG_OPT_ERGO_ROUTER_SIDE_STREAM.get())


class TestArchSelection(CustomTestCase):
    def _supported(self, capability, fast=True):
        with (
            envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS.override(True),
            envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_FAST.override(fast),
            _device(capability),
        ):
            return pe.ergo_persistent_experts_supported(**_SHAPES)

    def test_vr_and_gb300(self):
        self.assertTrue(self._supported((10, 7)))
        self.assertTrue(self._supported((10, 3)))

    def test_other_arches_fall_back(self):
        for capability in ((10, 0), (9, 0), (12, 0), None):
            with self.assertLogs(pe.logger, level="WARNING") as logs:
                self.assertFalse(self._supported(capability))
            self.assertIn("needs sm_107 or sm_103", logs.output[0])

    def test_needs_fast(self):
        with self.assertLogs(pe.logger, level="WARNING"):
            self.assertFalse(self._supported((10, 3), fast=False))

    def test_off(self):
        with _device((10, 3)):
            self.assertFalse(pe.ergo_persistent_experts_supported(**_SHAPES))

    def test_shapes(self):
        with (
            envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS.override(True),
            envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_FAST.override(True),
            _device((10, 3)),
        ):
            with self.assertLogs(pe.logger, level="WARNING"):
                self.assertFalse(
                    pe.ergo_persistent_experts_supported(**{**_SHAPES, "ep_size": 4})
                )


class TestFastFlags(CustomTestCase):
    """The kernel's l2_ahead word: lookahead in bits 0-7, log2 of FAST_GROUP in bits 20-21."""

    def _flags(self, capability, *, ahead=None, ahead_sm107=None, group=None):
        with contextlib.ExitStack() as st:
            if ahead is not None:
                st.enter_context(
                    envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_L2_AHEAD.override(ahead)
                )
            if ahead_sm107 is not None:
                st.enter_context(
                    envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_L2_AHEAD_SM107.override(
                        ahead_sm107
                    )
                )
            if group is not None:
                st.enter_context(
                    envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_FAST_GROUP.override(group)
                )
            st.enter_context(_device(capability))
            return pe._fast_flags()

    def test_g1_gb300(self):
        # G1: FAST_GROUP 4, L2_AHEAD 2 on sm_103
        self.assertEqual(self._flags((10, 3), ahead=2, group=4), 2 | (2 << 20))

    def test_gb300_default_and_range(self):
        self.assertEqual(self._flags((10, 3)), 4 | (2 << 20))
        self.assertEqual(self._flags((10, 3), ahead=0, group=1), 0)
        self.assertEqual(self._flags((10, 3), ahead=252, group=2), 252 | (1 << 20))
        with self.assertLogs(pe.logger, level="WARNING"):
            self.assertEqual(self._flags((10, 3), ahead=253), 4 | (2 << 20))
        with self.assertLogs(pe.logger, level="WARNING"):
            self.assertEqual(self._flags((10, 3), ahead=-1), 4 | (2 << 20))

    def test_gb300_ignores_the_sm107_knob(self):
        self.assertEqual(self._flags((10, 3), ahead=2, ahead_sm107=16), 2 | (2 << 20))

    def test_vr_unchanged(self):
        # sm_107 reads only ..._L2_AHEAD_SM107 (0..248, else 0), as before
        self.assertEqual(self._flags((10, 7), ahead=2), 0 | (2 << 20))
        self.assertEqual(self._flags((10, 7), ahead_sm107=16, group=2), 16 | (1 << 20))
        self.assertEqual(self._flags((10, 7), ahead_sm107=249), 0 | (2 << 20))


class TestJitBuilds(CustomTestCase):
    """One JIT module per (build, arch): sm_103 adds ERGO_PE_SM103 under its own names; sm_107 as before."""

    def _calls(self, capability):
        calls = []
        fake = lambda *a, **k: calls.append((a, k)) or object()
        with mock.patch.object(pe_ops, "load_jit", fake), _device(capability):
            for pdl in (0, 1):
                pe_ops._jit_module_fast.__wrapped__(pdl)
                pe_ops._jit_module_local.__wrapped__(pdl)
                pe_ops._jit_module_local.__wrapped__(pdl, raw=True)
        return [
            (a[0], k.get("extra_cuda_cflags") or [], k["cuda_wrappers"])
            for a, k in calls
        ]

    def test_vr_unchanged(self):
        self.assertEqual(
            [(n, f) for n, f, _ in self._calls((10, 7))],
            [
                ("ergo_persistent_experts_fast", []),
                (
                    "ergo_persistent_experts_fast_local",
                    ["-DERGO_PE_LOCAL=1", "-DERGO_PE_PDL=0"],
                ),
                (
                    "ergo_persistent_experts_fast_raw",
                    ["-DERGO_PE_LOCAL=1", "-DERGO_PE_PDL=0", "-DERGO_PE_RAW_TAIL=1"],
                ),
                ("ergo_persistent_experts_fast_pdl", ["-DERGO_PE_PDL=1"]),
                (
                    "ergo_persistent_experts_fast_local_pdl",
                    ["-DERGO_PE_LOCAL=1", "-DERGO_PE_PDL=1"],
                ),
                (
                    "ergo_persistent_experts_fast_raw_pdl",
                    ["-DERGO_PE_LOCAL=1", "-DERGO_PE_PDL=1", "-DERGO_PE_RAW_TAIL=1"],
                ),
            ],
        )

    def test_gb300(self):
        vr, gb = self._calls((10, 7)), self._calls((10, 3))
        for (n7, f7, w7), (n3, f3, w3) in zip(vr, gb):
            self.assertEqual(n3, n7 + "_sm103")
            self.assertEqual(f3, f7 + ["-DERGO_PE_SM103=1"])
            self.assertEqual(w3, w7)
        # G1's decode build: PE_PUSH_BOUNDARY + PE_RAW_TAIL + PDL 1
        self.assertIn(
            (
                "ergo_persistent_experts_fast_raw_pdl_sm103",
                [
                    "-DERGO_PE_LOCAL=1",
                    "-DERGO_PE_PDL=1",
                    "-DERGO_PE_RAW_TAIL=1",
                    "-DERGO_PE_SM103=1",
                ],
            ),
            [(n, f) for n, f, _ in gb],
        )


def _ref_sw64_boxes(w):
    """The sm_107 unit image's weight half: per unit two SW64 K-major boxes, 16-byte piece j of row r at
    j ^ ((r >> 1) & 3)."""
    rows, row_bytes = w.shape
    tiles, units = rows // 128, row_bytes // 128
    out = torch.empty(tiles, units, 16384, dtype=torch.uint8)
    for t in range(tiles):
        for u in range(units):
            for half in range(2):
                for r in range(128):
                    src = w[t * 128 + r, u * 128 + half * 64 : u * 128 + half * 64 + 64]
                    for j in range(4):
                        dst = half * 8192 + r * 64 + (j ^ ((r >> 1) & 3)) * 16
                        out[t, u, dst : dst + 16] = src[16 * j : 16 * j + 16]
    return out


class TestWeightImage(CustomTestCase):
    def setUp(self):
        g = torch.Generator().manual_seed(0)
        # two 128-row tiles of an FC2-like weight: 256 rows x 512 B (4 units of K 256)
        self.w = torch.randint(0, 256, (256, 512), dtype=torch.uint8, generator=g)

    def test_vr_sw64_boxes_unchanged(self):
        with _device((10, 7)):
            self.assertTrue(
                torch.equal(pe._weight_boxes(self.w), _ref_sw64_boxes(self.w))
            )

    def test_gb300_row_major_halves_match_the_tensor_map(self):
        """sm_103: the kernel's 16U4_ALIGN16B map over the weight half, dims {128 E2M1, 256 rows, units}, row stride
        64 B: row r' of a unit is K-half r' // 128 of weight row r' % 128 (64 packed bytes)."""
        with _device((10, 3)):
            img = pe._weight_boxes(self.w)
        tiles, units = self.w.shape[0] // 128, self.w.shape[1] // 128
        self.assertEqual(tuple(img.shape), (tiles, units, 16384))
        for t in range(tiles):
            for u in range(units):
                rows = img[t, u].view(256, 64)
                for rp in range(256):
                    half, r = rp // 128, rp % 128
                    col = u * 128 + half * 64
                    self.assertTrue(
                        torch.equal(rows[rp], self.w[t * 128 + r, col : col + 64])
                    )

    def test_scale_chunks_arch_independent(self):
        g = torch.Generator().manual_seed(1)
        s = torch.randint(0, 256, (256, 16), dtype=torch.uint8, generator=g)
        with _device((10, 7)):
            a = pe._scale_chunks(s)
        with _device((10, 3)):
            b = pe._scale_chunks(s)
        self.assertTrue(torch.equal(a, b))
        # row r of a tile at byte (r % 32) * 16 + (r / 32) * 4 + k of its unit's chunk (unit = 8 groups of 32)
        for t in range(2):
            for unit in range(2):
                for c in range(2):
                    for r in range(128):
                        for k in range(4):
                            got = a[
                                t, unit, c * 512 + (r % 32) * 16 + (r // 32) * 4 + k
                            ]
                            want = s[t * 128 + r, unit * 8 + c * 4 + k]
                            self.assertEqual(int(got), int(want))


if __name__ == "__main__":
    unittest.main()
