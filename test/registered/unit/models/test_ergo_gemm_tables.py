# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Ergo dense BF16 GEMM fusion tables (models/ergo.py): which tactic each
(m, n, k) gets per GPU arch and knob set. CPU only: the arch is patched, nothing
is compiled or launched."""

import contextlib
import sys
import types
import unittest
from unittest import mock

import torch
from torch import nn

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# Per-rank shapes (n, k) of Ergo-1 (hidden 8192).
_WQKV_TP8, _WQKV_TP4 = (1280, 8192), (2560, 8192)
_SHARED_UP_TP8, _SHARED_UP_TP4 = (1024, 8192), (2048, 8192)
_DENSE_UP_TP8, _DENSE_UP_TP4 = (4096, 8192), (8192, 8192)


class _Arch:
    def __init__(self, major: int, minor: int) -> None:
        self.cap = (major, minor)

    def is_sm(self, major: int, minor=None) -> bool:
        return self.cap[0] == major and (minor is None or self.cap[1] == minor)


@contextlib.contextmanager
def _ergo(arch, vr_table=False, **consts):
    from sglang.srt.models import ergo

    with contextlib.ExitStack() as stack:
        stack.enter_context(
            mock.patch.object(ergo, "current_arch", lambda: _Arch(*arch))
        )
        stack.enter_context(envs.SGLANG_OPT_ERGO_VR_GEMM_TABLE.override(vr_table))
        for name, value in consts.items():
            stack.enter_context(mock.patch.object(ergo, name, value))
        yield ergo


def _qkv(arch, vr_table=False, tp4=False):
    return _ergo(
        arch,
        vr_table,
        _QKV_GEMM_EPILOGUE=True,
        _FUSE_QK_NORM_ROPE_KV=True,
        _QKV_GEMM_EPILOGUE_TP4=tp4,
    )


class TestErgoQkvEpilogueTable(CustomTestCase):
    def test_gb300_tp8(self):
        # G1, G3-G5: no SGLANG_OPT_ERGO_VR_GEMM_TABLE on GB300.
        for vr_table in (False, True):
            with _qkv((10, 3), vr_table) as ergo:
                pick = lambda m: ergo._qkv_epilogue_tactic(m, *_WQKV_TP8)
                for m in range(1, 9):
                    self.assertEqual(pick(m), (16, 8, 256, 16, 2))
                for m in range(9, 17):
                    self.assertEqual(pick(m), (16, 16, 256, 13, 2))
                self.assertIsNone(pick(17))
                self.assertIsNone(pick(64))
                self.assertIsNone(ergo._qkv_epilogue_tactic(8, *_WQKV_TP4))

    def test_gb300_tp4(self):
        # G2, G6, G7: SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE_TP4.
        with _qkv((10, 3), tp4=True) as ergo:
            pick = lambda m: ergo._qkv_epilogue_tactic(m, *_WQKV_TP4)
            for m in range(1, 9):
                self.assertEqual(pick(m), (32, 8, 256, 10, 2))
            self.assertIsNone(pick(9))
            self.assertIsNone(pick(14))
            self.assertEqual(
                ergo._qkv_epilogue_tactic(8, *_WQKV_TP8), (16, 8, 256, 16, 2)
            )

    def test_vr_unchanged(self):
        with _qkv((10, 7), vr_table=True, tp4=True) as ergo:
            self.assertEqual(
                ergo._qkv_epilogue_table(),
                {
                    **ergo._QKV_EPILOGUE_TACTICS_SM107,
                    **ergo._QKV_EPILOGUE_TACTICS_SM107_TP4,
                },
            )
            pick = lambda m: ergo._qkv_epilogue_tactic(m, *_WQKV_TP8)
            self.assertIsNone(pick(7))
            self.assertEqual(pick(8), (16, 8, 256, 16, 2))
            self.assertEqual(pick(16), (16, 8, 256, 16, 2))
            self.assertEqual(
                ergo._qkv_epilogue_tactic(8, *_WQKV_TP4), (16, 8, 256, 16, 2)
            )
        with _qkv((10, 7), vr_table=True) as ergo:
            self.assertEqual(
                ergo._qkv_epilogue_table(), ergo._QKV_EPILOGUE_TACTICS_SM107
            )
        with _qkv((10, 7), vr_table=False, tp4=True) as ergo:
            self.assertEqual(ergo._qkv_epilogue_table(), {})

    def test_off_elsewhere(self):
        for arch in ((10, 0), (9, 0), (12, 0)):
            with _qkv(arch, vr_table=True, tp4=True) as ergo:
                self.assertEqual(ergo._qkv_epilogue_table(), {})
        with _ergo(
            (10, 3), _QKV_GEMM_EPILOGUE=False, _FUSE_QK_NORM_ROPE_KV=True
        ) as ergo:
            self.assertEqual(ergo._qkv_epilogue_table(), {})
        with _ergo(
            (10, 3), _QKV_GEMM_EPILOGUE=True, _FUSE_QK_NORM_ROPE_KV=False
        ) as ergo:
            self.assertEqual(ergo._qkv_epilogue_table(), {})


def _relu2(arch, vr_table=False, tp4=False, early=True, wide=False):
    return _ergo(
        arch,
        vr_table,
        _UP_RELU2_EPILOGUE=True,
        _UP_RELU2_EARLY_TRIGGER=early,
        _UP_RELU2_TP4_TACTIC=tp4,
        _GB_WIDE_ROWS=wide,
    )


def _picks(ergo, shape, ms):
    return {m: ergo._up_relu2_tactic(m, *shape) for m in ms}


class TestErgoUpRelu2Table(CustomTestCase):
    def test_gb300_tp8(self):
        # G1 (and G3-G5 below 33 rows): shared-expert and dense-block up.
        for vr_table in (False, True):
            with _relu2((10, 3), vr_table) as ergo:
                pick = lambda m: ergo._up_relu2_tactic(m, *_SHARED_UP_TP8)
                for m in range(1, 17):
                    self.assertEqual(pick(m), (16, 8, 256, 16, 2))
                for m in range(17, 33):
                    self.assertEqual(pick(m), (16, 16, 256, 13, 2))
                self.assertIsNone(pick(33))
                dense = lambda m: ergo._up_relu2_tactic(m, *_DENSE_UP_TP8)
                for m in range(1, 9):
                    self.assertEqual(dense(m), (32, 8, 256, 11, 2))
                self.assertIsNone(dense(9))
                self.assertIsNone(ergo._up_relu2_tactic(8, *_SHARED_UP_TP4))

    def test_gb300_tp4(self):
        # G2 (G6 / G7 with GB_WIDE_ROWS below): SGLANG_OPT_ERGO_UP_RELU2_TP4_TACTIC.
        with _relu2((10, 3), tp4=True) as ergo:
            pick = lambda m: ergo._up_relu2_tactic(m, *_SHARED_UP_TP4)
            for m in range(1, 17):
                self.assertEqual(pick(m), (16, 8, 256, 11, 2))
            self.assertIsNone(pick(17))
            self.assertIsNone(ergo._up_relu2_tactic(8, *_DENSE_UP_TP4))
        with _relu2((10, 3), tp4=False) as ergo:
            self.assertIsNone(ergo._up_relu2_tactic(8, *_SHARED_UP_TP4))

    def test_vr_unchanged(self):
        with _relu2((10, 7), vr_table=True, tp4=True) as ergo:
            self.assertIs(ergo._up_relu2_table(), ergo._UP_RELU2_TACTICS_SM107)
            got = _picks(ergo, _SHARED_UP_TP8, range(1, 18))
            want = {m: None for m in range(1, 18)}
            want.update(
                {
                    4: (64, 8, 4, 12),
                    5: (64, 8, 8, 10),
                    8: (64, 8, 4, 12),
                    10: (64, 16, 4, 10),
                    12: (64, 8, 4, 10),
                    15: (64, 16, 4, 10),
                    16: (64, 8, 4, 10),
                }
            )
            self.assertEqual(got, want)
            self.assertIsNone(ergo._up_relu2_tactic(8, *_SHARED_UP_TP4))
            self.assertIsNone(ergo._up_relu2_tactic(8, *_DENSE_UP_TP8))
        with _relu2((10, 7), vr_table=False) as ergo:
            self.assertEqual(ergo._up_relu2_table(), {})

    def test_off(self):
        with _ergo((10, 3), _UP_RELU2_EPILOGUE=False) as ergo:
            self.assertEqual(ergo._up_relu2_table(), {})
        for arch in ((10, 0), (9, 0)):
            with _relu2(arch, vr_table=True, tp4=True) as ergo:
                self.assertEqual(ergo._up_relu2_table(), {})


def _fake_model(ergo, shared_up, dense_up):
    moe = ergo.ErgoMoEFeedForward.__new__(ergo.ErgoMoEFeedForward)
    nn.Module.__init__(moe)
    moe.shared_up_proj = types.SimpleNamespace(weight=torch.empty(shared_up))
    dense = ergo.ErgoDenseFeedForward.__new__(ergo.ErgoDenseFeedForward)
    nn.Module.__init__(dense)
    dense.up = types.SimpleNamespace(weight=torch.empty(dense_up))
    dense._gated = False
    return nn.ModuleList([moe, dense])


@contextlib.contextmanager
def _record_precompiles():
    """Stand-ins for the GEMM kernel modules (they need CUDA and CuTe DSL):
    record which relu2 tactics `_precompile_up_relu2` compiles."""
    calls = []
    warp = types.ModuleType("warp_splitk")
    warp.WarpSplitKTactic = lambda *t: ("warp", t)
    warp._compile_relu2 = lambda dev, n, k, tactic, early_trigger=False: calls.append(
        ((n, k), tactic[1], early_trigger)
    )
    cluster = types.ModuleType("splitk_epilogue")
    cluster.SplitKTactic = lambda *t: ("cluster", t)
    cluster.run_splitk_dense_relu2 = lambda x, w, out, pdl, tactic, **kw: calls.append(
        ((w.shape[1], w.shape[0]), tactic[1], x.shape[0])
    )
    pkg = "sglang.kernels.ops.gemm."
    with (
        mock.patch.dict(
            sys.modules,
            {
                pkg + "dense_bf16_gemm_warp_splitk": warp,
                pkg + "dense_bf16_gemm_sm100_splitk_epilogue": cluster,
            },
        ),
        mock.patch.object(torch.cuda, "current_device", lambda: "cpu"),
        mock.patch.object(torch.cuda, "synchronize", lambda *a: None),
    ):
        yield calls


class TestErgoUpRelu2Precompile(CustomTestCase):
    def test_gb300_tp8_early_trigger(self):
        # G1: both shared rows plain + early trigger, the dense-block row plain.
        with _relu2((10, 3)) as ergo, _record_precompiles() as calls:
            model = _fake_model(ergo, _SHARED_UP_TP8, _DENSE_UP_TP8)
            self.assertEqual(ergo._precompile_up_relu2(model), 5)
        self.assertEqual(
            sorted(calls),
            sorted(
                [
                    (_SHARED_UP_TP8, (16, 8, 256, 16, 2), False),
                    (_SHARED_UP_TP8, (16, 16, 256, 13, 2), False),
                    (_SHARED_UP_TP8, (16, 8, 256, 16, 2), True),
                    (_SHARED_UP_TP8, (16, 16, 256, 13, 2), True),
                    (_DENSE_UP_TP8, (32, 8, 256, 11, 2), False),
                ]
            ),
        )

    def test_gb300_tp4(self):
        # G2: the TP4 shared row plain + early trigger; no TP4 dense-block row.
        with _relu2((10, 3), tp4=True) as ergo, _record_precompiles() as calls:
            model = _fake_model(ergo, _SHARED_UP_TP4, _DENSE_UP_TP4)
            self.assertEqual(ergo._precompile_up_relu2(model), 2)
        self.assertEqual(
            sorted(calls),
            [
                (_SHARED_UP_TP4, (16, 8, 256, 11, 2), False),
                (_SHARED_UP_TP4, (16, 8, 256, 11, 2), True),
            ],
        )

    def test_vr_unchanged(self):
        # VR P1: the 7 cluster rows once each, at their first m; no early trigger.
        with _relu2((10, 7), vr_table=True) as ergo, _record_precompiles() as calls:
            model = _fake_model(ergo, _SHARED_UP_TP8, _DENSE_UP_TP8)
            self.assertEqual(ergo._precompile_up_relu2(model), 7)
            rows = ergo._UP_RELU2_TACTICS_SM107[_SHARED_UP_TP8]
        self.assertEqual(
            calls, [(_SHARED_UP_TP8, tactic, first) for first, _, tactic in rows]
        )


class TestErgoGbWideRows(CustomTestCase):
    def _register(self, arch, wide):
        registered = []
        with (
            _ergo(arch, _GB_WIDE_ROWS=wide) as ergo,
            mock.patch.object(
                ergo, "register_bf16_wide_splitk_tactics", registered.append
            ),
        ):
            return ergo._register_gb_wide_rows(), registered

    def test_gb300_dense_rows(self):
        # G3-G7: wqkv, o_proj / shared down at 17-64 rows, TP8 and TP4 shards.
        table, registered = self._register((10, 3), True)
        self.assertEqual(registered, [table])
        self.assertEqual(len(table), 4 * 48)
        want = {
            (1280, 8192): ((64, 32, 4, 6), (64, 32, 2, 9)),
            (8192, 1024): ((64, 32, 1, 9), (64, 64, 1, 6)),
            (2560, 8192): ((64, 32, 2, 9), (64, 64, 2, 6)),
            (8192, 2048): ((64, 32, 1, 9), (64, 64, 1, 6)),
        }
        for (n, k), (le32, le64) in want.items():
            self.assertNotIn((16, n, k), table)
            for m in range(17, 33):
                self.assertEqual(table[(m, n, k)], le32)
            for m in range(33, 65):
                self.assertEqual(table[(m, n, k)], le64)
            self.assertNotIn((65, n, k), table)

    def test_off_and_vr(self):
        for arch, wide in (((10, 3), False), ((10, 7), True), ((10, 0), True)):
            table, registered = self._register(arch, wide)
            self.assertEqual((table, registered), ({}, []))

    def test_relu2_rows_tp8(self):
        # G3-G5 shared-expert up.
        with _relu2((10, 3), wide=True) as ergo:
            got = _picks(ergo, _SHARED_UP_TP8, (1, 16, 17, 32, 33, 64, 65, 128, 129))
            self.assertEqual(
                got,
                {
                    1: (16, 8, 256, 16, 2),
                    16: (16, 8, 256, 16, 2),
                    17: (16, 16, 256, 13, 2),
                    32: (16, 16, 256, 13, 2),
                    33: (64, 32, 4, 6),
                    64: (64, 32, 4, 6),
                    65: (64, 64, 2, 6),
                    128: (64, 64, 2, 6),
                    129: None,
                },
            )
            self.assertEqual(
                ergo._up_relu2_tactic(8, *_DENSE_UP_TP8), (32, 8, 256, 11, 2)
            )
            self.assertIsNone(ergo._up_relu2_tactic(9, *_DENSE_UP_TP8))

    def test_relu2_rows_tp4(self):
        # G6 / G7: SGLANG_OPT_ERGO_UP_RELU2_TP4_TACTIC + GB_WIDE_ROWS.
        with _relu2((10, 3), tp4=True, wide=True) as ergo:
            got = _picks(ergo, _SHARED_UP_TP4, (1, 16, 17, 32, 33, 64, 65, 128, 129))
            self.assertEqual(
                got,
                {
                    1: (16, 8, 256, 11, 2),
                    16: (16, 8, 256, 11, 2),
                    17: (16, 32, 256, 8, 2),
                    32: (16, 32, 256, 8, 2),
                    33: (64, 32, 2, 9),
                    64: (64, 32, 2, 9),
                    65: (64, 64, 2, 6),
                    128: (64, 64, 2, 6),
                    129: None,
                },
            )
            self.assertIsNone(ergo._up_relu2_tactic(7, *_DENSE_UP_TP4))

    def test_relu2_vr_ignores_knob(self):
        with _relu2((10, 7), vr_table=True, tp4=True, wide=True) as ergo:
            self.assertIs(ergo._up_relu2_table(), ergo._UP_RELU2_TACTICS_SM107)

    def test_precompile_counts(self):
        # G3-G5: 2 warp rows plain + early trigger, 2 cluster rows (no early
        # trigger) at their first m, the dense-block row.
        with _relu2((10, 3), wide=True) as ergo, _record_precompiles() as calls:
            model = _fake_model(ergo, _SHARED_UP_TP8, _DENSE_UP_TP8)
            self.assertEqual(ergo._precompile_up_relu2(model), 7)
        self.assertIn((_SHARED_UP_TP8, (64, 32, 4, 6), 33), calls)
        self.assertIn((_SHARED_UP_TP8, (64, 64, 2, 6), 65), calls)
        # G6 / G7: TP4 2 warp rows plain + early, 2 cluster rows.
        with (
            _relu2((10, 3), tp4=True, wide=True) as ergo,
            _record_precompiles() as calls,
        ):
            model = _fake_model(ergo, _SHARED_UP_TP4, _DENSE_UP_TP4)
            self.assertEqual(ergo._precompile_up_relu2(model), 6)
        self.assertIn((_SHARED_UP_TP4, (16, 32, 256, 8, 2), True), calls)
        self.assertIn((_SHARED_UP_TP4, (64, 32, 2, 9), 33), calls)


if __name__ == "__main__":
    unittest.main()
