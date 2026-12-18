# SPDX-License-Identifier: Apache-2.0
"""Unit and kernel regression tests for MurmurHash32 (`murmur_hash.py`)."""

from __future__ import annotations

import ast
import importlib.util
import operator
import unittest
from pathlib import Path

try:
    from sglang.test.ci.ci_register import (
        register_cpu_ci,
        register_cuda_ci,
        register_npu_ci,
    )
    from sglang.test.test_utils import CustomTestCase
except ModuleNotFoundError as exc:  # standalone CPU run without sglang; CI parses AST.
    if exc.name != "sglang" and not (exc.name or "").startswith("sglang."):
        raise

    def register_cpu_ci(*_a, **_kw):
        pass

    register_cuda_ci = register_npu_ci = register_cpu_ci
    CustomTestCase = unittest.TestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
# backend-specific: AscendNPU-IR lowers uint32->uint64 with sign-extension in rotl32,
# causing hash corruption that only reproduces on Ascend NPU Triton compilation (#51011).
register_npu_ci(est_time=30, suite="extra-b-test-1-npu-a3")

_M32, _M64 = 0xFFFFFFFF, 0xFFFFFFFFFFFFFFFF
_SEEDS = (0, 1, 20260929, 2092917972, 1 << 31, _M32, 1 << 32, (1 << 63) - 1)
_SEEDS += (42, 0x7FFFFFFF, _M64)
_POS = (0, 1, 88, 89, 70, 71, 72, 73, 123, 0x7FFFFFFF, 0x80000000)
_HIGH_BITS = (0, 1, 0x7FFFFFFF, 0x80000000, 0xCC9E2D51, 0xE6546B64, _M32)
_SAMPLE_COLS = (0, 1, 2, 15, 1023, 1024, 1030, 0x80000000, 0xCC9E2D51, _M32)


def _ref_rotl32(x: int, r: int) -> int:
    return (((x & _M32) << r) | ((x & _M32) >> (32 - r))) & _M32


def _ref_mix(h: int, k: int) -> int:
    k = (_ref_rotl32((k * 0xCC9E2D51) & _M32, 15) * 0x1B873593) & _M32
    return (_ref_rotl32((h & _M32) ^ k, 13) * 5 + 0xE6546B64) & _M32


def _ref_hash32(seed: int, pos: int, col: int) -> int:
    seed &= _M64
    h = _ref_mix(_ref_mix(_ref_mix(_ref_mix(0, seed), seed >> 32), pos), col) ^ 16
    h = ((h ^ (h >> 16)) * 0x85EBCA6B) & _M32
    h = ((h ^ (h >> 13)) * 0xC2B2AE35) & _M32
    return h ^ (h >> 16)


# Unsigned 32/64-bit integer; sign_ext=True models Ascend ArithToHFusion tensor extui.
class _UInt:
    __slots__ = ("v", "bits", "sign_ext")

    def __init__(self, v: int, bits: int = 32, sign_ext: bool = False):
        self.v = int(v) & (_M32 if bits == 32 else _M64)
        self.bits, self.sign_ext = bits, sign_ext

    def to(self, bits: int) -> _UInt:
        v = self.v
        if bits == 64 and self.bits == 32 and self.sign_ext and (v & 0x80000000):
            v |= 0xFFFFFFFF00000000
        return _UInt(v, bits, self.sign_ext)

    def _op(self, other, fn) -> _UInt:
        if isinstance(other, _UInt):
            bits = max(self.bits, other.bits)
            a, b = self.to(bits), other.to(bits)
            return _UInt(fn(a.v, b.v), bits, a.sign_ext or b.sign_ext)
        bits = 64 if (self.bits == 64 or other < 0 or other > _M32) else 32
        return _UInt(fn(self.to(bits).v, other), bits, self.sign_ext)


for _n in ("add", "mul", "and_", "or_", "xor", "lshift", "rshift"):
    _f = getattr(operator, _n)
    setattr(_UInt, f"__{_n.rstrip('_')}__", lambda s, o, f=_f: s._op(o, f))


def _load_murmur_helpers():
    rel = "python/sglang/kernels/ops/sampling/murmur_hash.py"
    p = Path(__file__).resolve().parents[5] / rel
    target = {"rotl32", "fmix32", "murmur3_mix"}
    body = ast.parse(p.read_text("utf-8")).body
    fns = [n for n in body if getattr(n, "name", "") in target]
    for fn in fns:
        fn.decorator_list = []
    ns = {"tl": type("_TL", (), {"uint32": 32, "uint64": 64, "constexpr": int})}
    exec(compile(ast.Module(body=fns, type_ignores=[]), str(p), "exec"), ns)
    return ns["rotl32"], ns["fmix32"], ns["murmur3_mix"]


def _detect_device() -> str | None:
    find = importlib.util.find_spec
    if not (find("torch") and find("triton")):
        return None
    import torch

    if find("torch_npu"):
        import torch_npu  # noqa: F401
    if hasattr(torch, "npu") and torch.npu.is_available():
        return "npu"
    return "cuda" if torch.cuda.is_available() else None


_DEVICE = _detect_device()


class TestMurmurHash32Rotl32(CustomTestCase):
    def setUp(self):
        super().setUp()
        self._rotl32, self._fmix32, self._mix = _load_murmur_helpers()

    def _eval(self, seed: int, pos: int, col: int, sign_ext: bool) -> int:
        h = self._mix(self._mix(_UInt(0), _UInt(seed)), _UInt(seed >> 32))
        h = self._mix(self._mix(h, _UInt(pos)), _UInt(col, 32, sign_ext))
        return self._fmix32(h ^ 16).v & _M32

    def test_rotl32_high_bit_values(self):
        for sign_ext in (False, True):
            for val in _HIGH_BITS:
                for shift in (1, 13, 15, 16, 31):
                    got = self._rotl32(_UInt(val, 32, sign_ext), shift).v & _M32
                    self.assertEqual(got, _ref_rotl32(val, shift))

    def test_issue_51011_minimal_repro(self):
        self.assertEqual(self._eval(0, 0, 1, False), 10027521)
        self.assertEqual(self._eval(0, 0, 1, True), 10027521)

    def test_pairs_edge_seeds_and_high_bit_keys(self):
        for sign_ext in (False, True):
            for seed, pos in zip(_SEEDS, _POS):
                for col in _SAMPLE_COLS:
                    got = self._eval(seed, pos, col, sign_ext)
                    self.assertEqual(got, _ref_hash32(seed, pos, col))
            k_hi = _UInt(0xCC9E2D51, 32, sign_ext)
            for h_val in _HIGH_BITS:
                got = self._mix(_UInt(h_val, 32, sign_ext), k_hi).v & _M32
                self.assertEqual(got, _ref_mix(h_val, 0xCC9E2D51))


@unittest.skipUnless(_DEVICE is not None, "Requires CUDA or Ascend NPU")
class TestMurmurHash32DeviceKernel(CustomTestCase):
    def test_murmur_hash32_matches_reference_on_device(self):
        import torch

        from sglang.kernels.ops.sampling.murmur_hash import murmur_hash32

        i64, pairs = torch.int64, list(zip(_SEEDS, _POS))
        n = len(pairs)

        def u64(vals):
            s = [v - (1 << 64) if v >= (1 << 63) else v for v in vals]
            return (
                torch.tensor(s, dtype=i64, device="cpu").view(torch.uint64).to(_DEVICE)
            )

        seed_t, pos_i64 = u64(_SEEDS), torch.tensor(_POS, dtype=i64, device=_DEVICE)
        for pos_t in (pos_i64, u64(_POS)):
            for cols in (range(1), range(16), range(128), range(1031), _HIGH_BITS):
                col_t = torch.tensor(list(cols), dtype=i64, device=_DEVICE)
                out = murmur_hash32(seed_t, pos_t, col_t)
                self.assertEqual((out.dtype, out.shape), (torch.uint32, (n, len(cols))))
                got = out.cpu().tolist()
                if len(cols) > 1 and cols[1] == 1:
                    self.assertEqual(got[0][1], 10027521)
                ref = [[_ref_hash32(s, p, c) for c in cols] for s, p in pairs]
                self.assertEqual(got, ref)


if __name__ == "__main__":
    unittest.main()
