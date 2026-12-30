"""Unit tests for sglang.srt.hardware_backend.npu.dsv4.dsv4_rope."""

import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.hardware_backend.npu.dsv4 import dsv4_rope as r
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=2, suite="extra-a-test-npu")

_ROPE_OPS = "sgl_kernel_npu.operators.rope"


def _freqs(max_pos=8, dim=4):
    real = torch.zeros(max_pos, dim)
    imag = torch.zeros(max_pos, dim)
    return torch.complex(real, imag)


def _bump_position(freqs, pos):
    freqs[pos, :] = torch.complex(
        torch.ones(freqs.shape[1]), torch.zeros(freqs.shape[1])
    )


def _clear_rope_caches():
    r.Dsv4NpuRoPE.clear_caches()


class TestForFreqs(CustomTestCase):
    def setUp(self):
        _clear_rope_caches()

    def tearDown(self):
        _clear_rope_caches()

    def test_singleton(self):
        freqs = _freqs()
        first = r.Dsv4NpuRoPE.for_freqs(freqs)
        second = r.Dsv4NpuRoPE.for_freqs(freqs)
        self.assertIs(first, second)

    def test_distinct_freqs_get_distinct_instances(self):
        freqs_a = _freqs(8, 2)
        freqs_b = _freqs(8, 2)
        first = r.Dsv4NpuRoPE.for_freqs(freqs_a)
        second = r.Dsv4NpuRoPE.for_freqs(freqs_b)
        self.assertIsNot(first, second)

    def test_shared_owner_reuses_table_buffers(self):
        freqs_a = _freqs(8, 2)
        freqs_b = _freqs(8, 2)
        owner = torch.nn.Module()
        first = r.Dsv4NpuRoPE.for_freqs(freqs_a, owner)
        second = r.Dsv4NpuRoPE.for_freqs(freqs_b, owner)
        table_a = first.ensure_half_split()
        table_b = second.ensure_half_split()
        self.assertIs(table_a, table_b)
        self.assertIn("_npu_half_split_rope_cache_float32", owner._buffers)
        self.assertIs(owner._npu_half_split_rope_cache_float32, table_a)
        expected = torch.cat([freqs_a.real, freqs_a.imag], dim=-1).to(torch.float32)
        torch.testing.assert_close(table_a, expected, rtol=0, atol=0)
        self.assertEqual(table_a.dtype, torch.float32)
        self.assertTrue(table_a.is_contiguous())

    def test_different_config_gets_own_table(self):
        freqs_a = _freqs(8, 2)
        freqs_b = _freqs(8, 2)
        _bump_position(freqs_b, 0)
        first = r.Dsv4NpuRoPE.for_freqs(freqs_a)
        second = r.Dsv4NpuRoPE.for_freqs(freqs_b)
        first_table = first.ensure_half_split()
        second_table = second.ensure_half_split()
        self.assertIsNot(first_table, second_table)
        self.assertFalse(torch.equal(first_table, second_table))

    def test_half_split_no_build_raises(self):
        inst = r.Dsv4NpuRoPE.for_freqs(_freqs(8, 2))
        with self.assertRaises(RuntimeError):
            inst.ensure_half_split(allow_build=False)
        inst.ensure_half_split()
        self.assertIsNotNone(inst.ensure_half_split(allow_build=False))

    def test_attaches_rotary_emb_after_creation(self):
        freqs = _freqs(8, 2)
        inst = r.Dsv4NpuRoPE.for_freqs(freqs)
        self.assertIsNone(inst.rotary_emb)
        table = inst.ensure_half_split()

        owner = torch.nn.Module()
        same = r.Dsv4NpuRoPE.for_freqs(freqs, owner)
        self.assertIs(same, inst)
        self.assertIs(inst.rotary_emb, owner)
        self.assertIn("_npu_half_split_rope_cache_float32", owner._buffers)
        self.assertIs(owner._npu_half_split_rope_cache_float32, table)

    def test_rebinds_to_new_owner(self):
        freqs = _freqs(8, 2)
        first_owner = torch.nn.Module()
        second_owner = torch.nn.Module()
        inst = r.Dsv4NpuRoPE.for_freqs(freqs, first_owner)
        table = inst.ensure_half_split()
        same = r.Dsv4NpuRoPE.for_freqs(freqs, second_owner)
        self.assertIs(same, inst)
        self.assertIs(inst.rotary_emb, second_owner)
        self.assertIs(second_owner._npu_half_split_rope_cache_float32, table)

    def test_init_fields(self):
        freqs = _freqs()
        inst = r.Dsv4NpuRoPE(freqs, "rotary")
        self.assertIs(inst.freqs_cis, freqs)
        self.assertEqual(inst.rotary_emb, "rotary")
        self.assertEqual(inst._tables, {})


class TestBufferNames(CustomTestCase):
    def test_bfloat16(self):
        cos, sin = r.Dsv4NpuRoPE._buffer_names(torch.bfloat16)
        self.assertEqual(cos, "_npu_interleaved_rope_cos_cache_bfloat16")
        self.assertEqual(sin, "_npu_interleaved_rope_sin_cache_bfloat16")

    def test_float32(self):
        cos, _ = r.Dsv4NpuRoPE._buffer_names(torch.float32)
        self.assertEqual(cos, "_npu_interleaved_rope_cos_cache_float32")


class TestRegisterOrSetBuffer(CustomTestCase):
    def test_registers_new(self):
        owner = torch.nn.Module()
        inst = r.Dsv4NpuRoPE(_freqs(), owner)
        inst._register_or_set_buffer("somename", torch.zeros(2))
        self.assertIn("somename", owner._buffers)

    def test_sets_existing(self):
        owner = torch.nn.Module()
        owner.register_buffer("somename", torch.zeros(2), persistent=False)
        inst = r.Dsv4NpuRoPE(_freqs(), owner)
        new = torch.ones(3)
        inst._register_or_set_buffer("somename", new)
        self.assertIs(owner.somename, new)

    def test_plain_object(self):
        owner = SimpleNamespace()
        inst = r.Dsv4NpuRoPE(_freqs(), owner)
        inst._register_or_set_buffer("somename", torch.ones(2))
        self.assertTrue(torch.equal(owner.somename, torch.ones(2)))


class TestEnsureTables(CustomTestCase):
    def test_interleaved_tables_match_both_precisions(self):
        angles = torch.linspace(-2, 2, 12).reshape(3, 4)
        freqs = torch.polar(torch.ones_like(angles), angles)
        inst = r.Dsv4NpuRoPE(freqs, torch.nn.Module())
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                cos, sin = inst.ensure_tables(dtype)
                for table, src in ((cos, freqs.real), (sin, freqs.imag)):
                    expected = src.repeat_interleave(2, dim=-1).to(dtype)
                    torch.testing.assert_close(table, expected, rtol=0, atol=0)
                    self.assertTrue(table.is_contiguous())
                cached_cos, cached_sin = inst.ensure_tables(dtype, allow_build=False)
                self.assertIs(cached_cos, cos)
                self.assertIs(cached_sin, sin)

    def test_builds_without_owner(self):
        inst = r.Dsv4NpuRoPE(_freqs(8, 4))
        cos, sin = inst.ensure_tables(torch.bfloat16)
        self.assertEqual(cos.shape, (8, 8))
        self.assertEqual(sin.shape, (8, 8))
        # cached on second call
        cos2, sin2 = inst.ensure_tables(torch.bfloat16)
        self.assertIs(cos, cos2)

    def test_no_build_raises(self):
        inst = r.Dsv4NpuRoPE(_freqs(8, 4))
        with self.assertRaises(RuntimeError):
            inst.ensure_tables(torch.bfloat16, allow_build=False)

    def test_owner_buffers_built_and_reused(self):
        owner = torch.nn.Module()
        inst = r.Dsv4NpuRoPE(_freqs(8, 4), owner)
        cos, sin = inst.ensure_tables(torch.bfloat16)
        self.assertIn("_npu_interleaved_rope_cos_cache_bfloat16", owner._buffers)
        cos2, sin2 = inst.ensure_tables(torch.bfloat16)
        self.assertIs(cos, cos2)

    def test_rebuilds_on_wrong_shape(self):
        inst = r.Dsv4NpuRoPE(_freqs(8, 4))
        inst.ensure_tables(torch.bfloat16)
        inst._tables[(torch.bfloat16, inst.freqs_cis.device)] = (
            torch.zeros(1, 1),
            torch.zeros(1, 1),
        )
        cos, _ = inst.ensure_tables(torch.bfloat16)
        self.assertEqual(cos.shape, (8, 8))


class TestGetCosSin(CustomTestCase):
    def test_gathers_positions(self):
        freqs = _freqs(8, 4)
        _bump_position(freqs, 2)
        inst = r.Dsv4NpuRoPE(freqs)
        cos, sin = inst.get_cos_sin(torch.tensor([2]), torch.bfloat16)
        self.assertEqual(cos.shape, (1, 8))
        self.assertEqual(cos[0, 0].item(), 1.0)

    def test_inverse_negates_sin(self):
        freqs = _freqs(8, 4)
        freqs[0, :] = torch.complex(torch.zeros(4), torch.ones(4))
        inst = r.Dsv4NpuRoPE(freqs)
        _, sin = inst.get_cos_sin(torch.tensor([0]), torch.bfloat16, inverse=True)
        self.assertEqual(sin[0, 0].item(), -1.0)

    def test_view_4d(self):
        inst = r.Dsv4NpuRoPE(_freqs(8, 4))
        cos, sin = inst.get_cos_sin(torch.tensor([0, 1]), torch.bfloat16, view_4d=True)
        self.assertEqual(cos.shape, (2, 1, 1, 8))

    def test_dtype_conversion(self):
        inst = r.Dsv4NpuRoPE(_freqs(8, 4))
        cos, sin = inst.get_cos_sin(
            torch.tensor([0]), torch.bfloat16, cache_dtype=torch.float32
        )
        self.assertEqual(cos.dtype, torch.bfloat16)


class TestApplyRotaryMulInplace(CustomTestCase):
    def _patch(self):
        mod = ModuleType(_ROPE_OPS)
        setattr(mod, "inplace_partial_rotary_mul", MagicMock())
        return mod, patch.dict(sys.modules, {_ROPE_OPS: mod})

    def test_q_only(self):
        mod, ctx = self._patch()
        with ctx:
            r.Dsv4NpuRoPE.apply_rotary_mul_inplace(
                torch.zeros(2, 2, 8),
                None,
                torch.zeros(2, 1, 1, 4),
                torch.zeros(2, 1, 1, 4),
                qk_nope_dim=4,
            )
        mod.inplace_partial_rotary_mul.assert_called_once()
        _, kwargs = mod.inplace_partial_rotary_mul.call_args
        self.assertEqual(kwargs["partial_slice"], [4, 8])

    def test_kv_3d(self):
        mod, ctx = self._patch()
        with ctx:
            r.Dsv4NpuRoPE.apply_rotary_mul_inplace(
                torch.zeros(2, 2, 8),
                torch.zeros(2, 1, 8),
                torch.zeros(2, 1, 1, 4),
                torch.zeros(2, 1, 1, 4),
            )
        self.assertEqual(mod.inplace_partial_rotary_mul.call_count, 2)

    def test_kv_4d(self):
        mod, ctx = self._patch()
        with ctx:
            r.Dsv4NpuRoPE.apply_rotary_mul_inplace(
                torch.zeros(2, 2, 8),
                torch.zeros(2, 1, 1, 8),
                torch.zeros(2, 1, 1, 4),
                torch.zeros(2, 1, 1, 4),
            )
        self.assertEqual(mod.inplace_partial_rotary_mul.call_count, 2)


class TestPrimeAndLookup(CustomTestCase):
    def setUp(self):
        _clear_rope_caches()
        self.freqs = _freqs(8, 4)
        _bump_position(self.freqs, 0)
        # Pre-build the bf16 tables so the no-build paths can find them.
        r.Dsv4NpuRoPE.for_freqs(self.freqs, None).ensure_tables(torch.bfloat16)

    def tearDown(self):
        _clear_rope_caches()

    def test_prime_populates_memo(self):
        attn = [SimpleNamespace(freqs_cis=self.freqs, rotary_emb=None)]
        fb = SimpleNamespace()
        positions = torch.tensor([0])
        r.prime_rope_cos_sin(attn, fb, positions)
        memo = getattr(fb, r._ROPE_MEMO_ATTR)
        key_fwd = (id(self.freqs), torch.bfloat16, False)
        key_inv = (id(self.freqs), torch.bfloat16, True)
        self.assertIn(key_fwd, memo)
        self.assertIn(key_inv, memo)
        # inverse entry negates sin
        self.assertTrue(torch.equal(memo[key_inv][2], -memo[key_fwd][2]))

    def test_prime_dedups_by_freqs(self):
        attn = [
            SimpleNamespace(freqs_cis=self.freqs, rotary_emb=None),
            SimpleNamespace(freqs_cis=self.freqs, rotary_emb=None),
        ]
        fb = SimpleNamespace()
        inst = r.Dsv4NpuRoPE.for_freqs(self.freqs, None)
        with patch.object(inst, "get_cos_sin", wraps=inst.get_cos_sin) as getter:
            r.prime_rope_cos_sin(attn, fb, torch.tensor([0]))
        getter.assert_called_once()
        self.assertEqual(len(getattr(fb, r._ROPE_MEMO_ATTR)), 2)

    def test_lookup_hits_memo(self):
        attn = [SimpleNamespace(freqs_cis=self.freqs, rotary_emb=None)]
        fb = SimpleNamespace()
        positions = torch.tensor([0])
        r.prime_rope_cos_sin(attn, fb, positions)
        cos, sin = r.rope_cos_sin(self.freqs, None, fb, positions, torch.bfloat16)
        self.assertEqual(cos.shape, (1, 1, 1, 8))

    def test_lookup_miss_rebuilds(self):
        fb = SimpleNamespace()
        positions = torch.tensor([0])
        # no memo set -> falls through to get_cos_sin
        cos, sin = r.rope_cos_sin(self.freqs, None, fb, positions, torch.bfloat16)
        self.assertEqual(cos.shape, (1, 1, 1, 8))

    def test_lookup_fp32_cache_dtype(self):
        fb = SimpleNamespace()
        positions = torch.tensor([0])
        # ensure fp32 table exists, then look up with fp32 dtype
        r.Dsv4NpuRoPE.for_freqs(self.freqs, None).ensure_tables(torch.float32)
        cos, _ = r.rope_cos_sin(self.freqs, None, fb, positions, torch.float32)
        self.assertEqual(cos.dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
