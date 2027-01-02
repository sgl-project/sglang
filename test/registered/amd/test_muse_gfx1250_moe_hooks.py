"""Muse's hooks on aiter's gfx1250 TDM MoE follow the call shapes of sglang's pinned aiter (e279372e): the deferred
routed dispatch returns four values from contiguous_psum_remap, and the hooks refuse the forms they cannot serve
instead of letting aiter read buffers nobody wrote. Stub aiter modules, so no GPU is needed."""

import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.rocm_muse_spark import mxfp4_moe
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=5, suite="base-b-test-1-gpu-small-amd")

E, MAX_M, TILE_M, TOPK = 4, 64, 16, 2


def _stub_aiter():
    """aiter.ops.flydsl.{grouped_moe_gfx1250, moe_kernels} with the hooked functions, each recording its calls."""
    calls = []

    def rec(name, result):
        def fn(*args, **kw):
            calls.append((name, args, kw))
            return result

        return fn

    mk = types.ModuleType("aiter.ops.flydsl.grouped_moe_gfx1250")
    mk.flydsl_moe_gather_reduce = rec("gather_reduce", "orig_gather")
    mk._build_g2l_lut = rec("lut", ("lut", None, None))
    mk.contiguous_psum_remap = rec("psum", ("starts", "psum", "rows", None))
    kernels = types.ModuleType("aiter.ops.flydsl.moe_kernels")
    kernels.flydsl_moe_fused_quant_preshuffle = rec("quant", ("payload", "scale"))
    kernels.flydsl_moe_topids_to_rows = rec("route", ("masked", "rows"))
    flydsl = types.ModuleType("aiter.ops.flydsl")
    flydsl.grouped_moe_gfx1250, flydsl.moe_kernels = mk, kernels
    ops = types.ModuleType("aiter.ops")
    ops.flydsl = flydsl
    aiter = types.ModuleType("aiter")
    aiter.ops = ops
    modules = {
        "aiter": aiter,
        "aiter.ops": ops,
        "aiter.ops.flydsl": flydsl,
        "aiter.ops.flydsl.grouped_moe_gfx1250": mk,
        "aiter.ops.flydsl.moe_kernels": kernels,
    }
    return modules, mk, kernels, calls


class TestMuseGfx1250MoeHooks(CustomTestCase):
    def setUp(self):
        modules, self.mk, self.kernels, self.calls = _stub_aiter()
        patcher = mock.patch.dict(sys.modules, modules)
        patcher.start()
        self.addCleanup(patcher.stop)
        mxfp4_moe._install_gfx1250_gather_hook()
        self.deferred = SimpleNamespace(
            ids=torch.zeros(E, dtype=torch.int32), psum=None
        )
        self.addCleanup(lambda: setattr(mxfp4_moe._GFX1250_DISPATCH, "ctx", None))
        self.addCleanup(lambda: setattr(mxfp4_moe._GFX1250_FINALIZE, "ctx", None))

    def _defer(self):
        mxfp4_moe._GFX1250_DISPATCH.ctx = (None, None, None, self.deferred)

    def _route(self):
        topk_ids = torch.zeros((8, TOPK), dtype=torch.int32)
        return self.kernels.flydsl_moe_topids_to_rows(topk_ids, E, MAX_M)

    def test_deferred_psum_remap_returns_four_values(self):
        self._defer()
        masked, rows = self._route()
        # The unpacking of the pinned aiter's grouped_moe_gfx1250 caller.
        starts, psum, _, tile_map = self.mk.contiguous_psum_remap(
            masked, rows, E, MAX_M, TILE_M, expert_tile_m=None, packed_expert_map=False,
            num_valid_routes=None, ep_scatter_params=None, row_to_token=None, topk=TOPK,
        )  # fmt: skip
        self.assertIsNone(tile_map)
        self.assertIs(starts, self.deferred.starts)
        self.assertIs(psum, self.deferred.psum)
        self.assertEqual(self.deferred.align_m, TILE_M)
        self.assertEqual([c[0] for c in self.calls], [])  # nothing reached aiter

    def test_deferred_psum_remap_refuses_expert_tile_map(self):
        self._defer()
        masked, rows = self._route()
        with self.assertRaises(RuntimeError):
            self.mk.contiguous_psum_remap(
                masked, rows, E, MAX_M, TILE_M, expert_tile_m=TILE_M
            )

    def test_psum_remap_without_deferred_dispatch_is_aiters(self):
        out = self.mk.contiguous_psum_remap(
            "m", "r", E, MAX_M, TILE_M, expert_tile_m=TILE_M
        )
        self.assertEqual(out, ("starts", "psum", "rows", None))
        self.assertEqual(self.calls[-1][2]["expert_tile_m"], TILE_M)

    def test_deferred_input_scatter_refuses_unsupported_form(self):
        self._defer()
        with self.assertRaises(RuntimeError):
            self.kernels.flydsl_moe_fused_quant_preshuffle(
                torch.empty(1, 8, 16), 1, MAX_M, wmma_rep=1, quant_mode="fp8", topids_to_rows=torch.empty(8, TOPK),
                source_topk=TOPK, prequantized_scale=torch.empty(8), clear_counter=torch.empty(E),
            )  # fmt: skip

    def test_deferred_stage2_quant_is_aiters(self):
        self._defer()
        out = self.kernels.flydsl_moe_fused_quant_preshuffle(
            torch.empty(1, MAX_M, 16), 1, MAX_M, wmma_rep=1, quant_mode="fp8", masked_m=None, topids_to_rows=None,
        )  # fmt: skip
        self.assertEqual(out, ("payload", "scale"))

    def test_finalize_refuses_epilogue_addend(self):
        mxfp4_moe._GFX1250_FINALIZE.ctx = (None,) * 9 + (None,)
        with self.assertRaises(RuntimeError):
            self.mk.flydsl_moe_gather_reduce("y", "rows", "w", out="out", addend="a")
        mxfp4_moe._GFX1250_FINALIZE.ctx = None
        out = self.mk.flydsl_moe_gather_reduce("y", "rows", "w", out="out", addend="a")
        self.assertEqual(out, "orig_gather")
        self.assertEqual(self.calls[-1][2]["addend"], "a")


def _installed_aiter():
    try:
        import aiter.ops.flydsl.grouped_moe_gfx1250 as mk
        import aiter.ops.flydsl.moe_kernels as kernels
    except Exception:
        return None
    return mk, kernels


@unittest.skipUnless(_installed_aiter(), "needs aiter with the gfx1250 TDM MoE")
class TestInstalledAiterInterface(CustomTestCase):
    """The installed aiter still has the arguments the hooks key on (run on the pinned aiter)."""

    def test_hooked_functions_take_the_keyed_arguments(self):
        import inspect

        mk, kernels = _installed_aiter()
        if getattr(mk, "_muse_gfx1250_hooked", False):
            self.skipTest("aiter already carries the Muse hooks in this process")
        expected = {
            mk.contiguous_psum_remap: ("expert_tile_m", "ep_scatter_params"),
            mk.flydsl_moe_gather_reduce: ("out", "num_valid_tokens", "addend"),
            mk._build_g2l_lut: ("nvt", "topk"),
            kernels.flydsl_moe_topids_to_rows: ("ep_rowmap",),
            kernels.flydsl_moe_fused_quant_preshuffle: (
                "quant_mode", "prequantized_scale", "topids_to_rows", "source_topk", "wmma_rep", "masked_m",
                "row_starts", "out_payload", "out_scale", "row_to_token", "ep_psum_params", "clear_counter",
                "row_major_scale", "payload_preshuffled",
            ),
        }  # fmt: skip
        for fn, names in expected.items():
            params = inspect.signature(getattr(fn, "__wrapped__", fn)).parameters
            for name in names:
                self.assertIn(name, params, f"{fn.__name__} has no {name}")


if __name__ == "__main__":
    unittest.main()
