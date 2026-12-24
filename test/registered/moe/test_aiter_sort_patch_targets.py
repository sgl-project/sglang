# SPDX-License-Identifier: Apache-2.0
"""``apply_aiter_small_moe_sort_patch`` must patch the module aiter really calls.

Newer aiter defines ``_moe_sorting_impl`` in ``aiter.moev2.segments.sort`` and
calls it through that module's globals; ``aiter/fused_moe.py`` only re-exports
the name. Rebinding the re-export alone is a silent no-op: the patch reports
success while the sort runs unpatched, so a pending MoE output addend is
dropped and the routed output is wrong with no error raised.

These tests drive the real function with stand-in ``aiter`` modules injected
into ``sys.modules``. No aiter install and no GPU are needed.
"""

import sys
import types
import unittest
from unittest.mock import patch

from sglang.kernels.ops.moe.moe_sorting_small import (
    _SORT_PARAMS,
    apply_aiter_small_moe_sort_patch,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _sorting_impl(
    topk_ids,
    topk_weights,
    num_experts,
    model_dim,
    moebuf_dtype,
    block_size,
    expert_mask,
    num_local_tokens,
    dispatch_policy,
    use_opus,
    return_local_topk_ids=False,
    accumulate=True,
    output_aux=False,
    **kwargs,
):
    """Matches ``_SORT_PARAMS`` so the signature guard accepts it."""
    return "pristine_sort"


def _quant(input, sorted_ids, *args, **kwargs):
    """Matches ``_QUANT_PARAMS``."""
    return "pristine_quant"


def _fused_moe(*args, **kwargs):
    return "pristine_fused_moe"


def _make_aiter(moev2_layout: bool, alias_only: bool = False):
    """Build stand-in aiter modules.

    ``moev2_layout`` mirrors current aiter: ``aiter.moev2.segments.sort`` owns
    the definition and ``aiter.fused_moe`` re-exports it.
    ``alias_only`` makes the sort module's binding un-patchable, reproducing
    the pre-fix behaviour where only the alias is rebound.
    """
    aiter = types.ModuleType("aiter")
    aiter.dtypes = types.SimpleNamespace(i32="i32", fp32="fp32")

    fm = types.ModuleType("aiter.fused_moe")
    fm.fused_moe = _fused_moe
    fm._moe_sorting_impl = _sorting_impl
    fm.fused_dynamic_mxfp8_quant_moe_sort = _quant

    mods = {"aiter": aiter, "aiter.fused_moe": fm}
    sort = None
    if moev2_layout:
        sort = types.ModuleType("aiter.moev2.segments.sort")
        # Same object as the alias unless we are simulating the old bug, where
        # the live binding stays pristine no matter what the patch does.
        sort._moe_sorting_impl = object() if alias_only else _sorting_impl
        for name in ("aiter.moev2", "aiter.moev2.segments"):
            mods[name] = types.ModuleType(name)
        mods["aiter.moev2.segments.sort"] = sort
    return mods, fm, sort


class TestAiterSortPatchTargets(unittest.TestCase):
    def setUp(self):
        apply_aiter_small_moe_sort_patch.cache_clear()
        self.addCleanup(apply_aiter_small_moe_sort_patch.cache_clear)

    def test_sort_params_contract_is_what_the_stub_declares(self):
        """Guards the stubs above: a reordered aiter must not silently pass."""
        import inspect

        lead = tuple(inspect.signature(_sorting_impl).parameters)
        self.assertEqual(lead[: len(_SORT_PARAMS)], _SORT_PARAMS)

    def test_moev2_layout_patches_the_live_module(self):
        mods, fm, sort = _make_aiter(moev2_layout=True)
        with (
            patch.dict(sys.modules, mods),
            patch(
                "sglang.kernels.ops.moe.moe_sorting_small.is_gfx95_supported",
                return_value=True,
            ),
        ):
            self.assertTrue(apply_aiter_small_moe_sort_patch())
        # The module aiter actually calls must hold the wrapper, not the original.
        self.assertIsNot(sort._moe_sorting_impl, _sorting_impl)
        self.assertIsNot(fm._moe_sorting_impl, _sorting_impl)
        self.assertIsNot(fm.fused_moe, _fused_moe)

    def test_alias_only_hit_reports_false(self):
        """The live module keeps its own impl: the patch must not claim success."""
        mods, fm, sort = _make_aiter(moev2_layout=True, alias_only=True)
        with (
            patch.dict(sys.modules, mods),
            patch(
                "sglang.kernels.ops.moe.moe_sorting_small.is_gfx95_supported",
                return_value=True,
            ),
        ):
            self.assertFalse(apply_aiter_small_moe_sort_patch())

    def test_alias_only_hit_rolls_back_and_leaves_fused_moe_alone(self):
        """A failed sort patch must not leave fused_moe or quant rewritten."""
        mods, fm, sort = _make_aiter(moev2_layout=True, alias_only=True)
        live_before = sort._moe_sorting_impl
        with (
            patch.dict(sys.modules, mods),
            patch(
                "sglang.kernels.ops.moe.moe_sorting_small.is_gfx95_supported",
                return_value=True,
            ),
        ):
            apply_aiter_small_moe_sort_patch()
        self.assertIs(fm._moe_sorting_impl, _sorting_impl)  # rolled back
        self.assertIs(sort._moe_sorting_impl, live_before)
        self.assertIs(fm.fused_moe, _fused_moe)
        self.assertIs(fm.fused_dynamic_mxfp8_quant_moe_sort, _quant)

    def test_legacy_layout_still_patches_fused_moe(self):
        """Pre-moev2 aiter: fused_moe owns the definition, so it is live."""
        mods, fm, _ = _make_aiter(moev2_layout=False)
        with (
            patch.dict(sys.modules, mods),
            patch(
                "sglang.kernels.ops.moe.moe_sorting_small.is_gfx95_supported",
                return_value=True,
            ),
        ):
            self.assertTrue(apply_aiter_small_moe_sort_patch())
        self.assertIsNot(fm._moe_sorting_impl, _sorting_impl)
        self.assertIsNot(fm.fused_moe, _fused_moe)

    def test_unsupported_arch_is_a_no_op(self):
        mods, fm, _ = _make_aiter(moev2_layout=True)
        with (
            patch.dict(sys.modules, mods),
            patch(
                "sglang.kernels.ops.moe.moe_sorting_small.is_gfx95_supported",
                return_value=False,
            ),
        ):
            self.assertFalse(apply_aiter_small_moe_sort_patch())
        self.assertIs(fm._moe_sorting_impl, _sorting_impl)


if __name__ == "__main__":
    unittest.main()
