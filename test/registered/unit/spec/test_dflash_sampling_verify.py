"""DFLASH refuses to start where it would verify non-greedy requests greedily, unless opted in."""

import unittest
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.speculative.dflash_utils import (
    DFlashVerifyHeads,
    check_dflash_sampling_verify_support,
)

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

_KERNEL = "sglang.srt.speculative.dflash_utils.is_dflash_sampling_verify_available"
_LOGGER = "sglang.srt.speculative.dflash_utils"
_FLAG = "--speculative-dflash-allow-greedy-verification"


def _heads(**flags):
    fields = dict(
        is_domino=False,
        has_selector=False,
        selector_sampling=False,
        corrector_sampling=False,
        lilicorr_sampling=False,
    )
    return DFlashVerifyHeads(**{**fields, **flags})


def _check(heads, *, mode="null", opt_in=False, kernel=False, tp_size=1, tp_rank=0):
    with (
        get_context().override_server_args(
            disaggregation_mode=mode,
            speculative_dflash_allow_greedy_verification=opt_in,
            tp_size=tp_size,
        ),
        get_parallel().override(tp_rank=tp_rank),
        patch(_KERNEL, return_value=kernel),
    ):
        check_dflash_sampling_verify_support(heads)


class TestDFlashSamplingVerify(CustomTestCase):
    def test_sampled_verify_matches_the_accept_path(self):
        """Non-greedy rows fall back to argmax without a sampled head or the kernel."""
        # (heads, kernel, watermark accepts, startup accepts)
        cases = [
            # Ascend: selector sampling off and no kernel.
            (dict(has_selector=True), False, False, False),
            # A selector draft without selector sampling verifies through the kernel.
            (dict(has_selector=True), True, True, True),
            (dict(has_selector=True, selector_sampling=True), False, True, True),
            (dict(lilicorr_sampling=True), False, True, True),
            ({}, False, False, False),
            ({}, True, True, True),
            # Selector sampling is on wherever the device allows it, selector or not.
            (dict(selector_sampling=True), False, False, False),
            # The selector proposes ahead of a LiLiCorr head.
            (dict(has_selector=True, lilicorr_sampling=True), False, True, False),
            # A transformer corrector hands verify its q when it samples.
            (dict(is_domino=True, corrector_sampling=True), False, True, True),
            # Domino proposes by greedy rollout and leaves both sampled heads unused;
            # the watermark check still counts them.
            (
                dict(is_domino=True, has_selector=True, selector_sampling=True),
                False,
                True,
                False,
            ),
            (dict(is_domino=True, lilicorr_sampling=True), False, True, False),
            (
                dict(is_domino=True, has_selector=True, selector_sampling=True),
                True,
                True,
                True,
            ),
        ]
        for flags, kernel, watermark, startup in cases:
            heads = _heads(**flags)
            with (
                self.subTest(heads=flags, kernel=kernel),
                patch(_KERNEL, return_value=kernel),
            ):
                self.assertEqual(heads.has_sampled_verify_path(), watermark)
                self.assertEqual(heads.supports_sampling_verify(), startup)

    def test_refuses_to_start_where_it_would_verify_greedily(self):
        # Domino never runs the selector, though the watermark check counts it.
        cases = [{}, dict(is_domino=True, has_selector=True, selector_sampling=True)]
        for mode in ("null", "decode"):
            for flags in cases:
                with (
                    self.subTest(mode=mode, heads=flags),
                    self.assertRaisesRegex(ValueError, _FLAG),
                ):
                    _check(_heads(**flags), mode=mode)

    def test_opt_in_starts_with_one_warning_on_tp_rank_0(self):
        # A corrector that cannot sample proposes the argmax, like any greedy draft.
        for flags in ({}, dict(is_domino=True)):
            with self.subTest(heads=flags):
                with self.assertLogs(_LOGGER, level="WARNING") as logs:
                    _check(_heads(**flags), opt_in=True)
                self.assertEqual(len(logs.records), 1)
                with self.assertNoLogs(_LOGGER):
                    _check(_heads(**flags), opt_in=True, tp_size=2, tp_rank=1)

    def test_server_that_verifies_by_sampling_starts_without_a_log(self):
        # A selector draft verifies by sampling without the kernel.
        cases = [({}, True), (dict(has_selector=True, selector_sampling=True), False)]
        for opt_in in (False, True):
            for flags, kernel in cases:
                with (
                    self.subTest(heads=flags, kernel=kernel, opt_in=opt_in),
                    self.assertNoLogs(_LOGGER),
                ):
                    _check(_heads(**flags), kernel=kernel, opt_in=opt_in)

    def test_pd_prefill_server_starts_without_a_log(self):
        # A PD prefill server never verifies.
        for opt_in in (False, True):
            with self.subTest(opt_in=opt_in), self.assertNoLogs(_LOGGER):
                _check(_heads(), mode="prefill", opt_in=opt_in)


if __name__ == "__main__":
    unittest.main()
