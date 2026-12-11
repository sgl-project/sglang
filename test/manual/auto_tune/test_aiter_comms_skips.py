"""Tests of which scanned classes the all-reduce tuner leaves out. CPU only, nothing is scanned or opened:

    cd python && python3 -m unittest discover -s ../test/manual/auto_tune -p 'test_aiter_comms_skips.py' -v
"""

import unittest

from sglang.auto_tune.aiter_comms import (
    DEFAULT_SKIP,
    skip_reason,
    unmatched_skips,
)

V2 = "sglang.srt.distributed.device_communicators.custom_all_reduce_v2.CustomAllReduceV2"
HPU = "sglang.srt.distributed.device_communicators.hpu_communicator.HpuCommunicator"
XPU = "sglang.srt.distributed.device_communicators.xpu_communicator.XpuCommunicator"
CUSTOM = "aiter.dist.device_communicators.custom_all_reduce.CustomAllreduce"
INT4 = "aiter.ops.flydsl.quick_allreduce_int4.QuickAllReduceInt4"


class DefaultSkipTest(unittest.TestCase):
    def test_nothing_is_left_out_for_its_name(self):
        # The tuner runs on more than one architecture, so these compete and fail per run.
        self.assertEqual(DEFAULT_SKIP, {})
        for qualname in (V2, HPU, XPU, CUSTOM, INT4):
            with self.subTest(qualname=qualname):
                self.assertIsNone(skip_reason(qualname))
                self.assertIsNone(skip_reason(qualname, default_skips=False))

    def test_a_named_skip_matches_the_class_name_and_not_a_longer_one(self):
        self.assertEqual(skip_reason("some.other.package.CustomAllReduceV2", ["CustomAllReduceV2"]), "named in --skip")
        self.assertIsNone(skip_reason("pkg.MyCustomAllReduceV2Wrapper", ["CustomAllReduceV2"]))


class NamedSkipTest(unittest.TestCase):
    def test_skip_takes_a_full_name_or_a_bare_class_name(self):
        self.assertEqual(skip_reason(INT4, ["QuickAllReduceInt4"]), "named in --skip")
        self.assertEqual(skip_reason(INT4, [INT4]), "named in --skip")

    def test_a_full_name_does_not_match_the_same_class_in_another_package(self):
        self.assertIsNone(skip_reason(CUSTOM, ["other.package.CustomAllreduce"]))

    def test_the_run_naming_a_class_is_its_own_reason_even_for_a_default_one(self):
        self.assertEqual(skip_reason(V2, ["CustomAllReduceV2"]), "named in --skip")

    def test_skip_still_applies_when_the_default_skips_are_off(self):
        self.assertEqual(skip_reason(INT4, ["QuickAllReduceInt4"], default_skips=False), "named in --skip")

    def test_entries_that_matched_nothing_are_reported(self):
        found = [CUSTOM, INT4]
        self.assertEqual(unmatched_skips(found, ["QuickAllReduceInt4", "Typo", "x.Y"]), ("Typo", "x.Y"))
        self.assertEqual(unmatched_skips(found, []), ())


if __name__ == "__main__":
    unittest.main()
