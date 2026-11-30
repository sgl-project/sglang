import unittest

from sglang.srt.managers.min_free_slots_delayer import resolve_min_free_slots
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestResolveMinFreeSlots(unittest.TestCase):
    def test_admission_cap_lowers_the_dflash_default(self):
        # A threshold at or above the cap is never met while a request runs,
        # so every admission would wait for the running batch to drain.
        for cap in (2, 3, 4, 7):
            self.assertIsNone(
                resolve_min_free_slots(
                    None, 36, is_dflash_family=True, admission_cap=cap
                )
            )
        self.assertEqual(
            resolve_min_free_slots(None, 36, is_dflash_family=True, admission_cap=8), 2
        )


if __name__ == "__main__":
    unittest.main()
