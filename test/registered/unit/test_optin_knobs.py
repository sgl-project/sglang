"""sglang.srt.optin_knobs: the SGLANG_OPTIN_* opt-in switches as the serving code reads them."""

import importlib
import unittest
from contextlib import ExitStack

import sglang.srt.optin_knobs as optin_knobs
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_BOOL_KNOBS = [
    name.removeprefix("SGLANG_OPTIN_")
    for name in dir(envs)
    if name.startswith("SGLANG_OPTIN_")
    and name
    not in (
        "SGLANG_OPTIN_HC_FUSED_DECODE_SITE",
        "SGLANG_OPTIN_FAST_TOPK_NO_SPLIT_512",
        "SGLANG_OPTIN_DEVICE_MEMORY_RESERVE_GB",
    )
]


def _reload(**values):
    with ExitStack() as stack:
        for name in [n for n in dir(envs) if n.startswith("SGLANG_OPTIN_")]:
            field = getattr(envs, name)
            short = name.removeprefix("SGLANG_OPTIN_")
            if short in values:
                stack.enter_context(field.override(values[short]))
            else:
                # override() restores the caller's value on exit; clear() unsets it meanwhile.
                stack.enter_context(field.override(None))
                field.clear()
        return importlib.reload(optin_knobs)


class TestOptinKnobs(CustomTestCase):
    def tearDown(self):
        _reload()

    def test_every_switch_is_off_by_default(self):
        knobs = _reload()
        for short in _BOOL_KNOBS:
            self.assertIs(getattr(knobs, short), False, short)
        self.assertFalse(knobs.FAST_TOPK_SPLIT_512)
        self.assertFalse(knobs.HC_FUSED_DECODE_SITE)
        self.assertEqual(knobs.HC_FUSED_DECODE_SITE_MAX_ROWS, 0)

    def test_every_switch_turns_on(self):
        knobs = _reload(**{short: "1" for short in _BOOL_KNOBS})
        for short in _BOOL_KNOBS:
            self.assertIs(getattr(knobs, short), True, short)

    def test_split_topk_follows_exact_topk_unless_disabled(self):
        self.assertTrue(_reload(FAST_TOPK_EXACT_OVERFLOW="1").FAST_TOPK_SPLIT_512)
        self.assertFalse(
            _reload(
                FAST_TOPK_EXACT_OVERFLOW="1", FAST_TOPK_NO_SPLIT_512="1"
            ).FAST_TOPK_SPLIT_512
        )
        self.assertTrue(
            _reload(
                FAST_TOPK_EXACT_OVERFLOW="1", FAST_TOPK_NO_SPLIT_512="0"
            ).FAST_TOPK_SPLIT_512
        )

    def test_fused_hc_site_row_cap(self):
        for raw, rows in (("0", 0), ("1", 20), ("2", 2), ("16", 16), ("128", 128)):
            with self.subTest(raw=raw):
                knobs = _reload(HC_FUSED_DECODE_SITE=raw)
                self.assertEqual(knobs.HC_FUSED_DECODE_SITE_MAX_ROWS, rows)
                self.assertEqual(knobs.HC_FUSED_DECODE_SITE, rows > 0)

    def test_invalid_values_are_rejected(self):
        for name, raw in (
            ("HC_FUSED_DECODE_SITE", "-5"),
            ("HC_FUSED_DECODE_SITE", "129"),
            ("HC_FUSED_DECODE_SITE", "true"),
            ("HC_FUSED_DECODE_SITE", "20 rows"),
            ("FAST_TOPK_EXACT_OVERFLOW", "maybe"),
        ):
            with self.subTest(name=name, raw=raw):
                with self.assertRaises(ValueError):
                    _reload(**{name: raw})


if __name__ == "__main__":
    unittest.main()
