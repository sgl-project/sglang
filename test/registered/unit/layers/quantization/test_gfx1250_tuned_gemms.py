"""gfx1250_tuned_gemms: the bundled TunableOp table is used only when the caller does not manage TunableOp, and the
enable / tuning flags and filename are the same before and after the context, exceptions included."""

import os
import unittest
from unittest import mock

import torch

from sglang.srt.layers.quantization import unquant
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_ENV = (
    "PYTORCH_TUNABLEOP_ENABLED",
    "PYTORCH_TUNABLEOP_TUNING",
    "PYTORCH_TUNABLEOP_FILENAME",
)


class _FakeTunable:
    """The torch.cuda.tunable calls gfx1250_tuned_gemms makes, with torch's defaults."""

    def __init__(self, filename="tunableop_results.csv", enabled=False, tuning=True):
        self.filename, self.enabled, self.tuning = filename, enabled, tuning
        self.reads = []

    def is_enabled(self):
        return self.enabled

    def enable(self, value=True):
        self.enabled = value

    def tuning_is_enabled(self):
        return self.tuning

    def tuning_enable(self, value=True):
        self.tuning = value

    def get_filename(self):
        return self.filename

    def set_filename(self, filename, insert_device_ordinal=False):
        self.filename = filename

    def read_file(self, filename=None):
        self.reads.append(filename)
        return True

    def state(self):
        return (self.filename, self.enabled, self.tuning)


class TestGfx1250TunedGemms(CustomTestCase):
    def _run(self, tunable, env=None, raise_inside=False):
        """State before, inside and after one context; the module-level decision starts fresh."""
        clean = {k: v for k, v in os.environ.items() if k not in _ENV}
        clean.update(env or {})
        inside = []
        with (
            mock.patch.dict(os.environ, clean, clear=True),
            mock.patch.object(torch.cuda, "tunable", tunable),
            mock.patch.object(torch.cuda, "current_device", return_value=0),
            mock.patch.object(unquant, "_GFX1250_TUNABLEOP_OWNED", None),
        ):
            before = tunable.state()
            try:
                with unquant.gfx1250_tuned_gemms():
                    inside.append(tunable.state())
                    if raise_inside:
                        raise RuntimeError("inside")
            except RuntimeError:
                self.assertTrue(raise_inside)
            after = tunable.state()
            with unquant.gfx1250_tuned_gemms():
                pass
        return before, inside[0], after

    def test_default_state_uses_bundled_table(self):
        for raise_inside in (False, True):
            tunable = _FakeTunable()
            before, inside, after = self._run(tunable, raise_inside=raise_inside)
            csv = unquant._GFX1250_TUNABLEOP_CSV
            self.assertEqual(tunable.reads, [csv])  # loaded once across both contexts
            self.assertEqual(inside, (csv, True, False))  # lookups on, tuning off
            self.assertEqual(after, (csv, before[1], before[2]))  # flags restored

    def test_default_filename_with_device_ordinal(self):
        tunable = _FakeTunable(filename="tunableop_results0.csv")
        _, inside, _ = self._run(tunable)
        self.assertEqual(inside[0], unquant._GFX1250_TUNABLEOP_CSV)

    def test_caller_managed_state_is_untouched(self):
        cases = [
            (
                _FakeTunable(enabled=True, tuning=True),
                None,
            ),  # enabled through the Python API
            (
                _FakeTunable(filename="mine.csv"),
                None,
            ),  # own file through the Python API
            (_FakeTunable(), {"PYTORCH_TUNABLEOP_FILENAME": "mine.csv"}),
            (_FakeTunable(), {"PYTORCH_TUNABLEOP_ENABLED": "0"}),
            (_FakeTunable(), {"PYTORCH_TUNABLEOP_TUNING": "1"}),
        ]
        for tunable, env in cases:
            for raise_inside in (False, True):
                tunable.reads.clear()
                before, inside, after = self._run(tunable, env, raise_inside)
                self.assertEqual(inside, before)
                self.assertEqual(after, before)
                self.assertEqual(tunable.reads, [])


if __name__ == "__main__":
    unittest.main()
