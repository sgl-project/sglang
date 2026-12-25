"""Unit tests for the StageValidators NaN-scan gate.

SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK skips the torch.isnan() scan (a
full-size kernel plus a host sync) while keeping shape/type checks; the
default (unset) must keep today's behavior.
"""

import os
import unittest
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.pipelines_core.stages.validators import (
    StageValidators as V,
)

_ENV_VAR = "SGLANG_DIFFUSION_DISABLE_STAGE_NAN_CHECK"


class TestStageValidatorsNanGate(unittest.TestCase):
    def test_default_still_rejects_nan(self):
        unset_env = {k: v for k, v in os.environ.items() if k != _ENV_VAR}
        with patch.dict(os.environ, unset_env, clear=True):
            nan_tensor = torch.tensor([1.0, float("nan")])
            self.assertFalse(V.is_tensor(nan_tensor))
            self.assertFalse(V.tensor_with_dims(nan_tensor, 1))
            self.assertFalse(V.list_of_tensors([nan_tensor]))
            self.assertFalse(V.none_or_tensor(nan_tensor))

    def test_disabling_the_scan_accepts_nan_but_keeps_shape_checks(self):
        with patch.dict(os.environ, {_ENV_VAR: "1"}):
            nan_tensor = torch.tensor([1.0, float("nan")])
            self.assertTrue(V.is_tensor(nan_tensor))
            self.assertTrue(V.tensor_with_dims(nan_tensor, 1))
            self.assertTrue(V.list_of_tensors([nan_tensor]))
            self.assertTrue(V.none_or_tensor(nan_tensor))
            # Shape/type checks are unaffected by the gate.
            self.assertFalse(V.tensor_with_dims(nan_tensor, 2))
            self.assertFalse(V.is_tensor("not a tensor"))

    def test_clean_tensor_passes_either_way(self):
        clean = torch.ones(3)
        for value in ("0", "1"):
            with patch.dict(os.environ, {_ENV_VAR: value}):
                self.assertTrue(V.is_tensor(clean))


if __name__ == "__main__":
    unittest.main()
