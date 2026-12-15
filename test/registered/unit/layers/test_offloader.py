"""Unit tests for the prefetch offloader (OffloaderV2) -- no server, no GPU."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from torch import nn

from sglang.srt.layers.offloader import OffloaderV2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestOffloaderV2(CustomTestCase):
    def test_model_without_offload_submodules_is_rejected_by_name(self):
        """--offload-group-size on a model that passes no offloader_kwargs to
        make_layers (e.g. Qwen2) stopped the scheduler with
        ``TypeError: 'NoneType' object is not callable``, which names neither
        the flag nor the model."""
        with (
            patch(
                "sglang.srt.layers.offloader.get_parallel",
                return_value=SimpleNamespace(dp_rank=0, num_dp_ranks=1),
            ),
            patch("sglang.srt.layers.offloader.get_stream", return_value=None),
            patch.dict(os.environ, {"SGLANG_RUN_ID": "test-offloader-v2"}),
        ):
            offloader = OffloaderV2(
                group_size=1, num_in_group=1, prefetch_step=1, mode="cpu"
            )
            with self.assertRaisesRegex(
                ValueError, "--offload-group-size needs a model.*Linear"
            ):
                offloader.wrap_modules(iter([nn.Linear(1, 1)]))


if __name__ == "__main__":
    unittest.main()
