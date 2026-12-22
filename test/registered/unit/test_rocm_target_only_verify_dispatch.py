"""Exercise target-only verifier registration on mocked and real platforms."""

import runpy
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

REGISTRY = (
    Path(__file__).resolve().parents[3]
    / "python/sglang/kernels/ops/speculative/verify_sampling.py"
)


def module(name, **attributes):
    stub = ModuleType(name)
    stub.__dict__.update(attributes)
    return stub


class TestRocmTargetOnlyVerifyDispatch(unittest.TestCase):
    def test_target_only_kernel_by_architecture(self):
        triton_verifier = object()
        cuda_verifier = object()
        ops = "sglang.kernels.ops.speculative"
        for arch, expected in (
            ("gfx942", triton_verifier),
            ("gfx950", triton_verifier),
            ("gfx90a", None),
            ("cpu", None),
            ("cuda", cuda_verifier),
        ):
            with self.subTest(arch=arch):
                stubs = {
                    "sglang.srt.utils": module(
                        "sglang.srt.utils",
                        is_cuda=lambda: arch == "cuda",
                        is_gfx942_supported=lambda: arch == "gfx942",
                        is_gfx95_supported=lambda: arch == "gfx950",
                        is_hip=lambda: arch.startswith("gfx"),
                        is_musa=lambda: False,
                        is_npu=lambda: False,
                    ),
                    f"{ops}.reject_sampling": module(
                        f"{ops}.reject_sampling",
                        chain_speculative_sampling_triton=object(),
                    ),
                    f"{ops}.sampling": module(
                        f"{ops}.sampling",
                        tree_speculative_sampling_target_only=cuda_verifier,
                    ),
                    f"{ops}.target_only_sampling": module(
                        f"{ops}.target_only_sampling",
                        tree_speculative_sampling_target_only_triton=triton_verifier,
                    ),
                }
                with patch.dict(sys.modules, stubs):
                    registry = runpy.run_path(str(REGISTRY))
                self.assertIs(
                    registry["tree_speculative_sampling_target_only"], expected
                )

    def test_gfx942_device_resolves_triton(self):
        import torch

        from sglang.srt.utils import is_gfx942_supported, is_hip

        if not (is_hip() and torch.cuda.is_available() and is_gfx942_supported()):
            self.skipTest("Requires a gfx942 GPU")

        from sglang.kernels.ops.speculative.target_only_sampling import (
            tree_speculative_sampling_target_only_triton,
        )
        from sglang.kernels.ops.speculative.verify_sampling import (
            tree_speculative_sampling_target_only,
        )

        self.assertIs(
            tree_speculative_sampling_target_only,
            tree_speculative_sampling_target_only_triton,
        )


if __name__ == "__main__":
    unittest.main()
