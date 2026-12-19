import subprocess
import sys
import unittest
from textwrap import dedent

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestCudaIpcCpuReductions(unittest.TestCase):
    def test_non_cuda_tensor_round_trip_after_patch(self):
        script = dedent(
            """
            import pickle
            from multiprocessing.reduction import ForkingPickler

            import torch

            from sglang.srt.utils.patch_torch import (
                monkey_patch_torch_reductions,
            )

            monkey_patch_torch_reductions()
            tensor = torch.arange(12).reshape(3, 4).t()
            restored = pickle.loads(ForkingPickler.dumps(tensor))
            torch.testing.assert_close(restored, tensor)
            assert restored.device == tensor.device
            assert restored.dtype == tensor.dtype
            assert restored.stride() == tensor.stride()

            meta = torch.empty(
                (2, 3),
                device="meta",
                requires_grad=True,
            )
            restored_meta = pickle.loads(ForkingPickler.dumps(meta))
            assert restored_meta.device == meta.device
            assert restored_meta.shape == meta.shape
            assert restored_meta.dtype == meta.dtype
            assert restored_meta.requires_grad == meta.requires_grad
            """
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=60,
        )
        self.assertEqual(
            result.returncode,
            0,
            result.stdout + result.stderr,
        )


if __name__ == "__main__":
    unittest.main()
