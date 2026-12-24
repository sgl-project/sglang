import unittest

from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-a-test-npu")
register_npu_ci(est_time=10, suite="full-test-1-npu-a3", nightly=True)


class TestNpuPleOffloadArgs(CustomTestCase):
    """Startup gate for --ple-offload-backend file with embedding offload disabled.

    [Test Category] Parameter
    [Test Target] --ple-offload-backend; --no-ple-offload-embedding
    """

    def test_file_backend_requires_ple_offload_embedding(self):
        with self.assertRaises(ValueError) as ctx:
            ServerArgs(
                model_path="dummy",
                ple_offload_backend="file",
                ple_offload_embedding=False,
            ).resolve_once()
        self.assertIn(
            "--ple-offload-backend file requires --ple-offload-embedding",
            str(ctx.exception),
        )


if __name__ == "__main__":
    unittest.main()
