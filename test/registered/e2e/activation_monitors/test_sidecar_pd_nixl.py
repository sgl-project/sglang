import unittest

import test_sidecar_pd as _pd

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=240, stage="extra-a", runner_config="2-gpu-large")


class TestSidecarPDNixl(_pd.TestSidecarPD):
    backend = "nixl"


if __name__ == "__main__":
    unittest.main()
