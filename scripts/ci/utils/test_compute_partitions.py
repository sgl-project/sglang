import unittest

from compute_partitions import _ci_register as ci


class TestColdJitPlacement(unittest.TestCase):
    def test_only_cuda_extra_large_keeps_source_floor(self):
        def order(backend, stage, measured):
            files = [
                ci.CIRegistry(backend, name, cost, stage, "1-gpu-large")
                for name, cost in [("cold", 1500), ("middle", 500), ("slow", 100)]
            ]
            return [f.filename for f in ci.auto_partition(files, 0, 1, measured)]

        times = {"cold": 80, "middle": 600, "slow": 2500}
        self.assertEqual(
            order(ci.HWBackend.CUDA, "extra-a", times), ["slow", "cold", "middle"]
        )
        self.assertEqual(
            order(ci.HWBackend.CUDA, "extra-a", None), ["cold", "middle", "slow"]
        )
        for backend, stage in [
            (ci.HWBackend.CUDA, "base-a"),
            (ci.HWBackend.CPU, "extra-a"),
        ]:
            self.assertEqual(order(backend, stage, times), ["slow", "middle", "cold"])
