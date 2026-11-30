"""No decode projection kernel is built by a forward.

``prebuild_decode_projection`` runs at model construction and must leave
nothing to compile: a JIT or Triton build inside a forward stalls the first
requests of a server for seconds. After the prebuild, every row count 1..256
goes through every entry point with ``load_jit`` wrapped and the Triton cache
directory watched; both must stay untouched.
"""

import os
import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=300, stage="base-b", runner_config="1-gpu-large")


def _is_sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0)


def _triton_cache_files() -> set:
    root = os.environ.get("TRITON_CACHE_DIR") or os.path.join(
        os.path.expanduser("~"), ".triton", "cache"
    )
    return {
        os.path.join(folder, name)
        for folder, _, names in os.walk(root)
        for name in names
    }


@unittest.skipIf(not _is_sm90(), "decode projection kernels require an SM90 GPU")
class TestNoBuildAfterConstruction(CustomTestCase):
    def test_decode_projection_entry_points_build_nothing(self):
        import sglang.kernels.ops.gemm.decode_projection as dp

        if not dp.decode_projection_supported(torch.cuda.current_device()):
            self.skipTest("the kernels' tables were recorded for another SM count")
        # The server sets this for the model before it is built (model_runner.py).
        precision = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("high")
        self.addCleanup(torch.set_float32_matmul_precision, precision)

        self.assertTrue(dp.prebuild_decode_projection())
        torch.cuda.synchronize()
        files_before = _triton_cache_files()
        loads = []
        real_load_jit = dp.load_jit

        def counted_load_jit(*args, **kwargs):
            loads.append(args)
            return real_load_jit(*args, **kwargs)

        generator = torch.Generator(device="cuda").manual_seed(1117)

        def normal(rows, cols, dtype=torch.bfloat16):
            return torch.randn(rows, cols, generator=generator, device="cuda").to(dtype)

        taken = {"dense": 0, "slice": 0, "router": 0, "split2": 0}
        with patch.object(dp, "load_jit", counted_load_jit):
            for n, k in sorted(dp.DENSE_SHAPES):
                weight = normal(n, k)
                for m in range(1, 257):
                    x = normal(m, k)
                    taken["dense"] += dp.decode_dense(x, weight, None) is not None
                    if {n, k} == {4096, 8192}:
                        for rank in (0, 7):
                            out = dp.decode_dense_slice(x, weight, rank, 8)
                            taken["slice"] += out is not None
            router = normal(256, 8192, torch.float32)
            hi, lo = normal(8192, 256), normal(8192, 256)
            for m in range(1, 257):
                out = dp.decode_router(normal(m, 8192, torch.float32), router)
                taken["router"] += out is not None
                out = dp.decode_router_split2(normal(m, 8192), hi, lo)
                taken["split2"] += out is not None
            torch.cuda.synchronize()
        print(f"calls taken after the prebuild: {taken}")
        # Guards against a vacuous pass: the calls must really run kernels.
        self.assertEqual((taken["router"], taken["split2"]), (7, 248))
        self.assertGreater(taken["dense"], 0)
        self.assertGreater(taken["slice"], 0)
        self.assertEqual(loads, [], "load_jit called by a forward")
        new_files = sorted(_triton_cache_files() - files_before)
        self.assertEqual(new_files, [], "Triton compiled inside a forward")


if __name__ == "__main__":
    unittest.main()
