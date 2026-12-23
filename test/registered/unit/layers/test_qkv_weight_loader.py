"""A fused local QKV checkpoint should not be sharded a second time."""

import unittest

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.linear import QKVParallelLinear
from sglang.srt.layers.parameter import ModelWeightParameter
from sglang.srt.runtime_context import SpawnRanks, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.parallel_groups import publish

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestPreshardedQKV(CustomTestCase):
    def test_local_fused_weight_and_shape_check(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(model_path="dummy", device="cpu", tp_size=4),
            role="test",
            ranks=SpawnRanks(world_rank=3),
        )
        layer = QKVParallelLinear(8, 2, 8, 2, bias=False, load_presharded_attn=True)
        # Two local Q heads and one replicated head each for K and V.
        local = torch.arange(64, dtype=torch.float32).view(8, 8)
        v2 = ModelWeightParameter(
            data=torch.empty_like(local),
            input_dim=1,
            output_dim=0,
            weight_loader=layer.weight_loader_v2,
        )
        for loader, param in (
            (layer.weight_loader, layer.weight),
            (layer.weight_loader_v2, v2),
        ):
            with self.subTest(loader=loader.__name__):
                loader(param, local)
                torch.testing.assert_close(param, local)
                with self.assertRaisesRegex(ValueError, "pre-sharded QKV"):
                    loader(param, local[:1])
                torch.testing.assert_close(param, local)


if __name__ == "__main__":
    unittest.main()
