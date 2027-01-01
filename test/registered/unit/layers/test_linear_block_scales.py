"""Block scales for fused and separate tensors in mixed-precision checkpoints."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.linear import MergedColumnParallelLinear, QKVParallelLinear
from sglang.srt.layers.parameter import BlockQuantScaleParameter
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestLinearBlockScales(CustomTestCase):
    def _check_load(self, layer, shards):
        expected = torch.arange(8, dtype=torch.float32).reshape(4, 2)
        param = BlockQuantScaleParameter(
            data=torch.empty_like(expected),
            input_dim=1,
            output_dim=0,
            weight_loader=layer.weight_loader_v2,
        )
        # Regex-only targets have no global Linear block size. A different
        # Linear default must not override the matched projection either.
        # A larger default can leave scale rows unwritten without raising.
        for local, default in ((128, None), (128, 64), (128, 256), (None, 128)):
            layer.weight_block_size = [local, 128] if local else None
            config = SimpleNamespace(
                weight_block_size=[default, 128] if default else None
            )
            layer.quant_method = SimpleNamespace(quant_config=config)
            for fused in (True, False):
                with self.subTest(local=local, default=default, fused=fused):
                    param.data.fill_(-1)
                    if fused:
                        layer.weight_loader_v2(param, expected)
                    else:
                        for key, rows in shards.items():
                            layer.weight_loader_v2(param, expected[rows], key)
                    torch.testing.assert_close(param.data, expected)

    def test_qkv(self):
        for v_head_size in (128, 96):
            layer = QKVParallelLinear(
                hidden_size=256,
                head_size=128,
                total_num_heads=2,
                total_num_kv_heads=1,
                v_head_size=v_head_size,
                bias=False,
                parallel_group="replicated",
            )
            with self.subTest(v_head_size=v_head_size):
                self._check_load(
                    layer, {"q": slice(2), "k": slice(2, 3), "v": slice(3, 4)}
                )

    def test_merged(self):
        layer = MergedColumnParallelLinear(
            256, [256, 256], bias=False, parallel_group="replicated"
        )
        self._check_load(layer, {0: slice(2), 1: slice(2, 4)})


if __name__ == "__main__":
    unittest.main()
