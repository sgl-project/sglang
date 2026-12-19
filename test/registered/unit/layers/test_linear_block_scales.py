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
        layer.use_presharded_weights = False
        expected = torch.arange(8, dtype=torch.float32).reshape(4, 2)
        param = BlockQuantScaleParameter(
            data=torch.empty_like(expected),
            input_dim=1,
            output_dim=0,
            weight_loader=layer.weight_loader_v2,
        )
        # Regex-only targets have no global Linear block size. A different
        # Linear default must not override the matched projection either.
        for local, default in ((128, None), (128, 64), (None, 128)):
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
        layer = QKVParallelLinear.__new__(QKVParallelLinear)
        torch.nn.Module.__init__(layer)
        layer.kv_tp_group = None
        layer.total_num_heads = layer.num_heads = 2
        layer.total_num_kv_heads = layer.num_kv_heads = layer.num_kv_head_replicas = 1
        layer.head_size = layer.v_head_size = 128
        self._check_load(layer, {"q": slice(2), "k": slice(2, 3), "v": slice(3, 4)})

    def test_merged(self):
        layer = MergedColumnParallelLinear.__new__(MergedColumnParallelLinear)
        torch.nn.Module.__init__(layer)
        layer.output_sizes = [256, 256]
        self._check_load(layer, {0: slice(2), 1: slice(2, 4)})


if __name__ == "__main__":
    unittest.main()
