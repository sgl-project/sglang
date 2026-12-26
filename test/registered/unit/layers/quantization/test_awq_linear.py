import unittest

import torch

from sglang.srt.layers.quantization.awq import (
    AWQConfig,
    AWQLinearMethod,
    AWQLinearScheme,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestAWQLinearWeights(CustomTestCase):
    def _create(self, config, size, partition):
        layer = torch.nn.Module()
        layer.scheme = AWQLinearScheme(config)
        AWQLinearMethod(config).create_weights(
            layer,
            input_size_per_partition=partition,
            output_partition_sizes=[16, 16],
            input_size=size,
            output_size=32,
            params_dtype=torch.float16,
        )
        return layer

    def test_channelwise_one_group_per_output(self):
        """Layers sharing a config must each allocate one row, regardless of K."""
        config = AWQConfig.from_config(
            {"bits": 4, "group_size": -1, "zero_point": True}
        )
        for size in (128, 256):
            layer = self._create(config, size, size)
            self.assertEqual(layer.qweight.shape, (size, 4))
            self.assertEqual(layer.qzeros.shape, (1, 4))
            self.assertEqual(layer.scales.shape, (1, 32))
            self.assertEqual(config.group_size, -1)

    def test_channelwise_rejects_split_input_group(self):
        """A rank holding half of K cannot shard a single row of scales."""
        config = AWQConfig(weight_bits=4, group_size=-1, zero_point=True)
        with self.assertRaisesRegex(ValueError, "input size"):
            self._create(config, 256, 128)

    def test_grouped_partition(self):
        """Ordinary groups may be partitioned only on group boundaries."""
        config = AWQConfig(weight_bits=4, group_size=64, zero_point=True)
        layer = self._create(config, 256, 128)
        self.assertEqual(layer.qzeros.shape, (2, 4))
        self.assertEqual(layer.scales.shape, (2, 32))
        with self.assertRaisesRegex(ValueError, "input size"):
            self._create(config, 192, 96)


if __name__ == "__main__":
    unittest.main()
