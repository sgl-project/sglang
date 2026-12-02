import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.quantization import moe_wna16
from sglang.srt.layers.quantization.moe_wna16 import MoeWNA16Config, MoeWNA16Method
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

HIDDEN_SIZE = 128
GROUP_SIZE = 64


class TestMoeWNA16WeightLoader(CustomTestCase):
    def setUp(self):
        parallel = SimpleNamespace(tp_group=SimpleNamespace(device=torch.device("cpu")))
        self.enterContext(
            patch.object(moe_wna16, "get_parallel", return_value=parallel)
        )
        self.load_shard = Mock()

    def _create_layer(self, weight_bits, tp_size=1, tp_rank=0, shard_size=64):
        config = MoeWNA16Config.from_config(
            {
                "quant_method": "gptq",
                "bits": weight_bits,
                "group_size": GROUP_SIZE,
                "sym": False,
            }
        )
        layer = torch.nn.Module()
        layer.moe_tp_size = tp_size
        layer.moe_tp_rank = tp_rank
        layer.intermediate_size_per_partition = shard_size
        layer.num_local_experts = 1
        layer.uses_expert_location = False
        layer._map_global_expert_id_to_local_expert_id = lambda expert_id: expert_id
        MoeWNA16Method(config).create_weights(
            layer,
            num_experts=1,
            hidden_size=HIDDEN_SIZE,
            intermediate_size_per_partition=shard_size,
            params_dtype=torch.float32,
            weight_loader=self.load_shard,
        )
        return layer

    def _assert_qzero_shards(self, param, w1, w3, expected_w1, expected_w3):
        split = expected_w1.size(0)
        param.weight_loader(param, w1, "w13_qzeros", "w1", 0)
        torch.testing.assert_close(param[0, :split], expected_w1)
        torch.testing.assert_close(param[0, split:], torch.zeros_like(expected_w3))

        param.weight_loader(param, w3, "w13_qzeros", "w3", 0)
        torch.testing.assert_close(param[0, :split], expected_w1)
        torch.testing.assert_close(param[0, split:], expected_w3)

    def test_gptq_int8_qzeros_load_both_projections_on_each_tp_rank(self):
        """Each 8-bit zero point occupies a byte, so each projection needs a full shard."""
        shard_size = 64
        for tp_size in (1, 2):
            width = shard_size * tp_size
            groups = HIDDEN_SIZE // GROUP_SIZE
            w1_bytes = torch.arange(groups * width, dtype=torch.uint8).reshape(
                groups, width
            )
            w1 = w1_bytes.view(torch.int32)
            w3 = (w1_bytes + 17).view(torch.int32)
            for rank in range(tp_size):
                with self.subTest(tp_size=tp_size, rank=rank):
                    layer = self._create_layer(8, tp_size, rank, shard_size)
                    shard = slice(rank * shard_size, (rank + 1) * shard_size)
                    self._assert_qzero_shards(
                        layer.w13_qzeros,
                        w1,
                        w3,
                        w1.view(torch.uint8).T[shard] + 1,
                        w3.view(torch.uint8).T[shard] + 1,
                    )

    def test_gptq_int4_qzeros_load_both_projections_into_half_shards(self):
        layer = self._create_layer(4)
        shard_size = layer.intermediate_size_per_partition
        groups = HIDDEN_SIZE // GROUP_SIZE
        w1 = torch.full((groups, shard_size // 8), 0x10101010, dtype=torch.int32)
        w3 = torch.full_like(w1, 0x32323232)
        shape = (shard_size // 2, groups)
        self._assert_qzero_shards(
            layer.w13_qzeros,
            w1,
            w3,
            torch.full(shape, 0x21, dtype=torch.uint8),
            torch.full(shape, 0x43, dtype=torch.uint8),
        )

    def test_scales_bypass_repeat_when_group_size_is_unchanged(self):
        """Aligned groups forward the transposed scales without a repeat-by-one copy."""
        layer = self._create_layer(4)
        self.assertEqual(layer.group_size_div_factor, 1)
        param = layer.w13_scales
        scales = torch.arange(128, dtype=torch.float32).reshape(2, 64)
        with patch.object(torch.Tensor, "repeat_interleave") as repeat:
            param.weight_loader(param, scales, "w13_scales", "w1", 0)
        repeat.assert_not_called()
        self.load_shard.assert_called_once()
        torch.testing.assert_close(self.load_shard.call_args.args[1], scales.T)

    def test_scales_and_qzeros_repeat_when_group_size_is_halved(self):
        layer = self._create_layer(4, shard_size=32)
        self.assertEqual(layer.group_size_div_factor, 2)
        source_groups = [0, 0, 1, 1]

        param = layer.w13_scales
        scales = torch.arange(64, dtype=torch.float32).reshape(2, 32)
        param.weight_loader(param, scales, "w13_scales", "w1", 0)
        self.load_shard.assert_called_once()
        torch.testing.assert_close(
            self.load_shard.call_args.args[1], scales.T[:, source_groups]
        )

        param = layer.w13_qzeros
        qzeros = torch.tensor([[0x10101010] * 4, [0x32323232] * 4], dtype=torch.int32)
        param.weight_loader(param, qzeros, "w13_qzeros", "w1", 0)
        expected = torch.tensor([0x21, 0x21, 0x43, 0x43], dtype=torch.uint8)
        torch.testing.assert_close(param[0, :16], expected.expand(16, -1))


if __name__ == "__main__":
    unittest.main()
