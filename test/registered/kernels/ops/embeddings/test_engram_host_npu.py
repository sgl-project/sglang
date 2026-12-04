"""ModelSlim INT8 Engram host-shard loading and graph replay on Ascend A2/A3."""

import unittest

import torch

from sglang.srt.arg_groups.engram_config import EngramConfig
from sglang.srt.layers.engram import EngramEmbedding, _e8m0_to_float
from sglang.srt.layers.offloader import create_offloader
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=30, suite="extra-b-test-1-npu-a3")


class _LookupLayer(torch.nn.Module):
    def __init__(self, embed, device):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(1, device=device))
        self.embed = embed

    def forward(self, ids):
        # Expose the storages visible inside OffloaderV1's functional_call.
        rows = self.embed._owned_rows(ids)
        return rows, self.embed.weight, self.embed.scale, self.bias


class TestEngramHostNPU(CustomTestCase):
    def test_graph_lookup_across_host_shards(self):
        bounds = (0, 7, 18)
        rows, dim = bounds[-1], 256
        storage = dict(
            format="int8_sym",
            weight_dtype="I8",
            layout="row_major",
            group_size=32,
            axis=1,
            scale_suffix="scale",
            scale_dtype="F8_E8M0",
            weight_shape=[rows, dim],
            scale_shape=[rows, dim // 32],
        )
        rng = torch.Generator().manual_seed(14)
        weight = torch.randint(-128, 128, (rows, dim), dtype=torch.int8, generator=rng)
        scale = torch.randint(
            120, 132, (rows, dim // 32), dtype=torch.uint8, generator=rng
        )
        # Compare with the same E8M0 scale convention as device-local INT8 lookup.
        weight[0, :64] = torch.tensor([-1, 0, 1, -128], dtype=torch.int8).repeat(16)
        scale[0, :2] = torch.tensor([0, 255], dtype=torch.uint8)
        dense = (
            weight.float() * _e8m0_to_float(scale).repeat_interleave(32, 1)
        ).bfloat16()
        dense = torch.cat((dense, torch.zeros_like(dense[:1])))
        cpu_ids = torch.tensor([[0, -1, 7, 9], [6, 18, 7, 17]])
        # The model slices one Engram layer out of the token/hash-layer tensor.
        ids = torch.empty(2, 2, 4, dtype=torch.int64, device="npu")[:, 1]
        ids.copy_(cpu_ids)
        inputs = EngramConfig.from_dict({"placement": "cpu"})
        with get_context().override_server_args(
            engram_config=inputs, tp_size=2, cpu_offload_gb=1
        ):
            for rank in range(2):
                start, end = bounds[rank : rank + 2]
                with self.subTest(rank=rank), get_parallel().override(tp_rank=rank):
                    embed = EngramEmbedding(rows, dim, 14, bounds, storage=storage)
                    self.addCleanup(embed.npu_host_table.close)
                    layer = _LookupLayer(embed, ids.device)
                    (layer,) = create_offloader().wrap_modules(iter([layer]))
                    self.assertEqual(layer.bias.device.type, "cpu")
                    self.assertEqual(
                        embed.weight.data_ptr(), embed.npu_host_table.weight.data_ptr()
                    )
                    self.assertEqual(
                        embed.scale.data_ptr(), embed.npu_host_table.scale.data_ptr()
                    )
                    embed.weight.weight_loader(embed.weight, weight)
                    embed.scale.weight_loader(
                        embed.scale, scale.view(torch.float8_e8m0fnu)
                    )
                    self.assertTrue(torch.equal(embed.weight, weight[start:end]))
                    self.assertTrue(torch.equal(embed.scale, scale[start:end]))

                    def check(output, indices):
                        unowned = (indices < start) | (indices >= end)
                        expected = dense[indices.masked_fill(unowned, rows)]
                        torch.testing.assert_close(
                            output.cpu(), expected, rtol=0, atol=0, equal_nan=True
                        )

                    # Check each TP contribution before the collective sums both.
                    ids.copy_(cpu_ids)
                    result, live_weight, live_scale, live_bias = layer(ids)
                    self.assertIs(live_weight, embed.weight)
                    self.assertIs(live_scale, embed.scale)
                    self.assertEqual(live_bias.device, ids.device)
                    check(result, cpu_ids)
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph, auto_dispatch_capture=True):
                        out = embed._owned_rows(ids)
                    for shift in (1, 3):
                        next_ids = cpu_ids.roll(shift)
                        ids.copy_(next_ids)
                        graph.replay()
                        check(out, next_ids)
                    del graph


if __name__ == "__main__":
    unittest.main()
