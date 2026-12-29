"""ModelSlim INT8 Engram host-shard loading and graph replay on Ascend A2."""

import os
import unittest
from unittest.mock import DEFAULT, patch

import torch

from sglang.srt.arg_groups.engram_config import EngramConfig
from sglang.srt.constants import GPU_MEMORY_TYPE_WEIGHTS
from sglang.srt.hardware_backend.npu.dsv4 import engram_host_uva
from sglang.srt.layers.engram import EngramEmbedding
from sglang.srt.layers.offloader import create_offloader
from sglang.srt.layers.quantization.modelslim.engram import table_dtype
from sglang.srt.layers.utils.common import e8m0_to_float
from sglang.srt.managers.scheduler_components.weight_updater import (
    _export_static_state,
    _import_static_state,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter
from sglang.test.ascend.test_npu_rl_utils import RL_SERVER_ENV
from sglang.test.test_utils import CustomTestCase


class _LookupLayer(torch.nn.Module):
    def __init__(self, embed, device):
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(1, device=device))
        self.embed = embed

    def forward(self, ids):
        # Expose the storages visible inside OffloaderV1's functional_call.
        rows = self.embed._owned_rows(ids)
        return rows, self.embed.weight, self.embed.scale, self.bias


def _check_lookup_after_resume(_rank):
    saver = TorchMemorySaverAdapter.create(enable=True)
    model = torch.nn.Module()
    with saver.region(GPU_MEMORY_TYPE_WEIGHTS, enable_cpu_backup=False):
        model.table = engram_host_uva.NpuHostInt8Engram(4, 32)
    table = model.table
    try:
        weights = torch.arange(-64, 64, dtype=torch.int8).view(4, 32)
        table.weight.copy_(weights)
        table.scale.fill_(127)  # E8M0 scale of one.
        ids = torch.tensor([3, 0, 2], device="npu")
        expected = weights[[3, 0, 2]].bfloat16()
        weight_bases = table.weight_bases.cpu()
        scale_bases = table.scale_bases.cpu()
        state = _export_static_state(model)
        assert not model.state_dict()
        torch.npu.synchronize()
        saver.pause(GPU_MEMORY_TYPE_WEIGHTS)
        saver.resume(GPU_MEMORY_TYPE_WEIGHTS)
        # A remap may reuse the same physical pages. Force loss of both tables.
        table.weight_bases.zero_()
        table.scale_bases.zero_()
        _import_static_state(model, state)
        # Check before launching a kernel that dereferences these addresses.
        torch.testing.assert_close(table.weight_bases.cpu(), weight_bases)
        torch.testing.assert_close(table.scale_bases.cpu(), scale_bases)
        torch.testing.assert_close(table.lookup(ids, 0).cpu(), expected, rtol=0, atol=0)
    finally:
        table.close()


@unittest.skipUnless(
    hasattr(torch, "npu")
    and torch.npu.is_available()
    and 220 <= torch.npu.get_soc_version() < 230,
    "requires Ascend A2",
)
class TestEngramHostNPU(CustomTestCase):
    def test_lookup_after_weight_resume(self):
        saver = TorchMemorySaverAdapter.create(enable=True)
        with patch.dict(os.environ, RL_SERVER_ENV), saver.configure_subprocess():
            torch.multiprocessing.spawn(_check_lookup_after_resume, nprocs=1)

    def test_partial_mapping_rollback(self):
        """A failed scale mapping preserves its error and allows a selective retry."""
        allocation = engram_host_uva._HostAllocation(torch.device("npu", 0))
        # Keep the one-row backing alive until the rollback and retry are checked.
        backing = allocation.allocate(engram_host_uva._HOST_ALIGNMENT + 1)
        lib = allocation.lib
        with (
            patch.object(engram_host_uva, "_HostAllocation", return_value=allocation),
            patch.object(allocation, "allocate", return_value=backing),
            patch.object(
                lib,
                "aclrtHostGetDevicePointer",
                wraps=lib.aclrtHostGetDevicePointer,
                side_effect=[DEFAULT, 17],
            ),
            patch.object(
                lib,
                "aclrtHostUnregister",
                wraps=lib.aclrtHostUnregister,
                side_effect=[19, DEFAULT],
            ),
            self.assertRaisesRegex(RuntimeError, "aclrtHostGetDevicePointer.*17") as cm,
        ):
            engram_host_uva.NpuHostInt8Engram(1, 32)
        self.assertIn("rc=19", " ".join(cm.exception.__notes__))
        self.assertEqual(
            allocation.registered,
            [backing.data_ptr() + engram_host_uva._HOST_ALIGNMENT],
        )
        allocation.unregister()
        self.assertEqual(allocation.registered, [])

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
        dtype = table_dtype(storage, rows, dim, torch.float8_e4m3fn)
        rng = torch.Generator().manual_seed(14)
        weight = torch.randint(-128, 128, (rows, dim), dtype=torch.int8, generator=rng)
        scale = torch.randint(
            120, 132, (rows, dim // 32), dtype=torch.uint8, generator=rng
        )
        # Compare with the same E8M0 scale convention as device-local INT8 lookup.
        weight[0, :64] = torch.tensor([-1, 0, 1, -128], dtype=torch.int8).repeat(16)
        scale[0, :2] = torch.tensor([0, 255], dtype=torch.uint8)
        dense = (
            weight.float() * e8m0_to_float(scale).repeat_interleave(32, 1)
        ).bfloat16()
        dense = torch.cat((dense, torch.zeros_like(dense[:1])))
        cpu_ids = torch.tensor([[0, -1, 7, 9], [6, 18, 7, 17]])
        # The model slices one Engram layer out of the token/hash-layer tensor.
        ids = torch.empty(2, 2, 4, dtype=torch.int64, device="npu")[:, 1]
        ids.copy_(cpu_ids)
        inputs = EngramConfig.from_dict({"placement": "cpu", "host_uva": True})
        with get_context().override_server_args(
            engram_config=inputs, tp_size=2, cpu_offload_gb=1
        ):
            for rank in range(2):
                start, end = bounds[rank : rank + 2]
                with self.subTest(rank=rank), get_parallel().override(tp_rank=rank):
                    embed = EngramEmbedding(rows, dim, 14, bounds, weight_dtype=dtype)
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
