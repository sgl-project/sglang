"""EngramEmbedding host tables under the presharded loader's meta pass. CPU only."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
from sglang.srt.arg_groups.engram_config import (
    EngramConfig,
    EngramLookup,
    EngramPlacement,
    EngramReplication,
)
from sglang.srt.layers import engram as engram_mod
from sglang.srt.layers.engram import EngramEmbedding
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestEngramMetaHostTable(CustomTestCase):
    def _build_under_meta(
        self, replication: str, weight_dtype: torch.dtype
    ) -> EngramEmbedding:
        config = EngramConfig(
            placement=EngramPlacement.CPU,
            replication=replication,
            lookup=EngramLookup.ALL_REDUCE,
        )
        with (
            mock.patch.object(
                engram_mod,
                "get_parallel",
                return_value=SimpleNamespace(tp_size=2, tp_rank=0, tp_group=None),
            ),
            mock.patch.object(engram_mod, "resolve_engram_config", return_value=config),
            # The real table mmaps and cudaHostRegisters the rows for the process.
            mock.patch.object(
                engram_mod, "_HostTable", side_effect=AssertionError("host table")
            ),
            torch.device("meta"),
        ):
            return EngramEmbedding(
                num_embeddings=1024,
                dim=256,
                layer_id=0,
                column_bounds=(0, 256, 512, 768, 1024),
                weight_dtype=weight_dtype,
            )

    def test_per_rank_fp8_table_is_meta(self):
        emb = self._build_under_meta(EngramReplication.NONE, torch.float8_e4m3fn)
        self.assertIsNone(emb.host_table)
        self.assertTrue(emb.weight.is_meta and emb.scale.is_meta)
        self.assertEqual(tuple(emb.weight.shape), (512, 256))
        self.assertEqual(emb.weight.dtype, torch.float8_e4m3fn)
        self.assertEqual(tuple(emb.scale.shape), (512, 256 // FP8_BLOCK_SIZE))
        self.assertEqual(emb.scale.dtype, torch.float8_e8m0fnu)

    def test_per_node_mxfp4_table_is_meta(self):
        emb = self._build_under_meta(EngramReplication.PER_NODE, torch.uint8)
        self.assertIsNone(emb.host_table)
        self.assertTrue(emb.weight.is_meta and emb.scale.is_meta)
        self.assertEqual(tuple(emb.weight.shape), (1024, 128))
        self.assertEqual(emb.weight.dtype, torch.uint8)
        self.assertEqual(tuple(emb.scale.shape), (1024, 256 // FP8_BLOCK_SIZE))


if __name__ == "__main__":
    unittest.main()
