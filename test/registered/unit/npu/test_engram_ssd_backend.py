import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

from sglang.srt.arg_groups.engram_config import EngramConfig
from sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend import (
    NPUCudaGraphBackend,
)
from sglang.srt.hardware_backend.npu.modules import engram_ssd
from sglang.test.test_utils import CustomTestCase


class SsdConfigTest(CustomTestCase):
    def test_valid(self):
        config = EngramConfig.from_dict(self.options())
        self.assertEqual(config.ssd.model_revision, "revision")
        self.assertIsNone(config.pool)

    @staticmethod
    def options():
        return {
            "placement": "ssd",
            "ssd": {
                "manifest": "manifest.json",
                "connection": "connection.json",
                "model_revision": "revision",
            },
        }

    def test_reject_incompatible_routes(self):
        for changes in (
            {"placement": "cpu"},
            {"pool": {}},
            {"replication": "per_node"},
            {"lookup": "all_reduce"},
            {"group_size": 2},
            {"host_uva": True},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                EngramConfig.from_dict(dict(self.options(), **changes))

    def test_required_and_unknown_fields(self):
        for bad in (
            {},
            {"manifest": "m", "connection": "c"},
            {"manifest": "", "connection": "c", "model_revision": "v"},
            {"manifest": "m", "connection": "c", "model_revision": "v", "write": True},
        ):
            with self.subTest(config=bad), self.assertRaises(ValueError):
                EngramConfig.from_dict({"placement": "ssd", "ssd": bad})

    def test_default_route_unchanged(self):
        self.assertEqual(EngramConfig.from_dict({}).placement, "gpu")
        self.assertIsNone(EngramConfig.from_dict({"placement": "cpu"}).ssd)

    def test_chunked_gather_keeps_row_order_and_block_scales(self):
        with tempfile.TemporaryDirectory() as directory:
            manifest = Path(directory) / "manifest.json"
            options = self.options()
            options["ssd"]["manifest"] = str(manifest)
            config = EngramConfig.from_dict(options)
            parallel = SimpleNamespace(dp_size=1, pp_size=1, nnodes=1)
            layout = SimpleNamespace(layer_ids=(5,), num_embeddings=(3,))
            session = Mock(device=torch.device("cpu"), capacity=2)
            with (
                patch.object(engram_ssd, "_SESSION", session),
                patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
                patch(
                    "sglang.srt.runtime_context.get_exec",
                    return_value=SimpleNamespace(
                        offload=SimpleNamespace(engram_config=config)
                    ),
                ),
                patch(
                    "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                    return_value=True,
                ),
            ):
                for dtype, tag in (
                    (torch.int8, "int8"),
                    (torch.float8_e4m3fn, "fp8_e4m3fn"),
                ):
                    with self.subTest(tag=tag):
                        table = dict(
                            layer_id=5,
                            rows=3,
                            row_bytes=64,
                            dtype=tag,
                            offset_bytes=4096,
                        )
                        manifest.write_text(
                            json.dumps(
                                dict(
                                    format="engram_raw_v1",
                                    model_revision="revision",
                                    tables=[table],
                                )
                            )
                        )
                        backend = engram_ssd.NpuEngramSsdBackend(
                            layout, 64, 5, {} if dtype == torch.int8 else None
                        )
                        session.table.assert_called_with(4096, 3, 64)
                        embed = torch.nn.Module()
                        backend.install_params(embed)
                        self.assertTrue(embed.weight.is_meta)
                        codes = (torch.arange(192).reshape(3, 64) % 13 - 6).to(dtype)
                        scales = torch.tensor(
                            [[127, 128], [129, 127], [126, 128]], dtype=torch.uint8
                        )
                        embed.weight.weight_loader(embed.weight, codes)
                        with self.assertRaisesRegex(RuntimeError, "incomplete"):
                            backend.finish_load("embedding")
                        embed.scale.weight_loader(embed.scale, scales)
                        backend.finish_load("embedding")
                        with self.assertRaisesRegex(RuntimeError, "online"):
                            embed.weight.weight_loader(embed.weight, codes)
                        gather = Mock(
                            side_effect=lambda ids: codes.view(torch.uint8)[ids]
                        )
                        session.table.return_value.gather = gather
                        ids = torch.tensor([[2, 0, 2], [1, 0, 2]]).T
                        expected = codes.float() * (
                            2.0 ** (scales.float() - 127)
                        ).repeat_interleave(32, dim=1)
                        torch.testing.assert_close(
                            backend.gather(ids), expected[ids].bfloat16()
                        )
                        self.assertEqual(backend.gather(ids[:0]).shape, (0, 2, 64))
                        self.assertEqual(gather.call_count, 3)

    def test_graph_replay_checks_before_returning_output(self):
        runner = NPUCudaGraphBackend.__new__(NPUCudaGraphBackend)
        runner._decode_runner = None
        graph = Mock()
        runner._graphs = {1: graph}
        runner._outputs = {1: "output"}
        session = Mock()
        session.check.side_effect = RuntimeError("SSD asynchronous error")
        with patch.object(engram_ssd, "_SESSION", session):
            with self.assertRaisesRegex(RuntimeError, "asynchronous"):
                runner.replay(1, None)
            graph.replay.assert_called_once()
            session.check.side_effect = None
            self.assertEqual(runner.replay(1, None), "output")


if __name__ == "__main__":
    unittest.main()
