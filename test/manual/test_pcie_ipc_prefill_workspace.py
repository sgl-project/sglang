"""Targeted checks for the optional Qwen3.5 BF16 PCIe IPC workspace."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.distributed.device_communicators import pcie_ipc_ar


class TestPrefillWorkspace(unittest.TestCase):
    def test_missing_graph_configuration_preserves_small_message_tuning(self):
        with patch.object(
            pcie_ipc_ar, "prefill_overlap_graph_config", return_value=None
        ):
            sizes = pcie_ipc_ar._tune_batches(8192)
            self.assertNotIn(4096, sizes)
            self.assertIn(8192, sizes)

    def test_public_switch_prepares_only_qualified_qwen35_tp2_rows(self):
        graph = SimpleNamespace(enable_tp_chunk_overlap_prefill=True)
        config = SimpleNamespace(
            hf_config=SimpleNamespace(
                architectures=["Qwen3_5MoeForConditionalGeneration"]
            ),
            hf_text_config=SimpleNamespace(
                model_type="qwen3_5_moe_text", hidden_size=2048, num_hidden_layers=40
            ),
        )
        with (
            patch(
                "sglang.srt.runtime_context.get_exec",
                return_value=SimpleNamespace(graph=graph),
            ),
            patch(
                "sglang.srt.runtime_context.process_model_config", return_value=config
            ),
        ):
            self.assertTrue({2048, 4096}.issubset(pcie_ipc_ar._tune_batches(8192, 2)))
            self.assertNotIn(2048, pcie_ipc_ar._tune_batches(8192, 4))
            config.hf_text_config.hidden_size = 4096
            self.assertNotIn(2048, pcie_ipc_ar._tune_batches(8192, 2))
            graph.enable_tp_chunk_overlap_prefill = False
            self.assertNotIn(2048, pcie_ipc_ar._tune_batches(8192, 2))
            config.hf_text_config.hidden_size = 2048
            graph.enable_tp_chunk_overlap_prefill = True
            for capacity in (1024, 4096, 8192):
                sizes = pcie_ipc_ar._tune_batches(capacity, 2)
                self.assertIn(capacity, sizes)
                self.assertEqual(2048 in sizes, capacity >= 2048)
                self.assertTrue(all(0 < size <= capacity for size in sizes))


if __name__ == "__main__":
    unittest.main()
