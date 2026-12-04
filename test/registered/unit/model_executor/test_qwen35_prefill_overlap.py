import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.models import qwen35_gdn_ar1_overlap as gdn
from sglang.srt.models import qwen35_moe_ar2_overlap as moe
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestQwen35PrefillOverlap(CustomTestCase):
    def test_tp4_gdn_checks_the_exact_requested_partition(self):
        whole = torch.empty((8192, 2048), device="meta", dtype=torch.bfloat16)
        resolve = Mock(return_value=None)
        group = SimpleNamespace(
            world_size=4, _resolve_outplace_all_reduce_method=resolve
        )
        projection = SimpleNamespace(tp_group=group, reduce_results=False, bias=None)
        layer = SimpleNamespace(
            linear_attn=SimpleNamespace(
                attn_tp_size=4,
                num_v_heads=32,
                num_k_heads=16,
                head_k_dim=128,
                head_v_dim=128,
                out_proj=projection,
            ),
            attn_boundary=SimpleNamespace(
                can_finish_completed_attention_sum=Mock(return_value=True)
            ),
        )
        layers = [layer] * 30
        with patch.object(gdn, "supports_output_projection", return_value=True):
            self.assertEqual(
                gdn.capture_partition(layers, None, group, whole, "pynccl"), 4096
            )
            self.assertEqual(resolve.call_args.args[0].shape[0], 4096)
            resolve.reset_mock()
            self.assertEqual(
                gdn.capture_partition(
                    layers, None, group, whole, "pynccl", requested_rows=2048
                ),
                2048,
            )
            self.assertEqual(resolve.call_count, 1)
            self.assertEqual(resolve.call_args.args[0].shape[0], 2048)
            resolve.reset_mock()
            resolve.return_value = "pcie_ipc"
            self.assertIsNone(
                gdn.capture_partition(
                    layers, None, group, whole, "pynccl", requested_rows=2048
                )
            )
            self.assertEqual(resolve.call_count, 1)
            self.assertEqual(resolve.call_args.args[0].shape[0], 2048)

    def test_graph_keys_distinguish_explicit_partitions(self):
        for route, partition in (
            ("qwen35_ar1_parallel_ar2_parallel_4096", (True, None, 4096)),
            ("qwen35_ar1_parallel_2048_ar2_parallel_4096", (True, 2048, 4096)),
            ("qwen35_ar1_parallel_4096_ar2_parallel_4096", (True, 4096, 4096)),
            ("qwen35_ar1_parallel_ar2_parallel_2048", (True, None, 2048)),
            ("qwen35_ar1_parallel_2048", (True, 2048, None)),
            ("qwen35_ar2_parallel_2048", (False, None, 2048)),
        ):
            self.assertTrue(moe.owns_variant(route))
            self.assertEqual(moe._VARIANTS[route], partition)
        self.assertFalse(moe.owns_variant("qwen35_ar2_serial_4096"))

    def test_ar2_checks_the_transport_at_every_segment_offset(self):
        whole = torch.empty((8192, 2048), device="meta", dtype=torch.bfloat16)
        probes = []

        def resolve(value):
            rows = value.shape[0]
            offset = value.storage_offset() // whole.shape[1]
            probes.append((rows, offset))
            return "pcie_ipc" if offset == 6144 else None

        group = SimpleNamespace(
            world_size=4, _resolve_outplace_all_reduce_method=resolve
        )
        layers = [object()] * 40
        with (
            patch.object(moe, "post_experts_sum_is_one_all_reduce", return_value=True),
            patch.object(moe, "post_experts_reduction_group", return_value=group),
            patch.object(moe, "_layer_checks", return_value={}),
        ):
            self.assertEqual(
                moe.graph_rejection(layers, None, group, whole, "pynccl", (2048,) * 4),
                ["segment_route"],
            )
        self.assertEqual(
            probes, [(8192, 0), (2048, 0), (2048, 2048), (2048, 4096), (2048, 6144)]
        )


if __name__ == "__main__":
    unittest.main()
