"""Compare tiled local expert calls with a complete weighted expert reference."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.moe import prefill_moe_tile as tile
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, stage="base-a", runner_config="cpu")


class TestPrefillMoETiling(CustomTestCase):
    def test_uneven_tiles_keep_routes_logits_and_values(self):
        generator = torch.Generator().manual_seed(52)
        inputs = torch.randn(13, 5, generator=generator)
        ids = torch.randint(0, 7, (13, 2), generator=generator)
        weights = torch.rand(13, 2, generator=generator)
        logits = torch.randn(13, 7, generator=generator)
        routes = StandardTopKOutput(weights, ids, logits)
        seen = []

        def expert(values, selected):
            seen.append((len(values), selected.router_logits.clone()))
            scale = (selected.topk_weights * (selected.topk_ids + 1)).sum(1)
            return values * scale[:, None]

        expected = expert(inputs, routes)
        seen.clear()
        actual = tile.tiled_experts(expert, inputs, routes, 4)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        self.assertEqual([size for size, _ in seen], [4, 4, 4, 1])
        torch.testing.assert_close(torch.cat([value for _, value in seen]), logits)

    def test_absent_logits_and_empty_input(self):
        for count in (0, 1, 8):
            with self.subTest(count=count):
                inputs = torch.arange(count * 3, dtype=torch.float32).view(count, 3)
                routes = StandardTopKOutput(
                    torch.ones(count, 1), torch.zeros(count, 1, dtype=torch.int64), None
                )
                actual = tile.tiled_experts(
                    lambda values, _: values + 1, inputs, routes, 4
                )
                torch.testing.assert_close(actual, inputs + 1)

    def test_bad_output_and_tile_size_are_rejected(self):
        inputs = torch.ones(3, 2)
        routes = StandardTopKOutput(
            torch.ones(3, 1), torch.zeros(3, 1, dtype=torch.int64), None
        )
        with self.assertRaises(ValueError):
            tile.tiled_experts(lambda *_: inputs, inputs, routes, 0)
        with self.assertRaises(RuntimeError):
            tile.tiled_experts(lambda values, _: values.double(), inputs, routes, 2)


class TestAutomaticPrefillTiling(CustomTestCase):
    def setUp(self):
        super().setUp()
        with (
            get_parallel().override(moe_ep_size=1, moe_ep_rank=0),
            patch(
                "sglang.srt.layers.moe.token_dispatcher.standard."
                "should_use_flashinfer_cutlass_moe_fp4_allgather",
                return_value=False,
            ),
        ):
            dispatcher = tile.StandardDispatcher(
                SimpleNamespace(
                    runner_backend=None,
                    num_experts=2,
                    num_local_experts=2,
                    num_fused_shared_experts=0,
                )
            )
        self.experts = Mock(
            dispatcher=dispatcher,
            moe_ep_size=1,
            reduce_results=False,
            _dwdp_bound=False,
            intermediate_size_per_partition=2,
        )
        self.layer = SimpleNamespace(
            experts=self.experts, _fuse_shared_experts_inside_sbo=False
        )
        self.inputs = SimpleNamespace(
            shape=(1024, 8),
            dtype=torch.bfloat16,
            device=SimpleNamespace(type="npu"),
            element_size=lambda: 2,
        )
        self.routes = StandardTopKOutput(
            torch.ones(1024, 2), torch.zeros(1024, 2, dtype=torch.int32), None
        )
        self.npu = self.enterContext(patch.object(torch, "npu", create=True))
        self.npu.is_current_stream_capturing.return_value = False
        self.npu.memory_stats.return_value = {
            "reserved_bytes.all.current": 8192,
            "active_bytes.all.current": 4096,
        }
        self.npu.mem_get_info.return_value = (0, 1024**3)
        self.arch = self.enterContext(
            patch.object(tile, "is_npu_arch22", return_value=True)
        )
        self.capture = self.enterContext(
            patch.object(tile, "get_is_capture_mode", return_value=False)
        )
        self.disagg = self.enterContext(patch.object(tile, "get_disagg")).return_value
        self.disagg.disaggregation_mode = "prefill"
        self.lora = self.enterContext(patch.object(tile, "get_lora")).return_value
        self.lora.enable_lora = False
        self.a2a = self.enterContext(
            patch.object(tile, "get_moe_a2a_backend")
        ).return_value
        self.a2a.is_none.return_value = True

    def test_uses_256_rows_only_under_memory_pressure(self):
        # 1024 tokens x 2 routes x 8 BF16 elements, with 4096 bytes of allocator cache.
        required = 1024 * 2 * 8 * 2
        self.npu.mem_get_info.return_value = (required - 4096, 1024**3)
        with patch.object(tile, "tiled_experts") as tiled:
            result = tile.run_prefill_experts(self.layer, self.inputs, self.routes)
            self.assertIs(result, self.experts.return_value)
            self.experts.assert_called_once_with(self.inputs, self.routes)
            tiled.assert_not_called()
            self.npu.mem_get_info.return_value = (required - 4097, 1024**3)
            result = tile.run_prefill_experts(self.layer, self.inputs, self.routes)
            self.assertIs(result, tiled.return_value)
            tiled.assert_called_once_with(self.experts, self.inputs, self.routes, 256)
            self.experts.assert_called_once()

    def test_reusable_blocks_cover_wider_gate_up_projection(self):
        self.experts.intermediate_size_per_partition = 16
        required = 1024 * 2 * (2 * 16) * 2
        self.npu.memory_stats.return_value["reserved_bytes.all.current"] = (
            required + 4096
        )
        self.assertFalse(
            tile.should_tile_prefill_moe(self.layer, self.inputs, self.routes)
        )
        self.npu.mem_get_info.assert_not_called()
        self.npu.memory_stats.return_value["reserved_bytes.all.current"] -= 1
        self.assertTrue(
            tile.should_tile_prefill_moe(self.layer, self.inputs, self.routes)
        )

    def test_missing_allocator_stats_preserve_the_original_call(self):
        self.npu.memory_stats.return_value = {}
        self.assertFalse(
            tile.should_tile_prefill_moe(self.layer, self.inputs, self.routes)
        )
        self.npu.memory_stats.side_effect = RuntimeError(
            "getDeviceStats is unsupported"
        )
        self.assertFalse(
            tile.should_tile_prefill_moe(self.layer, self.inputs, self.routes)
        )
        self.npu.mem_get_info.assert_not_called()

    def test_pressure_and_roomy_paths_match_on_real_cpu_tensors(self):
        rows = 1025
        source = torch.arange(rows * 8).reshape(rows, 8).to(torch.bfloat16)
        routes = StandardTopKOutput(
            torch.ones(rows, 2), torch.zeros(rows, 2, dtype=torch.int32), None
        )
        calls = []

        def expert(inputs, selection):
            calls.append(inputs.shape[0])
            return inputs + selection.topk_weights[:, :1].to(inputs.dtype)

        self.experts.side_effect = expert
        # CPU executes the tensor math. Only hardware identification, allocator
        # counters and stream capture state are substituted.
        with patch.object(
            torch.Tensor, "device", new=property(lambda _: self.inputs.device)
        ):
            self.npu.mem_get_info.return_value = (1024**3, 1024**3)
            roomy = tile.run_prefill_experts(self.layer, source, routes)
            self.assertEqual(calls, [1025])
            calls.clear()
            self.npu.mem_get_info.return_value = (0, 1024**3)
            tight = tile.run_prefill_experts(self.layer, source, routes)
            self.assertEqual(calls, [256, 256, 256, 256, 1])
        torch.testing.assert_close(tight, roomy, rtol=0, atol=0)

    def test_ineligible_paths_do_not_query_the_allocator(self):
        for obj, attr, value in (
            (self.inputs, "shape", (1023, 8)),
            (self.inputs, "device", torch.device("cpu")),
            (self.inputs, "dtype", torch.float16),
            (self.arch, "return_value", False),
            (self.capture, "return_value", True),
            (self.npu.is_current_stream_capturing, "return_value", True),
            (self.disagg, "disaggregation_mode", "decode"),
            (self.lora, "enable_lora", True),
            (self.a2a.is_none, "return_value", False),
            (self.experts, "dispatcher", object()),
            (self.experts.dispatcher, "fp4_allgather", True),
            (self.experts, "moe_ep_size", 2),
            (self.experts, "reduce_results", True),
            (self.experts, "_dwdp_bound", True),
            (self.layer, "_fuse_shared_experts_inside_sbo", True),
        ):
            with self.subTest(attr=attr, value=value), patch.object(obj, attr, value):
                self.assertFalse(
                    tile.should_tile_prefill_moe(self.layer, self.inputs, self.routes)
                )
        with patch.object(tile, "is_in_tc_piecewise_cuda_graph", return_value=True):
            self.assertFalse(
                tile.should_tile_prefill_moe(self.layer, self.inputs, self.routes)
            )
        with patch.object(torch.compiler, "is_compiling", return_value=True):
            self.assertFalse(
                tile.should_tile_prefill_moe(self.layer, self.inputs, self.routes)
            )
        self.experts.dispatcher.register_pre_combine_hook(lambda *args: None)
        self.assertFalse(
            tile.should_tile_prefill_moe(self.layer, self.inputs, self.routes)
        )
        self.npu.memory_stats.assert_not_called()
        self.npu.mem_get_info.assert_not_called()

    def test_routes_must_cover_the_same_rows(self):
        for routes in (
            object(),
            self.routes._replace(topk_ids=self.routes.topk_ids[:16]),
            self.routes._replace(topk_weights=self.routes.topk_weights[:, :1]),
            self.routes._replace(router_logits=torch.zeros(16, 1)),
        ):
            with self.subTest():
                self.assertFalse(
                    tile.should_tile_prefill_moe(self.layer, self.inputs, routes)
                )
        self.npu.memory_stats.assert_not_called()


if __name__ == "__main__":
    unittest.main()
