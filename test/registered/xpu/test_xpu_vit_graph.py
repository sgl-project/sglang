import copy
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers.models.qwen2_5_vl.configuration_qwen2_5_vl import (
    Qwen2_5_VLVisionConfig,
)

from sglang.srt.configs.qwen3_vl import Qwen3VLVisionConfig
from sglang.srt.entrypoints.engine import _set_envs_and_config
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.xpu.graph_runner.vit_xpu_graph_runner import (
    ViTXpuGraphRunner,
)
from sglang.srt.layers.attention import vision
from sglang.srt.models.qwen2_5_vl import Qwen2_5_VisionTransformer
from sglang.srt.models.qwen3_vl import Qwen3VLMoeVisionModel
from sglang.srt.runtime_context import SpawnRanks, get_parallel, publish
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=20, suite="extra-test-1-gpu-xpu")


def _init_weights(module: torch.nn.Module) -> None:
    torch.manual_seed(42)
    with torch.no_grad():
        for param in module.parameters():
            torch.nn.init.normal_(param, mean=0.0, std=0.02)


class _MockBlock:
    attn = SimpleNamespace(
        qkv_backend_name="xpu_attn",
        num_attention_heads_per_partition=2,
        head_size=4,
    )

    def forward(self, x, cu_seqlens=None, output_ws=None):
        return x


class TestXPUViTGraphUnit(CustomTestCase):
    def test_xpu_vit_graph_keys_and_buffer_ownership(self):
        """Distinct layouts get distinct graphs; capture/replay preserve caller data."""
        runner = ViTXpuGraphRunner(
            SimpleNamespace(
                blocks=[_MockBlock()],
                device=torch.device("cpu"),
                dtype=torch.float32,
                use_data_parallel=True,
            )
        )

        def capture(graph_key, **kwargs):
            # Simulate in-place capture and a static output reused by replay.
            runner.block_input[graph_key].add_(10)
            runner.block_output[graph_key] = runner.block_input[graph_key].clone()
            runner.block_graphs[graph_key] = SimpleNamespace(
                replay=lambda: runner.block_output[graph_key].copy_(
                    runner.block_input[graph_key] + 10
                )
            )

        runner._create_graph = capture
        x = torch.ones(8, 8)
        rotary = torch.zeros(8, 4)
        first_layout = torch.tensor([0, 4, 8], dtype=torch.int32)
        second_layout = torch.tensor([0, 2, 8], dtype=torch.int32)

        with patch.object(
            ViTXpuGraphRunner, "_get_capture_stream", return_value=object()
        ):
            out = runner.run(
                x=x,
                cu_seqlens=first_layout,
                cu_window_seqlens=None,
                position_embeddings=None,
                rotary_pos_emb_cos=rotary,
                rotary_pos_emb_sin=rotary,
            )
            retained = out[:4]
            torch.testing.assert_close(x, torch.ones_like(x))
            torch.testing.assert_close(out, torch.full_like(out, 11))
            later = runner.run(
                x=torch.full_like(x, 2),
                cu_seqlens=first_layout,
                cu_window_seqlens=None,
                position_embeddings=None,
                rotary_pos_emb_cos=rotary,
                rotary_pos_emb_sin=rotary,
            )
            runner.run(
                x=torch.full_like(x, 3),
                cu_seqlens=second_layout,
                cu_window_seqlens=None,
                position_embeddings=None,
                rotary_pos_emb_cos=rotary,
                rotary_pos_emb_sin=rotary,
            )

        torch.testing.assert_close(retained, torch.full_like(retained, 11))
        torch.testing.assert_close(later, torch.full_like(later, 12))
        self.assertEqual(len(runner.block_graphs), 2)
        self.assertEqual(
            {key[1][0] for key in runner.block_graphs}, {(0, 4, 8), (0, 2, 8)}
        )
        self.assertTrue(
            all(ws.shape[0] == x.shape[0] for ws in runner.block_ws.values())
        )

    def test_unsupported_attn_backend_raises(self):
        class _BadBackendBlock:
            attn = SimpleNamespace(
                qkv_backend_name="unsupported_backend",
                num_attention_heads_per_partition=2,
                head_size=4,
            )

            def forward(self, x, cu_seqlens=None, output_ws=None):
                return x

        runner = ViTXpuGraphRunner(
            SimpleNamespace(
                blocks=[_BadBackendBlock()],
                device=torch.device("cpu"),
                dtype=torch.float32,
                use_data_parallel=True,
            )
        )
        graph_key = (8, ((0, 8),))
        runner.cu_full_len[graph_key] = torch.tensor([0, 8], dtype=torch.int32)
        runner.cu_full_len_kk[graph_key] = torch.tensor([8], dtype=torch.int32)
        runner.block_input[graph_key] = torch.zeros(8, 8)
        runner.block_ws[graph_key] = torch.zeros(8, 2, 4)

        with (
            patch.object(
                ViTXpuGraphRunner, "_get_capture_stream", return_value=object()
            ),
            patch("torch.xpu.graph_pool_handle", return_value=object()),
            patch("torch.xpu.current_device", return_value=0),
            patch("torch.xpu.XPUGraph", return_value=object()),
        ):
            with self.assertRaisesRegex(
                RuntimeError, "does not support attention backend"
            ):
                runner._create_graph(graph_key)

    def test_vision_intel_xpu_attention_metadata_fast_paths(self):
        """Both forward_metadata and graph-runner [cu_seqlens, max_seqlen] bypass D2H sync."""
        recorded = []

        def fake_flash_attn(q, k, v, **kwargs):
            recorded.append(kwargs)
            return kwargs.get("out", q)

        def fail_sync(*args, **kwargs):
            raise AssertionError("unexpected D2H sync")

        with (
            patch.object(vision, "_is_xpu", True),
            patch.object(
                vision, "flash_attn_varlen_func", fake_flash_attn, create=True
            ),
            patch.object(vision, "resolve_max_seqlen", fail_sync),
        ):
            attn = vision.VisionIntelXPUAttention()
            q = torch.zeros(8, 2, 4)
            cu = torch.tensor([0, 4, 8], dtype=torch.int32)
            ws = torch.empty_like(q)

            # 1. Graph-runner list fast path with output_ws
            out1 = attn(q, q, q, cu_seqlens=[cu, 4], bsz=1, seq_len=8, output_ws=ws)
            self.assertIs(out1, ws)
            self.assertIs(recorded[-1]["cu_seqlens_q"], cu)
            self.assertEqual(recorded[-1]["max_seqlen_q"], 4)
            self.assertIs(recorded[-1]["out"], ws)

            # 2. Eager precomputed VisionAttentionMetadata fast path
            meta = vision.VisionAttentionMetadata(
                cu_seqlens=cu,
                seq_lens=torch.tensor([4, 4], dtype=torch.int32),
                max_seqlen=4,
            )
            out2 = attn(
                q, q, q, cu_seqlens=None, bsz=1, seq_len=8, forward_metadata=meta
            )
            self.assertIs(out2, q)
            self.assertIs(recorded[-1]["cu_seqlens_q"], cu)
            self.assertEqual(recorded[-1]["max_seqlen_q"], 4)
            self.assertNotIn("out", recorded[-1])


class TestXPUViTGraph(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if not hasattr(torch, "xpu") or not torch.xpu.is_available():
            raise unittest.SkipTest("XPU not available")

        server_args = ServerArgs(
            model_path="openai/whisper-tiny",
            device="xpu",
            attention_backend="intel_xpu",
        )
        server_args.resolve_once()
        _set_envs_and_config(server_args)
        publish(server_args, role="scheduler", ranks=SpawnRanks(world_rank=0, gpu_id=0))

        dummy_group = SimpleNamespace(
            world_size=1,
            rank_in_group=0,
            rank=0,
            ca_comm=None,
            device_group=None,
            is_first_rank=True,
            is_last_rank=True,
        )
        get_parallel().override_permanently(
            tp_group=dummy_group,
            attn_tp_group=dummy_group,
            pp_group=dummy_group,
        )

    def test_qwen2_5_vit_cold_start_and_multi_shape_xpu_graph(self):
        """Cold-start Qwen2.5-VL ViT with SGLANG_VIT_ENABLE_CUDA_GRAPH=1 on CPU->XPU."""
        config = Qwen2_5_VLVisionConfig(
            depth=2,
            embed_dim=128,
            hidden_size=256,
            out_hidden_size=256,
            num_heads=4,
            mlp_ratio=2.0,
            patch_size=14,
            spatial_merge_size=2,
            temporal_patch_size=2,
            window_size=112,
            fullatt_block_indexes=[1],
        )

        with envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(True):
            # Constructed on CPU first, then moved to XPU: must still pick ViTXpuGraphRunner.
            vit_graph = Qwen2_5_VisionTransformer(config).to(
                device="xpu", dtype=torch.bfloat16
            )
            _init_weights(vit_graph)
            self.assertTrue(vit_graph.enable_cg)
            self.assertIsInstance(vit_graph.cuda_graph_runner, ViTXpuGraphRunner)

            vit_eager = copy.deepcopy(vit_graph)
            vit_eager.enable_cg = False
            vit_eager.cuda_graph_runner = None

            x1 = torch.randn(64, 3 * 2 * 14 * 14, device="xpu", dtype=torch.bfloat16)
            grid_thw1 = torch.tensor([[1, 8, 8]], device="xpu", dtype=torch.int32)

            with torch.no_grad():
                # 1. True cold-start XPU graph capture (no prior eager run on vit_graph)
                graph_out1 = vit_graph(x1, grid_thw1)
                eager_out1 = vit_eager(x1, grid_thw1)

                self.assertEqual(graph_out1.shape, (16, 256))
                torch.testing.assert_close(graph_out1, eager_out1, rtol=1e-2, atol=1e-2)
                self.assertEqual(len(vit_graph.cuda_graph_runner.block_graphs), 1)

                # 2. Replay same shape with new pixel values while retaining first output
                retained_out1 = graph_out1.clone()
                x1_alt = torch.randn_like(x1)
                replay_out1 = vit_graph(x1_alt, grid_thw1)
                eager_out1_alt = vit_eager(x1_alt, grid_thw1)
                torch.testing.assert_close(
                    replay_out1, eager_out1_alt, rtol=1e-2, atol=1e-2
                )
                torch.testing.assert_close(graph_out1, retained_out1)
                self.assertEqual(len(vit_graph.cuda_graph_runner.block_graphs), 1)

                # 3. Larger shape creates a 2nd graph, then replaying 1st graph still matches
                x2 = torch.randn(
                    128, 3 * 2 * 14 * 14, device="xpu", dtype=torch.bfloat16
                )
                grid_thw2 = torch.tensor([[1, 16, 8]], device="xpu", dtype=torch.int32)
                graph_out2 = vit_graph(x2, grid_thw2)
                eager_out2 = vit_eager(x2, grid_thw2)

                self.assertEqual(graph_out2.shape, (32, 256))
                torch.testing.assert_close(graph_out2, eager_out2, rtol=1e-2, atol=1e-2)
                self.assertEqual(len(vit_graph.cuda_graph_runner.block_graphs), 2)

                replay_after_grow = vit_graph(x1, grid_thw1)
                torch.testing.assert_close(
                    replay_after_grow, eager_out1, rtol=1e-2, atol=1e-2
                )

    def test_qwen3_vl_deepstack_cold_start_xpu_graph(self):
        """Cold-start Qwen3-VL ViT with DeepStack mergers and output view safety."""
        config = Qwen3VLVisionConfig(
            depth=2,
            hidden_size=256,
            intermediate_size=512,
            num_heads=4,
            in_channels=3,
            patch_size=16,
            spatial_merge_size=2,
            temporal_patch_size=2,
            out_hidden_size=512,
            num_position_embeddings=64,
            deepstack_visual_indexes=[0, 1],
        )

        # Constructed on CPU first, then moved to XPU: graph_runners must be ViTXpuGraphRunner.
        vit_graph = Qwen3VLMoeVisionModel(config, use_data_parallel=True).to(
            device="xpu", dtype=torch.bfloat16
        )
        _init_weights(vit_graph)
        self.assertIsInstance(vit_graph.graph_runners, ViTXpuGraphRunner)

        vit_eager = copy.deepcopy(vit_graph)

        x1 = torch.randn(64, 3 * 2 * 16 * 16, device="xpu", dtype=torch.bfloat16)
        grid_thw1 = torch.tensor([[1, 8, 8]], dtype=torch.int32)

        with torch.no_grad():
            with envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(True):
                graph_out1 = vit_graph(x1, grid_thw1)
            with envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(False):
                eager_out1 = vit_eager(x1, grid_thw1)

            # main_out (512) + 2 deepstack mergers (2 * 512) = 1536
            self.assertEqual(graph_out1.shape, (16, 1536))
            torch.testing.assert_close(graph_out1, eager_out1, rtol=1e-2, atol=1e-2)

            # Retain output reference (simulating embedding_cache) across a subsequent replay
            cached_ref = graph_out1
            x1_next = torch.randn_like(x1)
            with envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(True):
                graph_out_next = vit_graph(x1_next, grid_thw1)
            with envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(False):
                eager_out_next = vit_eager(x1_next, grid_thw1)

            torch.testing.assert_close(
                graph_out_next, eager_out_next, rtol=1e-2, atol=1e-2
            )
            torch.testing.assert_close(cached_ref, eager_out1, rtol=1e-2, atol=1e-2)

            # Non-matching grid size (6x6 vs 8x8 base grid) exercises position
            # embedding interpolation parity between eager and graph paths.
            self.assertFalse(vit_graph.align_corners)
            x_interp = torch.randn(
                36, 3 * 2 * 16 * 16, device="xpu", dtype=torch.bfloat16
            )
            grid_thw_interp = torch.tensor([[1, 6, 6]], dtype=torch.int32)
            with envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(True):
                graph_out_interp = vit_graph(x_interp, grid_thw_interp)
            with envs.SGLANG_VIT_ENABLE_CUDA_GRAPH.override(False):
                eager_out_interp = vit_eager(x_interp, grid_thw_interp)

            self.assertEqual(graph_out_interp.shape, (9, 1536))
            torch.testing.assert_close(
                graph_out_interp, eager_out_interp, rtol=1e-2, atol=1e-2
            )


if __name__ == "__main__":
    unittest.main()
