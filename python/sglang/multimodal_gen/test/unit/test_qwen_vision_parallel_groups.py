"""Qwen generation projections tested in the diffusion dependency environment."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from sglang.srt.layers.dp_attention import initialize_dp_attention_flags
from sglang.srt.layers.linear import QKVParallelLinear
from sglang.srt.runtime_context import SpawnRanks, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.parallel_groups import parallel_scope, publish, rank_size


class TestQwenGenerationParallelGroups(unittest.TestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def test_native_vision_projection_math_and_reload(self):
        from sglang.multimodal_gen.runtime.layers.attention.selector import (
            global_force_attn_backend_context_manager,
        )
        from sglang.multimodal_gen.runtime.models.encoders.qwen_vl_vision import (
            qwen_vl_vision_attention,
        )
        from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

        # diffusion publishes attn_dp_size=1, so attention TP is the encoder TP
        server = ServerArgs(model_path="dummy", device="cpu", tp_size=4, attn_dp_size=1)
        publish(server, role="test", ranks=SpawnRanks(world_rank=3))
        initialize_dp_attention_flags(server)
        with global_force_attn_backend_context_manager(AttentionBackendEnum.TORCH_SDPA):
            module = qwen_vl_vision_attention(
                SimpleNamespace(hidden_size=32, num_heads=8),
                prefix="visual",
                model_name="Qwen",
                allow_fa3=True,
            )
        self.assertEqual(module.num_attention_heads_per_partition, 2)
        tp = Mock(all_reduce=Mock(side_effect=lambda x: x * 2))
        attn = Mock(all_reduce=Mock(side_effect=AssertionError("wrong group")))
        for layer in (module.qkv_proj, module.proj):
            rank, size = rank_size(layer)
            self.assertEqual((rank, size), (3, 4))
            full = (
                torch.arange(32 * 32, dtype=layer.weight.dtype).reshape(32, 32) / 1024
            )
            bias = torch.arange(32, dtype=layer.weight.dtype) / 64
            qkv = isinstance(layer, QKVParallelLinear)
            with parallel_scope(tp_rank=0, attn_tp_rank=0, attn_dp_rank=0):
                for shard in ("q", "k", "v") if qkv else (None,):
                    args = (shard,) if qkv else ()
                    layer.weight.weight_loader(layer.weight, full, *args)
                    layer.bias.weight_loader(layer.bias, bias, *args)
            weight = (
                torch.cat([full.chunk(size)[rank]] * 3)
                if qkv
                else full.chunk(size, dim=1)[rank]
            )
            expected_bias = torch.cat([bias.chunk(size)[rank]] * 3) if qkv else None
            inputs = (
                torch.arange(2 * weight.shape[1], dtype=weight.dtype).reshape(2, -1)
                / 64
            )
            expected = F.linear(inputs, weight, expected_bias) * (1 if qkv else 2)
            with (
                parallel_scope(tp_group=tp, attn_tp_group=attn),
                # CPU-only math/reload checks use the PyTorch GEMM path.
                patch(
                    "sglang.srt.layers.quantization.unquant._skip_aiter_unquant",
                    True,
                ),
                patch(
                    "sglang.srt.layers.linear.is_allocation_symmetric",
                    return_value=False,
                ),
                patch(
                    "sglang.srt.layers.linear.use_symmetric_memory",
                    return_value=nullcontext(),
                ),
            ):
                torch.testing.assert_close(layer(inputs)[0], expected)
            torch.testing.assert_close(layer.weight, weight, rtol=0, atol=0)
        attn.all_reduce.assert_not_called()
        tp.all_reduce.assert_called_once()

    def test_replicated_vision_projection_keeps_whole_weights_and_reload(self):
        from sglang.multimodal_gen.runtime.layers.attention.selector import (
            global_force_attn_backend_context_manager,
        )
        from sglang.multimodal_gen.runtime.models.encoders.qwen_vl_vision import (
            qwen_vl_vision_attention,
        )
        from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

        server = ServerArgs(model_path="dummy", device="cpu", tp_size=4, attn_dp_size=1)
        publish(server, role="test", ranks=SpawnRanks(world_rank=3))
        initialize_dp_attention_flags(server)
        with global_force_attn_backend_context_manager(AttentionBackendEnum.TORCH_SDPA):
            module = qwen_vl_vision_attention(
                SimpleNamespace(hidden_size=32, num_heads=8),
                prefix="visual",
                model_name="Qwen",
                allow_fa3=True,
                replicated=True,
            )
        # every head stays on this rank, whatever the TP width
        self.assertEqual(module.num_attention_heads_per_partition, 8)
        tp = Mock(all_reduce=Mock(side_effect=AssertionError("replicated reduce")))
        attn = Mock(all_reduce=Mock(side_effect=AssertionError("wrong group")))
        for layer in (module.qkv_proj, module.proj):
            self.assertEqual(rank_size(layer), (0, 1))
            full = (
                torch.arange(32 * 32, dtype=layer.weight.dtype).reshape(32, 32) / 1024
            )
            bias = torch.arange(32, dtype=layer.weight.dtype) / 64
            qkv = isinstance(layer, QKVParallelLinear)
            # the encoder hands each parameter the whole checkpoint tensor; a
            # replicated layer keeps all of it on rank 3 of 4
            with parallel_scope(tp_rank=0, attn_tp_rank=0, attn_dp_rank=0):
                for shard in ("q", "k", "v") if qkv else (None,):
                    args = (shard,) if qkv else ()
                    layer.weight.weight_loader(layer.weight, full, *args)
                    layer.bias.weight_loader(layer.bias, bias, *args)
            weight = torch.cat([full] * 3) if qkv else full
            expected_bias = torch.cat([bias] * 3) if qkv else bias
            inputs = (
                torch.arange(2 * weight.shape[1], dtype=weight.dtype).reshape(2, -1)
                / 64
            )
            with (
                parallel_scope(tp_group=tp, attn_tp_group=attn),
                patch(
                    "sglang.srt.layers.linear.is_allocation_symmetric",
                    return_value=False,
                ),
                patch(
                    "sglang.srt.layers.linear.use_symmetric_memory",
                    return_value=nullcontext(),
                ),
            ):
                torch.testing.assert_close(
                    layer(inputs)[0], F.linear(inputs, weight, expected_bias)
                )
            torch.testing.assert_close(layer.weight, weight, rtol=0, atol=0)
            torch.testing.assert_close(layer.bias, expected_bias, rtol=0, atol=0)
        tp.all_reduce.assert_not_called()
        attn.all_reduce.assert_not_called()

    def test_qwen25_full_attention_keeps_native_backend(self):
        from sglang.multimodal_gen.runtime.models.encoders import (
            qwen2_5vl_vision,
            qwen_vl_vision,
        )

        server = ServerArgs(model_path="dummy", device="cpu", tp_size=1, attn_dp_size=1)
        publish(server, role="test", ranks=SpawnRanks(world_rank=0))
        initialize_dp_attention_flags(server)
        config = SimpleNamespace(
            hidden_size=32, num_heads=8, intermediate_size=64, hidden_act="silu"
        )
        # Switching even the full-attention layers changes Qwen-Image-Edit output.
        with (
            patch.object(qwen_vl_vision, "_vision_qkv_backend") as select,
            patch.object(qwen_vl_vision, "VisionAttention"),
            patch.object(qwen2_5vl_vision, "Qwen2_5_VLMLP"),
        ):
            qwen2_5vl_vision.Qwen2_5VLVisionBlock(config, layer_idx=7)
        self.assertIs(select.call_args.kwargs["allow_fa3"], False)

    def test_hopper_fa3_requires_opt_in_and_supported_dtype(self):
        from sglang.multimodal_gen.runtime.layers.attention.selector import (
            get_attn_backend,
            global_force_attn_backend_context_manager,
        )
        from sglang.multimodal_gen.runtime.models.encoders import qwen_vl_vision
        from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

        server = ServerArgs(model_path="dummy", device="cpu", tp_size=1, attn_dp_size=1)
        publish(server, role="test", ranks=SpawnRanks(world_rank=0))
        kwargs = dict(
            head_dim=4,
            local_heads=8,
            softmax_scale=0.5,
            prefix="visual",
            model_name="Qwen",
        )
        with global_force_attn_backend_context_manager(AttentionBackendEnum.TORCH_SDPA):
            sdpa = get_attn_backend(4, torch.float32)
        chosen = {}
        with (
            patch.object(qwen_vl_vision, "get_attn_backend", return_value=sdpa),
            patch.object(torch, "get_default_dtype", return_value=torch.bfloat16),
        ):
            for hopper in (True, False):
                with patch.object(
                    qwen_vl_vision.current_platform, "is_hopper", return_value=hopper
                ):
                    for allow_fa3 in (True, False):
                        chosen[hopper, allow_fa3] = qwen_vl_vision._vision_qkv_backend(
                            allow_fa3=allow_fa3, **kwargs
                        )
                    # an explicitly forced backend still applies to whole-image layers
                    with global_force_attn_backend_context_manager(
                        AttentionBackendEnum.TORCH_SDPA
                    ):
                        chosen[hopper, "forced"] = qwen_vl_vision._vision_qkv_backend(
                            allow_fa3=True, **kwargs
                        )
                    with patch.object(
                        torch, "get_default_dtype", return_value=torch.float32
                    ):
                        chosen[hopper, "fp32"] = qwen_vl_vision._vision_qkv_backend(
                            allow_fa3=True, **kwargs
                        )
        self.assertEqual(chosen[True, True], "fa3")
        for key in ((True, False), (False, True), (False, False)):
            self.assertIsInstance(chosen[key], qwen_vl_vision._PackedVarlenAttention)
        for hopper in (True, False):
            self.assertIsInstance(
                chosen[hopper, "fp32"], qwen_vl_vision._PackedVarlenAttention
            )
            self.assertIsInstance(
                chosen[hopper, "forced"], qwen_vl_vision._PackedVarlenAttention
            )

    def test_sdpa_fallback_reads_strided_qkv(self):
        from sglang.multimodal_gen.runtime.models.encoders import qwen_vl_vision

        server = ServerArgs(model_path="dummy", device="cpu", tp_size=1, attn_dp_size=1)
        publish(server, role="test", ranks=SpawnRanks(world_rank=0))
        initialize_dp_attention_flags(server)
        # a selected kernel without a packed varlen path, like flashinfer_fa2
        unpacked = Mock(
            supports_packed_varlen=Mock(return_value=False),
            get_enum=Mock(return_value=SimpleNamespace(name="FLASHINFER_FA2")),
        )
        with patch.object(qwen_vl_vision, "get_attn_backend", return_value=unpacked):
            module = qwen_vl_vision.qwen_vl_vision_attention(
                SimpleNamespace(hidden_size=32, num_heads=4),
                prefix="visual",
                model_name="Qwen",
                allow_fa3=True,
            )
        self.assertIsInstance(module.qkv_backend, qwen_vl_vision._StridedSdpaAttention)
        self.assertTrue(module.pass_strided_qkv)

        generator = torch.Generator().manual_seed(0)
        with torch.no_grad():
            for parameter in module.parameters():
                parameter.copy_(torch.randn(parameter.shape, generator=generator) / 8)
        # packed tokens, as the towers pass them
        x = torch.randn(10, 32, generator=generator)
        cu_seqlens = torch.tensor([0, 4, 10], dtype=torch.int32)
        with (
            torch.no_grad(),
            patch(
                "sglang.srt.layers.quantization.unquant._skip_aiter_unquant",
                True,
            ),
            patch(
                "sglang.srt.layers.linear.is_allocation_symmetric",
                return_value=False,
            ),
            patch(
                "sglang.srt.layers.linear.use_symmetric_memory",
                return_value=nullcontext(),
            ),
        ):
            metadata = qwen_vl_vision.PackedSequenceMetadata.from_cu_seqlens(cu_seqlens)
            strided = module(x, forward_metadata=metadata)
            # what VisionAttention hands the "sdpa" string backend: dense copies
            module.pass_strided_qkv = False
            dense = module(x, forward_metadata=metadata)
        self.assertEqual(strided.shape, x.shape)
        torch.testing.assert_close(strided, dense, rtol=0, atol=0)
