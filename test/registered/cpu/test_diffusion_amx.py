import unittest
from types import SimpleNamespace
from unittest.mock import patch

import sgl_kernel  # noqa: F401
import torch
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers.attention.backends.amx_attn import (
    AMXATTNImpl,
)
from sglang.multimodal_gen.runtime.layers.attention.selector import (
    _cached_get_attn_backend,
    get_attn_backend,
)
from sglang.multimodal_gen.runtime.layers.linear import (
    ReplicatedLinear,
)
from sglang.multimodal_gen.runtime.layers.quantization import mxfp4
from sglang.multimodal_gen.runtime.layers.quantization.fp8 import (
    Fp8Config,
    input_to_float8,
)
from sglang.multimodal_gen.runtime.models.dits.qwen_image import (
    _split_unquantized_merged_linear,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum
from sglang.multimodal_gen.runtime.platforms.cpu import CpuPlatform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import MXFP4QuantizeUtil, convert_weight, precision
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="extra-test-cpu-intel")

_SELECTOR = "sglang.multimodal_gen.runtime.layers.attention.selector"


class TestCpuAttentionBackendSelection(CustomTestCase):
    """The selector asks the platform once per candidate backend. The CPU
    platform used to answer amx_attn to every question, so a layer whose
    supported set lacks amx_attn failed at startup, an explicit torch_sdpa
    still ran amx_attn, and fp32 layers reached a kernel that only dispatches
    bf16/fp16."""

    def setUp(self) -> None:
        _cached_get_attn_backend.cache_clear()

    def _resolve(
        self,
        *,
        supported: set[AttentionBackendEnum],
        dtype: torch.dtype = torch.bfloat16,
        selected: AttentionBackendEnum | None = None,
    ) -> AttentionBackendEnum:
        with (
            patch(f"{_SELECTOR}.get_global_forced_attn_backend", return_value=None),
            patch(f"{_SELECTOR}.get_component_forced_attn_backend", return_value=None),
            patch(
                f"{_SELECTOR}.get_global_server_args",
                return_value=SimpleNamespace(attention_backend=None),
            ),
            patch(
                "sglang.multimodal_gen.runtime.platforms.current_platform", CpuPlatform
            ),
            patch(
                "sglang.multimodal_gen.runtime.platforms.cpu.cpu_has_amx_support",
                return_value=True,
            ),
        ):
            backend_cls = get_attn_backend(
                128,
                dtype,
                supported_attention_backends=supported,
                selected_attention_backend=selected,
            )
        return backend_cls.get_enum()

    def test_layer_without_amx_attn_falls_back_to_sdpa(self):
        backend = self._resolve(
            supported={AttentionBackendEnum.FA, AttentionBackendEnum.TORCH_SDPA}
        )
        self.assertEqual(backend, AttentionBackendEnum.TORCH_SDPA)

    def test_explicit_sdpa_is_honored(self):
        backend = self._resolve(
            supported={AttentionBackendEnum.TORCH_SDPA, AttentionBackendEnum.AMX_ATTN},
            selected=AttentionBackendEnum.TORCH_SDPA,
        )
        self.assertEqual(backend, AttentionBackendEnum.TORCH_SDPA)

    def test_fp32_layer_uses_sdpa(self):
        backend = self._resolve(
            supported={AttentionBackendEnum.TORCH_SDPA, AttentionBackendEnum.AMX_ATTN},
            dtype=torch.float32,
        )
        self.assertEqual(backend, AttentionBackendEnum.TORCH_SDPA)

    def test_bf16_layer_that_allows_amx_attn_gets_it(self):
        backend = self._resolve(
            supported={AttentionBackendEnum.TORCH_SDPA, AttentionBackendEnum.AMX_ATTN}
        )
        self.assertEqual(backend, AttentionBackendEnum.AMX_ATTN)


class TestAMXAttentionBatch(CustomTestCase):
    def test_every_batch_is_attended(self):
        """forward used to attend only query[0], so a batch of two came back
        as a batch of one."""
        torch.manual_seed(0)
        batch, seqlen, heads, head_size = 2, 64, 4, 64
        query, key, value = (
            torch.randn(batch, seqlen, heads, head_size, dtype=torch.bfloat16)
            for _ in range(3)
        )
        impl = AMXATTNImpl(
            num_heads=heads,
            head_size=head_size,
            causal=False,
            softmax_scale=head_size**-0.5,
        )

        out = impl.forward(query, key, value, attn_metadata=None)

        expected = F.scaled_dot_product_attention(
            query.transpose(1, 2), key.transpose(1, 2), value.transpose(1, 2)
        ).transpose(1, 2)
        tolerance = precision[torch.bfloat16]
        torch.testing.assert_close(out, expected, atol=tolerance, rtol=tolerance)


class TestQwenImagePackedAddedQKV(CustomTestCase):
    def test_split_reads_packed_weight(self):
        """Qwen-Image's lossless path used to slice to_added_qkv.weight by rows
        and run a plain linear per shard. Once AMX packing has run, the weight
        is VNNI-laid-out under an unchanged [N, K] shape and the bias is fp32,
        so that path failed or returned wrong values."""
        torch.manual_seed(0)
        shard_size, in_features = 128, 256
        weight = torch.randn(3 * shard_size, in_features, dtype=torch.bfloat16) * 0.02
        bias = torch.randn(3 * shard_size, dtype=torch.float32) * 0.02
        x = torch.randn(2, 16, in_features, dtype=torch.bfloat16)
        packed_linear = SimpleNamespace(
            weight=torch.ops.sgl_kernel.convert_weight_packed(weight),
            bias=bias,
            output_partition_sizes=[shard_size] * 3,
            use_intel_amx_backend=True,
        )

        shards = _split_unquantized_merged_linear(packed_linear, x)

        expected = F.linear(x.float(), weight.float(), bias).split(shard_size, dim=-1)
        tolerance = precision[torch.bfloat16]
        for shard, expected_shard in zip(shards, expected):
            torch.testing.assert_close(
                shard.float(), expected_shard, atol=tolerance, rtol=tolerance
            )


class TestDiffusionCpuMxfp4(CustomTestCase):
    def test_prequantized_woq_linear(self):
        torch.manual_seed(0)
        weight = torch.randn(64, 128, dtype=torch.bfloat16)
        quantized, scales = MXFP4QuantizeUtil.quantize(weight.float())
        scales = scales.reshape(64, 4)
        quant_config = mxfp4.Mxfp4Config.from_config({"quant_method": "mxfp4"})
        layer = ReplicatedLinear(
            128, 64, bias=False, params_dtype=torch.bfloat16, quant_config=quant_config
        )
        layer.weight.data.copy_(quantized)
        layer.weight_scale.data.copy_(scales)
        layer.quant_method.process_weights_after_loading(layer)

        x = torch.randn(2, 4, 128, dtype=torch.bfloat16)
        actual, _ = layer(x)
        dequantized = MXFP4QuantizeUtil.dequantize(quantized, torch.bfloat16, scales)
        expected = F.linear(x.float(), dequantized.float()).bfloat16()
        torch.testing.assert_close(actual, expected, atol=0.125, rtol=0.02)

    def test_online_woq_linear(self):
        torch.manual_seed(0)
        layer = ReplicatedLinear(
            64, 288, params_dtype=torch.bfloat16, quant_config=mxfp4.Mxfp4Config()
        )
        self.assertIsInstance(layer.quant_method, mxfp4.CPUMxfp4LinearMethod)
        weight = torch.randn(288, 64, dtype=torch.bfloat16)
        weight[0].zero_()
        bias = torch.randn(288, dtype=torch.bfloat16)
        layer.weight.data.copy_(weight)
        layer.bias.data.copy_(bias)
        layer.quant_method.process_weights_after_loading(layer)

        quantized, scales = MXFP4QuantizeUtil.quantize(weight.float())
        dequantized = MXFP4QuantizeUtil.dequantize(quantized, torch.bfloat16, scales)
        x = torch.randn(2, 4, 128, dtype=torch.bfloat16)[..., ::2]
        expected = F.linear(x.float(), dequantized.float(), bias.float()).bfloat16()
        actual, _ = layer(x)
        self.assertEqual(layer.weight.dtype, torch.uint8)
        self.assertEqual(layer.weight_scale.dtype, torch.uint8)
        torch.testing.assert_close(actual, expected, atol=0.125, rtol=0.02)


class TestDiffusionCpuFp8(CustomTestCase):
    def test_online_per_tensor_fp8_uses_cpu_woq(self):
        torch.manual_seed(7)
        n, k = 128, 256
        source_weight = torch.randn(n, k, dtype=torch.bfloat16)
        source_bias = torch.randn(n, dtype=torch.bfloat16)
        layer = ReplicatedLinear(
            k, n, params_dtype=torch.bfloat16, quant_config=Fp8Config()
        )
        layer.weight.data.copy_(source_weight)
        layer.bias.data.copy_(source_bias)

        quantized_weight, weight_scale = input_to_float8(source_weight)
        dequantized_weight = quantized_weight.float() * weight_scale
        layer.quant_method.process_weights_after_loading(layer)

        x = torch.randn(2, 3, k, dtype=torch.bfloat16)
        output, _ = layer(x)
        expected = F.linear(
            x.float(), dequantized_weight.float(), source_bias.float()
        ).bfloat16()
        self.assertTrue(layer.use_intel_amx_backend)
        self.assertEqual(layer.weight_scale.numel(), 1)
        torch.testing.assert_close(output, expected, atol=0.125, rtol=0.02)

    def test_prequantized_blockwise_woq_linear(self):
        torch.manual_seed(6)
        n, k = 128, 256
        source_weight = torch.randn(n, k, dtype=torch.bfloat16)
        weight_fp8, scales, dequantized_weight = convert_weight(
            source_weight, [128, 128], torch.bfloat16
        )
        source_bias = torch.randn(n, dtype=torch.bfloat16)
        with patch(
            "sglang.multimodal_gen.runtime.layers.quantization.fp8.get_tensor_model_parallel_world_size",
            return_value=1,
        ):
            layer = ReplicatedLinear(
                k,
                n,
                params_dtype=torch.bfloat16,
                quant_config=Fp8Config(
                    is_checkpoint_fp8_serialized=True,
                    weight_block_size=[128, 128],
                ),
            )
        layer.weight.data.copy_(weight_fp8)
        layer.weight_scale_inv.data.copy_(scales)
        layer.bias.data.copy_(source_bias)
        layer.quant_method.process_weights_after_loading(layer)

        x = torch.randn(2, 3, k, dtype=torch.bfloat16)
        output, _ = layer(x)
        expected = F.linear(
            x.float(), dequantized_weight.float(), source_bias.float()
        ).bfloat16()
        self.assertEqual(layer.bias.dtype, torch.float32)
        torch.testing.assert_close(output, expected, atol=0.125, rtol=0.02)


if __name__ == "__main__":
    unittest.main()
