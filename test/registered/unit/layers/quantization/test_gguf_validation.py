"""CPU regression tests for GGUF load-time validation (sglang#55360).

Unsupported quant types (e.g. TQ1_0) and malformed packed weights used to
be accepted at load time and only fail at the first forward pass. These
tests construct fake layers/tensors directly, so no GPU or GGUF checkpoint
is needed.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import gguf
import torch
from gguf import GGMLQuantizationType as WT
from sglang.srt.layers.quantization import gguf as gguf_runtime
from sglang.srt.layers.quantization.gguf import (
    GGUFConfig,
    GGUFLinearMethod,
    GGUFMoEMethod,
    apply_gguf_embedding,
    dequantize_gguf_weight,
    fused_moe_gguf,
    fused_mul_mat_gguf,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _packed_bytes(cols: int, quant_type: int) -> int:
    block_size, type_size = gguf.GGML_QUANT_SIZES[int(quant_type)]
    assert cols % block_size == 0
    return cols // block_size * type_size


def _bytes_for_materialization(cols: int, quant_type: int) -> int:
    """Packed byte width for a fake materialized weight.

    Unsupported types (TQ1_0, enum holes) have no meaningful width; any
    width works because type validation rejects them before shape checks.
    """
    try:
        block_size, type_size = gguf.GGML_QUANT_SIZES[int(quant_type)]
    except KeyError:
        return 18
    return max(cols // block_size * type_size, type_size)


class _GgufLayerMixin:
    @staticmethod
    def _linear_layer(
        method,
        *,
        scalar_type=int(WT.Q4_0),
        shard_types=None,
        input_cols=64,
    ):
        layer = torch.nn.Module()
        method.create_weights(
            layer,
            input_size_per_partition=input_cols,
            output_partition_sizes=[32, 32, 32],
            input_size=input_cols,
            output_size=96,
            params_dtype=torch.float16,
        )
        layer.qweight_type.weight_type = scalar_type
        for idx, t in (shard_types or {}).items():
            layer.qweight_type.shard_weight_type[idx] = t
        return layer

    @staticmethod
    def _merged_shards(layer, *, quant_type=int(WT.Q4_0), input_cols=64):
        for shard in ("q", "k", "v"):
            data = torch.zeros(
                32, _packed_bytes(input_cols, quant_type), dtype=torch.uint8
            )
            layer.qweight.shard_id.append(shard)
            layer.qweight.shard_id_map[shard] = len(layer.qweight.data_container)
            layer.qweight.data_container.append(data)

    @staticmethod
    def _materialize(layer, param_name, shape, dtype=torch.uint8):
        param = getattr(layer, param_name)
        data = torch.zeros(shape, dtype=dtype)
        param.materialize(tuple(data.shape), dtype=data.dtype)
        param.data.copy_(data)
        return data

    @staticmethod
    def _moe_layer(
        method,
        *,
        w13_type=int(WT.Q4_0),
        w2_type=int(WT.Q4_0),
        hidden_size=64,
        intermediate_size=32,
        num_experts=2,
    ):
        layer = torch.nn.Module()
        method.create_weights(
            layer,
            num_experts=num_experts,
            hidden_size=hidden_size,
            intermediate_size_per_partition=intermediate_size,
            params_dtype=torch.float16,
        )
        layer.w13_qweight_type.weight_type = w13_type
        layer.w2_qweight_type.weight_type = w2_type
        _GgufLayerMixin._materialize(
            layer,
            "w13_qweight",
            (
                num_experts,
                2 * intermediate_size,
                _bytes_for_materialization(hidden_size, w13_type),
            ),
        )
        _GgufLayerMixin._materialize(
            layer,
            "w2_qweight",
            (
                num_experts,
                hidden_size,
                _bytes_for_materialization(intermediate_size, w2_type),
            ),
        )
        return layer


class TestGgufMoEValidation(unittest.TestCase, _GgufLayerMixin):
    def test_tq1_0_rejected_at_load(self):
        method = GGUFMoEMethod(GGUFConfig())
        layer = self._moe_layer(method, w13_type=34, w2_type=34)
        with self.assertRaisesRegex(ValueError, "Unsupported GGUF"):
            method.process_weights_after_loading(layer)

    def test_enum_hole_rejected_at_load(self):
        method = GGUFMoEMethod(GGUFConfig())
        for hole in (4, 5, 31, 32, 33, 36, 37, 38):
            with self.subTest(hole=hole):
                layer = self._moe_layer(method, w13_type=hole)
                with self.assertRaisesRegex(ValueError, "not a valid ggml_type"):
                    method.process_weights_after_loading(layer)

    def test_q8_1_w13_with_mmq_w2_rejected(self):
        # Q8_1 is in MMQ_QUANT_TYPES but ggml_moe_get_block_size returns 0
        # for it, so the >64-token MMQ branch would fail inside
        # moe_align_block_size. Fail fast at load instead.
        method = GGUFMoEMethod(GGUFConfig())
        layer = self._moe_layer(method, w13_type=int(WT.Q8_1), w2_type=int(WT.Q4_0))
        with self.assertRaisesRegex(ValueError, "no MMQ block size"):
            method.process_weights_after_loading(layer)

    def test_q8_1_w13_with_non_mmq_w2_accepted(self):
        # The MMQ branch needs both types in MMQ_QUANT_TYPES; with a
        # non-MMQ w2 type the MMVQ path is used instead.
        method = GGUFMoEMethod(GGUFConfig())
        layer = self._moe_layer(
            method,
            w13_type=int(WT.Q8_1),
            w2_type=int(WT.IQ4_NL),
            hidden_size=256,
            intermediate_size=256,
        )
        method.process_weights_after_loading(layer)

    def test_truncated_w13_bytes_rejected(self):
        method = GGUFMoEMethod(GGUFConfig())
        layer = self._moe_layer(method)
        layer.w13_qweight.data = torch.zeros(2, 64, 35, dtype=torch.uint8)
        with self.assertRaisesRegex(ValueError, "not a whole number"):
            method.process_weights_after_loading(layer)

    def test_w2_dequant_cols_mismatch_rejected(self):
        method = GGUFMoEMethod(GGUFConfig())
        # 18 bytes of Q4_0 dequantize to 32 cols, but intermediate_size is 64.
        layer = self._moe_layer(method, intermediate_size=64)
        layer.w2_qweight.data = torch.zeros(2, 64, 18, dtype=torch.uint8)
        with self.assertRaisesRegex(ValueError, "dequantizes to 32 columns"):
            method.process_weights_after_loading(layer)

    def test_valid_q4_0_accepted(self):
        method = GGUFMoEMethod(GGUFConfig())
        layer = self._moe_layer(method)
        method.process_weights_after_loading(layer)

    def test_valid_unquantized_accepted(self):
        method = GGUFMoEMethod(GGUFConfig())
        layer = torch.nn.Module()
        method.create_weights(
            layer,
            num_experts=2,
            hidden_size=64,
            intermediate_size_per_partition=32,
            params_dtype=torch.float16,
        )
        layer.w13_qweight_type.weight_type = int(WT.F16)
        layer.w2_qweight_type.weight_type = int(WT.F16)
        self._materialize(layer, "w13_qweight", (2, 64, 64), torch.float16)
        self._materialize(layer, "w2_qweight", (2, 64, 32), torch.float16)
        method.process_weights_after_loading(layer)

    def test_unquantized_wrong_cols_rejected(self):
        method = GGUFMoEMethod(GGUFConfig())
        layer = torch.nn.Module()
        method.create_weights(
            layer,
            num_experts=2,
            hidden_size=64,
            intermediate_size_per_partition=32,
            params_dtype=torch.float16,
        )
        layer.w13_qweight_type.weight_type = int(WT.F16)
        layer.w2_qweight_type.weight_type = int(WT.F16)
        self._materialize(layer, "w13_qweight", (2, 64, 63), torch.float16)
        self._materialize(layer, "w2_qweight", (2, 64, 32), torch.float16)
        with self.assertRaisesRegex(ValueError, "expects 64 input columns"):
            method.process_weights_after_loading(layer)

    def test_unmaterialized_weights_still_type_checked(self):
        method = GGUFMoEMethod(GGUFConfig())
        layer = torch.nn.Module()
        method.create_weights(
            layer,
            num_experts=2,
            hidden_size=64,
            intermediate_size_per_partition=32,
            params_dtype=torch.float16,
        )
        layer.w13_qweight_type.weight_type = 34
        layer.w2_qweight_type.weight_type = int(WT.Q4_0)
        with self.assertRaisesRegex(ValueError, "Unsupported GGUF"):
            method.process_weights_after_loading(layer)
        # ... while valid types pass even before materialization.
        layer.w13_qweight_type.weight_type = int(WT.Q4_0)
        method.process_weights_after_loading(layer)

    def test_materialize_hook_is_called(self):
        method = GGUFMoEMethod(GGUFConfig())
        layer = self._moe_layer(method)
        called = []
        layer.materialize_gguf_weights = lambda: called.append(True)
        method.process_weights_after_loading(layer)
        self.assertEqual(called, [True])

    def test_non_silu_activation_rejected(self):
        method = GGUFMoEMethod(GGUFConfig())
        method.moe_runner_config = SimpleNamespace(activation="gelu")
        with self.assertRaisesRegex(ValueError, "Only SiLU"):
            method.apply(torch.nn.Module(), None)


class TestGgufLinearValidation(unittest.TestCase, _GgufLayerMixin):
    def test_merged_shard_type_rejected(self):
        method = GGUFLinearMethod(GGUFConfig())
        layer = self._linear_layer(
            method,
            shard_types={
                "q": int(WT.Q4_0),
                "k": 34,  # TQ1_0, hidden from the scalar-only check
                "v": int(WT.Q4_0),
            },
        )
        self._merged_shards(layer)
        with self.assertRaisesRegex(ValueError, "Unsupported GGUF"):
            method.process_weights_after_loading(layer)

    def test_merged_shard_enum_hole_rejected(self):
        method = GGUFLinearMethod(GGUFConfig())
        layer = self._linear_layer(
            method, shard_types={"q": 36, "k": int(WT.Q4_0), "v": int(WT.Q4_0)}
        )
        self._merged_shards(layer)
        with self.assertRaisesRegex(ValueError, "not a valid ggml_type"):
            method.process_weights_after_loading(layer)

    def test_single_weight_bad_byte_width_rejected(self):
        method = GGUFLinearMethod(GGUFConfig())
        layer = self._linear_layer(method)
        self._materialize(layer, "qweight", (96, 35))
        with self.assertRaisesRegex(ValueError, "not a whole number"):
            method.process_weights_after_loading(layer)

    def test_single_weight_dequant_cols_mismatch_rejected(self):
        method = GGUFLinearMethod(GGUFConfig())
        layer = self._linear_layer(method)
        # 18 bytes of Q4_0 dequantize to 32 cols, expected 64.
        self._materialize(layer, "qweight", (96, 18))
        with self.assertRaisesRegex(ValueError, "dequantizes to 32 columns"):
            method.process_weights_after_loading(layer)

    def test_valid_single_weight_accepted(self):
        method = GGUFLinearMethod(GGUFConfig())
        layer = self._linear_layer(method)
        self._materialize(layer, "qweight", (96, 36))
        method.process_weights_after_loading(layer)

    def test_valid_merged_shards_accepted(self):
        method = GGUFLinearMethod(GGUFConfig())
        layer = self._linear_layer(
            method,
            shard_types={
                "q": int(WT.Q4_0),
                "k": int(WT.Q4_0),
                "v": int(WT.Q4_0),
            },
        )
        self._merged_shards(layer)
        method.process_weights_after_loading(layer)
        # Padding keeps each shard's original byte width in the offset map.
        self.assertEqual(layer.qweight.shard_offset_map["q"][2], 36)

    def test_merged_shard_bad_byte_width_rejected(self):
        method = GGUFLinearMethod(GGUFConfig())
        layer = self._linear_layer(
            method,
            shard_types={
                "q": int(WT.Q4_0),
                "k": int(WT.Q4_0),
                "v": int(WT.Q4_0),
            },
        )
        # One shard with a truncated byte width (35 is not a multiple of 18).
        for shard, width in (("q", 36), ("k", 35), ("v", 36)):
            data = torch.zeros(32, width, dtype=torch.uint8)
            layer.qweight.shard_id.append(shard)
            layer.qweight.shard_id_map[shard] = len(layer.qweight.data_container)
            layer.qweight.data_container.append(data)
        with self.assertRaisesRegex(ValueError, "not a whole number"):
            method.process_weights_after_loading(layer)

    def test_mixed_dtype_shards_rejected(self):
        method = GGUFLinearMethod(GGUFConfig())
        layer = self._linear_layer(method)
        for shard, dtype in (
            ("q", torch.uint8),
            ("k", torch.int8),
            ("v", torch.uint8),
        ):
            data = torch.zeros(32, 36, dtype=dtype)
            layer.qweight.shard_id.append(shard)
            layer.qweight.shard_id_map[shard] = len(layer.qweight.data_container)
            layer.qweight.data_container.append(data)
        with self.assertRaisesRegex(ValueError, "mixed dtypes"):
            method.process_weights_after_loading(layer)

    def test_valid_unquantized_accepted(self):
        method = GGUFLinearMethod(GGUFConfig())
        layer = self._linear_layer(method, scalar_type=int(WT.F16))
        self._materialize(layer, "qweight", (96, 64), torch.float16)
        method.process_weights_after_loading(layer)

    def test_unquantized_wrong_cols_rejected(self):
        method = GGUFLinearMethod(GGUFConfig())
        layer = self._linear_layer(method, scalar_type=int(WT.F16))
        self._materialize(layer, "qweight", (96, 63), torch.float16)
        with self.assertRaisesRegex(ValueError, "expects 64 input columns"):
            method.process_weights_after_loading(layer)


class TestGgufDequantizeAndMulMat(unittest.TestCase):
    def test_dequantize_rejects_non_divisible_bytes(self):
        with self.assertRaisesRegex(ValueError, "not a whole number"):
            dequantize_gguf_weight(
                torch.zeros(4, 19, dtype=torch.uint8),
                int(WT.Q4_0),
                torch.float16,
            )

    def test_dequantize_rejects_unknown_type(self):
        with self.assertRaisesRegex(ValueError, "not a valid ggml_type"):
            dequantize_gguf_weight(
                torch.zeros(4, 18, dtype=torch.uint8), 36, torch.float16
            )

    def test_dequantize_valid_shape_calls_kernel(self):
        qweight = torch.zeros(4, 36, dtype=torch.uint8)
        sentinel = torch.zeros(4, 64, dtype=torch.float16)
        with patch.object(
            gguf_runtime, "ggml_dequantize", create=True, return_value=sentinel
        ) as dequant:
            out = dequantize_gguf_weight(qweight, int(WT.Q4_0), torch.float16)
        self.assertIs(out, sentinel)
        dequant.assert_called_once()
        args = dequant.call_args.args
        self.assertEqual(args[1], int(WT.Q4_0))
        self.assertEqual(args[2:], (4, 64, torch.float16))

    def test_fused_mul_mat_rejects_short_weight(self):
        with self.assertRaisesRegex(ValueError, "requiring at least 36 bytes"):
            fused_mul_mat_gguf(
                torch.zeros(2, 64, dtype=torch.float16),
                torch.zeros(8, 18, dtype=torch.uint8),
                int(WT.Q4_0),
            )

    def test_fused_mul_mat_valid_shape_calls_kernel(self):
        x = torch.zeros(2, 64, dtype=torch.float16)
        qweight = torch.zeros(8, 36, dtype=torch.uint8)
        sentinel = torch.zeros(2, 8, dtype=torch.float16)
        with patch.object(
            gguf_runtime, "ggml_mul_mat_vec_a8", create=True, return_value=sentinel
        ) as kernel:
            out = fused_mul_mat_gguf(x, qweight, int(WT.Q4_0))
        self.assertIs(out, sentinel)
        kernel.assert_called_once()

    def test_fused_mul_mat_empty_input_returns_early(self):
        # The chunked-prefill empty-input fast path must not trip the
        # byte-length check.
        out = fused_mul_mat_gguf(
            torch.zeros(0, 64, dtype=torch.float16),
            torch.zeros(8, 18, dtype=torch.uint8),
            int(WT.Q4_0),
        )
        self.assertEqual(tuple(out.shape), (0, 8))

    def test_fused_moe_mmq_zero_block_size_rejected(self):
        # >64 tokens with Q8_1 w13 + Q4_0 w2 would enter the MMQ branch with
        # BLOCK_SIZE 0; it must fail here, not inside moe_align_block_size.
        x = torch.zeros(65, 64, dtype=torch.float16)
        w1 = torch.zeros(2, 64, 36, dtype=torch.uint8)
        w2 = torch.zeros(2, 64, 18, dtype=torch.uint8)
        weights = torch.zeros(65, 2, dtype=torch.float16)
        ids = torch.zeros(65, 2, dtype=torch.int32)
        with self.assertRaisesRegex(ValueError, "no MMQ block size"):
            fused_moe_gguf(x, w1, w2, weights, ids, int(WT.Q8_1), int(WT.Q4_0), "silu")


class TestGgufEmbeddingValidation(unittest.TestCase):
    def test_embedding_wrong_hidden_size_rejected(self):
        qweight = torch.zeros(10, 36, dtype=torch.uint8)
        with self.assertRaisesRegex(ValueError, "dequantizes to 64 columns"):
            apply_gguf_embedding(
                torch.tensor([0, 1, 2]),
                qweight,
                int(WT.Q4_0),
                hidden_size=32,
                dtype=torch.float16,
            )

    def test_embedding_non_divisible_bytes_rejected(self):
        qweight = torch.zeros(10, 35, dtype=torch.uint8)
        with self.assertRaisesRegex(ValueError, "not a whole number"):
            apply_gguf_embedding(
                torch.tensor([0, 1, 2]),
                qweight,
                int(WT.Q4_0),
                hidden_size=64,
                dtype=torch.float16,
            )

    def test_embedding_valid_shape_calls_kernel(self):
        qweight = torch.zeros(10, 36, dtype=torch.uint8)
        sentinel = torch.zeros(3, 64, dtype=torch.float16)
        with patch.object(
            gguf_runtime, "ggml_dequantize", create=True, return_value=sentinel
        ):
            out = apply_gguf_embedding(
                torch.tensor([0, 1, 2]),
                qweight,
                int(WT.Q4_0),
                hidden_size=64,
                dtype=torch.float16,
            )
        self.assertEqual(tuple(out.shape), (3, 64))

    def test_embedding_unquantized_works(self):
        qweight = torch.randn(10, 64, dtype=torch.float16)
        out = apply_gguf_embedding(
            torch.tensor([0, 1, 2]),
            qweight,
            int(WT.F16),
            hidden_size=64,
            dtype=torch.float16,
        )
        self.assertEqual(tuple(out.shape), (3, 64))


if __name__ == "__main__":
    unittest.main()
