import functools
import unittest
from unittest import mock

import torch

from sglang.kernels.jit.utils.compile.parallel import parallel_compile
from sglang.kernels.ops.embeddings.nvfp4_embedding import (
    _jit_nvfp4_embedding_module,
    can_use_nvfp4_embedding,
    nvfp4_embedding,
)
from sglang.srt.layers.quantization.modelopt_quant import (
    _E2M1_LUT,
    ModelOptFp4Config,
    ModelOptNvFp4EmbeddingMethod,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

_GROUP_SIZE = 16
_ID_DTYPES = (torch.int32, torch.int64)
_OUT_DTYPES = (torch.bfloat16, torch.float16)


def _pytorch_reference(
    ids: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_scale_2: torch.Tensor,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    index_shape = ids.shape
    flat = ids.reshape(-1)
    packed = weight[flat]
    scale = weight_scale[flat]
    rows, half = packed.shape
    hidden = half * 2

    codes = packed.new_empty((rows, hidden))
    codes[:, 0::2] = packed & 0x0F
    codes[:, 1::2] = packed >> 4

    lut = torch.tensor(_E2M1_LUT, dtype=torch.float32, device=weight.device)
    mag = lut[(codes & 0x7).long()]
    vals = torch.where(codes & 0x8 != 0, -mag, mag)

    eff = scale.float() * weight_scale_2.float()
    out = vals.view(rows, hidden // _GROUP_SIZE, _GROUP_SIZE) * eff.unsqueeze(-1)
    return out.view(*index_shape, hidden).to(out_dtype)


def _make_nvfp4_table(
    vocab_size: int, hidden_size: int, seed: int = 0
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    weight = torch.randint(
        0, 256, (vocab_size, hidden_size // 2), dtype=torch.uint8, generator=gen
    )
    # Guarantee every 8-bit packed code (including -0.0 in both nibbles) appears.
    flat_w = weight.view(-1)
    n_bytes = min(256, flat_w.numel())
    flat_w[:n_bytes] = torch.arange(n_bytes, dtype=torch.uint8)

    # Sample all finite float8_e4m3fn bit patterns (excluding 0x7F and 0xFF NaNs).
    finite_fp8_u8 = torch.cat(
        [
            torch.arange(0x00, 0x7F, dtype=torch.uint8),
            torch.arange(0x80, 0xFF, dtype=torch.uint8),
        ]
    )
    scale_idx = torch.randint(
        0,
        finite_fp8_u8.numel(),
        (vocab_size, hidden_size // _GROUP_SIZE),
        generator=gen,
    )
    weight_scale = finite_fp8_u8[scale_idx].view(torch.float8_e4m3fn)
    weight_scale_2 = torch.tensor([0.137], dtype=torch.float32)

    return weight.cuda(), weight_scale.cuda(), weight_scale_2.cuda()


def _build_modelopt_layer(
    vocab_size: int, hidden_size: int, params_dtype: torch.dtype, seed: int = 0
) -> tuple[ModelOptNvFp4EmbeddingMethod, torch.nn.Module]:
    method = ModelOptNvFp4EmbeddingMethod(
        ModelOptFp4Config(is_checkpoint_nvfp4_serialized=True, group_size=_GROUP_SIZE)
    )
    layer = torch.nn.Module()
    method.create_weights(
        layer,
        input_size_per_partition=hidden_size,
        output_partition_sizes=[vocab_size],
        input_size=hidden_size,
        output_size=vocab_size,
        params_dtype=params_dtype,
    )
    weight, weight_scale, weight_scale_2 = _make_nvfp4_table(
        vocab_size, hidden_size, seed=seed
    )
    layer.to("cuda")
    layer.weight.data.copy_(weight)
    layer.weight_scale.data.copy_(weight_scale)
    layer.weight_scale_2.data.copy_(weight_scale_2)
    return method, layer


class TestNvFp4Embedding(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or torch.version.hip is not None:
            raise unittest.SkipTest("CUDA is required for NVFP4 embedding kernel tests")
        parallel_compile(
            functools.partial(_jit_nvfp4_embedding_module, id_dtype, out_dtype)
            for id_dtype in _ID_DTYPES
            for out_dtype in _OUT_DTYPES
        )

    def _assert_bitwise_equal(self, actual: torch.Tensor, expected: torch.Tensor):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        self.assertTrue(torch.equal(actual, expected))
        self.assertTrue(
            torch.equal(actual.view(torch.int16), expected.view(torch.int16))
        )

    def test_bitwise_parity_across_dtypes_and_hidden_sizes(self):
        vocab_size = 64
        for hidden_size in (16, 256, 4096, 6656):
            weight, weight_scale, weight_scale_2 = _make_nvfp4_table(
                vocab_size, hidden_size, seed=hidden_size
            )
            gen = torch.Generator().manual_seed(hidden_size + 1)
            raw_ids = torch.randint(0, vocab_size, (37,), generator=gen).cuda()
            for id_dtype in _ID_DTYPES:
                ids = raw_ids.to(id_dtype)
                for out_dtype in _OUT_DTYPES:
                    expected = _pytorch_reference(
                        ids, weight, weight_scale, weight_scale_2, out_dtype
                    )
                    actual = nvfp4_embedding(
                        ids, weight, weight_scale, weight_scale_2, out_dtype=out_dtype
                    )
                    self._assert_bitwise_equal(actual, expected)

    def test_multidim_shapes_and_preallocated_out(self):
        vocab_size, hidden_size = 32, 256
        weight, weight_scale, weight_scale_2 = _make_nvfp4_table(
            vocab_size, hidden_size, seed=7
        )
        gen = torch.Generator().manual_seed(8)
        for shape in ((), (1,), (7,), (2, 3), (2, 3, 4)):
            ids = torch.randint(
                0, vocab_size, shape, dtype=torch.int64, generator=gen
            ).cuda()
            for out_dtype in _OUT_DTYPES:
                expected = _pytorch_reference(
                    ids, weight, weight_scale, weight_scale_2, out_dtype
                )
                actual = nvfp4_embedding(
                    ids, weight, weight_scale, weight_scale_2, out_dtype=out_dtype
                )
                self._assert_bitwise_equal(actual, expected)

                out = torch.empty((*shape, hidden_size), dtype=out_dtype, device="cuda")
                ret = nvfp4_embedding(
                    ids, weight, weight_scale, weight_scale_2, out=out
                )
                self.assertIs(ret, out)
                self._assert_bitwise_equal(out, expected)

    def test_16b_aligned_non_32b_preallocated_out(self):
        vocab_size, hidden_size = 32, 256
        weight, weight_scale, weight_scale_2 = _make_nvfp4_table(
            vocab_size, hidden_size, seed=9
        )
        ids = torch.tensor([0, 7, 15, 31], dtype=torch.int64, device="cuda")
        for out_dtype in _OUT_DTYPES:
            expected = _pytorch_reference(
                ids, weight, weight_scale, weight_scale_2, out_dtype
            )
            # Offset by 8 BF16/FP16 elements = 16 bytes so out is 16B-aligned but not 32B-aligned.
            backing = torch.empty(
                (ids.numel() * hidden_size + 8,), dtype=out_dtype, device="cuda"
            )
            out_16b = backing[8:].view(ids.numel(), hidden_size)
            self.assertEqual(out_16b.data_ptr() % 32, 16)
            ret = nvfp4_embedding(
                ids, weight, weight_scale, weight_scale_2, out=out_16b
            )
            self.assertIs(ret, out_16b)
            self._assert_bitwise_equal(out_16b, expected)

    def test_empty_inputs(self):
        vocab_size, hidden_size = 16, 256
        weight, weight_scale, weight_scale_2 = _make_nvfp4_table(
            vocab_size, hidden_size, seed=11
        )
        for shape in ((0,), (2, 0)):
            for id_dtype in _ID_DTYPES:
                ids = torch.empty(shape, dtype=id_dtype, device="cuda")
                for out_dtype in _OUT_DTYPES:
                    actual = nvfp4_embedding(
                        ids, weight, weight_scale, weight_scale_2, out_dtype=out_dtype
                    )
                    self.assertEqual(tuple(actual.shape), (*shape, hidden_size))
                    self.assertEqual(actual.dtype, out_dtype)

                    out = torch.empty(
                        (*shape, hidden_size), dtype=out_dtype, device="cuda"
                    )
                    ret = nvfp4_embedding(
                        ids, weight, weight_scale, weight_scale_2, out=out
                    )
                    self.assertIs(ret, out)
                    self.assertEqual(tuple(out.shape), (*shape, hidden_size))

    def test_negative_indices(self):
        vocab_size, hidden_size = 32, 256
        weight, weight_scale, weight_scale_2 = _make_nvfp4_table(
            vocab_size, hidden_size, seed=13
        )
        vals = [-1, -vocab_size, -vocab_size + 1, 0, vocab_size - 1, -7]
        for id_dtype in _ID_DTYPES:
            ids = torch.tensor(vals, dtype=id_dtype, device="cuda")
            for out_dtype in _OUT_DTYPES:
                expected = _pytorch_reference(
                    ids, weight, weight_scale, weight_scale_2, out_dtype
                )
                actual = nvfp4_embedding(
                    ids, weight, weight_scale, weight_scale_2, out_dtype=out_dtype
                )
                self._assert_bitwise_equal(actual, expected)

    def test_non_contiguous_input_ids(self):
        vocab_size, hidden_size = 48, 256
        weight, weight_scale, weight_scale_2 = _make_nvfp4_table(
            vocab_size, hidden_size, seed=19
        )
        gen = torch.Generator().manual_seed(20)
        for id_dtype in _ID_DTYPES:
            base_1d = torch.randint(
                0, vocab_size, (20,), dtype=id_dtype, generator=gen
            ).cuda()
            base_2d = torch.randint(
                0, vocab_size, (4, 6), dtype=id_dtype, generator=gen
            ).cuda()
            for ids in (base_1d[::2], base_2d[:, ::2], base_2d.transpose(0, 1)):
                self.assertFalse(ids.is_contiguous())
                expected = _pytorch_reference(
                    ids, weight, weight_scale, weight_scale_2, torch.bfloat16
                )
                actual = nvfp4_embedding(
                    ids, weight, weight_scale, weight_scale_2, out_dtype=torch.bfloat16
                )
                self._assert_bitwise_equal(actual, expected)

    def test_modelopt_embedding_method_and_gate(self):
        vocab_size, hidden_size = 32, 256
        for params_dtype in _OUT_DTYPES:
            method, layer = _build_modelopt_layer(
                vocab_size, hidden_size, params_dtype, seed=29
            )
            ids_cases = [
                torch.tensor([0, 5, -1, -vocab_size], dtype=torch.int32, device="cuda"),
                torch.tensor(
                    [[1, 2, 3], [vocab_size - 1, 0, -2]],
                    dtype=torch.int64,
                    device="cuda",
                ),
                torch.arange(12, dtype=torch.int64, device="cuda").view(3, 4)[:, ::2],
                torch.empty((0,), dtype=torch.int64, device="cuda"),
            ]
            for ids in ids_cases:
                self.assertTrue(
                    can_use_nvfp4_embedding(
                        ids,
                        layer.weight,
                        layer.weight_scale,
                        layer.weight_scale_2,
                        params_dtype,
                    )
                )
                actual = method.embedding(layer, ids)
                expected = _pytorch_reference(
                    ids,
                    layer.weight,
                    layer.weight_scale,
                    layer.weight_scale_2,
                    params_dtype,
                )
                self._assert_bitwise_equal(actual, expected)

        # Verify gate exclusions.
        _, layer = _build_modelopt_layer(vocab_size, hidden_size, torch.bfloat16)
        ids = torch.zeros((4,), dtype=torch.int64, device="cuda")
        self.assertFalse(
            can_use_nvfp4_embedding(
                ids.cpu(),
                layer.weight,
                layer.weight_scale,
                layer.weight_scale_2,
                torch.bfloat16,
            )
        )
        self.assertFalse(
            can_use_nvfp4_embedding(
                ids,
                layer.weight,
                layer.weight_scale,
                layer.weight_scale_2,
                torch.float32,
            )
        )
        self.assertFalse(
            can_use_nvfp4_embedding(
                ids.to(torch.int16),
                layer.weight,
                layer.weight_scale,
                layer.weight_scale_2,
                torch.bfloat16,
            )
        )
        self.assertFalse(
            can_use_nvfp4_embedding(
                ids,
                layer.weight,
                layer.weight_scale,
                layer.weight_scale_2,
                torch.bfloat16,
                group_size=32,
            )
        )
        self.assertFalse(
            can_use_nvfp4_embedding(
                ids,
                layer.weight[::2],
                layer.weight_scale[::2],
                layer.weight_scale_2,
                torch.bfloat16,
            )
        )

    def test_modelopt_embedding_cache_invalidation_and_dynamo_guard(self):
        vocab_size, hidden_size = 32, 256
        method, layer = _build_modelopt_layer(
            vocab_size, hidden_size, torch.bfloat16, seed=37
        )
        method.process_weights_after_loading(layer)
        ids = torch.tensor([0, 3, 7], dtype=torch.int64, device="cuda")

        # Prime cache on valid weights.
        expected = _pytorch_reference(
            ids,
            layer.weight,
            layer.weight_scale,
            layer.weight_scale_2,
            torch.bfloat16,
        )
        self._assert_bitwise_equal(method.embedding(layer, ids), expected)
        self.assertTrue(layer._nvfp4_emb_ok)

        # Dynamo compiling must short-circuit before touching data_ptr().
        with (
            mock.patch("torch.compiler.is_dynamo_compiling", return_value=True),
            mock.patch.object(
                method,
                "_nvfp4_embedding_cache_key",
                side_effect=AssertionError("must not read data_ptr under Dynamo"),
            ),
        ):
            self._assert_bitwise_equal(method.embedding(layer, ids), expected)

        # Same-data_ptr shape mutation on weight_scale_2 invalidates cache and falls back.
        orig_ws2 = layer.weight_scale_2
        layer._parameters["weight_scale_2"] = torch.nn.Parameter(
            orig_ws2.data.expand(2), requires_grad=False
        )
        with mock.patch(
            "sglang.srt.layers.quantization.modelopt_quant.nvfp4_embedding",
            side_effect=AssertionError("should not dispatch kernel on invalid ws2"),
        ):
            with self.assertRaises(RuntimeError):
                method.embedding(layer, ids)
        self.assertFalse(layer._nvfp4_emb_ok)
        layer._parameters["weight_scale_2"] = orig_ws2
        self._assert_bitwise_equal(method.embedding(layer, ids), expected)
        self.assertTrue(layer._nvfp4_emb_ok)

        # group_size mutation invalidates cache and falls back.
        orig_gs = method.quant_config.group_size
        try:
            method.quant_config.group_size = 32
            with mock.patch(
                "sglang.srt.layers.quantization.modelopt_quant.nvfp4_embedding",
                side_effect=AssertionError(
                    "should not dispatch kernel for group_size=32"
                ),
            ):
                with self.assertRaises(RuntimeError):
                    method.embedding(layer, ids)
            self.assertFalse(layer._nvfp4_emb_ok)
        finally:
            method.quant_config.group_size = orig_gs

        # Re-prime and verify device move on weight_scale_2 invalidates cache.
        self._assert_bitwise_equal(method.embedding(layer, ids), expected)
        self.assertTrue(layer._nvfp4_emb_ok)
        layer._parameters["weight_scale_2"] = torch.nn.Parameter(
            orig_ws2.data.cpu(), requires_grad=False
        )
        with mock.patch(
            "sglang.srt.layers.quantization.modelopt_quant.nvfp4_embedding",
            side_effect=AssertionError("should not dispatch kernel on CPU ws2"),
        ):
            with self.assertRaises(RuntimeError):
                method.embedding(layer, ids)
        self.assertFalse(layer._nvfp4_emb_ok)

    def test_cuda_graph_capture_and_replay(self):
        vocab_size, hidden_size = 64, 6656
        method, layer = _build_modelopt_layer(
            vocab_size, hidden_size, torch.bfloat16, seed=31
        )
        ids_buf = torch.tensor([0, 3, 17, 63], dtype=torch.int64, device="cuda")

        # Warmup on a side stream before capture.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            _ = method.embedding(layer, ids_buf)
        torch.cuda.current_stream().wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out_buf = method.embedding(layer, ids_buf)

        new_ids = torch.tensor(
            [63, -1, -vocab_size, 12], dtype=torch.int64, device="cuda"
        )
        ids_buf.copy_(new_ids)
        graph.replay()

        expected = _pytorch_reference(
            new_ids,
            layer.weight,
            layer.weight_scale,
            layer.weight_scale_2,
            torch.bfloat16,
        )
        self._assert_bitwise_equal(out_buf, expected)


if __name__ == "__main__":
    unittest.main(verbosity=2)
