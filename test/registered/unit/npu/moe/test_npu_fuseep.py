"""Unit tests for sglang.srt.hardware_backend.npu.moe.fuseep."""

import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.hardware_backend.npu.moe import fuseep
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=8, suite="extra-a-test-npu")


class TestPermuteW13Scale(CustomTestCase):
    def test_interleaves_halves_of_each_tile(self):
        weight = torch.tensor([[0, 1, 2, 3], [4, 5, 6, 7]])
        out = fuseep._permute_w13_weight_scale(weight, tile_n=2)
        self.assertTrue(torch.equal(out, torch.tensor([[0, 2, 1, 3], [4, 6, 5, 7]])))

    def test_odd_tile_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "tile_n must be even"):
            fuseep._permute_w13_weight_scale(torch.zeros(1, 4), tile_n=3)

    def test_non_divisible_last_dim_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "must be divisible"):
            fuseep._permute_w13_weight_scale(torch.zeros(1, 5), tile_n=2)


class TestReshapeW13Weight(CustomTestCase):
    def test_one_dimensional_rotation(self):
        weight = torch.tensor([0, 1, 2, 3])
        out = fuseep._reshape_w13_weight(weight, dim=-1, chunk_size=1)
        self.assertTrue(torch.equal(out, torch.tensor([0, 2, 1, 3])))

    def test_negative_dim_is_normalized(self):
        weight = torch.arange(8).reshape(2, 4)
        out = fuseep._reshape_w13_weight(weight, dim=-1, chunk_size=2)
        self.assertEqual(out.shape, weight.shape)
        self.assertTrue(torch.equal(torch.sort(out.flatten()).values, torch.arange(8)))

    def test_non_divisible_dimension_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "must be divisible"):
            fuseep._reshape_w13_weight(torch.zeros(2, 5), dim=-1, chunk_size=1)


class TestReleaseWeightCache(CustomTestCase):
    def test_returns_transposed_copy_and_frees_source(self):
        weight = torch.arange(24).reshape(2, 3, 4)
        expected = weight.transpose(1, 2).contiguous()
        out = fuseep._release_weight_cache(weight)
        self.assertTrue(torch.equal(out, expected))
        self.assertEqual(weight.untyped_storage().nbytes(), 0)


class TestScaleConversion(CustomTestCase):
    def test_reinterprets_float32_bytes_as_int64(self):
        scale = torch.tensor([1.0], dtype=torch.float32)
        out = fuseep._scale_from_float_to_int64(scale)
        self.assertIsInstance(out, torch.nn.Parameter)
        self.assertEqual(out.dtype, torch.int64)
        self.assertFalse(out.requires_grad)
        self.assertEqual(out.item(), 1065353216)


class TestBufferAndForward(CustomTestCase):
    def test_buffer_request_uses_parallel_and_env(self):
        fake_buffer = SimpleNamespace(
            get_deepep_buffer=MagicMock(return_value="buf"),
            set_dispatch_mode_as_low_latency=MagicMock(),
        )
        parallel = SimpleNamespace(
            moe_ep_group=SimpleNamespace(device_group="ep-group")
        )
        env = SimpleNamespace(
            SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=SimpleNamespace(
                get=lambda: 32
            )
        )
        layer: Any = SimpleNamespace(hidden_size=4096, num_experts=8)
        with (
            patch.object(fuseep, "DeepEPBuffer", fake_buffer),
            patch.object(fuseep, "get_parallel", return_value=parallel),
            patch.object(fuseep, "envs", env),
        ):
            result = fuseep._get_fuseep_buffer(layer)
        self.assertEqual(result, "buf")
        fake_buffer.set_dispatch_mode_as_low_latency.assert_called_once()
        args = fake_buffer.get_deepep_buffer.call_args.args
        self.assertEqual(args[0], "ep-group")
        self.assertEqual(args[1], 4096)
        self.assertEqual(args[2], 2)
        self.assertEqual(args[-2:], (32, 8))

    def test_forward_passes_weights_and_topk(self):
        topk: Any = SimpleNamespace(
            topk_ids=torch.tensor([[0, 1]]),
            topk_weights=torch.tensor([[0.5, 0.5]]),
        )
        layer: Any = SimpleNamespace(
            w13_weight="w13",
            w13_weight_scale="w13s",
            w2_weight="w2",
            w2_weight_scale="w2s",
            num_experts=8,
        )
        buf = MagicMock()
        buf.fused_deep_moe.return_value = ("out", "extra")
        env = SimpleNamespace(
            SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=SimpleNamespace(
                get=lambda: 32
            )
        )
        with (
            patch.object(fuseep, "_get_fuseep_buffer", return_value=buf),
            patch.object(fuseep, "envs", env),
            patch.object(
                fuseep,
                "get_exec",
                return_value=SimpleNamespace(moe=SimpleNamespace(fuseep_mode=2)),
            ),
        ):
            result = fuseep.forward_fuseep(layer, "hidden", topk)
        self.assertEqual(result, "out")
        kwargs = buf.fused_deep_moe.call_args.kwargs
        self.assertEqual(kwargs["gmm1_permuted_weight"], "w13")
        self.assertEqual(kwargs["gmm2_weight"], "w2")
        self.assertEqual(kwargs["num_experts"], 8)
        self.assertEqual(kwargs["fuse_mode"], 2)


class TestProcessFuseEpWeights(CustomTestCase):
    def _layer(self) -> Any:
        return SimpleNamespace(
            w13_weight=torch.arange(2 * 128 * 2, dtype=torch.float32).reshape(
                2, 128, 2
            ),
            w13_weight_scale=torch.ones(2, 3, 128, 1),
            w2_weight=torch.arange(24, dtype=torch.float32).reshape(2, 3, 4),
            w2_weight_scale=torch.ones(2, 3, 1),
        )

    def _exec(self, mode):
        return SimpleNamespace(moe=SimpleNamespace(fuseep_mode=mode))

    def test_mode1_w13_reshapes_and_permutes_scale(self):
        layer = self._layer()
        with (
            patch.object(fuseep, "get_exec", return_value=self._exec(1)),
            patch.object(torch.Tensor, "npu", lambda self: self, create=True),
            patch.object(fuseep, "npu_format_cast", side_effect=lambda x: x),
        ):
            fuseep.process_fuseep_weights(layer, "w13")
        self.assertEqual(layer.w13_weight.data.shape, (2, 2, 128))
        self.assertEqual(layer.w13_weight_scale.shape, (2, 3, 128))
        self.assertEqual(layer.w13_weight_scale.dtype, torch.float32)

    def test_mode1_w2_only_format_cast(self):
        layer = self._layer()
        with (
            patch.object(fuseep, "get_exec", return_value=self._exec(1)),
            patch.object(
                fuseep, "npu_format_cast", side_effect=lambda x: x
            ) as format_cast,
        ):
            fuseep.process_fuseep_weights(layer, "w2")
        format_cast.assert_called_once()
        self.assertEqual(layer.w2_weight_scale.dtype, torch.float32)

    def test_mode2_w13_releases_cache_and_converts_scale(self):
        layer = self._layer()
        with (
            patch.object(fuseep, "get_exec", return_value=self._exec(2)),
            patch.object(fuseep, "npu_format_cast", side_effect=lambda x: x),
        ):
            fuseep.process_fuseep_weights(layer, "w13")
        self.assertEqual(layer.w13_weight.data.shape, (2, 2, 128))
        self.assertEqual(layer.w13_weight_scale.dtype, torch.int64)

    def test_mode2_w2_converts_scale(self):
        layer = self._layer()
        with (
            patch.object(fuseep, "get_exec", return_value=self._exec(2)),
            patch.object(fuseep, "npu_format_cast", side_effect=lambda x: x),
        ):
            fuseep.process_fuseep_weights(layer, "w2")
        self.assertEqual(layer.w2_weight.data.shape, (2, 4, 3))
        self.assertEqual(layer.w2_weight_scale.dtype, torch.int64)

    def test_offset_is_squeezed_when_present(self):
        layer = self._layer()
        layer.w13_weight_offset = SimpleNamespace(data=torch.zeros(2, 3, 1))
        with (
            patch.object(fuseep, "get_exec", return_value=self._exec(1)),
            patch.object(torch.Tensor, "npu", lambda self: self, create=True),
            patch.object(fuseep, "npu_format_cast", side_effect=lambda x: x),
        ):
            fuseep.process_fuseep_weights(layer, "w13")
        self.assertIsInstance(layer.w13_weight_offset, torch.nn.Parameter)
        self.assertEqual(layer.w13_weight_offset.shape, (2, 3))


if __name__ == "__main__":
    unittest.main()
