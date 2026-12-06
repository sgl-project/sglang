"""CPU unit tests for the Marlin MXFP4 MoE gate on load formats that bypass
``model.load_weights()`` (dummy, sharded state, remote KV).

``GptOssForCausalLM._load_mxfp4_experts_weights`` is the only producer of
``loaded_intermediate_size``, and it runs only through ``model.load_weights()``.
``create_weights`` pads the expert width past ``intermediate_size / tp`` for the
whole-block shard (768 vs 720 at tp=4, 384 vs 360 at tp=8), and that padded width
is what the repack and the Marlin kernel consume, so a layer whose loader never
ran must still be admitted.
"""

import types
import unittest
from unittest import mock

import torch

from sglang.srt.layers.quantization import marlin_utils_fp4
from sglang.srt.layers.quantization.marlin_utils import (
    check_moe_marlin_supports_layer,
)
from sglang.srt.layers.quantization.mxfp4 import Mxfp4MoEMethod
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

MXFP4_BLOCK = 32
GPT_OSS_INTERMEDIATE = 2880
GPT_OSS_HIDDEN = 2880


class TestMxfp4MarlinUnloadedGate(CustomTestCase):
    def _marlin_layer(self, tp_size):
        method = object.__new__(Mxfp4MoEMethod)
        method.use_marlin = True
        method.use_deep_gemm = False
        method.use_mega_moe = False
        method.use_aiter_moe = False
        method.use_flashinfer = False
        method.use_deepgemm_mxfp4_w4a16_valu = False
        method.use_deepgemm_mxfp4_w4a16_mma = False
        method._fi_kernel = None
        layer = torch.nn.Module()
        layer.num_local_experts = 2
        layer.moe_tp_size = tp_size
        layer.moe_tp_rank = 0
        layer.hidden_size = GPT_OSS_HIDDEN
        layer.intermediate_size_per_partition = GPT_OSS_INTERMEDIATE // tp_size
        # gpt-oss sets gemm1_alpha, so the real path de-interleaves w13 first.
        layer.moe_runner_config = types.SimpleNamespace(
            gemm1_alpha=1.702,
            apply_router_weight_on_input=False,
            is_gated=True,
            activation="silu",
        )
        method.moe_runner_config = layer.moe_runner_config
        with override_platform(is_sm90=True, is_sm100=False):
            method.create_weights(
                layer,
                num_experts=2,
                hidden_size=GPT_OSS_HIDDEN,
                intermediate_size_per_partition=GPT_OSS_INTERMEDIATE // tp_size,
                params_dtype=torch.bfloat16,
                with_bias=True,
            )
        return method, layer

    def test_process_weights_after_loading_without_a_loader(self):
        # tp 1/2 are controls: their logical shard width is already whole groups.
        for tp_size, padded in ((1, None), (2, None), (4, 768), (8, 384), (16, 256)):
            with self.subTest(tp_size=tp_size):
                method, layer = self._marlin_layer(tp_size)
                self.assertFalse(hasattr(layer, "loaded_intermediate_size"))
                logical = layer.intermediate_size_per_partition
                if padded is None:
                    self.assertEqual(logical % MXFP4_BLOCK, 0)
                    padded = layer.w13_weight.shape[1] // 2
                else:
                    # No loader ran, so the whole-block shard size is unknown and
                    # the logical shard width is not a whole number of groups.
                    self.assertNotEqual(logical % MXFP4_BLOCK, 0)
                    self.assertEqual(layer.w13_weight.shape[1] // 2, padded)
                # The repack needs CUDA (workspace); this test covers the gate it
                # runs after, plus the de-interleave that precedes it.
                with (
                    override_platform(is_sm90=True, is_sm100=False),
                    mock.patch.object(
                        marlin_utils_fp4, "prepare_moe_mxfp4_layer_for_marlin"
                    ),
                ):
                    method.process_weights_after_loading(layer)
                self.assertEqual(layer._mxfp4_backend, "marlin")
                # The de-interleave permutes rows, it does not drop any.
                self.assertEqual(layer.w13_weight.shape[1], 2 * padded)

    def test_a_loaded_size_still_takes_precedence(self):
        # The whole-block loader writes whole 32-element blocks, so its size is
        # the one the repack pads against when it is known.
        # The padded width (768) alone would pass, so a rejected 730 shows the
        # loader-recorded width is the one checked.
        _, layer = self._marlin_layer(4)
        for loaded, admitted in ((736, True), (730, False)):
            with self.subTest(loaded=loaded):
                layer.loaded_intermediate_size = loaded
                self.assertEqual(
                    check_moe_marlin_supports_layer(
                        layer,
                        MXFP4_BLOCK,
                        allow_tile_padding=True,
                        has_w13_bias=True,
                        padded_intermediate_size=768,
                    ),
                    admitted,
                )


if __name__ == "__main__":
    unittest.main()
