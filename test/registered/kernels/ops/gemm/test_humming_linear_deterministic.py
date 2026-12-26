"""Humming dense linear layers under --enable-deterministic-inference: a row's
output must not depend on the other rows in the batch."""

import json
import math
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from humming.schema import HummingInputSchema, HummingWeightSchema

from sglang.srt.layers.quantization import humming as humming_quant
from sglang.srt.utils import get_device_sm
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _exec_config(enabled, published=True):
    """Patch the server config that the Humming linear method reads."""

    def get_exec():
        if not published:
            raise AssertionError("exec config read without being published")
        return SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=enabled)
        )

    context = SimpleNamespace(
        is_config_namespace_published=lambda name: published and name == "exec"
    )
    return mock.patch.multiple(
        humming_quant,
        is_batch_invariant_mode_enabled=mock.Mock(return_value=False),
        get_context=mock.Mock(return_value=context),
        get_exec=get_exec,
    )


def _build_layer(weight_dtype, n, k):
    method = humming_quant.HummingLinearMethod(
        humming_quant.HummingLayerQuantizationConfig(
            weight_schema=HummingWeightSchema(
                b_dtype=weight_dtype, weight_scale_group_size=128
            ),
            input_schema=HummingInputSchema(),
            is_online_quant=True,
        )
    )
    layer = torch.nn.Module()
    layer.with_bias = False
    with torch.device("cuda"):
        method.create_weights(
            layer,
            input_size_per_partition=k,
            output_partition_sizes=[n],
            input_size=k,
            output_size=n,
            params_dtype=torch.bfloat16,
        )
    # Checkpoint loaders yield CPU tensors even when parameters are on CUDA.
    weights = torch.randn(n, k, dtype=torch.bfloat16) / math.sqrt(k)
    layer.weight.weight_loader(layer.weight, weights)
    method.process_weights_after_loading(layer)
    return method, layer


class TestHummingLinearBatchInvariant(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if not torch.cuda.is_available() or get_device_sm() < 80:
            raise unittest.SkipTest("Humming dense GEMM requires SM80+")

    def test_compute_config_follows_deterministic_inference(self):
        for enabled, published in ((False, True), (True, True), (False, False)):
            with self.subTest(enabled=enabled, published=published):
                torch.manual_seed(0)
                with _exec_config(enabled, published):
                    method, _ = _build_layer("uint4", n=256, k=512)
                compute_config = json.loads(method.compute_config)
                if enabled:
                    self.assertIs(compute_config.get("use_batch_invariant"), True)
                else:
                    # The flag off leaves the Humming config unchanged.
                    self.assertNotIn("use_batch_invariant", compute_config)

    def test_rows_do_not_depend_on_the_batch(self):
        # K > 1024 so that Humming would pick Stream-K without the flag.
        n, k = 2048, 4096
        for weight_dtype in ("uint4", "uint8"):
            with self.subTest(weight_dtype=weight_dtype):
                torch.manual_seed(0)
                with _exec_config(enabled=True):
                    method, layer = _build_layer(weight_dtype, n, k)
                target = torch.randn(1, k, dtype=torch.bfloat16, device="cuda")
                alone = method.apply(layer, target)
                for m in (2, 16, 17, 64, 129, 512, 2048):
                    others = torch.randn(m - 1, k, dtype=torch.bfloat16, device="cuda")
                    head = method.apply(layer, torch.cat((target, others)))[:1]
                    tail = method.apply(layer, torch.cat((others, target)))[-1:]
                    self.assertTrue(torch.equal(head, alone), f"M={m}, first row")
                    self.assertTrue(torch.equal(tail, alone), f"M={m}, last row")


if __name__ == "__main__":
    unittest.main()
