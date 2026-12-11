"""Phi-4-multimodal's audio subsampling sizes a layer from a value it computes
with tensors. The weight cache builds a model without weights, on the meta
device, where a tensor has no value: the size must not depend on that device."""

import unittest

import torch

from sglang.srt.models.phi4mm_utils import NemoConvSubsampling
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestSubsamplingBuildsWithoutWeights(CustomTestCase):
    def test_the_layer_is_sized_the_same_on_the_meta_device(self):
        for subsampling in ("dw_striding", "striding"):
            with self.subTest(subsampling=subsampling):
                kwargs = dict(
                    feat_in=80,
                    feat_out=64,
                    subsampling_factor=8,
                    subsampling=subsampling,
                    conv_channels=32,
                )
                real = NemoConvSubsampling(**kwargs)
                with torch.device("meta"):
                    built = NemoConvSubsampling(**kwargs)
                self.assertEqual(built.out.in_features, real.out.in_features)
                self.assertEqual(built.out.weight.device.type, "meta")


if __name__ == "__main__":
    unittest.main()
