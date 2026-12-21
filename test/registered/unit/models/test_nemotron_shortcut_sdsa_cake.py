"""Choosing Cake NVFP4 attention for SDSA: a static check of the target and the
installed FlashInfer, so an older FlashInfer keeps the trtllm-gen route."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import inspect
import sys
import types
import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import sdsa_cake
from sglang.test.test_utils import CustomTestCase

SHAPE = dict(head_dim=256, num_heads=32, index_topk=2048, page_size=64)


def _flashinfer(*, wrapper_params, target, module):
    def core_attention_nvfp4(query, kv_cache, *args, **kwargs):
        pass

    # A FlashInfer without the LSE wrapper lacks these keyword arguments.
    core_attention_nvfp4.__signature__ = inspect.Signature(
        [
            inspect.Parameter("query", inspect.Parameter.POSITIONAL_OR_KEYWORD),
            *(
                inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=None)
                for name in wrapper_params
            ),
        ]
    )
    cake = types.SimpleNamespace(
        target_of=lambda device: target, module=lambda name: module
    )
    sdsa = types.ModuleType("flashinfer.sdsa")
    sdsa.core_attention_nvfp4 = core_attention_nvfp4
    root = types.ModuleType("flashinfer")
    root.cake_sdsa_nvfp4 = cake
    root.sdsa = sdsa
    return {"flashinfer": root, "flashinfer.sdsa": sdsa}


class TestCakeNvfp4Available(CustomTestCase):
    def setUp(self):
        sdsa_cake._cake_kernels_loaded.cache_clear()
        self.addCleanup(sdsa_cake._cake_kernels_loaded.cache_clear)

    def _available(self, modules, **shape):
        with patch.dict(sys.modules, modules):
            return sdsa_cake.cake_nvfp4_available(
                torch.device("cuda", 0), **{**SHAPE, **shape}
            )

    def test_needs_sm103_kernels_and_lse_wrapper(self):
        full = ("lse", "lengths", "shared_block_table")
        self.assertTrue(
            self._available(
                _flashinfer(wrapper_params=full, target="sm103", module=object())
            )
        )
        for case in (
            dict(wrapper_params=full[:1], target="sm103", module=object()),
            dict(wrapper_params=full, target="sm100", module=object()),
            dict(wrapper_params=full, target="sm103", module=None),
        ):
            sdsa_cake._cake_kernels_loaded.cache_clear()
            self.assertFalse(self._available(_flashinfer(**case)), case)

    def test_missing_flashinfer_module_degrades(self):
        self.assertFalse(self._available({"flashinfer": None}))

    def test_shapes_cake_does_not_serve(self):
        full = ("lse", "lengths", "shared_block_table")
        modules = _flashinfer(wrapper_params=full, target="sm103", module=object())
        for shape in (
            dict(index_topk=512),
            dict(num_heads=64),
            dict(page_size=128),
            dict(head_dim=128),
        ):
            self.assertFalse(self._available(modules, **shape), shape)


if __name__ == "__main__":
    unittest.main()
