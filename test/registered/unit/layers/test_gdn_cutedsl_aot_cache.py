"""CPU unit tests for Blackwell CuTeDSL GDN persistent AOT cache and startup prewarm."""

import importlib.util
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.layers.attention.linear.gdn_backend import (
    GDNAttnBackend,
    RadixLinearAttention,
    prewarm_gdn_prefill_kernels,
)

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestGdnBlackwellCuteAotCache(CustomTestCase):
    def test_prewarm_gdn_prefill_kernels_dispatches_cutedsl(self):
        class CuteDSLGDNKernel:
            supports_prefill = True

            def __init__(self):
                self.prewarm_extend = MagicMock(return_value=4)

        kernel = CuteDSLGDNKernel()
        gdn = GDNAttnBackend.__new__(GDNAttnBackend)
        gdn.kernel_dispatcher = SimpleNamespace(extend_kernel=kernel)
        gdn.state_pool = SimpleNamespace(
            mamba_cache=SimpleNamespace(temporal=torch.empty(0, dtype=torch.float32))
        )
        hybrid = HybridLinearAttnBackend.__new__(HybridLinearAttnBackend)
        hybrid.linear_attn_backend = gdn

        layer = RadixLinearAttention.__new__(RadixLinearAttention)
        layer.num_q_heads = 16
        layer.num_v_heads = 32
        layer.head_k_dim = 128
        layer.head_v_dim = 128
        model = SimpleNamespace(modules=lambda: [layer, layer])

        prewarm_gdn_prefill_kernels(attn_backend=hybrid, model=model)
        kernel.prewarm_extend.assert_called_once_with(
            num_qk_heads=16,
            num_v_heads=32,
            head_k_dim=128,
            head_v_dim=128,
            pool_state_dtype=torch.float32,
        )

    def test_gdn_blackwell_jit_cache_uses_persistent_tvm_ffi_cache(self):
        cache_file = (
            Path(__file__).resolve().parents[4]
            / "python/sglang/kernels/ops/attention/linear/gdn_blackwell/_cache.py"
        )
        spec = importlib.util.spec_from_file_location("gdn_bw_cache", cache_file)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)

        sentinel = object()
        with patch.object(mod, "get_jit_cache", return_value=sentinel) as mock_get:
            res = mod.get_gdn_blackwell_jit_cache("h")
        self.assertIs(res, sentinel)
        mock_get.assert_called_once()
        args, kwargs = mock_get.call_args
        self.assertEqual(args, ("gdn_blackwell_h",))
        self.assertTrue(kwargs["enable_tvm_ffi"])
        self.assertEqual(len(kwargs["source_paths"]), 3)
        for p in kwargs["source_paths"]:
            self.assertTrue(Path(p).exists(), p)
        mod.get_gdn_blackwell_jit_cache.cache_clear()


if __name__ == "__main__":
    unittest.main()
