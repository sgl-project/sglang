"""Block-FP8 dense MLPs on gfx942: decode must match the other forward modes."""

import os
import unittest
from types import SimpleNamespace

# Set before importing SGLang: the block-FP8 GEMM backend is chosen at import.
os.environ.setdefault("SGLANG_USE_AITER", "1")

import torch

from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.utils import is_gfx942_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.layer_ut_utils import init_single_process_dist, load_linear_weights
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd")


@unittest.skipUnless(is_gfx942_supported(), "gfx942 preshuffles fnuz weights")
class TestDenseSiluBlockFp8Gfx942(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        init_single_process_dist()

    def _make_mlp(self, mlp_cls):
        config = Fp8Config(
            is_checkpoint_fp8_serialized=True,
            activation_scheme="dynamic",
            weight_block_size=[128, 128],
        )
        with set_default_torch_dtype(torch.bfloat16):
            mlp = mlp_cls(
                512, 768, "silu", quant_config=config, reduce_results=False
            ).cuda()
        for layer in (mlp.gate_up_proj, mlp.down_proj):
            weight = torch.randn(layer.weight.shape, device="cuda") * 16
            load_linear_weights(
                layer,
                weight=weight.to(torch.float8_e4m3fn),
                weight_scale_inv=torch.rand_like(layer.weight_scale_inv) / 256,
            )
            layer.quant_method.process_weights_after_loading(layer)
        return mlp

    @torch.inference_mode()
    def test_decode_matches_prefill(self):
        from sglang.srt.models.llama import LlamaMLP
        from sglang.srt.models.qwen2 import Qwen2MLP

        torch.manual_seed(7)
        decode = SimpleNamespace(forward_mode=ForwardMode.DECODE)
        prefill = SimpleNamespace(forward_mode=ForwardMode.EXTEND)
        for mlp_cls in (LlamaMLP, Qwen2MLP):
            mlp = self._make_mlp(mlp_cls)
            self.assertTrue(mlp.down_proj.aiter_bpreshuffled)
            for m in (1, 3, 32):
                with self.subTest(mlp=mlp_cls.__name__, m=m):
                    x = torch.randn(m, 512, device="cuda", dtype=torch.bfloat16)
                    torch.testing.assert_close(
                        mlp(x, decode), mlp(x, prefill), rtol=0, atol=0
                    )


if __name__ == "__main__":
    unittest.main()
