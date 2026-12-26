import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.linear import QKVParallelLinear
from sglang.srt.layers.quantization.modelopt_quant import (
    ModelOptFp4Config,
    _import_humming_nvfp4,
    _prepare_context_kv,
)
from sglang.srt.models.dflash import DFlashAttention
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestDFlashContextKV(CustomTestCase):
    @torch.inference_mode()
    def test_uses_kv_tail_and_preserves_layer_scales(self):
        humming = _import_humming_nvfp4()
        if humming is None:
            self.skipTest("Humming is unavailable")
        quant_config = ModelOptFp4Config(
            is_checkpoint_nvfp4_serialized=True,
            group_size=16,
            packed_modules_mapping={},
        )
        quant_config.is_w4a16 = True
        x = torch.eye(256, device="cuda", dtype=torch.bfloat16)
        for scale in (0.125, 0.25):
            with torch.device("cuda"):
                layer = QKVParallelLinear(
                    hidden_size=256,
                    head_size=128,
                    total_num_heads=2,
                    total_num_kv_heads=1,
                    bias=False,
                    params_dtype=x.dtype,
                    quant_config=quant_config,
                    parallel_group="replicated",
                )
            # E2M1 codes 2, 4 and 6 represent 1, 2 and 4 respectively.
            layer.weight.fill_(0x22)
            layer.weight[256:384].fill_(0x44)
            layer.weight[384:].fill_(0x66)
            layer.weight_scale.copy_(
                torch.ones(512, 16, device="cuda").to(torch.float8_e4m3fn)
            )
            layer.weight_scale_2.fill_(scale)
            _prepare_context_kv(layer, humming, 256)
            self.assertFalse(layer.context_kv_proj.state_dict())
            attn = SimpleNamespace(
                q_size=256, kv_size=128, v_scale=0.25, qkv_proj=layer
            )
            k, v = DFlashAttention.kv_proj_only(attn, x)
            expected = torch.full_like(x[:, :128], 2 * scale)
            torch.testing.assert_close(k, expected, atol=0, rtol=0)
            torch.testing.assert_close(v, expected * 0.5, atol=0, rtol=0)


if __name__ == "__main__":
    unittest.main()
