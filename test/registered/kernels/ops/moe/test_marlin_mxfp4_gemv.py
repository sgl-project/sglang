import unittest

import torch

from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import (
    _should_use_mxfp4_gemv,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")


class TestMarlinMxfp4GemvDispatch(unittest.TestCase):
    def _base_kwargs(self, **overrides):
        kw = dict(
            is_cuda_device=True,
            device_major=9,
            skip_inactive_ep=True,
            is_mxfp4_marlin=True,
            activation="situ",
            is_gated=True,
            has_bias=False,
            has_global_scale=False,
            num_tokens=64,
            topk=16,
            local_num_experts=56,
            global_num_experts=896,
            hidden_size=3584,
            intermediate_size=1024,
            w1_scale_shape=(56, 3584 // 32, 2048),
            w2_scale_shape=(56, 1024 // 32, 3584),
            w1_scale_contiguous=True,
            w2_scale_contiguous=True,
            topk_ids_contiguous=True,
            topk_weights_contiguous=True,
            topk_weights_dtype=torch.float32,
        )
        kw.update(overrides)
        return kw

    def test_kimi_k31_decode_shapes_enabled(self):
        for m in (1, 8, 16, 32, 64, 128):
            self.assertTrue(_should_use_mxfp4_gemv(**self._base_kwargs(num_tokens=m)))

    def test_prefill_and_guards_rejected(self):
        self.assertFalse(_should_use_mxfp4_gemv(**self._base_kwargs(num_tokens=256)))
        self.assertFalse(_should_use_mxfp4_gemv(**self._base_kwargs(num_tokens=8192)))
        self.assertFalse(_should_use_mxfp4_gemv(**self._base_kwargs(device_major=10)))
        self.assertFalse(_should_use_mxfp4_gemv(**self._base_kwargs(device_major=8)))
        self.assertFalse(
            _should_use_mxfp4_gemv(**self._base_kwargs(skip_inactive_ep=False))
        )
        self.assertFalse(
            _should_use_mxfp4_gemv(**self._base_kwargs(is_mxfp4_marlin=False))
        )
        self.assertFalse(_should_use_mxfp4_gemv(**self._base_kwargs(activation="silu")))
        self.assertFalse(_should_use_mxfp4_gemv(**self._base_kwargs(has_bias=True)))
        self.assertFalse(
            _should_use_mxfp4_gemv(**self._base_kwargs(local_num_experts=256))
        )
        self.assertFalse(
            _should_use_mxfp4_gemv(
                **self._base_kwargs(topk_weights_dtype=torch.bfloat16)
            )
        )


if __name__ == "__main__":
    unittest.main()
