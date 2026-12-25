"""Attention forward-method dispatch of the intel_amx (CPU) backend for MLA."""

import unittest
from types import SimpleNamespace as NS
from unittest import mock

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_common import attention_backend_handler
from sglang.srt.models.deepseek_common.attention_backend_handler import (
    AttentionBackendRegistry,
)
from sglang.srt.models.deepseek_common.attention_forward_methods.forward_methods import (
    AttnForwardMethod,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _attn(
    kv_b_proj_packed=True,
    kv_b_proj_dtype=torch.bfloat16,
    fused_rope=False,
    kv_lora_rank=512,
):
    attn = NS(
        kv_b_proj=NS(
            weight=torch.empty(0, dtype=kv_b_proj_dtype),
            use_intel_amx_backend=kv_b_proj_packed,
        ),
        use_intel_amx_backend=True,
        kv_lora_rank=kv_lora_rank,
        qk_nope_head_dim=128,
    )
    if fused_rope:
        attn.fused_qkv_a_proj_with_mqa = object()
    return attn


def _batch(prefix_lens, extend_lens, forward_mode=ForwardMode.EXTEND):
    return NS(
        forward_mode=forward_mode,
        extend_prefix_lens_cpu=list(prefix_lens),
        extend_seq_lens_cpu=list(extend_lens),
    )


class TestIntelAMXAttentionDispatch(CustomTestCase):
    def setUp(self):
        super().setUp()
        deterministic = NS(enable_deterministic_inference=False)
        for name, value in (
            ("get_exec", NS(deterministic=deterministic)),
            ("_has_mla_extend_attention_cpu", True),
        ):
            patcher = mock.patch.object(
                attention_backend_handler, name, return_value=value
            )
            patcher.start()
            self.addCleanup(patcher.stop)
        self.handler = AttentionBackendRegistry.get_handler("intel_amx")

    def test_no_cached_prefix_is_per_head(self):
        for attn in (_attn(), _attn(kv_b_proj_packed=False)):
            self.assertEqual(
                self.handler(attn, _batch(prefix_lens=[0, 0], extend_lens=[7, 300])),
                AttnForwardMethod.MHA,
            )

    def test_pairs_per_cached_key(self):
        # One sequence on a long prefix: per head from 33 new tokens, the
        # latent kernel's 32-row query block.
        self.assertEqual(
            self.handler(_attn(), _batch(prefix_lens=[32768], extend_lens=[32])),
            AttnForwardMethod.MLA,
        )
        self.assertEqual(
            self.handler(_attn(), _batch(prefix_lens=[32768], extend_lens=[33])),
            AttnForwardMethod.MHA,
        )
        # A fresh prompt adds pairs but no cached keys.
        self.assertEqual(
            self.handler(
                _attn(), _batch(prefix_lens=[32768, 0], extend_lens=[16, 2048])
            ),
            AttnForwardMethod.MHA,
        )
        self.assertEqual(
            self.handler(
                _attn(),
                _batch(prefix_lens=[32768] * 3 + [0], extend_lens=[16] * 3 + [64]),
            ),
            AttnForwardMethod.MLA,
        )

    def test_latent_without_packed_bf16_kv_b_proj(self):
        batch = _batch(prefix_lens=[1024], extend_lens=[2048])
        self.assertEqual(self.handler(_attn(), batch), AttnForwardMethod.MHA)
        self.assertEqual(
            self.handler(_attn(kv_b_proj_packed=False), batch), AttnForwardMethod.MLA
        )
        for dtype in (torch.float16, torch.float8_e4m3fn, torch.int8):
            self.assertEqual(
                self.handler(_attn(kv_b_proj_dtype=dtype), batch),
                AttnForwardMethod.MLA,
            )
        self.assertEqual(
            self.handler(_attn(kv_b_proj_packed=False, fused_rope=True), batch),
            AttnForwardMethod.MLA_FUSED_ROPE_CPU,
        )

    def test_latent_without_the_kernel(self):
        with mock.patch.object(
            attention_backend_handler,
            "_has_mla_extend_attention_cpu",
            return_value=False,
        ):
            self.assertEqual(
                self.handler(_attn(), _batch(prefix_lens=[8], extend_lens=[4096])),
                AttnForwardMethod.MLA,
            )

    def test_latent_when_kv_lora_rank_equals_qk_nope_head_dim(self):
        # The backend tells the per-head layer from the latent one by head size,
        # so with equal sizes a batch on a cached prefix has to stay latent.
        prefix_batch = _batch(prefix_lens=[2048], extend_lens=[100])
        self.assertEqual(self.handler(_attn(), prefix_batch), AttnForwardMethod.MHA)
        self.assertEqual(
            self.handler(_attn(kv_lora_rank=128), prefix_batch), AttnForwardMethod.MLA
        )
        self.assertEqual(
            self.handler(
                _attn(kv_lora_rank=128), _batch(prefix_lens=[0], extend_lens=[100])
            ),
            AttnForwardMethod.MHA,
        )

    def test_decode_and_verify_stay_latent(self):
        for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY):
            self.assertEqual(
                self.handler(
                    _attn(fused_rope=True),
                    _batch(prefix_lens=[1024], extend_lens=[2048], forward_mode=mode),
                ),
                AttnForwardMethod.MLA_FUSED_ROPE_CPU,
            )


if __name__ == "__main__":
    unittest.main()
