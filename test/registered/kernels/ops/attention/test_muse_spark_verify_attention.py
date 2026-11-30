"""
Tests the opt-in SM90 speculative-verify attention for Muse Spark
(``verify_attention.py``: 8 query tokens per request, 16 query and 2 KV heads of
size 64, FP8 KV pages of one token) for bit equality with the route it stands in
front of: FA3 paged attention on the same cache followed by the output norm gate.
The start-up self-test must pass on SM90 with and without a rotary embedding.
"""

import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=180, stage="base-b-kernel-unit", runner_config="1-gpu-large")

EPS, SLOTS, MAX_K = 1e-6, 16384, 8192


def _is_sm90() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9


@unittest.skipIf(not _is_sm90(), "verify attention requires an SM90 GPU")
class TestMuseSparkVerifyAttention(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from sgl_fa3 import get_scheduler_metadata  # noqa: F401

            from sglang.kernels.ops.attention.flash_attention_v3 import (  # noqa: F401
                flash_attn_with_kvcache,
            )
        except ImportError as error:
            raise unittest.SkipTest(f"FA3 kernel not available: {error}")
        import sglang.srt.layers.muse_spark.verify_attention as verify_attention

        cls.va = verify_attention
        cls.generator = torch.Generator(device="cuda").manual_seed(1130)

    def test_start_up_self_test_passes(self):
        device = torch.cuda.current_device()
        for rope in (True, False):
            self.assertIsNotNone(self.va.build_prepare(device, rope, EPS), rope)

    def _case(self, batch, rope, window):
        from sglang.kernels.ops.attention.flash_attention_v3 import (
            flash_attn_with_kvcache,
        )
        from sglang.kernels.ops.layernorm.muse_spark_norm_gate_jit import rms_norm_gate

        gen, t = self.generator, 8 * batch
        qkv = torch.randn((t, 2304), dtype=torch.bfloat16, device="cuda", generator=gen)
        cache = lambda: (
            torch.randn((SLOTS + 1, 2, 64), device="cuda", generator=gen)
            .clamp(-8, 8)
            .to(torch.float8_e4m3fn)
        )
        kc, vc = cache(), cache()
        loc = (torch.randperm(SLOTS, device="cuda", generator=gen)[:t] + 1).long()
        pos = torch.randint(0, 4096, (t,), device="cuda", generator=gen)
        angles = torch.rand((4096, 32), device="cuda", generator=gen) * 6.28
        cs = torch.cat([angles.cos(), angles.sin()], dim=-1).float() if rope else None
        lengths = torch.randint(
            8, MAX_K + 1, (batch,), device="cuda", generator=gen, dtype=torch.int32
        )
        table = torch.randint(
            1,
            SLOTS + 1,
            (batch, MAX_K),
            device="cuda",
            generator=gen,
            dtype=torch.int32,
        )
        cu = torch.arange(batch + 1, dtype=torch.int32, device="cuda") * 8
        bounds = (window - 1, 0) if window else (-1, -1)
        self.assertTrue(self.va.compatible(qkv, kc, vc, loc, pos, cs, (table, lengths)))
        # Writes K and V of the new tokens into the cache and returns Q in FP8.
        q, _, _ = self.va.prepare(
            qkv, kc, vc, loc, pos, cs, EPS, lengths, MAX_K, window
        )
        raw = flash_attn_with_kvcache(
            q=q.view(t, 16, 64),
            k_cache=kc.view(-1, 1, 2, 64),
            v_cache=vc.view(-1, 1, 2, 64),
            page_table=table,
            cache_seqlens=lengths,
            cu_seqlens_q=cu,
            max_seqlen_q=8,
            softmax_scale=0.125,
            causal=True,
            window_size=bounds,
        )
        reference = rms_norm_gate(
            raw.view(t, 1024), qkv[:, -1024:], head_dim=64, eps=EPS
        )
        output = self.va.run_attention(
            qkv, kc, vc, loc, pos, cs, lengths, table, window, 0.125, EPS
        )
        return torch.equal(output.view(torch.int16), reference.view(torch.int16))

    def test_equals_fa3_and_norm_gate_bits(self):
        wrong = []
        for batch in (1, 2, 3, 8, 17, 32):
            for rope, window in ((True, 2048), (True, 0), (False, 0)):
                if not self._case(batch, rope, window):
                    wrong.append((batch, rope, window))
        self.assertEqual(wrong, [])

    def test_declines_other_shapes(self):
        qkv = torch.zeros((12, 2304), dtype=torch.bfloat16, device="cuda")
        kc = torch.zeros((64, 2, 64), dtype=torch.float8_e4m3fn, device="cuda")
        loc = torch.arange(1, 13, device="cuda")
        # 12 rows are not a multiple of the 8 draft tokens.
        self.assertFalse(
            self.va.compatible(qkv, kc, torch.zeros_like(kc), loc, loc, None)
        )
        qkv = torch.zeros((16, 2304), dtype=torch.bfloat16, device="cuda")
        loc = torch.arange(1, 17, device="cuda")
        bf16_cache = torch.zeros((64, 2, 64), dtype=torch.bfloat16, device="cuda")
        self.assertFalse(
            self.va.compatible(qkv, bf16_cache, bf16_cache.clone(), loc, loc, None)
        )
        # K and V must not overlap.
        self.assertFalse(self.va.compatible(qkv, kc, kc, loc, loc, None))


if __name__ == "__main__":
    unittest.main()
