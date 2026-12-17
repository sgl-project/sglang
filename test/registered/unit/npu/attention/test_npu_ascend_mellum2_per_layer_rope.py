"""NPU unit tests for Mellum2 per-layer-type RoPE (Ascend `forward_prepare_npu` path).

Mellum2 interleaves sliding-window layers (default RoPE) and full-attention layers
(YaRN, with attention_scaling folded into cos/sin). On NPU the QKV projection,
QK RMSNorm and RoPE are fused by ``sgl_kernel_npu.split_qkv_rmsnorm_rope``, which
takes cos/sin primed by ``rotary_emb.get_cos_sin_with_position``. Unlike
Qwen3-MoE, the cos/sin cannot be primed once per PP stage and reused by the
following layers, so ``MellumAttention.forward_prepare_npu`` primes them per layer.

These tests check, for both layer types, that the fused NPU path agrees with
  * the unfused NPU path (``apply_qk_norm`` + ``rotary_emb``), and
  * a float32 HuggingFace-style reference (``transformers`` MellumRotaryEmbedding
    formulas, incl. YaRN interpolation and attention_scaling),
and that reusing the cos/sin of a sliding-window layer on a full-attention layer
is rejected (i.e. the test is sensitive to the bug it guards against).
"""

import math
import unittest
from types import SimpleNamespace
from typing import Dict, Tuple

import torch
import torch_npu  # noqa: F401
from sgl_kernel_npu.operators.norm import split_qkv_rmsnorm_rope

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu

maybe_stub_npu()

from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.layers.rotary_embedding.yarn import YaRNScalingRotaryEmbedding
from sglang.srt.models.mellum import MellumAttention
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=60, suite="extra-a-test-npu")

# Same values as JetBrains/Mellum2-12B-A2.5B config.json.
HEAD_DIM = 128
MAX_POSITION = 131072
ROPE_THETA = 500000
SLIDING_WINDOW = 1024
# rope_parameters["full_attention"]
YARN_ROPE_PARAMS: Dict = {
    "rope_type": "yarn",
    "rope_theta": ROPE_THETA,
    "factor": 16,
    "original_max_position_embeddings": 8192,
    "beta_fast": 32,
    "beta_slow": 1,
    "attention_factor": 1.2772588722239782,
}
RMS_NORM_EPS = 1e-6
# bf16 outputs vs float32 reference: a few bf16 roundings in between.
RTOL, ATOL = 2e-2, 1e-2


def _hf_inv_freq_default(dim: int, base: float) -> torch.Tensor:
    # transformers.models.mellum.modeling_mellum.MellumRotaryEmbedding.compute_default_rope_parameters
    return 1.0 / (base ** (torch.arange(0, dim, 2).float() / dim))


def _hf_inv_freq_yarn(
    dim: int,
    base: float,
    original_max_position: int,
    factor: float,
    beta_fast: float = 32,
    beta_slow: float = 1,
) -> torch.Tensor:
    # transformers.modeling_rope_utils._compute_yarn_parameters
    def find_correction_dim(num_rotations, dim, base, max_position_embeddings):
        return (
            dim * math.log(max_position_embeddings / (num_rotations * 2 * math.pi))
        ) / (2 * math.log(base))

    def find_correction_range(low_rot, high_rot, dim, base, max_position_embeddings):
        low = math.floor(
            find_correction_dim(low_rot, dim, base, max_position_embeddings)
        )
        high = math.ceil(
            find_correction_dim(high_rot, dim, base, max_position_embeddings)
        )
        return max(low, 0), min(high, dim - 1)

    pos_freqs = base ** (torch.arange(0, dim, 2).float() / dim)
    inv_freq_extrapolation = 1.0 / pos_freqs
    inv_freq_interpolation = 1.0 / (factor * pos_freqs)
    low, high = find_correction_range(
        beta_fast, beta_slow, dim, base, original_max_position
    )
    linear_func = (torch.arange(dim // 2).float() - low) / (high - low)
    ramp_func = torch.clamp(linear_func, 0, 1)
    inv_freq_mask = 1 - ramp_func
    return (
        inv_freq_interpolation * (1 - inv_freq_mask)
        + inv_freq_extrapolation * inv_freq_mask
    )


def _hf_cos_sin(
    inv_freq: torch.Tensor, positions: torch.Tensor, scaling: float
) -> Tuple[torch.Tensor, torch.Tensor]:
    # MellumRotaryEmbedding.forward: fp32 freqs, attention_scaling, then cast.
    freqs = positions.float()[..., None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return (emb.cos() * scaling).to(torch.bfloat16), (emb.sin() * scaling).to(
        torch.bfloat16
    )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _rmsnorm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight.float()


class _IdentityProj:
    """Stand-in for qkv_proj: returns the (pre-packed) qkv unchanged."""

    def __call__(self, x):
        return x, None


def _hf_reference(
    qkv: torch.Tensor,
    positions: torch.Tensor,
    num_heads: int,
    num_kv_heads: int,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    inv_freq: torch.Tensor,
    scaling: float,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """HF MellumAttention numerics in float32 (cos/sin are the bf16 values HF would produce)."""
    q_size, kv_size = num_heads * HEAD_DIM, num_kv_heads * HEAD_DIM
    q, k, v = qkv.float().split([q_size, kv_size, kv_size], dim=-1)
    T = positions.shape[0]
    q = q.view(T, num_heads, HEAD_DIM)
    k = k.view(T, num_kv_heads, HEAD_DIM)
    cos, sin = _hf_cos_sin(inv_freq, positions, scaling)
    cos, sin = cos.float()[:, None, :], sin.float()[:, None, :]
    q = _rmsnorm_fp32(q, q_weight, RMS_NORM_EPS)
    k = _rmsnorm_fp32(k, k_weight, RMS_NORM_EPS)
    q = q * cos + _rotate_half(q) * sin
    k = k * cos + _rotate_half(k) * sin
    return (
        q.reshape(T, q_size).to(torch.bfloat16),
        k.reshape(T, kv_size).to(torch.bfloat16),
        v.to(torch.bfloat16),
    )


class TestAscendMellum2PerLayerRope(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("npu:0")
        cls.sliding_rope = get_rope(
            HEAD_DIM,
            rotary_dim=HEAD_DIM,
            max_position=MAX_POSITION,
            base=ROPE_THETA,
            rope_scaling=None,
            dtype=torch.bfloat16,
        ).to(cls.device)
        cls.full_rope = get_rope(
            HEAD_DIM,
            rotary_dim=HEAD_DIM,
            max_position=MAX_POSITION,
            base=ROPE_THETA,
            rope_scaling=dict(YARN_ROPE_PARAMS),
            dtype=torch.bfloat16,
        ).to(cls.device)
        cls.sliding_inv_freq = _hf_inv_freq_default(HEAD_DIM, ROPE_THETA)
        cls.full_inv_freq = _hf_inv_freq_yarn(HEAD_DIM, ROPE_THETA, 8192, 16)

    def _make_attention(
        self, num_heads: int, num_kv_heads: int, rope
    ) -> MellumAttention:
        # MellumAttention.__init__ needs the parallel/context plumbing of the model
        # runner; the path under test only relies on the attributes set below.
        attn = MellumAttention.__new__(MellumAttention)
        torch.nn.Module.__init__(attn)
        attn.head_dim = HEAD_DIM
        attn.num_heads = num_heads
        attn.num_kv_heads = num_kv_heads
        attn.q_size = num_heads * HEAD_DIM
        attn.kv_size = num_kv_heads * HEAD_DIM
        attn.rotary_emb = rope
        attn.q_norm = RMSNorm(HEAD_DIM, eps=RMS_NORM_EPS).to(
            device=self.device, dtype=torch.bfloat16
        )
        attn.k_norm = RMSNorm(HEAD_DIM, eps=RMS_NORM_EPS).to(
            device=self.device, dtype=torch.bfloat16
        )
        with torch.no_grad():
            attn.q_norm.weight.copy_(
                torch.randn(HEAD_DIM, generator=torch.Generator().manual_seed(1)).to(
                    torch.bfloat16
                )
            )
            attn.k_norm.weight.copy_(
                torch.randn(HEAD_DIM, generator=torch.Generator().manual_seed(2)).to(
                    torch.bfloat16
                )
            )
        attn.qkv_proj = _IdentityProj()
        attn.use_fused_qk_norm_rope = False
        attn.alt_stream = None
        return attn

    def _inputs(self, positions, num_heads: int, num_kv_heads: int):
        T = positions.shape[0]
        g = torch.Generator().manual_seed(3)
        qkv = (
            torch.randn(T, (num_heads + 2 * num_kv_heads) * HEAD_DIM, generator=g)
            .to(torch.bfloat16)
            .to(self.device)
        )
        positions = positions.to(self.device)
        return qkv, positions

    @staticmethod
    def _unfused(attn: MellumAttention, qkv, positions):
        q, k, v, rope_positions = attn.apply_qk_norm_rope(qkv, positions, None)
        q, k = attn.rotary_emb(rope_positions, q, k)
        return q, k, v

    def test_rope_types_per_layer(self):
        self.assertNotIsInstance(self.sliding_rope, YaRNScalingRotaryEmbedding)
        self.assertIsInstance(self.full_rope, YaRNScalingRotaryEmbedding)
        self.assertAlmostEqual(
            self.full_rope.mscale, YARN_ROPE_PARAMS["attention_factor"], places=6
        )
        for rope in (self.sliding_rope, self.full_rope):
            self.assertEqual(rope.cos_sin_cache.shape, (MAX_POSITION, HEAD_DIM))
            self.assertTrue(rope.is_neox_style)

    def test_cos_sin_cache_matches_hf(self):
        positions = torch.tensor(
            [
                0,
                1,
                5,
                SLIDING_WINDOW - 1,
                8191,
                8192,
                9000,
                20000,
                60000,
                MAX_POSITION - 1,
            ]
        )
        for rope, inv_freq, scaling in (
            (self.sliding_rope, self.sliding_inv_freq, 1.0),
            (self.full_rope, self.full_inv_freq, YARN_ROPE_PARAMS["attention_factor"]),
        ):
            with self.subTest(rope=type(rope).__name__):
                cos_ref, sin_ref = _hf_cos_sin(inv_freq, positions, scaling)
                cache = rope.cos_sin_cache.cpu()
                half = HEAD_DIM // 2
                torch.testing.assert_close(
                    cache[positions, :half], cos_ref[:, :half], rtol=RTOL, atol=ATOL
                )
                torch.testing.assert_close(
                    cache[positions, half:], sin_ref[:, :half], rtol=RTOL, atol=ATOL
                )
                # get_cos_sin_with_position feeds the fused kernel: (T, 1, 1, head_dim), [cos_d | cos_d].
                rope.get_cos_sin_with_position(positions.to(self.device))
                self.assertEqual(
                    tuple(rope.position_cos.shape), (positions.shape[0], 1, 1, HEAD_DIM)
                )
                self.assertEqual(
                    tuple(rope.position_sin.shape), (positions.shape[0], 1, 1, HEAD_DIM)
                )
                torch.testing.assert_close(
                    rope.position_cos.cpu().view(-1, HEAD_DIM),
                    cos_ref,
                    rtol=RTOL,
                    atol=ATOL,
                )
                torch.testing.assert_close(
                    rope.position_sin.cpu().view(-1, HEAD_DIM),
                    sin_ref,
                    rtol=RTOL,
                    atol=ATOL,
                )

    def test_full_attention_layer_rope_differs_from_sliding(self):
        # YaRN interpolation must be visible at long positions: beyond the original
        # context the two layer types rotate with different frequencies.
        self.assertFalse(
            torch.allclose(
                self.sliding_inv_freq, self.full_inv_freq, rtol=1e-3, atol=1e-9
            )
        )
        pos = torch.tensor([9000, 20000, 60000])
        cos_s, _ = _hf_cos_sin(self.sliding_inv_freq, pos, 1.0)
        cos_f, _ = _hf_cos_sin(
            self.full_inv_freq, pos, YARN_ROPE_PARAMS["attention_factor"]
        )
        self.assertGreater((cos_s.float() - cos_f.float()).abs().mean().item(), 0.1)

    def test_sliding_layer_fused_matches_unfused_and_hf(self):
        positions = torch.tensor(
            [0, 1, 5, 100, SLIDING_WINDOW - 1, 8191, 8192, 9000, 20000, 60000]
        )
        self._check_layer(self.sliding_rope, self.sliding_inv_freq, 1.0, positions)

    def test_full_attention_layer_fused_matches_unfused_and_hf(self):
        positions = torch.tensor(
            [0, 1, 5, 100, SLIDING_WINDOW - 1, 8191, 8192, 9000, 20000, 60000]
        )
        self._check_layer(
            self.full_rope,
            self.full_inv_freq,
            YARN_ROPE_PARAMS["attention_factor"],
            positions,
        )

    def test_single_token_decode(self):
        positions = torch.tensor([20000])
        self._check_layer(self.sliding_rope, self.sliding_inv_freq, 1.0, positions)
        self._check_layer(
            self.full_rope,
            self.full_inv_freq,
            YARN_ROPE_PARAMS["attention_factor"],
            positions,
        )

    def _check_layer(self, rope, inv_freq, scaling, positions):
        # (num_heads, num_kv_heads) after TP=1 / TP=4 / TP=8 of 32Q-4KV heads.
        for num_heads, num_kv_heads in ((32, 4), (8, 1), (4, 1)):
            with self.subTest(
                layer=type(rope).__name__,
                heads=(num_heads, num_kv_heads),
                T=positions.shape[0],
            ):
                attn = self._make_attention(num_heads, num_kv_heads, rope)
                qkv, positions_dev = self._inputs(positions, num_heads, num_kv_heads)
                _, forward_batch, inner_state = attn.forward_prepare_npu(
                    positions_dev, qkv, None
                )
                self.assertIsNone(forward_batch)
                q, k, v, fb, extra = inner_state
                self.assertIsNone(fb)
                self.assertIsNone(extra)
                q_ref, k_ref, v_ref = self._unfused(attn, qkv, positions_dev)
                self.assertEqual(q.dtype, torch.bfloat16)
                self.assertEqual(
                    tuple(q.shape), (positions.shape[0], num_heads * HEAD_DIM)
                )
                self.assertEqual(
                    tuple(k.shape), (positions.shape[0], num_kv_heads * HEAD_DIM)
                )
                self.assertTrue(torch.equal(v, v_ref))
                torch.testing.assert_close(
                    q.float(), q_ref.float(), rtol=RTOL, atol=ATOL
                )
                torch.testing.assert_close(
                    k.float(), k_ref.float(), rtol=RTOL, atol=ATOL
                )

                q_hf, k_hf, v_hf = _hf_reference(
                    qkv.cpu(),
                    positions,
                    num_heads,
                    num_kv_heads,
                    attn.q_norm.weight.cpu(),
                    attn.k_norm.weight.cpu(),
                    inv_freq,
                    scaling,
                )
                torch.testing.assert_close(
                    q.float().cpu(), q_hf.float(), rtol=RTOL, atol=ATOL
                )
                torch.testing.assert_close(
                    k.float().cpu(), k_hf.float(), rtol=RTOL, atol=ATOL
                )
                torch.testing.assert_close(
                    v.float().cpu(), v_hf.float(), rtol=0, atol=0
                )

    def test_forward_prepare_npu_primes_cos_sin_per_layer(self):
        # Layers run back-to-back on the same positions: the full-attention layer must
        # not pick up the cos/sin primed by the sliding-window layer before it.
        positions = torch.tensor([0, 100, 9000, 20000, 60000])
        sliding = self._make_attention(32, 4, self.sliding_rope)
        full = self._make_attention(32, 4, self.full_rope)
        qkv, positions_dev = self._inputs(positions, 32, 4)

        _, _, state_s = sliding.forward_prepare_npu(positions_dev, qkv, None)
        _, _, state_f = full.forward_prepare_npu(positions_dev, qkv, None)
        q_f, k_f = state_f[0], state_f[1]
        q_f_ref, k_f_ref, _ = self._unfused(full, qkv, positions_dev)
        torch.testing.assert_close(q_f.float(), q_f_ref.float(), rtol=RTOL, atol=ATOL)
        torch.testing.assert_close(k_f.float(), k_f_ref.float(), rtol=RTOL, atol=ATOL)

        # Sensitivity check: the same fused op with the *sliding* layer's cos/sin on the
        # full-attention layer must be rejected by the tolerance above.
        sliding.rotary_emb.get_cos_sin_with_position(positions_dev)
        q_bad, k_bad, _ = split_qkv_rmsnorm_rope(
            qkv,
            sliding.rotary_emb.position_sin,
            sliding.rotary_emb.position_cos,
            full.q_size,
            full.kv_size,
            full.head_dim,
            eps=RMS_NORM_EPS,
            q_weight=full.q_norm.weight,
            k_weight=full.k_norm.weight,
        )
        with self.assertRaises(AssertionError):
            torch.testing.assert_close(
                q_bad.float(), q_f_ref.float(), rtol=RTOL, atol=ATOL
            )
        with self.assertRaises(AssertionError):
            torch.testing.assert_close(
                k_bad.float(), k_f_ref.float(), rtol=RTOL, atol=ATOL
            )


class TestAscendSwaSinksRouting(CustomTestCase):
    """Which layers take the attention_sinks branch in forward_extend / forward_decode."""

    def _backend(self, hybrid_swa: bool, use_fia: bool = False):
        from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
            AscendAttnBackend,
        )

        backend = AscendAttnBackend.__new__(AscendAttnBackend)
        backend.is_hybrid_swa = hybrid_swa
        backend.use_fia = use_fia
        return backend

    def test_swa_layers_without_logit_cap_take_the_sinks_path(self):
        # Mellum2: hybrid SWA, no sinks, no logit cap.
        backend = self._backend(hybrid_swa=True)
        layer = SimpleNamespace(sliding_window_size=1024, logit_cap=0.0)
        self.assertTrue(backend._takes_sinks_path(layer, None))

    def test_swa_layers_with_logit_cap_stay_on_the_generic_path(self):
        # Gemma 2 style soft-capping: the attention_sinks kernels have no logit cap.
        backend = self._backend(hybrid_swa=True)
        layer = SimpleNamespace(sliding_window_size=4096, logit_cap=50.0)
        self.assertFalse(backend._takes_sinks_path(layer, None))

    def test_swa_layers_with_logit_cap_keep_the_fia_branch(self):
        # Under FIA these layers already took this branch, which is what applies
        # the sliding window there (not the attention_sinks kernels).
        backend = self._backend(hybrid_swa=True, use_fia=True)
        layer = SimpleNamespace(sliding_window_size=4096, logit_cap=50.0)
        self.assertTrue(backend._takes_sinks_path(layer, None))

    def test_sinks_layers_and_full_attention_layers_are_unchanged(self):
        backend = self._backend(hybrid_swa=True)
        sinks = torch.zeros(4)
        self.assertTrue(
            backend._takes_sinks_path(
                SimpleNamespace(sliding_window_size=None, logit_cap=50.0), sinks
            )
        )
        self.assertFalse(
            backend._takes_sinks_path(
                SimpleNamespace(sliding_window_size=None, logit_cap=0.0), None
            )
        )
        self.assertFalse(
            backend._takes_sinks_path(
                SimpleNamespace(sliding_window_size=-1, logit_cap=0.0), None
            )
        )
        self.assertFalse(
            self._backend(hybrid_swa=False)._takes_sinks_path(
                SimpleNamespace(sliding_window_size=1024, logit_cap=0.0), None
            )
        )


if __name__ == "__main__":
    unittest.main()
