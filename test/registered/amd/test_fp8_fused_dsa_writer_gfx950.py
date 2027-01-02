"""AITER fused FP8 DSA writer parity on GLM-5.2 geometry (gfx942 and gfx950)."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsa.fp8_fused_writer_hip import (
    aiter_fused_fp8_qk_write,
    aiter_fused_fp8_writer_available,
    has_aiter_rope_tables,
    prepare_aiter_rope_caches,
    split_cos_sin_cache,
)
from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.layers.attention.dsa.dsa_indexer_hip import Fp32LayerNormHip
from sglang.srt.layers.layernorm import LayerNorm
from sglang.srt.layers.rotary_embedding import get_rope_wrapper
from sglang.srt.layers.rotary_embedding.rope_variant import (
    DeepseekScalingRotaryEmbedding,
)
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.mistral_large_4 import IdentityRotaryEmbedding
from sglang.srt.utils import is_gfx942_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")
register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

HEADS = 32
HEAD_DIM = 128
ROPE_DIM = 64
PAGE_SIZE = 64
HIDDEN = 1024


def _ue8m0_quant(x: torch.Tensor):
    """CPU/GPU reference for per-1x128 ue8m0 FP8 used by the fused writer."""
    fp8_max = torch.finfo(fp8_dtype).max
    amax = x.detach().float().abs().amax(dim=-1, keepdim=True).clamp_min(1e-4)
    scale = torch.exp2(torch.ceil(torch.log2(amax / fp8_max)))
    y = (x.float() / scale).clamp(-fp8_max, fp8_max)
    return y.to(fp8_dtype), scale.squeeze(-1)


class _Linear(torch.nn.Module):
    def __init__(self, n: int, gen: torch.Generator):
        super().__init__()
        weight = torch.randn(n, HIDDEN, device="cuda", generator=gen) * 0.02
        self.weight = weight.bfloat16()

    def forward(self, x):
        # fp64 accumulation: the bf16 result does not depend on the number of rows.
        return (x.double() @ self.weight.double().t()).bfloat16(), None


def _indexer(architecture: str) -> Indexer:
    config = SimpleNamespace(architectures=[architecture], index_topk=2048)
    with published_topology():
        indexer = Indexer(
            hidden_size=HIDDEN,
            index_n_heads=HEADS,
            index_head_dim=HEAD_DIM,
            rope_head_dim=ROPE_DIM,
            index_topk=2048,
            q_lora_rank=HIDDEN,
            max_position_embeddings=4096,
            rope_theta=10000.0,
            layer_id=0,
            scale_fmt="ue8m0",
            is_neox_style=False,
            config=config,
        ).cuda()
    gen = torch.Generator(device="cuda").manual_seed(1)
    indexer.wq_b = _Linear(HEADS * HEAD_DIM, gen)
    # The model's rope: one combined cos_sin_cache.
    indexer.rotary_emb = DeepseekScalingRotaryEmbedding(
        ROPE_DIM, ROPE_DIM, 4096, 10000, False, 8.0, torch.bfloat16, device="cuda"
    )
    # One GEMM gives a token's key and its head gates.
    indexer.wk_weights_proj = _Linear(HEAD_DIM + HEADS, gen)
    return indexer


@unittest.skipUnless(
    torch.cuda.is_available() and aiter_fused_fp8_writer_available(),
    "needs AITER's fused FP8 writer on gfx942 or gfx950",
)
class TestFp8FusedDsaWriter(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.norm = LayerNorm(HEAD_DIM, dtype=torch.float32).cuda()
        cls.rope = get_rope_wrapper(
            ROPE_DIM,
            rotary_dim=ROPE_DIM,
            max_position=4096,
            base=1_000_000,
            is_neox_style=False,
            device="cuda",
        )
        if not (hasattr(cls.rope, "cos_cache") and hasattr(cls.rope, "sin_cache")):
            raise unittest.SkipTest("AITER split cos/sin RoPE caches are required")
        cls.cos_cache, cls.sin_cache = prepare_aiter_rope_caches(
            cls.rope.cos_cache,
            cls.rope.sin_cache,
            device=torch.device("cuda"),
            dtype=torch.bfloat16,
        )
        cls.rope.cos_cache = cls.rope.cos_cache.to(device="cuda", dtype=torch.bfloat16)
        cls.rope.sin_cache = cls.rope.sin_cache.to(device="cuda", dtype=torch.bfloat16)

    def _inputs(self, tokens: int):
        torch.manual_seed(2026 + tokens)
        q = torch.randn(tokens, HEADS, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
        k = torch.randn(tokens, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
        weights = torch.randn(tokens, HEADS, dtype=torch.bfloat16, device="cuda")
        positions = torch.arange(tokens, dtype=torch.int64, device="cuda")
        slots = torch.arange(tokens, dtype=torch.int64, device="cuda")
        pages = max(1, (tokens + PAGE_SIZE - 1) // PAGE_SIZE)
        return q, k, weights, positions, slots, pages

    def _cache(self, pages: int, fill: int = 0):
        return torch.full(
            (pages, PAGE_SIZE, HEAD_DIM + 4),
            fill,
            dtype=torch.uint8,
            device="cuda",
        )

    def _rotate_k(self, k, positions):
        unused_q = torch.zeros(
            k.shape[0], HEADS, ROPE_DIM, dtype=torch.bfloat16, device="cuda"
        )
        self.rope(positions, unused_q, k[..., :ROPE_DIM])
        return k

    def _separate_no_hadamard(self, q, k, weights, positions, slots, cache, rope=None):
        q_ref = q.clone()
        k_ref = self.norm(k)
        q_rope = q_ref[..., :ROPE_DIM]
        k_rope = k_ref[..., :ROPE_DIM]
        if rope is None:
            self.rope(positions, q_rope, k_rope)
        else:
            q_rot, k_rot = rope(positions, q_rope, k_rope[:, None])
            q_rope.copy_(q_rot)
            k_rope.copy_(k_rot[:, 0])
        q_fp8, q_scale = _ue8m0_quant(q_ref)

        from aiter.ops.cache import indexer_k_quant_and_cache

        indexer_k_quant_and_cache(
            k_ref,
            cache.view(fp8_dtype),
            slots,
            128,
            "ue8m0",
            preshuffle=True,
        )
        weights_out = (
            weights.float() * q_scale.squeeze(-1) * (HEAD_DIM**-0.5) * (HEADS**-0.5)
        )
        return q_fp8, weights_out

    def _fused(self, q, k, weights, positions, slots, cache):
        q_out = torch.empty_like(q, dtype=fp8_dtype)
        weights_out = torch.empty_like(weights, dtype=torch.float32)
        aiter_fused_fp8_qk_write(
            q,
            q_out,
            weights,
            weights_out,
            k,
            cache.view(fp8_dtype),
            slots,
            self.norm.weight,
            self.norm.bias,
            positions,
            self.cos_cache,
            self.sin_cache,
            self.norm.variance_epsilon,
            128,
            "ue8m0",
            (HEAD_DIM**-0.5) * (HEADS**-0.5),
            preshuffle=True,
            is_neox=False,
            compute_all_q_rope=True,
        )
        return q_out, weights_out

    def test_matches_separate_no_hadamard_path(self):
        for tokens in (1, 4, 8, 24, 48, 300):
            with self.subTest(tokens=tokens):
                q, k, weights, positions, slots, pages = self._inputs(tokens)
                ref_cache = self._cache(pages)
                got_cache = self._cache(pages)
                ref_q, ref_weights = self._separate_no_hadamard(
                    q, k, weights, positions, slots, ref_cache
                )
                got_q, got_weights = self._fused(
                    q, k, weights, positions, slots, got_cache
                )
                self.assertTrue(torch.isfinite(got_q.float()).all())
                self.assertTrue(torch.isfinite(got_weights).all())
                # At most one FP8 rounding step apart.
                torch.testing.assert_close(
                    got_q.float(), ref_q.float(), rtol=0.13, atol=0.01
                )
                torch.testing.assert_close(
                    got_weights, ref_weights, rtol=2e-2, atol=1e-6
                )
                self.assertTrue(torch.equal(got_cache, ref_cache))

    def test_combined_rope_table_matches_split_tables(self):
        angles = torch.arange(4096, device="cuda").float().unsqueeze(
            -1
        ) * torch.logspace(0, -6, ROPE_DIM // 2, device="cuda")
        rope = torch.nn.Module()
        rope.register_buffer(
            "cos_sin_cache", torch.cat([angles.cos(), angles.sin()], dim=-1)
        )
        self.assertTrue(has_aiter_rope_tables(rope, allow_combined=True))
        self.assertFalse(has_aiter_rope_tables(rope, allow_combined=False))
        kw = {"device": rope.cos_sin_cache.device, "dtype": torch.bfloat16}
        cos, sin = split_cos_sin_cache(rope, **kw)
        self.assertTrue(torch.equal(cos, angles.cos().bfloat16()))
        self.assertTrue(torch.equal(sin, angles.sin().bfloat16()))
        self.assertTrue(cos.is_contiguous() and sin.is_contiguous())
        # Indexer layers that share a rope share the split copy.
        self.assertEqual(split_cos_sin_cache(rope, **kw)[0].data_ptr(), cos.data_ptr())
        # A replaced table is split again.
        rope.cos_sin_cache = rope.cos_sin_cache.flip(0)
        self.assertTrue(
            torch.equal(
                split_cos_sin_cache(rope, **kw)[0], angles.cos().bfloat16().flip(0)
            )
        )

    def test_lerope_refreshes_the_split_tables_in_place(self):
        rope = DeepseekScalingRotaryEmbedding(
            ROPE_DIM, ROPE_DIM, 4096, 10000, False, 8.0, torch.bfloat16, device="cuda"
        )
        kw = {"device": rope.cos_sin_cache.device, "dtype": torch.bfloat16}
        with torch.inference_mode():  # as a warmup runs
            before = split_cos_sin_cache(rope, **kw)
        old = [table.clone() for table in before]
        with torch.no_grad():  # as a weight update runs
            rope.set_lerope_alpha(torch.linspace(0.5, 1.0, ROPE_DIM // 2))
        after = split_cos_sin_cache(rope, **kw)
        halves = rope.cos_sin_cache.bfloat16().chunk(2, dim=-1)
        for was, table, now, half in zip(old, before, after, halves):
            self.assertEqual(now.data_ptr(), table.data_ptr())
            self.assertTrue(torch.equal(now, half.reshape(now.shape)))
            self.assertFalse(torch.equal(now, was))

    def test_small_negatives_do_not_become_nan(self):
        # 0x80 is -0 in e4m3fn (gfx950) but NaN in e4m3fnuz (gfx942).
        q, k, weights, positions, slots, pages = self._inputs(8)
        q[..., 1::2] = -1e-7
        k[..., 1::2] = k[..., :1]
        cache = self._cache(pages)
        q_out, weights_out = self._fused(q, k, weights, positions, slots, cache)
        self.assertTrue(torch.isfinite(q_out.float()).all())
        self.assertTrue(torch.isfinite(weights_out).all())
        keys = cache.view(pages, -1)[:, : PAGE_SIZE * HEAD_DIM].contiguous()
        self.assertTrue(torch.isfinite(keys.view(fp8_dtype).float()).all())

    def test_k_only_store_matches_fused_keys(self):
        # Below index_topk tokens only K is stored, through the one-launch norm.
        from aiter.ops.cache import indexer_k_quant_and_cache

        norm = Fp32LayerNormHip(HEAD_DIM, dtype=torch.float32).cuda()
        q, k, weights, positions, slots, pages = self._inputs(24)
        fused, k_only = self._cache(pages), self._cache(pages)
        self._fused(q, k, weights, positions, slots, fused)
        indexer_k_quant_and_cache(
            self._rotate_k(norm(k), positions),
            k_only.view(fp8_dtype),
            slots,
            128,
            "ue8m0",
            preshuffle=True,
        )
        self.assertTrue(torch.equal(k_only, fused))

    def test_negative_slot_computes_q_but_does_not_write_k(self):
        q, k, weights, positions, slots, pages = self._inputs(4)
        slots.fill_(-1)
        cache = self._cache(pages, fill=0xA5)
        before = cache.clone()
        q_out, weights_out = self._fused(q, k, weights, positions, slots, cache)
        self.assertTrue(torch.equal(cache, before))
        self.assertTrue(torch.isfinite(q_out.float()).all())
        self.assertTrue(torch.isfinite(weights_out).all())

    def _forward(self, indexer, x, q_lora, positions, slots, cache):
        captured = {}

        def capture_topk(forward_batch, layer_id, q_fp8, weights, metadata):
            captured.update(q_fp8=q_fp8.clone(), weights=weights.clone().squeeze(-1))
            return torch.zeros(q_fp8.shape[0], 1, dtype=torch.int32, device="cuda")

        seq_lens = torch.full_like(slots, 3000, dtype=torch.int32)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            out_cache_loc=slots,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens.cpu(),
            attn_cp_metadata=None,
        )
        pool = SimpleNamespace(
            index_page_size=PAGE_SIZE,
            get_index_k_with_scale_buffer=lambda layer_id: cache,
        )
        backend = SimpleNamespace(
            token_to_kv_pool=pool, get_indexer_metadata=lambda *_: object()
        )
        with (
            published_topology(),
            forward_context(ForwardContext(attn_backend=backend)),
            patch.object(indexer, "_get_topk_paged", capture_topk),
        ):
            indexer.forward_cuda(x, q_lora, positions, batch, 0)
        return captured["q_fp8"], captured["weights"]

    def _assert_near(self, got, ref):
        # The writer rotates with BF16 cos / sin, the separate launches with FP32.
        self.assertGreater(float(ref.norm()), 0)
        self.assertLess(float((got - ref).norm() / ref.norm()), 2e-2)

    @unittest.skipUnless(is_gfx942_supported(), "Mistral-Large-4 uses it on gfx942")
    def test_indexer_matches_the_separate_launches(self):
        for identity in (False, True):
            indexer = _indexer("MistralLarge4ForCausalLM")
            self.assertTrue(indexer.use_aiter_fused_fp8_writer)
            indexer.q_input_norm = Fp32LayerNormHip(HIDDEN, dtype=torch.float32).cuda()
            if identity:  # a NoPE layer; its table grows with the context
                rope = IdentityRotaryEmbedding(indexer.rotary_emb)
                rope._ensure_cos_sin_cache_length(4999)
                indexer.rotary_emb = rope
            first = 4990 if identity else 700
            for tokens in (1, 10):
                with self.subTest(identity=identity, tokens=tokens):
                    gen = torch.Generator(device="cuda").manual_seed(tokens)
                    x, q_lora = torch.randn(
                        2, tokens, HIDDEN, device="cuda", generator=gen
                    ).bfloat16()
                    positions = torch.arange(first, first + tokens, device="cuda")
                    slots = torch.arange(tokens, device="cuda")
                    got_cache, ref_cache = self._cache(1), self._cache(1)
                    got_q, got_weights = self._forward(
                        indexer, x, q_lora, positions, slots, got_cache
                    )
                    q = indexer.wq_b(indexer.q_input_norm(q_lora))[0]
                    k_gates = indexer.wk_weights_proj(x)[0]
                    ref_q, ref_weights = self._separate_no_hadamard(
                        q.view(-1, HEADS, HEAD_DIM),
                        *k_gates.split([HEAD_DIM, HEADS], dim=-1),
                        positions,
                        slots,
                        ref_cache,
                        rope=indexer.rotary_emb,
                    )
                    # The score multiplies both, so their product does not depend on
                    # which of two neighbouring scales a query took.
                    self._assert_near(
                        got_q.float() * got_weights[..., None],
                        ref_q.float() * ref_weights[..., None],
                    )
                    keys = slice(0, PAGE_SIZE * HEAD_DIM)
                    got_k, ref_k = (
                        c.view(-1)[keys].view(fp8_dtype).float()
                        for c in (got_cache, ref_cache)
                    )
                    self._assert_near(got_k, ref_k)
                    if identity:
                        self.assertTrue(torch.equal(got_cache, ref_cache))

    @unittest.skipUnless(is_gfx942_supported(), "Mistral-Large-4 uses it on gfx942")
    def test_other_models_keep_the_separate_launches(self):
        for architecture in ("DeepseekV32ForCausalLM", "GlmMoeDsaForCausalLM"):
            with self.subTest(architecture=architecture):
                self.assertFalse(_indexer(architecture).use_aiter_fused_fp8_writer)


if __name__ == "__main__":
    unittest.main()
