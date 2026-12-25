import types
import unittest

import torch

from sglang.multimodal_gen.runtime.layers.rotary_embedding import get_rope
from sglang.multimodal_gen.runtime.models.encoders import gemma_3


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def _reference_rope(positions, q, k, cache, head_dim):
    """The pre-fusion eager chain, verbatim (per-layer cos/sin rebuild)."""
    positions_flat = positions.flatten().to(device=cache.device, dtype=torch.long)
    cos_sin = cache.index_select(0, positions_flat)
    cos, sin = cos_sin.chunk(2, dim=-1)
    cos = torch.cat((cos, cos), dim=-1).to(device=q.device, dtype=q.dtype)
    sin = torch.cat((sin, sin), dim=-1).to(device=q.device, dtype=q.dtype)
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    num_tokens = positions_flat.shape[0]
    q = q.reshape(num_tokens, -1, head_dim)
    k = k.reshape(num_tokens, -1, head_dim)
    q = q * cos + _rotate_half(q) * sin
    k = k * cos + _rotate_half(k) * sin
    return q, k


def _bare_attention(rotary_pos_emb, head_dim):
    attn = object.__new__(gemma_3.Gemma3Attention)
    attn.rotary_pos_emb = rotary_pos_emb
    attn.head_dim = head_dim
    return attn


def _make_cache(head_dim, base, device, max_position=4096):
    rope = get_rope(
        head_dim,
        rotary_dim=head_dim,
        max_position=max_position,
        base=base,
        is_neox_style=True,
        dtype=torch.float32,
    )
    return types.SimpleNamespace(cos_sin_cache=rope.cos_sin_cache.to(device))


class TestGemma3EncoderRopeFusion(unittest.TestCase):
    def test_eager_fallback_matches_reference_cpu(self):
        torch.manual_seed(0)
        head_dim, heads, kv_heads, seq = 32, 3, 1, 33
        cache = _make_cache(head_dim, 10000.0, torch.device("cpu"), 128)
        attn = _bare_attention(cache, head_dim)
        positions = torch.arange(seq).unsqueeze(0)
        q = torch.randn(1, seq, heads, head_dim)
        k = torch.randn(1, seq, kv_heads, head_dim)
        ref_q, ref_k = _reference_rope(positions, q, k, cache.cos_sin_cache, head_dim)
        q, k = attn._apply_rotary_pos_emb(positions, q, k)
        self.assertTrue(torch.equal(ref_q, q))
        self.assertTrue(torch.equal(ref_k, k))

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_fused_rope_matches_prefusion_chain(self):
        torch.manual_seed(0)
        device = torch.device("cuda")
        for batch, seq, heads, kv_heads, head_dim, base in [
            (2, 257, 4, 1, 256, 10000.0),
            (1, 512, 8, 4, 256, 1000000.0),
            (1, 64, 3, 1, 64, 10000.0),
        ]:
            cache = _make_cache(head_dim, base, device)
            attn = _bare_attention(cache, head_dim)
            positions = torch.arange(seq, device=device).unsqueeze(0).expand(batch, seq)
            q = torch.randn(
                batch, seq, heads, head_dim, device=device, dtype=torch.bfloat16
            )
            k = torch.randn(
                batch, seq, kv_heads, head_dim, device=device, dtype=torch.bfloat16
            )
            ref_q, ref_k = _reference_rope(
                positions, q, k, cache.cos_sin_cache, head_dim
            )
            # shared-table path (what Gemma3TextModel.forward passes down)
            tables = attn._rope_tables(positions, device, torch.bfloat16)
            out_q, out_k = attn._apply_rotary_pos_emb(positions, q, k, tables)
            self.assertTrue(
                torch.equal(out_q, ref_q) and torch.equal(out_k, ref_k),
                f"rope mismatch at {(batch, seq, heads, kv_heads, head_dim, base)}",
            )
            self.assertTrue(
                gemma_3._GEMMA3_ENCODER_ROPE.verified_sigs,
                "fused path was not taken",
            )
            self.assertFalse(gemma_3._GEMMA3_ENCODER_ROPE.disabled)
            # local-table path (rope_tables=None) must match too
            out_q, out_k = attn._apply_rotary_pos_emb(positions, q, k)
            self.assertTrue(torch.equal(out_q, ref_q) and torch.equal(out_k, ref_k))


if __name__ == "__main__":
    unittest.main()
