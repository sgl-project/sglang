import unittest

import torch
import triton

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.attention.fused_qk_rmsnorm_rope_gate import (
    _fused_qk_rmsnorm_rope_gate_kernel,
    fused_qk_gemma_rmsnorm_rope_gate,
)
from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=8, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def gemma_rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    dtype = x.dtype
    x = x.float()
    x = x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps)
    return (x * (1.0 + weight.float())).to(dtype)


def neox_rope(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, rotary_dim: int
) -> torch.Tensor:
    half = rotary_dim // 2
    rotated, passthrough = x[..., :rotary_dim], x[..., rotary_dim:]
    first, second = rotated[..., :half], rotated[..., half:]
    cos = cos.unsqueeze(1).to(x.dtype)
    sin = sin.unsqueeze(1).to(x.dtype)
    return torch.cat(
        [first * cos - second * sin, second * cos + first * sin, passthrough], dim=-1
    )


def _run_scalar_ref_kernel(
    q_gate: torch.Tensor,
    k: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    eps: float,
    num_q_heads: int,
    num_kv_heads: int,
    head_dim: int,
    rotary_dim: int,
    has_gate: bool = True,
    mrope_axis_map=None,
):
    T = q_gate.shape[0]
    mrope = positions.dim() == 2
    q_out = torch.empty(
        T, num_q_heads * head_dim, dtype=q_gate.dtype, device=q_gate.device
    )
    k_out = torch.empty(T, num_kv_heads * head_dim, dtype=k.dtype, device=k.device)
    gate_out = (
        torch.empty(T, num_q_heads, head_dim, dtype=q_gate.dtype, device=q_gate.device)
        if has_gate
        else q_out
    )
    half_rotary = rotary_dim // 2
    use_pdl = current_arch().supports_pdl
    pdl_kwargs = {"launch_pdl": True} if use_pdl else {}
    _fused_qk_rmsnorm_rope_gate_kernel[(T, num_q_heads + num_kv_heads)](
        q_gate,
        k,
        q_out,
        k_out,
        gate_out,
        q_weight,
        k_weight,
        cos_sin_cache,
        positions,
        mrope_axis_map,
        q_gate.stride(0),
        k.stride(0),
        q_out.stride(0),
        k_out.stride(0),
        gate_out.stride(0),
        cos_sin_cache.stride(0),
        positions.stride(0),
        NUM_Q_HEADS=num_q_heads,
        NUM_KV_HEADS=num_kv_heads,
        HEAD_DIM=head_dim,
        ROTARY_DIM=rotary_dim,
        HALF_ROTARY=half_rotary,
        HEAD_BLOCK=triton.next_power_of_2(head_dim),
        ROT_HALF_BLOCK=triton.next_power_of_2(half_rotary),
        EPS=eps,
        FP16=q_gate.dtype == torch.float16,
        HAS_PASS=rotary_dim < head_dim,
        HAS_GATE=has_gate,
        MROPE=mrope,
        ENABLE_PDL=use_pdl,
        **pdl_kwargs,
    )
    return q_out, k_out, gate_out if has_gate else None


class TestFusedQKRMSNormRoPEGate(CustomTestCase):
    def setUp(self):
        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        torch.manual_seed(0)
        self.tokens = 17
        self.num_q_heads = 8
        self.num_kv_heads = 2
        self.head_dim = 128
        self.rotary_dim = 64
        self.eps = 1e-6
        device, dtype = "cuda", torch.bfloat16
        self.q_gate = torch.randn(
            self.tokens,
            self.num_q_heads * 2 * self.head_dim,
            device=device,
            dtype=dtype,
        )
        self.k = torch.randn(
            self.tokens, self.num_kv_heads * self.head_dim, device=device, dtype=dtype
        )
        self.q_weight = torch.randn(self.head_dim, device=device, dtype=dtype)
        self.k_weight = torch.randn(self.head_dim, device=device, dtype=dtype)
        inv_freq = 10000 ** (
            -torch.arange(self.rotary_dim // 2, device=device).float()
            * 2
            / self.rotary_dim
        )
        angles = torch.arange(512, device=device).float().unsqueeze(1) * inv_freq
        self.cos_sin_cache = torch.cat([angles.cos(), angles.sin()], dim=-1).to(dtype)

    def call(self, positions, cos_sin_cache=None, mrope_axis_map=None, rotary_dim=None):
        if cos_sin_cache is None:
            cos_sin_cache = self.cos_sin_cache
        return fused_qk_gemma_rmsnorm_rope_gate(
            self.q_gate,
            self.k,
            self.q_weight,
            self.k_weight,
            cos_sin_cache,
            positions,
            self.eps,
            self.num_q_heads,
            self.num_kv_heads,
            self.head_dim,
            rotary_dim or self.rotary_dim,
            has_gate=True,
            mrope_axis_map=mrope_axis_map,
        )

    def build_mrope(self, mrope_section, interleaved, head_dim=None):
        hd = head_dim or self.head_dim
        return MRotaryEmbedding(
            head_size=hd,
            rotary_dim=2 * sum(mrope_section),
            max_position_embeddings=1024,
            base=10000,
            is_neox_style=True,
            dtype=torch.bfloat16,
            mrope_section=mrope_section,
            mrope_interleaved=interleaved,
        ).to("cuda")

    def graph_buffer_positions(self, tokens=None):
        t = tokens or self.tokens
        buffer = torch.zeros(3, 4 * t, dtype=torch.int64, device="cuda")
        buffer[:, :t] = torch.stack(
            [
                torch.arange(t, device="cuda") % 7,
                torch.arange(t, device="cuda") % 5 + 3,
                torch.arange(t, device="cuda") % 3 + 11,
            ]
        )
        return buffer[:, :t]

    def test_matches_reference_for_1d_positions(self):
        positions = torch.arange(self.tokens, device="cuda", dtype=torch.int64)
        q_out, k_out, gate_out = self.call(positions)

        packed = self.q_gate.view(self.tokens, self.num_q_heads, 2 * self.head_dim)
        cos, sin = self.cos_sin_cache[positions].chunk(2, dim=-1)
        want_q = neox_rope(
            gemma_rmsnorm(packed[..., : self.head_dim], self.q_weight, self.eps),
            cos,
            sin,
            self.rotary_dim,
        )
        want_k = neox_rope(
            gemma_rmsnorm(
                self.k.view(self.tokens, self.num_kv_heads, self.head_dim),
                self.k_weight,
                self.eps,
            ),
            cos,
            sin,
            self.rotary_dim,
        )
        torch.testing.assert_close(
            q_out.view_as(want_q).float(), want_q.float(), atol=2e-2, rtol=2e-2
        )
        torch.testing.assert_close(
            k_out.view_as(want_k).float(), want_k.float(), atol=2e-2, rtol=2e-2
        )
        torch.testing.assert_close(
            gate_out.float(), packed[..., self.head_dim :].float(), atol=0, rtol=0
        )

    def test_mrope_matches_the_rotary_module(self):
        """With t == h == w every layout agrees, so only distinct rows catch a wrong
        axis. Interleaved [11, 11, 10] is what Qwen3.6-35B-A3B ships, and [24, 20, 20]
        fills the head dimension, leaving no pass-through tail.
        """
        for section, interleaved in (
            ([11, 11, 10], False),
            ([11, 11, 10], True),
            ([24, 20, 20], True),
        ):
            with self.subTest(section=section, interleaved=interleaved):
                rope = self.build_mrope(section, interleaved)
                positions = self.graph_buffer_positions()

                q_in = self.q_gate.view(
                    self.tokens, self.num_q_heads, 2 * self.head_dim
                )[..., : self.head_dim].reshape(self.tokens, -1)
                want_q, want_k = rope.forward_native(
                    positions,
                    gemma_rmsnorm(
                        q_in.view(self.tokens, self.num_q_heads, self.head_dim),
                        self.q_weight,
                        self.eps,
                    ).reshape(self.tokens, -1),
                    gemma_rmsnorm(
                        self.k.view(self.tokens, self.num_kv_heads, self.head_dim),
                        self.k_weight,
                        self.eps,
                    ).reshape(self.tokens, -1),
                )

                q_out, k_out, _gate = self.call(
                    positions,
                    cos_sin_cache=rope.cos_sin_cache,
                    mrope_axis_map=rope.axis_map,
                    rotary_dim=rope.rotary_dim,
                )
                torch.testing.assert_close(
                    q_out.float(), want_q.float(), atol=2e-2, rtol=2e-2
                )
                torch.testing.assert_close(
                    k_out.float(), want_k.float(), atol=2e-2, rtol=2e-2
                )

    def test_qwen35_bf16_rounding_parity_and_iters_invariance(self):
        """Verify Qwen3.5 GQA shape (32Q, 2KV, D=256, R=64) preserves exact BF16
        rounding boundary, non-rotated tail [64:256], gate layout, and bit-exact
        invariance across iters=1 (T=128) vs iters=2 (T=512)."""
        torch.manual_seed(42)
        num_q_heads, num_kv_heads, head_dim, rotary_dim = 32, 2, 256, 64
        q_gate_dim = num_q_heads * 2 * head_dim
        kv_dim = num_kv_heads * head_dim
        tokens = 512
        device, dtype = "cuda", torch.bfloat16

        qkv = torch.randn(tokens, q_gate_dim + 2 * kv_dim, device=device, dtype=dtype)
        q_gate, k, _v = qkv.split([q_gate_dim, kv_dim, kv_dim], dim=-1)
        q_weight = torch.randn(head_dim, device=device, dtype=dtype)
        k_weight = torch.randn(head_dim, device=device, dtype=dtype)
        rope = self.build_mrope([11, 11, 10], interleaved=True, head_dim=head_dim)

        for use_mrope in (False, True):
            with self.subTest(use_mrope=use_mrope):
                if use_mrope:
                    pos_full = self.graph_buffer_positions(tokens)
                    cache = rope.cos_sin_cache
                    axis_map = rope.axis_map
                else:
                    pos_full = torch.arange(tokens, device=device, dtype=torch.int64)
                    cache = rope.cos_sin_cache.to(dtype)
                    axis_map = None

                # Compare against scalar reference kernel (exact BF16 rounding position)
                ref_q, ref_k, ref_g = _run_scalar_ref_kernel(
                    q_gate,
                    k,
                    q_weight,
                    k_weight,
                    cache,
                    pos_full,
                    self.eps,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    rotary_dim,
                    has_gate=True,
                    mrope_axis_map=axis_map,
                )
                opt_q, opt_k, opt_g = fused_qk_gemma_rmsnorm_rope_gate(
                    q_gate,
                    k,
                    q_weight,
                    k_weight,
                    cache,
                    pos_full,
                    self.eps,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    rotary_dim,
                    has_gate=True,
                    mrope_axis_map=axis_map,
                )
                # At most 1 BF16 ULP from fp32 sum reduction order; >99.99% bit-exact
                self.assertGreater((opt_q == ref_q).float().mean().item(), 0.9999)
                self.assertGreater((opt_k == ref_k).float().mean().item(), 0.9999)
                # Check both rotary [0:64] and non-rotated pass-through [64:256]
                opt_q_h = opt_q.view(tokens, num_q_heads, head_dim)
                ref_q_h = ref_q.view(tokens, num_q_heads, head_dim)
                torch.testing.assert_close(
                    opt_q_h[..., :rotary_dim].float(),
                    ref_q_h[..., :rotary_dim].float(),
                    atol=2e-2,
                    rtol=1e-2,
                )
                torch.testing.assert_close(
                    opt_q_h[..., rotary_dim:].float(),
                    ref_q_h[..., rotary_dim:].float(),
                    atol=2e-2,
                    rtol=1e-2,
                )
                torch.testing.assert_close(
                    opt_k.float(), ref_k.float(), atol=2e-2, rtol=1e-2
                )
                torch.testing.assert_close(opt_g, ref_g, atol=0, rtol=0)

                # Verify iters=1 (T=128) matches iters=2 (T=512) bit-for-bit
                pos_128 = pos_full[:, :128] if use_mrope else pos_full[:128]
                q128, k128, g128 = fused_qk_gemma_rmsnorm_rope_gate(
                    q_gate[:128],
                    k[:128],
                    q_weight,
                    k_weight,
                    cache,
                    pos_128,
                    self.eps,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    rotary_dim,
                    has_gate=True,
                    mrope_axis_map=axis_map,
                )
                torch.testing.assert_close(q128, opt_q[:128], atol=0, rtol=0)
                torch.testing.assert_close(k128, opt_k[:128], atol=0, rtol=0)
                torch.testing.assert_close(g128, opt_g[:128], atol=0, rtol=0)

    def test_edge_shapes_and_layouts(self):
        """Cover empty/single token, non-gated layout, FP16, full rotary, TP=8,
        non-power-of-2 dims, large head_dim=512, and non-divisible KV packing."""
        torch.manual_seed(7)
        device = "cuda"
        cases = [
            # (T, nq, nkv, hd, rd, has_gate, dtype, mrope_section)
            (0, 32, 2, 256, 64, True, torch.bfloat16, None),
            (1, 32, 2, 256, 64, True, torch.bfloat16, [11, 11, 10]),
            (7, 4, 1, 256, 64, True, torch.bfloat16, [11, 11, 10]),
            (257, 32, 2, 128, 64, False, torch.bfloat16, None),
            (19, 8, 2, 128, 128, True, torch.bfloat16, None),
            (13, 32, 2, 256, 64, True, torch.float16, None),
            (11, 6, 3, 96, 48, True, torch.bfloat16, None),
            (9, 4, 1, 512, 64, True, torch.bfloat16, None),
            (9, 4, 1, 512, 128, True, torch.bfloat16, None),
            (5, 1, 1, 64, 32, False, torch.bfloat16, None),
        ]
        for T, nq, nkv, hd, rd, has_gate, dtype, section in cases:
            with self.subTest(
                T=T, nq=nq, nkv=nkv, hd=hd, rd=rd, has_gate=has_gate, dtype=dtype
            ):
                q_in_dim = nq * (2 if has_gate else 1) * hd
                kv_dim = nkv * hd
                qkv = torch.randn(T, q_in_dim + 2 * kv_dim, device=device, dtype=dtype)
                q_gate, k, _v = qkv.split([q_in_dim, kv_dim, kv_dim], dim=-1)
                qw = torch.randn(hd, device=device, dtype=dtype)
                kw = torch.randn(hd, device=device, dtype=dtype)
                if section is not None:
                    rope = self.build_mrope(section, interleaved=True, head_dim=hd)
                    cache = rope.cos_sin_cache
                    axis_map = rope.axis_map
                    positions = self.graph_buffer_positions(max(T, 1))[:, :T]
                else:
                    cache = torch.randn(512, rd, device=device, dtype=dtype)
                    axis_map = None
                    positions = torch.arange(T, device=device, dtype=torch.int64)

                q_out, k_out, g_out = fused_qk_gemma_rmsnorm_rope_gate(
                    q_gate,
                    k,
                    qw,
                    kw,
                    cache,
                    positions,
                    self.eps,
                    nq,
                    nkv,
                    hd,
                    rd,
                    has_gate=has_gate,
                    mrope_axis_map=axis_map,
                )
                self.assertEqual(q_out.shape, (T, nq * hd))
                self.assertEqual(k_out.shape, (T, nkv * hd))
                if not has_gate:
                    self.assertIsNone(g_out)
                else:
                    self.assertEqual(g_out.shape, (T, nq, hd))
                if T == 0:
                    continue

                ref_q, ref_k, ref_g = _run_scalar_ref_kernel(
                    q_gate,
                    k,
                    qw,
                    kw,
                    cache,
                    positions,
                    self.eps,
                    nq,
                    nkv,
                    hd,
                    rd,
                    has_gate=has_gate,
                    mrope_axis_map=axis_map,
                )
                tol = 5e-3 if dtype == torch.float16 else 2e-2
                torch.testing.assert_close(
                    q_out.float(), ref_q.float(), atol=tol, rtol=tol
                )
                torch.testing.assert_close(
                    k_out.float(), ref_k.float(), atol=tol, rtol=tol
                )
                if has_gate:
                    torch.testing.assert_close(g_out, ref_g, atol=0, rtol=0)

    def test_rejects_positions_and_map_apart(self):
        flat = torch.arange(self.tokens, device="cuda", dtype=torch.int64)
        axis_map = self.build_mrope([11, 11, 10], interleaved=True).axis_map
        cases = ((flat.unsqueeze(0).repeat(3, 1), None), (flat, axis_map))
        for positions, axis_map_passed in cases:
            with self.subTest(mrope_positions=positions.dim() == 2):
                with self.assertRaises(AssertionError):
                    self.call(positions, mrope_axis_map=axis_map_passed)

    def test_tokens_past_int32_offset(self):
        """Past 2**31 elements of the packed QKV projection, the last tokens must
        match the same tokens run alone."""
        num_q_heads, num_kv_heads, head_dim = 16, 4, 256
        q_gate_dim = 2 * num_q_heads * head_dim
        kv_dim = num_kv_heads * head_dim
        width = q_gate_dim + 2 * kv_dim
        tokens = 2**31 // width + 2
        # qkv and cos_sin_cache in, then q, k and gate out.
        required = tokens * (width + self.rotary_dim + q_gate_dim + kv_dim) * 2
        if torch.cuda.mem_get_info()[0] < required + (1 << 30):
            self.skipTest("Requires about 9 GiB of free GPU memory")
        qkv = torch.randn(tokens, width, device="cuda", dtype=torch.bfloat16)
        q_weight = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16)
        k_weight = torch.randn(head_dim, device="cuda", dtype=torch.bfloat16)
        cos_sin_cache = torch.randn(
            tokens, self.rotary_dim, device="cuda", dtype=torch.bfloat16
        )
        positions = torch.arange(tokens, device="cuda", dtype=torch.int64)

        def run(rows):
            return fused_qk_gemma_rmsnorm_rope_gate(
                qkv[rows, :q_gate_dim],
                qkv[rows, q_gate_dim : q_gate_dim + kv_dim],
                q_weight,
                k_weight,
                cos_sin_cache,
                positions[rows],
                self.eps,
                num_q_heads,
                num_kv_heads,
                head_dim,
                self.rotary_dim,
                has_gate=True,
            )

        n = 4096
        for out, tail in zip(run(slice(None)), run(slice(-n, None))):
            torch.testing.assert_close(out[-n:], tail, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
