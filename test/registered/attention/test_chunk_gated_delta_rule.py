import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.fla import chunk as chunk_mod
from sglang.kernels.ops.attention.fla import chunk_o, kda
from sglang.kernels.ops.attention.fla.chunk import (
    CHUNK_SIZE,
    chunk_gated_delta_rule,
    chunk_gated_delta_rule_fwd_h,
)
from sglang.kernels.ops.attention.fla.chunk_delta_h import (
    chunk_gated_delta_rule_fwd_h as triton_chunk_gated_delta_rule_fwd_h,
)
from sglang.kernels.ops.attention.fla.chunk_intra import chunk_kda_fwd_intra
from sglang.kernels.ops.attention.fla.cumsum import chunk_local_cumsum
from sglang.kernels.ops.attention.fla.fused_recurrent import (
    fused_recurrent_gated_delta_rule,
)
from sglang.kernels.ops.attention.fla.index import prepare_chunk_indices
from sglang.srt.utils import get_device, is_hip
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cuda_ci,
    register_xpu_ci,
)

register_cuda_ci(est_time=9, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=14, stage="base-b", runner_config="1-gpu-large-amd")
register_xpu_ci(est_time=930, suite="extra-scheduled-test-1-gpu-xpu")


@unittest.skipIf(
    not (torch.cuda.is_available() or torch.xpu.is_available()),
    "Test requires CUDA or XPU",
)
class TestChunkGatedDeltaRule(unittest.TestCase):
    """Test chunk_gated_delta_rule against token-by-token fused_recurrent reference."""

    ATOL = 2e-2
    RTOL = 1e-2

    def _run_reference(self, pool_init, cache_indices, q, k, v, g, beta):
        """Per-batch token-by-token reference using fused_recurrent_gated_delta_rule.

        initial_state shape: [N, H, V, K] (native layout on this branch).
        """
        B = cache_indices.shape[0]
        T_per_seq = q.shape[1] // B
        pool = pool_init.clone()
        h_cur = pool[cache_indices].contiguous().clone()

        o_list = []
        for b in range(B):
            sl = slice(b * T_per_seq, (b + 1) * T_per_seq)
            o_b, h_b = fused_recurrent_gated_delta_rule(
                q=q[0, sl].unsqueeze(0),
                k=k[0, sl].unsqueeze(0),
                v=v[0, sl].unsqueeze(0),
                g=g[0, sl].unsqueeze(0),
                beta=beta[0, sl].unsqueeze(0),
                initial_state=h_cur[b : b + 1],
                output_final_state=True,
                use_qk_l2norm_in_kernel=True,
            )
            o_list.append(o_b)
            h_cur[b] = h_b[0]

        pool[cache_indices] = h_cur
        return torch.cat(o_list, dim=1), pool

    def _run_chunk(self, pool_init, cache_indices, q, k, v, g, beta, cu_seqlens):
        """Run chunk_gated_delta_rule with native [V, K] pool."""
        pool = pool_init.clone()
        o, _, _ = chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=pool,
            initial_state_indices=cache_indices,
            cu_seqlens=cu_seqlens,
            head_first=False,
            use_qk_l2norm_in_kernel=True,
        )
        return o, pool

    def test_resume_from_track_snapshot_matches_full_prefill(self):
        """Resuming a prefill from the fp32 track snapshot must give bitwise the same
        output and final state as one prefill over the whole sequence; resuming from the
        per-chunk state h (rounded to bf16) does not, which made prefix-cache hits on
        hybrid GDN models change their decode results."""
        device = get_device()
        Hk, Hv, K, V, L = 16, 48, 128, 128, 128
        torch.manual_seed(0)
        q = torch.randn(1, L, Hk, K, dtype=torch.bfloat16, device=device)
        k = torch.randn(1, L, Hk, K, dtype=torch.bfloat16, device=device)
        v = torch.randn(1, L, Hv, V, dtype=torch.bfloat16, device=device)
        g = -torch.rand(1, L, Hv, dtype=torch.float32, device=device) * 0.5
        beta = torch.rand(1, L, Hv, dtype=torch.bfloat16, device=device)
        idx = torch.zeros(1, dtype=torch.int32, device=device)

        def run(lo, state, **track):
            cu_seqlens = torch.tensor([0, L - lo], dtype=torch.long, device=device)
            o, _, h = chunk_gated_delta_rule(
                *(t[:, lo:] for t in (q, k, v, g, beta)),
                initial_state=state,
                initial_state_indices=idx,
                cu_seqlens=cu_seqlens,
                head_first=False,
                use_qk_l2norm_in_kernel=True,
                **track,
            )
            return o, h

        full_state = torch.zeros(1, Hv, V, K, dtype=torch.float32, device=device)
        snapshot = torch.empty_like(full_state)
        o_full, h_full = run(
            0,
            full_state,
            track_state=snapshot,
            track_chunk_idx=torch.ones(1, dtype=torch.int32, device=device),
        )
        resumed_state = snapshot.clone()
        o_resumed, _ = run(64, resumed_state)
        self.assertTrue(torch.equal(o_resumed, o_full[:, 64:]))
        self.assertTrue(torch.equal(resumed_state, full_state))

        rounded_state = h_full[0, 1].float().unsqueeze(0).contiguous()
        run(64, rounded_state)
        self.assertFalse(torch.equal(rounded_state, full_state))

    @patch.object(chunk_o, "is_batch_invariant_mode_enabled", lambda: True)
    def test_short_sequence_output_independent_of_batchmates(self):
        """In batch-invariant mode a short sequence must give bitwise the same output
        alone and packed with other sequences: the output kernel's tile must not shrink
        with the batch's total length (it did, which made deterministic inference
        batch-variant)."""
        device = get_device()
        Hk, Hv, K, V = 16, 48, 128, 128
        for L in range(10, 17):
            for seed in range(6):
                torch.manual_seed(seed * 1000 + L)
                q = torch.randn(1, L, Hk, K, dtype=torch.bfloat16, device=device)
                k = torch.randn(1, L, Hk, K, dtype=torch.bfloat16, device=device)
                v = torch.randn(1, L, Hv, V, dtype=torch.bfloat16, device=device)
                g = -torch.rand(1, L, Hv, dtype=torch.float32, device=device) * 0.5
                beta = torch.rand(1, L, Hv, dtype=torch.bfloat16, device=device)
                outs = []
                for n in (1, 2):
                    cu_seqlens = torch.arange(
                        0, (n + 1) * L, L, dtype=torch.long, device=device
                    )
                    o = chunk_gated_delta_rule(
                        *(torch.cat([t] * n, dim=1) for t in (q, k, v, g, beta)),
                        initial_state=torch.zeros(
                            n, Hv, V, K, dtype=torch.float32, device=device
                        ),
                        initial_state_indices=torch.arange(
                            n, dtype=torch.int32, device=device
                        ),
                        cu_seqlens=cu_seqlens,
                        head_first=False,
                        use_qk_l2norm_in_kernel=True,
                    )[0]
                    outs.append(o[:, :L])
                self.assertTrue(torch.equal(outs[0], outs[1]), f"L={L} seed={seed}")

    def _check_shape(
        self, B, T_per_seq, H, K, V, pool_size, sequential_indices=False, seed=42
    ):
        """Run correctness check for one (B, T_per_seq, H, K, V, pool_size) config."""
        device = get_device()
        dtype = torch.bfloat16
        T = B * T_per_seq

        torch.manual_seed(seed)

        if sequential_indices:
            cache_indices = torch.arange(B, dtype=torch.int32, device=device)
        else:
            perm = torch.randperm(pool_size, device=device)[:B]
            cache_indices = perm.to(torch.int32)

        pool_init = (
            torch.randn(pool_size, H, V, K, dtype=torch.float32, device=device) * 0.1
        )
        cu_seqlens = torch.zeros(B + 1, dtype=torch.long, device=device)
        cu_seqlens[1:] = (
            torch.arange(1, B + 1, dtype=torch.long, device=device) * T_per_seq
        )

        q = torch.randn(1, T, H, K, dtype=dtype, device=device)
        k = torch.randn(1, T, H, K, dtype=dtype, device=device)
        v = torch.randn(1, T, H, V, dtype=dtype, device=device)
        g = torch.nn.functional.logsigmoid(
            torch.randn(1, T, H, dtype=dtype, device=device)
        )
        beta = torch.sigmoid(torch.randn(1, T, H, dtype=dtype, device=device))

        o_ref, pool_ref = self._run_reference(
            pool_init, cache_indices, q, k, v, g, beta
        )
        o_new, pool_new = self._run_chunk(
            pool_init, cache_indices, q, k, v, g, beta, cu_seqlens
        )

        self.assertTrue(
            torch.allclose(
                o_ref.float(), o_new.float(), atol=self.ATOL, rtol=self.RTOL
            ),
            f"Output mismatch: max_diff="
            f"{(o_ref.float() - o_new.float()).abs().max().item():.2e}",
        )

        ref_slots = pool_ref[cache_indices].contiguous()
        new_slots = pool_new[cache_indices].contiguous()
        self.assertTrue(
            torch.allclose(
                ref_slots.float(), new_slots.float(), atol=self.ATOL, rtol=self.RTOL
            ),
            f"State mismatch: max_diff="
            f"{(ref_slots.float() - new_slots.float()).abs().max().item():.2e}",
        )

    def test_zero_log_decay_between_nonzero_decays(self):
        """Chunk prefill where many tokens do not decay (g == 0), so the cumulative
        log decay between two of them is zero only up to FP32 cumsum rounding."""
        device = get_device()
        T, H, K, V = 192, 16, 128, 128
        torch.manual_seed(0)
        q = torch.randn(1, T, H, K, dtype=torch.bfloat16, device=device)
        k = torch.randn(1, T, H, K, dtype=torch.bfloat16, device=device)
        v = torch.randn(1, T, H, V, dtype=torch.bfloat16, device=device)
        # Every third token decays; this is how an n=3 Gated DeltaProduct prefill
        # expands its gates.
        g = torch.zeros(1, T, H, dtype=torch.float32, device=device)
        g[:, ::3] = -torch.rand(1, len(range(0, T, 3)), H, device=device)
        beta = torch.rand(1, T, H, dtype=torch.bfloat16, device=device)
        idx = torch.zeros(1, dtype=torch.int32, device=device)
        cu_seqlens = torch.tensor([0, T], dtype=torch.long, device=device)
        pool_init = torch.randn(1, H, V, K, dtype=torch.float32, device=device) * 0.1

        o_ref, pool_ref = self._run_reference(pool_init, idx, q, k, v, g, beta)
        o, pool = self._run_chunk(pool_init, idx, q, k, v, g, beta, cu_seqlens)

        torch.testing.assert_close(
            o.float(), o_ref.float(), atol=self.ATOL, rtol=self.RTOL
        )
        torch.testing.assert_close(pool, pool_ref, atol=self.ATOL, rtol=self.RTOL)

    # ------------------------------------------------------------------
    # Production-style configs (Qwen3-Next)
    # ------------------------------------------------------------------
    def test_production_nt1(self):
        self._check_shape(B=4, T_per_seq=64, H=16, K=128, V=128, pool_size=32)

    def test_production_nt2(self):
        self._check_shape(B=4, T_per_seq=128, H=16, K=128, V=128, pool_size=32)

    def test_production_nt4(self):
        self._check_shape(B=4, T_per_seq=256, H=16, K=128, V=128, pool_size=32)

    # ------------------------------------------------------------------
    # Batch size sweep
    # ------------------------------------------------------------------
    def test_batch_1(self):
        self._check_shape(B=1, T_per_seq=128, H=16, K=128, V=128, pool_size=32)

    def test_batch_2(self):
        self._check_shape(B=2, T_per_seq=128, H=16, K=128, V=128, pool_size=32)

    def test_batch_8(self):
        self._check_shape(B=8, T_per_seq=128, H=16, K=128, V=128, pool_size=64)

    def test_batch_16(self):
        self._check_shape(B=16, T_per_seq=64, H=16, K=128, V=128, pool_size=128)

    def test_batch_32(self):
        self._check_shape(B=32, T_per_seq=32, H=16, K=128, V=128, pool_size=256)

    @unittest.skipUnless(
        torch.cuda.is_available(),
        "The read-only initial-state path is not implemented by the XPU chunk kernel",
    )
    def test_read_only_initial_state_supports_duplicate_indices(self):
        """MIS item branches may share one query-end state without updating it."""
        device = get_device()
        dtype = torch.bfloat16
        batch_size, tokens_per_item = 3, 65
        num_heads, key_dim, value_dim = 4, 32, 32
        total_tokens = batch_size * tokens_per_item

        torch.manual_seed(1234)
        pool_init = torch.randn(
            4,
            num_heads,
            value_dim,
            key_dim,
            dtype=torch.float32,
            device=device,
        )
        duplicate_indices = torch.tensor([2, 2, 2], dtype=torch.int32, device=device)
        cu_seqlens = torch.arange(
            0,
            total_tokens + 1,
            tokens_per_item,
            dtype=torch.int32,
            device=device,
        )
        q = torch.randn(1, total_tokens, num_heads, key_dim, dtype=dtype, device=device)
        k = torch.randn_like(q)
        v = torch.randn(
            1, total_tokens, num_heads, value_dim, dtype=dtype, device=device
        )
        g = torch.nn.functional.logsigmoid(
            torch.randn(1, total_tokens, num_heads, dtype=dtype, device=device)
        )
        beta = torch.sigmoid(
            torch.randn(1, total_tokens, num_heads, dtype=dtype, device=device)
        )

        expected, _ = self._run_reference(
            pool_init, duplicate_indices, q, k, v, g, beta
        )
        actual_pool = pool_init.clone()
        actual, _, _ = chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=actual_pool,
            initial_state_indices=duplicate_indices,
            cu_seqlens=cu_seqlens,
            head_first=False,
            use_qk_l2norm_in_kernel=True,
            inplace_update=False,
        )

        torch.testing.assert_close(
            actual.float(), expected.float(), atol=self.ATOL, rtol=self.RTOL
        )
        self.assertTrue(torch.equal(actual_pool, pool_init))

        updating_pool = pool_init.clone()
        chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=updating_pool,
            initial_state_indices=torch.arange(
                batch_size, dtype=torch.int32, device=device
            ),
            cu_seqlens=cu_seqlens,
            head_first=False,
            use_qk_l2norm_in_kernel=True,
        )
        self.assertFalse(
            torch.equal(updating_pool[:batch_size], pool_init[:batch_size])
        )

    # ------------------------------------------------------------------
    # Head count sweep
    # ------------------------------------------------------------------
    def test_heads_4(self):
        self._check_shape(B=4, T_per_seq=128, H=4, K=128, V=128, pool_size=32)

    def test_heads_8(self):
        self._check_shape(B=4, T_per_seq=128, H=8, K=128, V=128, pool_size=32)

    def test_heads_32(self):
        self._check_shape(B=4, T_per_seq=128, H=32, K=128, V=128, pool_size=32)

    def test_heads_64(self):
        self._check_shape(B=4, T_per_seq=128, H=64, K=128, V=128, pool_size=32)

    # ------------------------------------------------------------------
    # K != V  (exercises that [V,K] != [K,V] byte-order matters)
    # ------------------------------------------------------------------
    def test_dim_64x64(self):
        self._check_shape(B=4, T_per_seq=128, H=16, K=64, V=64, pool_size=32)

    def test_dim_k_lt_v(self):
        self._check_shape(B=4, T_per_seq=128, H=16, K=64, V=128, pool_size=32)

    def test_dim_k_gt_v(self):
        self._check_shape(B=4, T_per_seq=128, H=16, K=128, V=64, pool_size=32)

    @unittest.skipIf(
        is_hip(),
        "K=V=256 head dim exceeds the FLA chunk triton kernel's shared-memory "
        "budget on ROCm (out-of-resource at launch); smaller head dims pass.",
    )
    def test_dim_256x256(self):
        self._check_shape(B=4, T_per_seq=128, H=16, K=256, V=256, pool_size=32)

    # ------------------------------------------------------------------
    # Short sequences (T < chunk_size=64)
    # ------------------------------------------------------------------
    def test_seqlen_1(self):
        self._check_shape(B=4, T_per_seq=1, H=16, K=128, V=128, pool_size=32)

    def test_seqlen_7(self):
        self._check_shape(B=4, T_per_seq=7, H=16, K=128, V=128, pool_size=32)

    def test_seqlen_16(self):
        self._check_shape(B=4, T_per_seq=16, H=16, K=128, V=128, pool_size=32)

    def test_seqlen_32(self):
        self._check_shape(B=4, T_per_seq=32, H=16, K=128, V=128, pool_size=32)

    # ------------------------------------------------------------------
    # Multi-chunk and large pool
    # ------------------------------------------------------------------
    def test_multi_chunk_nt8(self):
        self._check_shape(B=4, T_per_seq=512, H=16, K=128, V=128, pool_size=32)

    def test_large_pool(self):
        self._check_shape(B=4, T_per_seq=128, H=16, K=128, V=128, pool_size=512)

    # ------------------------------------------------------------------
    # Long prompts (many chunks; regression test for cross-chunk errors)
    # ------------------------------------------------------------------
    def test_long_prompt(self):
        for B, T_per_seq in [(1, 1024), (1, 1536), (1, 2048), (2, 1024)]:
            with self.subTest(T_per_seq=T_per_seq):
                self._check_shape(
                    B=B, T_per_seq=T_per_seq, H=16, K=128, V=128, pool_size=32
                )

    # ------------------------------------------------------------------
    # Combined stress
    # ------------------------------------------------------------------
    def test_stress(self):
        self._check_shape(B=32, T_per_seq=128, H=32, K=128, V=128, pool_size=256)

    # ------------------------------------------------------------------
    # Sequential-index variants (pool_size == B, indices = 0..B-1)
    # ------------------------------------------------------------------
    def test_seq_idx_b4(self):
        self._check_shape(
            B=4,
            T_per_seq=128,
            H=16,
            K=128,
            V=128,
            pool_size=4,
            sequential_indices=True,
        )

    def test_seq_idx_b8(self):
        self._check_shape(
            B=8,
            T_per_seq=128,
            H=16,
            K=128,
            V=128,
            pool_size=8,
            sequential_indices=True,
        )

    def test_seq_idx_h32(self):
        self._check_shape(
            B=4,
            T_per_seq=128,
            H=32,
            K=128,
            V=128,
            pool_size=4,
            sequential_indices=True,
        )

    def test_seq_idx_h64(self):
        self._check_shape(
            B=4,
            T_per_seq=128,
            H=64,
            K=128,
            V=128,
            pool_size=4,
            sequential_indices=True,
        )

    def test_seq_idx_stress(self):
        self._check_shape(
            B=32,
            T_per_seq=128,
            H=32,
            K=128,
            V=128,
            pool_size=32,
            sequential_indices=True,
        )

    # ------------------------------------------------------------------
    # Padded rows (idle DP ranks under breakable CUDA graph prefill)
    # ------------------------------------------------------------------

    def test_padded_state_index_is_skipped(self):
        """Rows carrying state index -1 must be skipped, not addressed.

        Without the guard the sentinel reaches pointer arithmetic and
        addresses before the state pool.
        """
        device = get_device()
        dtype = torch.bfloat16
        B, T_per_seq, H, K, V, pool_size = 4, 64, 4, 128, 128, 8
        T = B * T_per_seq
        torch.manual_seed(0)

        pool_init = (
            torch.randn(pool_size, H, V, K, dtype=torch.float32, device=device) * 0.1
        )
        cu_seqlens = torch.zeros(B + 1, dtype=torch.long, device=device)
        cu_seqlens[1:] = (
            torch.arange(1, B + 1, dtype=torch.long, device=device) * T_per_seq
        )
        q = torch.randn(1, T, H, K, dtype=dtype, device=device)
        k = torch.randn(1, T, H, K, dtype=dtype, device=device)
        v = torch.randn(1, T, H, V, dtype=dtype, device=device)
        g = torch.nn.functional.logsigmoid(
            torch.randn(1, T, H, dtype=dtype, device=device)
        )
        beta = torch.sigmoid(torch.randn(1, T, H, dtype=dtype, device=device))

        # "all padded" is the idle-DP-rank case that faulted.
        for label, indices in (("mixed", [0, -1, 2, -1]), ("all_padded", [-1] * B)):
            with self.subTest(label):
                cache_indices = torch.tensor(indices, dtype=torch.int32, device=device)
                o, pool = self._run_chunk(
                    pool_init, cache_indices, q, k, v, g, beta, cu_seqlens
                )
                # Forces a sync: an out-of-bounds access surfaces here.
                self.assertTrue(torch.isfinite(o.float()).all())

                untouched = [s for s in range(pool_size) if s not in indices]
                self.assertTrue(
                    torch.equal(pool[untouched], pool_init[untouched]),
                    f"{label}: padded rows wrote into the state pool",
                )

    # ------------------------------------------------------------------
    # Long packed prefills (chunk-state offsets beyond the int32 range)
    # ------------------------------------------------------------------

    def test_chunk_state_slot_beyond_int32_offset(self):
        """A sequence whose chunk-state offset exceeds int32 must fill its own slots.

        Chunk states are addressed by chunk_offsets[i] * H * V * K elements.
        Computed in int32, that product wraps once it passes 2**31: between
        2**31 and 2**32 the sequence writes before the buffer, and at 2**32 it
        lands on slot 0, over the first sequence's chunk states. The test sits
        exactly at 2**32 so the bug shows up as a failed comparison rather
        than an illegal memory access.

        Two sequences with identical inputs and identical initial states must
        produce identical chunk states, whatever offset they sit at.
        """
        device = get_device()
        dtype = torch.bfloat16
        Hg = H = 32
        K = V = 128
        T_per_seq = 2 * CHUNK_SIZE
        nt_seq = T_per_seq // CHUNK_SIZE
        # First chunk slot whose element offset lands on a multiple of 2**32.
        overflow_slot = 2**32 // (H * V * K)
        num_chunks = overflow_slot + nt_seq
        torch.manual_seed(0)

        k_seq = torch.randn(1, T_per_seq, Hg, K, dtype=dtype, device=device)
        w_seq = 0.1 * torch.randn(1, T_per_seq, H, K, dtype=dtype, device=device)
        u_seq = torch.randn(1, T_per_seq, H, V, dtype=dtype, device=device)
        # g enters this kernel already cumulatively summed within each chunk.
        g_seq = (
            torch.nn.functional.logsigmoid(
                torch.randn(1, T_per_seq, H, dtype=torch.float32, device=device) + 4.0
            )
            .view(1, nt_seq, CHUNK_SIZE, H)
            .cumsum(dim=2)
            .view(1, T_per_seq, H)
        )
        k = torch.cat([k_seq, k_seq], dim=1)
        w = torch.cat([w_seq, w_seq], dim=1)
        u = torch.cat([u_seq, u_seq], dim=1)
        g = torch.cat([g_seq, g_seq], dim=1)

        state = torch.randn(1, H, V, K, dtype=torch.float32, device=device) * 0.1
        pool = state.repeat(2, 1, 1, 1)
        state_indices = torch.tensor([0, 1], dtype=torch.int32, device=device)
        cu_seqlens = torch.tensor(
            [0, T_per_seq, 2 * T_per_seq], dtype=torch.long, device=device
        )
        # The second sequence sits behind the chunks of earlier, already
        # scheduled sequences; only their slots are reserved here, not their
        # tokens, which keeps the test to one chunk-state buffer.
        chunk_offsets = cu_seqlens.new_tensor([0, overflow_slot])
        # chunk_indices never reaches the kernel; its length sizes that buffer.
        chunk_indices = cu_seqlens.new_zeros(num_chunks, 2)

        buffer_bytes = num_chunks * H * V * K * dtype.itemsize
        free_bytes, _ = getattr(torch, device).mem_get_info()
        if free_bytes < buffer_bytes + 2**30:
            self.skipTest(
                f"needs {buffer_bytes / 2**30 + 1:.1f} GiB of free device memory"
            )

        # Poison the block the buffer is about to be carved out of, so an
        # unwritten slot cannot pass for a correctly written one. This relies
        # on the caching allocator handing the same-sized block back.
        poison = torch.empty(num_chunks * H * V * K, dtype=dtype, device=device)
        poison.fill_(float("nan"))
        del poison
        h, _ = chunk_gated_delta_rule_fwd_h(
            k=k,
            w=w,
            u=u,
            g=g,
            initial_state=pool,
            initial_state_indices=state_indices,
            cu_seqlens=cu_seqlens,
            chunk_indices=chunk_indices,
            chunk_offsets=chunk_offsets,
        )
        same = torch.equal(h[0, overflow_slot : overflow_slot + nt_seq], h[0, :nt_seq])
        del h
        getattr(torch, device).empty_cache()

        self.assertTrue(
            same,
            "chunk states of the sequence past the int32 offset were written "
            "somewhere other than its own slots",
        )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_inplace_v_new_parity_and_guards(self):
        device, dtype = "cuda", torch.bfloat16
        torch.manual_seed(7)
        for cu_seqlens, shape in (
            (None, (2, 128, 4, 64, 64)),
            (
                torch.tensor([0, 70, 128, 128], dtype=torch.long, device=device),
                (1, 128, 4, 64, 64),
            ),
        ):
            B, T, H, K, V = shape
            N = B if cu_seqlens is None else len(cu_seqlens) - 1
            k = torch.randn(B, T, H, K, dtype=dtype, device=device)
            w = 0.1 * torch.randn(B, T, H, K, dtype=dtype, device=device)
            u = torch.randn(B, T, H, V, dtype=dtype, device=device)
            g = -torch.rand(B, T, H, dtype=torch.float32, device=device) * 0.2
            s0 = torch.randn(N, H, V, K, dtype=torch.float32, device=device) * 0.1
            idx = torch.arange(N, dtype=torch.int32, device=device)
            s_ref, s_opt = s0.clone(), s0.clone()
            h_ref, v_ref = triton_chunk_gated_delta_rule_fwd_h(
                k=k,
                w=w,
                u=u,
                g=g,
                initial_state=s_ref,
                initial_state_indices=idx,
                cu_seqlens=cu_seqlens,
                inplace_v_new=False,
            )
            u_in = u.clone()
            h_opt, v_opt = triton_chunk_gated_delta_rule_fwd_h(
                k=k,
                w=w,
                u=u_in,
                g=g,
                initial_state=s_opt,
                initial_state_indices=idx,
                cu_seqlens=cu_seqlens,
                inplace_v_new=True,
            )
            self.assertEqual(v_opt.data_ptr(), u_in.data_ptr())
            self.assertTrue(torch.equal(h_opt, h_ref))
            self.assertTrue(torch.equal(v_opt, v_ref))
            self.assertTrue(torch.equal(s_opt, s_ref))

            u_nc = u.transpose(1, 2).contiguous().transpose(1, 2)
            u_nc_orig = u_nc.clone()
            _, v_nc = triton_chunk_gated_delta_rule_fwd_h(
                k=k,
                w=w,
                u=u_nc,
                g=g,
                initial_state=s0.clone(),
                initial_state_indices=idx,
                cu_seqlens=cu_seqlens,
                inplace_v_new=True,
            )
            self.assertNotEqual(v_nc.data_ptr(), u_nc.data_ptr())
            self.assertTrue(torch.equal(u_nc, u_nc_orig))

            u_grad = u.clone().requires_grad_(True)
            _, v_grad = triton_chunk_gated_delta_rule_fwd_h(
                k=k,
                w=w,
                u=u_grad,
                g=g,
                initial_state=s0.clone(),
                initial_state_indices=idx,
                cu_seqlens=cu_seqlens,
                inplace_v_new=True,
            )
            self.assertNotEqual(v_grad.data_ptr(), u_grad.data_ptr())
            self.assertTrue(torch.equal(v_grad, v_ref))
            self.assertTrue(torch.equal(u_grad.detach(), u))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_gdn_and_kda_release_intermediates_parity_and_hbm(self):
        device, dtype = "cuda", torch.bfloat16
        T, H, K, V = 2048, 16, 128, 128
        cu = torch.tensor([0, 1024, T], dtype=torch.long, device=device)
        idx = torch.arange(2, dtype=torch.int32, device=device)
        torch.manual_seed(11)
        q = torch.randn(1, T, H, K, dtype=dtype, device=device)
        k = torch.nn.functional.normalize(
            torch.randn(1, T, H, K, dtype=torch.float32, device=device), dim=-1
        ).to(dtype)
        v = torch.randn(1, T, H, V, dtype=dtype, device=device) * 0.1
        g = torch.nn.functional.logsigmoid(
            torch.randn(1, T, H, dtype=dtype, device=device)
        )
        beta = torch.sigmoid(torch.randn(1, T, H, dtype=dtype, device=device))
        s0 = torch.randn(2, H, V, K, dtype=torch.float32, device=device) * 0.05
        scale = K**-0.5

        def measure_peak(fn):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
            out = fn()
            torch.cuda.synchronize()
            return torch.cuda.max_memory_allocated() - before, out

        orig_gdn_fwd_h = chunk_mod.chunk_gated_delta_rule_fwd_h
        chunk_gated_delta_rule(q, k, v, g, beta, scale, s0.clone(), idx, cu_seqlens=cu)

        s_ref, s_opt = s0.clone(), s0.clone()
        with patch.object(
            chunk_mod,
            "chunk_gated_delta_rule_fwd_h",
            lambda *a, **kw: orig_gdn_fwd_h(*a, **{**kw, "inplace_v_new": False}),
        ):
            peak_ref, (o_ref, _, _) = measure_peak(
                lambda: chunk_gated_delta_rule(
                    q, k, v, g, beta, scale, s_ref, idx, cu_seqlens=cu
                )
            )
        peak_opt, (o_opt, _, _) = measure_peak(
            lambda: chunk_gated_delta_rule(
                q, k, v, g, beta, scale, s_opt, idx, cu_seqlens=cu
            )
        )
        self.assertTrue(torch.equal(o_opt, o_ref))
        self.assertTrue(torch.equal(s_opt, s_ref))
        self.assertLess(peak_opt, peak_ref)

        gk = -torch.rand(1, T, H, K, dtype=dtype, device=device) * 0.5
        ci = prepare_chunk_indices(cu, 64)
        gk_cs = chunk_local_cumsum(
            gk, chunk_size=64, scale=kda.RCP_LN2, cu_seqlens=cu, chunk_indices=ci
        )
        for fuse in (False, True):
            _, u_intra, _, _, _, _ = chunk_kda_fwd_intra(
                q=q,
                k=k,
                v=v,
                gk=gk_cs,
                beta=beta,
                scale=scale,
                cu_seqlens=cu,
                chunk_size=64,
                chunk_indices=ci,
                safe_gate=False,
                fuse_diagonal=fuse,
                fuse_recompute=fuse,
            )
            self.assertNotEqual(u_intra.data_ptr(), v.data_ptr())

        orig_fwd_h = kda.chunk_gated_delta_rule_fwd_h
        s_kda_ref, s_kda_opt = s0.clone(), s0.clone()
        v_kda_ref, v_kda_opt = v.clone(), v.clone()
        kda.chunk_kda_fwd(
            q, k, v.clone(), gk, beta, scale, s0.clone(), idx, cu_seqlens=cu
        )
        with patch.object(
            kda,
            "chunk_gated_delta_rule_fwd_h",
            lambda *a, **kw: orig_fwd_h(*a, **{**kw, "inplace_v_new": False}),
        ):
            peak_kda_ref, o_kda_ref = measure_peak(
                lambda: kda.chunk_kda_fwd(
                    q, k, v_kda_ref, gk, beta, scale, s_kda_ref, idx, cu_seqlens=cu
                )
            )
        peak_kda_opt, o_kda_opt = measure_peak(
            lambda: kda.chunk_kda_fwd(
                q, k, v_kda_opt, gk, beta, scale, s_kda_opt, idx, cu_seqlens=cu
            )
        )
        self.assertTrue(torch.equal(o_kda_opt, o_kda_ref))
        self.assertTrue(torch.equal(s_kda_opt, s_kda_ref))
        self.assertLess(peak_kda_opt, peak_kda_ref)


if __name__ == "__main__":
    unittest.main()
