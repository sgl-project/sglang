import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
import triton
import triton.language as tl

import sglang.kernels.ops.attention.fla.fused_recurrent as fused_recurrent
from sglang.kernels.ops.attention.fla.chunk_intra_token_parallel import (
    chunk_kda_fwd_intra_token_parallel,
)
from sglang.kernels.ops.attention.fla.cumsum import chunk_local_cumsum
from sglang.kernels.ops.attention.fla.fused_recurrent import (
    fused_recurrent_kda_packed_decode,
)
from sglang.kernels.ops.attention.fla.index import prepare_chunk_indices
from sglang.kernels.ops.attention.fla.kda import (
    chunk_kda,
    fused_recurrent_kda,
    kda_gate_chunk_cumsum,
)
from sglang.kernels.ops.attention.linear.fused_sigmoid_gating_recurrent import (
    fused_sigmoid_gating_delta_rule_update,
)
from sglang.srt.utils.device import get_device
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=34, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=22, stage="base-b", runner_config="1-gpu-large-amd")


@triton.jit
def _normalize_qk_reference(X, Y, K: tl.constexpr, BK: tl.constexpr):
    offsets = tl.program_id(0) * K + tl.arange(0, BK)
    x = tl.load(X + offsets, tl.arange(0, BK) < K, other=0).to(tl.float32)
    reciprocal_norm = 1.0 / tl.sqrt(tl.sum(x * x) + 1e-6)
    tl.store(Y + offsets, x * reciprocal_norm, tl.arange(0, BK) < K)


@unittest.skipIf(not torch.cuda.is_available(), "Test requires CUDA")
class TestRecurrentQKNormalization(unittest.TestCase):
    def test_fused_matches_pre_normalized_inputs(self):
        torch.manual_seed(42)
        device = get_device()
        for is_kda in (False, True):
            for K in (32, 64, 128):
                with self.subTest(is_kda=is_kda, head_dim=K):
                    B, T, H, V = 2, 4, 2, 32
                    # Exact sums of squares isolate normalization arithmetic
                    # from the standalone kernel's different reduction layout.
                    q = torch.randint(-8, 9, (B, T, H, K), device=device).float()
                    k = torch.randint(-8, 9, q.shape, device=device).float()
                    normalized_q, normalized_k = (
                        torch.empty_like(q),
                        torch.empty_like(k),
                    )
                    for raw, normalized in ((q, normalized_q), (k, normalized_k)):
                        _normalize_qk_reference[(B * T * H,)](
                            raw, normalized, K, triton.next_power_of_2(K), num_warps=1
                        )

                    state = torch.randn(B, H, V, K, device=device)
                    reference_state = state.clone()
                    gate_dim = H * K if is_kda else H
                    common = dict(
                        A_log=torch.randn(H, device=device),
                        a=torch.randn(B, T, gate_dim, device=device),
                        dt_bias=torch.randn(gate_dim, device=device),
                        softplus_beta=1.0,
                        softplus_threshold=20.0,
                        v=torch.randn(B, T, H, V, device=device),
                        b=torch.randn(B, T, H, device=device),
                        initial_state_indices=torch.arange(B, device=device),
                        is_kda=is_kda,
                    )
                    expected = fused_sigmoid_gating_delta_rule_update(
                        q=normalized_q,
                        k=normalized_k,
                        initial_state_source=reference_state,
                        use_qk_l2norm_in_kernel=False,
                        **common,
                    )
                    actual = fused_sigmoid_gating_delta_rule_update(
                        q=q,
                        k=k,
                        initial_state_source=state,
                        use_qk_l2norm_in_kernel=True,
                        **common,
                    )
                    self.assertTrue(torch.equal(actual, expected))
                    self.assertTrue(torch.equal(state, reference_state))


@unittest.skipIf(
    not (torch.cuda.is_available() or torch.xpu.is_available()),
    "Test requires CUDA or XPU",
)
class TestKDAFusedSigmoidGatingRecurrent(unittest.TestCase):
    def setUp(self):
        self.device = get_device()
        self.token_num = 4
        self.query_start_loc = torch.tensor([0, 1, 2, 3, 4], device=self.device)
        self.cache_indices = torch.tensor([0, 2, 5, 8], device=self.device)
        self.local_num_heads = 8
        self.head_dim = 128
        self.cache_len = 64

        self.A_log = torch.randn(
            1, 1, self.local_num_heads, 1, dtype=torch.float32, device=self.device
        )
        self.a = torch.randn(
            1,
            self.token_num,
            self.local_num_heads * self.head_dim,
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.dt_bias = torch.randn(
            self.local_num_heads * self.head_dim,
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.softplus_beta = 1.0
        self.softplus_threshold = 20.0
        self.q = torch.randn(
            1,
            self.token_num,
            self.local_num_heads,
            self.head_dim,
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.k = torch.randn(
            1,
            self.token_num,
            self.local_num_heads,
            self.head_dim,
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.v = torch.randn(
            1,
            self.token_num,
            self.local_num_heads,
            self.head_dim,
            dtype=torch.bfloat16,
            device=self.device,
        )
        self.beta = torch.randn(
            1,
            self.token_num,
            self.local_num_heads,
            dtype=torch.bfloat16,
            device=self.device,
        )

        self.ssm_states = torch.zeros(
            self.cache_len,
            self.local_num_heads,
            self.head_dim,
            self.head_dim,
            dtype=torch.float32,
            device=self.device,
        )

    def run_fused(self):
        ssm_states = self.ssm_states.clone()
        core_attn_out = fused_sigmoid_gating_delta_rule_update(
            A_log=self.A_log,
            dt_bias=self.dt_bias,
            q=self.q,
            k=self.k,
            v=self.v,
            a=self.a,
            b=self.beta,
            initial_state_source=ssm_states,
            initial_state_indices=self.cache_indices,
            cu_seqlens=self.query_start_loc,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=self.softplus_beta,
            softplus_threshold=self.softplus_threshold,
            is_kda=True,
        )
        return core_attn_out, ssm_states[self.cache_indices]

    def run_kda(self):
        b = self.beta.float().sigmoid()
        # Reference gate activation using torch ops:
        #   g = -exp(A_log) * softplus(raw_g + dt_bias)
        H, K = self.local_num_heads, self.head_dim
        raw_g = self.a.float()  # [1, T, H*K]
        if self.dt_bias is not None:
            raw_g = raw_g + self.dt_bias.float()
        g = -torch.exp(
            self.A_log.float().view(1, 1, H, 1)
        ) * torch.nn.functional.softplus(raw_g.view(1, -1, H, K))
        initial_state = self.ssm_states[self.cache_indices].clone()
        core_attn_out, last_state = fused_recurrent_kda(
            q=self.q,
            k=self.k,
            v=self.v,
            g=g,
            beta=b,
            initial_state=initial_state,
            use_qk_l2norm_in_kernel=True,
            cu_seqlens=self.query_start_loc,
        )
        return core_attn_out, last_state

    def test_kda_fused_sigmoid_gating_recurrent(self):
        core_attn_out, last_state = self.run_fused()
        core_attn_out_ref, last_state_ref = self.run_kda()
        abs_diff_out = (core_attn_out - core_attn_out_ref).abs().max()
        abs_diff_state = (last_state - last_state_ref).abs().max()
        print(f"{abs_diff_out=}, {abs_diff_state=}")
        self.assertTrue(
            torch.allclose(core_attn_out, core_attn_out_ref, rtol=1e-3, atol=1e-4)
        )
        self.assertTrue(torch.allclose(last_state, last_state_ref))


@unittest.skipIf(not torch.cuda.is_available(), "Test requires CUDA")
class TestKDAGateChunkCumsum(unittest.TestCase):
    """Test kda_gate_chunk_cumsum against torch reference (gate activation + cumsum)."""

    CHUNK_SIZE = 64

    def _ref_gate_cumsum(self, raw_g, A_log, dt_bias, cu_seqlens, chunk_size):
        """Reference: torch gate activation then chunk_local_cumsum."""
        B, T, H, K = raw_g.shape
        g = raw_g.float()
        if dt_bias is not None:
            g = g + dt_bias.float().view(1, 1, H, K)
        g = -torch.exp(A_log.float().view(1, 1, H, 1)) * torch.nn.functional.softplus(g)
        chunk_indices = (
            prepare_chunk_indices(cu_seqlens, chunk_size)
            if cu_seqlens is not None
            else None
        )
        return chunk_local_cumsum(
            g, chunk_size=chunk_size, cu_seqlens=cu_seqlens, chunk_indices=chunk_indices
        )

    def _run_case(self, B, T_per_seq, H, K, use_bias, use_varlen):
        T = B * T_per_seq
        torch.manual_seed(42)
        raw_g = torch.randn(1, T, H, K, dtype=torch.bfloat16, device="cuda")
        A_log = torch.randn(H, dtype=torch.float32, device="cuda") * 0.5
        dt_bias = (
            torch.randn(H * K, dtype=torch.float32, device="cuda") * 0.1
            if use_bias
            else None
        )
        cu_seqlens = (
            torch.arange(
                0, (B + 1) * T_per_seq, T_per_seq, dtype=torch.long, device="cuda"
            )
            if use_varlen
            else None
        )

        out_fused = kda_gate_chunk_cumsum(
            raw_g,
            A_log=A_log,
            chunk_size=self.CHUNK_SIZE,
            dt_bias=dt_bias,
            cu_seqlens=cu_seqlens,
        )
        out_ref = self._ref_gate_cumsum(
            raw_g, A_log, dt_bias, cu_seqlens, self.CHUNK_SIZE
        )

        max_diff = (out_fused - out_ref).abs().max().item()
        rel_diff = max_diff / (out_ref.abs().mean().item() + 1e-8)
        return max_diff, rel_diff

    def test_varlen_with_bias(self):
        max_diff, rel_diff = self._run_case(
            B=4, T_per_seq=256, H=16, K=128, use_bias=True, use_varlen=True
        )
        self.assertLess(
            max_diff, 1e-3, f"max_diff={max_diff:.2e}, rel_diff={rel_diff:.2e}"
        )

    def test_varlen_no_bias(self):
        max_diff, rel_diff = self._run_case(
            B=4, T_per_seq=256, H=16, K=128, use_bias=False, use_varlen=True
        )
        self.assertLess(
            max_diff, 1e-3, f"max_diff={max_diff:.2e}, rel_diff={rel_diff:.2e}"
        )

    def test_fixed_len_with_bias(self):
        max_diff, rel_diff = self._run_case(
            B=4, T_per_seq=256, H=16, K=128, use_bias=True, use_varlen=False
        )
        self.assertLess(
            max_diff, 1e-3, f"max_diff={max_diff:.2e}, rel_diff={rel_diff:.2e}"
        )

    def test_single_seq_long(self):
        max_diff, rel_diff = self._run_case(
            B=1, T_per_seq=2048, H=16, K=128, use_bias=True, use_varlen=True
        )
        self.assertLess(
            max_diff, 1e-3, f"max_diff={max_diff:.2e}, rel_diff={rel_diff:.2e}"
        )

    def test_small_head_dim(self):
        max_diff, rel_diff = self._run_case(
            B=4, T_per_seq=128, H=8, K=64, use_bias=True, use_varlen=True
        )
        self.assertLess(
            max_diff, 1e-3, f"max_diff={max_diff:.2e}, rel_diff={rel_diff:.2e}"
        )


@unittest.skipIf(not torch.cuda.is_available(), "Test requires CUDA")
class TestKDAPrefillBeyondInt32TokenOffset(unittest.TestCase):
    """A packed sequence starting past 2**31 / (H * K) tokens must read and write its own rows.

    Its row offset bos * H * K exceeds int32 there. Computed in int32 it wraps
    negative: the gate cumsum kernels fault and the token-parallel intra-chunk
    kernel writes the wrong rows.
    """

    H, K, BT, BC = 32, 128, 64, 16
    L_B = 1024

    def setUp(self):
        self.L_A = 2**31 // (self.H * self.K) + 4096
        self.T = self.L_A + self.L_B
        self.cu_packed = torch.tensor(
            [0, self.L_A, self.T], dtype=torch.long, device="cuda"
        )
        self.cu_alone = torch.tensor([0, self.L_B], dtype=torch.long, device="cuda")
        torch.manual_seed(0)

    def _require_free_gib(self, gib):
        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes < gib * 2**30:
            self.skipTest(f"needs {gib} GiB of free device memory")

    def _assert_second_sequence_matches(self, fn, *tensors):
        alone = fn(*(t[:, self.L_A :].contiguous() for t in tensors), self.cu_alone)
        packed = fn(*tensors, self.cu_packed)[:, self.L_A :]
        self.assertTrue(torch.equal(packed, alone))

    def test_gate_cumsum(self):
        self._require_free_gib(20)
        H, K, BT = self.H, self.K, self.BT
        raw_g = (torch.randn(1, self.T, H, K, device="cuda") * 0.5 - 2.0).to(
            torch.bfloat16
        )
        A_log = torch.randn(H, device="cuda") * 0.1
        dt_bias = torch.randn(H * K, device="cuda") * 0.1
        with self.subTest("chunk_local_cumsum"):
            self._assert_second_sequence_matches(
                lambda g, cu: chunk_local_cumsum(g, chunk_size=BT, cu_seqlens=cu),
                raw_g,
            )
        with self.subTest("kda_gate_chunk_cumsum"):
            self._assert_second_sequence_matches(
                lambda g, cu: kda_gate_chunk_cumsum(
                    g, A_log=A_log, chunk_size=BT, dt_bias=dt_bias, cu_seqlens=cu
                ),
                raw_g,
            )

    def test_intra_token_parallel(self):
        self._require_free_gib(32)
        H, K, BT, BC = self.H, self.K, self.BT, self.BC
        shape = (1, self.T, H, K)
        bf16 = dict(device="cuda", dtype=torch.bfloat16)
        q = F.normalize(torch.randn(shape, **bf16), dim=-1)
        k = F.normalize(torch.randn(shape, **bf16), dim=-1)
        gk = chunk_local_cumsum(
            -F.softplus(torch.randn(shape, **bf16) * 0.5 - 2.0), chunk_size=BT
        )
        beta = torch.rand(1, self.T, H, **bf16).sigmoid()

        def intra(q, k, gk, beta, cu):
            n = q.shape[1]
            # The kernel only fills the diagonal blocks; zero the rest.
            Aqk = torch.zeros(1, n, H, BT, device="cuda", dtype=torch.bfloat16)
            Akk = torch.zeros(1, n, H, BC, device="cuda", dtype=torch.float32)
            chunk_kda_fwd_intra_token_parallel(
                q=q,
                k=k,
                gk=gk,
                beta=beta,
                Aqk=Aqk,
                Akk=Akk,
                scale=K**-0.5,
                cu_seqlens=cu,
                chunk_size=BT,
                sub_chunk_size=BC,
            )
            return torch.cat([Aqk.float(), Akk], dim=-1)

        self._assert_second_sequence_matches(intra, q, k, gk, beta)


@unittest.skipIf(not torch.cuda.is_available(), "Test requires CUDA")
class TestKDAChunkExponentDomain(CustomTestCase):
    """Guard KDA prefill against mixing natural-log gates with exp2 kernels."""

    @staticmethod
    def _naive_recurrent(q, k, v, g, beta, initial_state, lengths):
        q, k, v, g, beta = (tensor.float() for tensor in (q, k, v, g, beta))
        scale = q.shape[-1] ** -0.5
        output = torch.empty_like(v)
        final_state = initial_state.float().clone()

        offset = 0
        for sequence_index, length in enumerate(lengths):
            state = final_state[sequence_index]
            for token_index in range(offset, offset + length):
                state = state * g[0, token_index].exp().unsqueeze(-2)
                residual = v[0, token_index] - torch.einsum(
                    "hvk,hk->hv", state, k[0, token_index]
                )
                state = state + torch.einsum(
                    "hv,hk->hvk",
                    residual * beta[0, token_index, :, None],
                    k[0, token_index],
                )
                output[0, token_index] = (
                    torch.einsum("hvk,hk->hv", state, q[0, token_index]) * scale
                )
            final_state[sequence_index] = state
            offset += length
        return output, final_state

    @staticmethod
    def _relative_rmse(actual, expected):
        error = (actual.float() - expected.float()).square().mean().sqrt()
        baseline = expected.float().square().mean().sqrt().clamp_min(1e-8)
        return (error / baseline).item()

    @torch.inference_mode()
    def test_chunk_prefill_matches_natural_exp_recurrence(self):
        device = get_device()
        dtype = torch.bfloat16
        num_heads, head_dim = 2, 64

        cases = (
            ([129], False, False),
            ([15, 16, 17, 63, 65], True, True),
            # 129 chunks x 2 heads = 258 CTAs > 256 -> _small_grid=False: exercises
            # the standalone (non-fused) diagonal and recompute kernels.
            ([2] * 129, True, False),
        )
        for lengths, use_varlen, fuse_gate in cases:
            with self.subTest(
                lengths=lengths, use_varlen=use_varlen, fuse_gate=fuse_gate
            ):
                torch.manual_seed(42)
                total_tokens = sum(lengths)
                shape = (1, total_tokens, num_heads, head_dim)
                q = torch.nn.functional.normalize(
                    torch.randn(shape, dtype=torch.float32, device=device), dim=-1
                ).to(dtype)
                k = torch.nn.functional.normalize(
                    torch.randn(shape, dtype=torch.float32, device=device), dim=-1
                ).to(dtype)
                v = torch.randn(shape, dtype=dtype, device=device) * 0.1
                raw_gate = (
                    torch.randn(shape, dtype=torch.float32, device=device) * 0.5 - 2.0
                ).to(dtype)
                A_log = torch.randn(num_heads, dtype=torch.float32, device=device) * 0.1
                dt_bias = (
                    torch.randn(
                        num_heads * head_dim,
                        dtype=torch.float32,
                        device=device,
                    )
                    * 0.1
                )
                activated_gate = -torch.exp(
                    A_log.view(1, 1, num_heads, 1)
                ) * torch.nn.functional.softplus(
                    raw_gate.float() + dt_bias.view(1, 1, num_heads, head_dim)
                )
                kernel_gate = raw_gate if fuse_gate else activated_gate.to(dtype)
                reference_gate = activated_gate if fuse_gate else kernel_gate.float()
                beta = torch.rand(
                    1, total_tokens, num_heads, dtype=dtype, device=device
                ).sigmoid()
                initial_state = (
                    torch.randn(
                        len(lengths),
                        num_heads,
                        head_dim,
                        head_dim,
                        dtype=torch.float32,
                        device=device,
                    )
                    * 0.05
                )

                expected_output, expected_state = self._naive_recurrent(
                    q=q,
                    k=k,
                    v=v,
                    g=reference_gate,
                    beta=beta,
                    initial_state=initial_state,
                    lengths=lengths,
                )
                actual_state = initial_state.clone()
                cu_seqlens = None
                if use_varlen:
                    cu_seqlens = torch.tensor(
                        [0, *torch.tensor(lengths).cumsum(0).tolist()],
                        dtype=torch.int32,
                        device=device,
                    )
                actual_output = chunk_kda(
                    q=q.clone(),
                    k=k.clone(),
                    v=v.clone(),
                    g=kernel_gate.clone(),
                    beta=beta.clone(),
                    initial_state=actual_state,
                    initial_state_indices=torch.arange(
                        len(lengths), dtype=torch.int32, device=device
                    ),
                    cu_seqlens=cu_seqlens,
                    A_log=A_log if fuse_gate else None,
                    dt_bias=dt_bias if fuse_gate else None,
                )

                output_error = self._relative_rmse(actual_output, expected_output)
                state_error = self._relative_rmse(actual_state, expected_state)
                self.assertLess(output_error, 1e-2, f"output error={output_error:.3%}")
                self.assertLess(state_error, 1e-2, f"state error={state_error:.3%}")

    @torch.inference_mode()
    def test_short_prefill_matches_recurrence_under_steep_gate_decay(self):
        """A short prefill without a gate lower bound must match the recurrence
        when a channel decays by more than 2^126 within a 16-token sub-chunk."""
        device = get_device()
        dtype = torch.bfloat16
        num_tokens, num_heads, head_dim = 64, 2, 64
        shape = (1, num_tokens, num_heads, head_dim)
        torch.manual_seed(42)
        normalize = torch.nn.functional.normalize
        q = normalize(torch.randn(shape, device=device), dim=-1).to(dtype)
        k = normalize(torch.randn(shape, device=device), dim=-1).to(dtype)
        v = (torch.randn(shape, device=device) * 0.1).to(dtype)
        # Even channels lose 8 nats per token: 15 steps span 173 in log2.
        decay = torch.where(torch.arange(head_dim, device=device) % 2 == 0, 8.0, 0.05)
        gate = (-decay * (1 + 0.1 * torch.rand(shape, device=device))).to(dtype)
        beta = torch.rand(1, num_tokens, num_heads, device=device).sigmoid().to(dtype)
        initial_state = torch.zeros(1, num_heads, head_dim, head_dim, device=device)

        expected_output, _ = self._naive_recurrent(
            q=q,
            k=k,
            v=v,
            g=gate,
            beta=beta,
            initial_state=initial_state,
            lengths=[num_tokens],
        )
        actual_output = chunk_kda(
            q=q.clone(),
            k=k.clone(),
            v=v.clone(),
            g=gate.clone(),
            beta=beta.clone(),
            initial_state=initial_state.clone(),
            initial_state_indices=torch.zeros(1, dtype=torch.int32, device=device),
        )

        output_error = self._relative_rmse(actual_output, expected_output)
        self.assertLess(output_error, 1e-2, f"output error={output_error:.3%}")


@unittest.skipIf(not torch.cuda.is_available(), "Test requires CUDA")
class TestKDAPackedDecode(unittest.TestCase):
    """Verify ``fused_recurrent_kda_packed_decode`` matches the existing decode
    path (split + unflatten + ``fused_sigmoid_gating_delta_rule_update``)."""

    @staticmethod
    def _make_inputs(B, H, HV, K, V, pool_size, dtype, device, seed=42):
        torch.manual_seed(seed)
        qkv_dim = 2 * H * K + HV * V
        mixed_qkv = (
            torch.randn(B, qkv_dim, dtype=dtype, device=device) * 0.1
        ).contiguous()
        a = (
            torch.randn(B, HV * K, dtype=dtype, device=device) * 0.5 - 1.0
        ).contiguous()
        b = (torch.randn(B, HV, dtype=dtype, device=device) * 0.5).contiguous()
        A_log = torch.randn(HV, dtype=torch.float32, device=device) * 0.2
        dt_bias = torch.randn(HV * K, dtype=torch.float32, device=device) * 0.1
        ssm_states = (
            torch.randn(pool_size, HV, V, K, dtype=dtype, device=device) * 0.01
        ).contiguous()
        cache_indices = torch.arange(B, device=device, dtype=torch.int32)
        return mixed_qkv, a, b, A_log, dt_bias, ssm_states, cache_indices

    @staticmethod
    def _run_baseline(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        H,
        HV,
        K,
        V,
        lower_bound=None,
    ):
        B = mixed_qkv.shape[0]
        q_flat, k_flat, v_flat = torch.split(mixed_qkv, [H * K, H * K, HV * V], dim=-1)
        q = q_flat.view(1, B, H, K)
        k = k_flat.view(1, B, H, K)
        v = v_flat.view(1, B, HV, V)
        # The real backend passes query_start_loc = [0, 1, ..., B] so that
        # each of the B tokens becomes its own length-1 sequence with an
        # independent state; without this the kernel would share state.
        cu_seqlens = torch.arange(B + 1, device=mixed_qkv.device, dtype=torch.int32)
        return fused_sigmoid_gating_delta_rule_update(
            A_log=A_log,
            dt_bias=dt_bias,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=ssm_states,
            initial_state_indices=cache_indices,
            cu_seqlens=cu_seqlens,
            scale=K**-0.5,
            use_qk_l2norm_in_kernel=True,
            is_kda=True,
            lower_bound=lower_bound,
        )

    @staticmethod
    def _run_packed(
        mixed_qkv,
        a,
        b,
        A_log,
        dt_bias,
        ssm_states,
        cache_indices,
        HV,
        K,
        V,
        lower_bound=None,
    ):
        B = mixed_qkv.shape[0]
        out = mixed_qkv.new_empty(B, 1, HV, V)
        fused_recurrent_kda_packed_decode(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=K**-0.5,
            initial_state=ssm_states,
            out=out,
            ssm_state_indices=cache_indices,
            use_qk_l2norm_in_kernel=True,
            lower_bound=lower_bound,
        )
        return out.transpose(0, 1)

    def _check(self, B, H, HV, K, V, lower_bound=None):
        device = get_device()
        dtype = torch.bfloat16
        pool_size = B + 4
        mixed_qkv, a, b, A_log, dt_bias, ssm_states, cache_indices = self._make_inputs(
            B, H, HV, K, V, pool_size, dtype, device
        )
        s_packed = ssm_states.clone()
        s_baseline = ssm_states.clone()

        o_packed = self._run_packed(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            s_packed,
            cache_indices,
            HV,
            K,
            V,
            lower_bound=lower_bound,
        )
        o_baseline = self._run_baseline(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            s_baseline,
            cache_indices,
            H,
            HV,
            K,
            V,
            lower_bound=lower_bound,
        )

        torch.testing.assert_close(
            o_packed.float(), o_baseline.float(), atol=2e-2, rtol=1e-2
        )
        torch.testing.assert_close(
            s_packed[cache_indices].float(),
            s_baseline[cache_indices].float(),
            atol=2e-2,
            rtol=1e-2,
        )

    def test_b1(self):
        self._check(B=1, H=16, HV=16, K=128, V=128)

    def test_b4(self):
        self._check(B=4, H=16, HV=16, K=128, V=128)

    def test_b32(self):
        self._check(B=32, H=16, HV=16, K=128, V=128)

    def test_b128(self):
        self._check(B=128, H=16, HV=16, K=128, V=128)

    def test_asymmetric_heads(self):
        # Common KDA config with HV > H (grouped query).
        self._check(B=8, H=8, HV=16, K=128, V=128)

    def test_safe_gate_lower_bound(self):
        self._check(B=8, H=16, HV=16, K=128, V=128, lower_bound=-5.0)

    def test_pad_slot(self):
        """Entries with state_idx == -1 must produce zero output and skip state writeback."""
        device = get_device()
        dtype = torch.bfloat16
        B, H, HV, K, V = 8, 16, 16, 128, 128
        pool_size = B + 4
        mixed_qkv, a, b, A_log, dt_bias, ssm_states, cache_indices = self._make_inputs(
            B, H, HV, K, V, pool_size, dtype, device
        )
        # Mark every other request as padded.
        cache_indices = cache_indices.clone()
        cache_indices[::2] = -1

        s_packed = ssm_states.clone()
        s_baseline = ssm_states.clone()
        o_packed = self._run_packed(
            mixed_qkv, a, b, A_log, dt_bias, s_packed, cache_indices, HV, K, V
        )
        o_baseline = self._run_baseline(
            mixed_qkv, a, b, A_log, dt_bias, s_baseline, cache_indices, H, HV, K, V
        )
        torch.testing.assert_close(
            o_packed.float(), o_baseline.float(), atol=2e-2, rtol=1e-2
        )

    def test_production_shapes_through_dispatcher(self):
        """Go through ``TritonKDAKernel.packed_decode`` with the exact tensor
        shapes the KimiDeltaAttention model produces at decode time, so the
        a/b/A_log/dt_bias reshape-normalization is unit-tested (not only E2E).

        Production decode shapes (see kimi_linear.py forward + __init__):
          - a (forget_gate): [B, HV*K]   (2D, not unflattened in decode)
          - b (beta):        [1, B, HV]  (unsqueeze(0), pre-sigmoid)
          - A_log:           [1, 1, HV, 1]
          - dt_bias:         [HV*K]
        """
        from sglang.srt.layers.attention.linear.kernels.kda_triton import (
            TritonKDAKernel,
        )

        device = get_device()
        dtype = torch.bfloat16
        B, H, HV, K, V = 4, 16, 16, 128, 128
        lower_bound = -5.0
        pool_size = B + 4
        mixed_qkv, a, b, A_log, dt_bias, ssm_states, cache_indices = self._make_inputs(
            B, H, HV, K, V, pool_size, dtype, device
        )

        # Reshape the flat reference tensors into the production layouts.
        b_prod = b.unsqueeze(0)  # [B, HV] -> [1, B, HV]
        A_log_prod = A_log.view(1, 1, HV, 1)  # [HV] -> [1, 1, HV, 1]

        kernel = TritonKDAKernel()
        self.assertTrue(kernel.supports_packed_decode)

        s_packed = ssm_states.clone()
        out = kernel.packed_decode(
            mixed_qkv,
            a,
            b_prod,
            A_log=A_log_prod,
            dt_bias=dt_bias,
            scale=K**-0.5,
            ssm_states=s_packed,
            cache_indices=cache_indices,
            num_v_heads=HV,
            head_v_dim=V,
            lower_bound=lower_bound,
        )

        s_baseline = ssm_states.clone()
        o_baseline = self._run_baseline(
            mixed_qkv,
            a,
            b,
            A_log,
            dt_bias,
            s_baseline,
            cache_indices,
            H,
            HV,
            K,
            V,
            lower_bound=lower_bound,
        )

        # Dispatcher returns [1, B, HV, V], same layout as the baseline.
        torch.testing.assert_close(
            out.float(), o_baseline.float(), atol=2e-2, rtol=1e-2
        )
        torch.testing.assert_close(
            s_packed[cache_indices].float(),
            s_baseline[cache_indices].float(),
            atol=2e-2,
            rtol=1e-2,
        )

    @unittest.skipIf(torch.version.hip, "Safe-gate packed decode is CUDA-only")
    def test_safe_gate_packed_decode_stays_on_triton(self):
        """Safe-gate layers take packed decode on CUDA, on the triton kernel: the
        row-streaming kernel is slower at their 8-32 heads per rank."""
        from sglang.kernels.ops.attention import kda_packed_decode as row_kernel
        from sglang.srt.layers.attention.linear.kda_backend import KDAKernelDispatcher
        from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend

        backend = LinearAttnKernelBackend.TRITON
        dispatcher = KDAKernelDispatcher(
            decode_backend=backend, prefill_backend=backend, verify_backend=backend
        )
        self.assertTrue(dispatcher.supports_packed_decode_safe_gate)
        inputs = list(self._make_inputs(16, 8, 8, 128, 128, 20, torch.bfloat16, "cuda"))
        inputs[5] = inputs[5].float()
        with patch.object(row_kernel, "kda_packed_decode", side_effect=AssertionError):
            self._run_packed(*inputs, 8, 128, 128, lower_bound=-5.0)
            # Without the safe gate the same inputs reach the row kernel.
            with self.assertRaises(AssertionError):
                self._run_packed(*inputs, 8, 128, 128)

    @unittest.skipIf(torch.version.hip, "8-row value tiles are CUDA-only")
    def test_fp32_state_value_tile_matches_bv32(self):
        """SM90 and SM10x decode an FP32 state with 8-row value tiles, other GPUs
        with 32-row tiles; output and state must stay bit-identical to the
        BV = 32 launch."""
        tile = 8 if torch.cuda.get_device_capability()[0] in (9, 10) else 32
        for B, H, lower_bound in ((1, 8, -5.0), (64, 64, -5.0), (4, 16, None)):
            with self.subTest(B=B, H=H, lower_bound=lower_bound):
                inputs = list(
                    self._make_inputs(B, H, H, 128, 128, B + 4, torch.bfloat16, "cuda")
                )
                inputs[5] = inputs[5].float()
                self.assertEqual(
                    fused_recurrent._kda_packed_decode_value_tile(inputs[5]), tile
                )
                ref_states = inputs[5].clone()
                with patch.object(
                    fused_recurrent, "_kda_packed_decode_value_tile", return_value=32
                ):
                    ref = self._run_packed(
                        *inputs[:5],
                        ref_states,
                        inputs[6],
                        H,
                        128,
                        128,
                        lower_bound=lower_bound,
                    )
                states = inputs[5].clone()
                # Forced, so the comparison also runs on GPUs that keep BV = 32.
                with patch.object(
                    fused_recurrent, "_kda_packed_decode_value_tile", return_value=8
                ):
                    out = self._run_packed(
                        *inputs[:5],
                        states,
                        inputs[6],
                        H,
                        128,
                        128,
                        lower_bound=lower_bound,
                    )
                self.assertTrue(torch.equal(out, ref))
                self.assertTrue(torch.equal(states, ref_states))


@unittest.skipIf(not torch.cuda.is_available(), "Test requires CUDA")
class TestKDAVerifyDecodeParity(CustomTestCase):
    """With ``match_cutedsl_decode`` a T-token verify launch must reproduce the
    T single-token launches a decode loop runs over a BF16 state pool, bit for
    bit; the default path carries FP32 state across the chain and drifts."""

    @staticmethod
    def _run_decode_loop_and_verify(B, T, H, K, state_dtype, match_decode):
        torch.manual_seed(1234)
        device = get_device()
        q = torch.randn(1, B * T, H, K, dtype=torch.bfloat16, device=device)
        k = torch.randn(1, B * T, H, K, dtype=torch.bfloat16, device=device)
        v = torch.randn(1, B * T, H, K, dtype=torch.bfloat16, device=device)
        a = torch.randn(B * T, H * K, dtype=torch.bfloat16, device=device)
        b = torch.randn(1, B * T, H, dtype=torch.bfloat16, device=device)
        if match_decode:
            # The parity contract: beta arrives already sigmoided in FP32.
            b = b.float().sigmoid()
        A_log = torch.randn(H, dtype=torch.float32, device=device)
        dt_bias = torch.randn(H * K, dtype=torch.float32, device=device)
        num_slots = B + 2
        pool = torch.randn(num_slots, H, K, K, dtype=torch.float32, device=device).to(
            state_dtype
        )
        slots = torch.arange(B, dtype=torch.int32, device=device)
        common = dict(
            A_log=A_log,
            dt_bias=dt_bias,
            initial_state_indices=slots,
            use_qk_l2norm_in_kernel=True,
            softplus_beta=1.0,
            softplus_threshold=20.0,
            is_kda=True,
            match_cutedsl_decode=match_decode,
        )

        # Token t of request i sits at row i * T + t.
        decode_pool = pool.clone()
        decode_cu_seqlens = torch.arange(B + 1, dtype=torch.int32, device=device)
        decode_outputs, decode_states = [], []
        for t in range(T):
            rows = [i * T + t for i in range(B)]
            decode_outputs.append(
                fused_sigmoid_gating_delta_rule_update(
                    q=q[:, rows].contiguous(),
                    k=k[:, rows].contiguous(),
                    v=v[:, rows].contiguous(),
                    a=a[rows].contiguous(),
                    b=b[:, rows].contiguous(),
                    initial_state_source=decode_pool,
                    cu_seqlens=decode_cu_seqlens,
                    **common,
                )
            )
            decode_states.append(decode_pool[slots].clone())
        decode_output = torch.stack(decode_outputs, dim=2).reshape(1, B * T, H, K)
        decode_state = torch.stack(decode_states, dim=1)

        verify_pool = pool.clone()
        verify_state = torch.zeros(
            num_slots, T, H, K, K, dtype=state_dtype, device=device
        )
        verify_output = fused_sigmoid_gating_delta_rule_update(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            initial_state_source=verify_pool,
            cu_seqlens=torch.arange(0, B * T + 1, T, dtype=torch.int32, device=device),
            disable_state_update=True,
            intermediate_states_buffer=verify_state,
            intermediate_state_indices=slots,
            cache_steps=T,
            retrieve_parent_token=None,
            **common,
        )
        return decode_output, decode_state, verify_output, verify_state[slots]

    @unittest.skipIf(torch.version.hip, "match_cutedsl_decode is NVIDIA-only")
    def test_bf16_state_verify_matches_single_token_launches(self):
        for K in (128, 64):
            with self.subTest(head_dim=K):
                decode_output, decode_state, verify_output, verify_state = (
                    self._run_decode_loop_and_verify(
                        B=2,
                        T=16,
                        H=4,
                        K=K,
                        state_dtype=torch.bfloat16,
                        match_decode=True,
                    )
                )
                self.assertTrue(torch.equal(verify_output, decode_output))
                self.assertTrue(torch.equal(verify_state, decode_state))

    def test_default_path_keeps_fp32_state_across_the_chain(self):
        decode_output, decode_state, verify_output, verify_state = (
            self._run_decode_loop_and_verify(
                B=2, T=16, H=4, K=128, state_dtype=torch.bfloat16, match_decode=False
            )
        )
        self.assertFalse(torch.equal(verify_state, decode_state))
        # Still the same recurrence: the drift is BF16 rounding, not a bug.
        torch.testing.assert_close(
            verify_output.float(), decode_output.float(), atol=2e-2, rtol=1e-2
        )

    @unittest.skipIf(torch.version.hip, "match_cutedsl_decode is NVIDIA-only")
    def test_fp32_state_pool_is_not_rounded(self):
        _, decode_state, _, verify_state = self._run_decode_loop_and_verify(
            B=2, T=16, H=4, K=128, state_dtype=torch.float32, match_decode=True
        )
        self.assertTrue(torch.equal(verify_state, decode_state))
        rounded = verify_state.to(torch.bfloat16).to(torch.float32)
        self.assertFalse(torch.equal(verify_state, rounded))

    @unittest.skipUnless(torch.version.hip, "ROCm rejects the parity mode")
    def test_parity_mode_is_rejected_on_rocm(self):
        with self.assertRaises(NotImplementedError):
            self._run_decode_loop_and_verify(
                B=1, T=1, H=1, K=64, state_dtype=torch.bfloat16, match_decode=True
            )


if __name__ == "__main__":
    unittest.main()
