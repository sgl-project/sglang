"""GDP (Gated DeltaProduct) on FlashInfer's kernels vs a PyTorch recurrence of
the reference mixer (FP32 state, V-major [H, V, K])."""

import types
import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="extra-b", runner_config="4-gpu-b200")
register_cuda_ci(est_time=60, stage="extra-a", runner_config="1-gpu-large")

_SUPPORTED = torch.cuda.is_available() and torch.cuda.get_device_capability()[0] in (
    9,
    10,
)

H, K, V, N = 8, 128, 64, 3  # heads, key dim, value dim, householder steps
POOL = 10
TOL = 2e-2


def _l2norm(x):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + 1e-6)


def _reference(q, k, v, alpha, beta, state):
    """q [T,H,K], k [T,N,H,K], v [T,N,H,V], alpha [T,H], beta [T,N,H]."""
    s = state.clone().float()
    q = _l2norm(q.float()) * K**-0.5
    k, v = _l2norm(k.float()), v.float()
    outs = []
    for t in range(q.shape[0]):
        s = s * alpha[t].float()[:, None, None]
        for j in range(N):
            u = torch.einsum("hvk,hk->hv", s, k[t, j])
            delta = beta[t, j].float()[:, None] * (v[t, j] - u)
            s = s + delta[:, :, None] * k[t, j][:, None, :]
        outs.append(torch.einsum("hvk,hk->hv", s, q[t]))
    return torch.stack(outs), s


def _rel(a, b):
    return ((a.float() - b.float()).norm() / (b.float().norm() + 1e-12)).item()


def _inputs(tokens):
    dev, dt = "cuda", torch.bfloat16
    return (
        torch.randn(tokens, H, K, device=dev, dtype=dt),
        torch.randn(tokens, N, H, K, device=dev, dtype=dt),
        torch.randn(tokens, N, H, V, device=dev, dtype=dt),
        torch.randn(tokens, H, device=dev, dtype=dt),
        torch.randn(tokens, N * H, device=dev, dtype=dt),
    )


@unittest.skipUnless(_SUPPORTED, "FlashInfer GDP kernels need SM90 or SM100")
class TestGDPKernels(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.srt.layers.attention.linear import gdp_backend

        cls.gdp = gdp_backend
        torch.manual_seed(0)
        a_log = torch.empty(H, device="cuda").uniform_(0.0, 16.0).clamp_min(1e-3).log()
        dt_bias = torch.randn(H, device="cuda") * 0.5 - 3.0
        cls.layer = types.SimpleNamespace(A_log=a_log, dt_bias=dt_bias)
        cls.slots = torch.tensor([3, 1, 7, 5], device="cuda", dtype=torch.int32)
        cls.pool = torch.randn(POOL, H, V, K, device="cuda") * 0.05
        cls.pool[1] = 0  # a fresh sequence

    def _gates(self, a, b):
        return self.gdp.gdp_gates(
            A_log=self.layer.A_log,
            dt_bias=self.layer.dt_bias,
            a=a,
            b=b,
            num_householder=N,
        )

    def test_prefill_matches_reference_and_leaves_other_slots(self):
        seq_lens = [1, 7, 64, 300]
        total = sum(seq_lens)
        q, k, v, a, b = _inputs(total)
        alpha, beta = self._gates(a, b)
        cu = [0]
        for length in seq_lens:
            cu.append(cu[-1] + length)
        pool = self.pool.clone()
        backend = self.gdp._gdp_prefill_backend(torch.device("cuda"))
        out = self.gdp.gdp_prefill_flashinfer(
            query=q,
            key=k,
            value=v,
            alpha=alpha,
            beta=beta,
            ssm_states=pool,
            cache_indices=self.slots,
            query_start_loc=torch.tensor(cu, device="cuda", dtype=torch.int32),
            backend=backend,
        )
        for i, slot in enumerate(self.slots.tolist()):
            s, e = cu[i], cu[i + 1]
            ref_out, ref_state = _reference(
                q[s:e],
                k[s:e],
                v[s:e],
                alpha[s:e],
                beta.view(total, N, H)[s:e],
                self.pool[slot],
            )
            self.assertLess(_rel(out[s:e], ref_out), TOL)
            self.assertLess(_rel(pool[slot], ref_state), TOL)
        untouched = [i for i in range(POOL) if i not in self.slots.tolist()]
        self.assertTrue(torch.equal(pool[untouched], self.pool[untouched]))

    def test_decode_matches_reference_and_skips_padding_rows(self):
        rows = self.slots.numel()
        q, k, v, a, b = _inputs(rows)
        pad = lambda x: torch.cat([x, x[:1]])  # noqa: E731
        slots = torch.cat(
            [self.slots, torch.tensor([-1], device="cuda", dtype=torch.int32)]
        )
        pool = self.pool.clone()
        out = self.gdp.gdp_decode_flashinfer(
            layer=self.layer,
            query=pad(q),
            key=pad(k),
            value=pad(v),
            a=pad(a),
            b=pad(b),
            ssm_states=pool,
            cache_indices=slots,
        )
        alpha, beta = self._gates(a, b)
        for i, slot in enumerate(self.slots.tolist()):
            ref_out, ref_state = _reference(
                q[i : i + 1],
                k[i : i + 1],
                v[i : i + 1],
                alpha[i : i + 1],
                beta.view(rows, N, H)[i : i + 1],
                self.pool[slot],
            )
            self.assertLess(_rel(out[i], ref_out[0]), TOL)
            self.assertLess(_rel(pool[slot], ref_state), TOL)
        self.assertEqual(out[rows].abs().max().item(), 0.0)

    def test_verify_writes_every_draft_state_to_scratch_only(self):
        rows, steps = self.slots.numel(), 3
        q, k, v, a, b = _inputs(rows * steps)
        scratch = torch.zeros(POOL + 1, steps, H, V, K, device="cuda")
        scratch_rows = torch.tensor([2, 0, 6, 4], device="cuda", dtype=torch.int32)
        pool = self.pool.clone()
        out = self.gdp.gdp_verify_flashinfer(
            layer=self.layer,
            query=q,
            key=k,
            value=v,
            a=a,
            b=b,
            ssm_states=pool,
            cache_indices=self.slots,
            scratch=scratch,
            scratch_rows=scratch_rows,
            num_draft_tokens=steps,
        )
        alpha, beta = self._gates(a, b)
        beta = beta.view(rows * steps, N, H)
        for i, slot in enumerate(self.slots.tolist()):
            state = self.pool[slot]
            for t in range(steps):
                j = i * steps + t
                ref_out, state = _reference(
                    q[j : j + 1],
                    k[j : j + 1],
                    v[j : j + 1],
                    alpha[j : j + 1],
                    beta[j : j + 1],
                    state,
                )
                self.assertLess(_rel(out[j], ref_out[0]), TOL)
                self.assertLess(_rel(scratch[scratch_rows[i], t], state), TOL)
        # The accepted prefix is committed after verify, not by the kernel.
        self.assertTrue(torch.equal(pool, self.pool))


def _cake_launches_merged_body(cu_cpu, num_heads):
    from flashinfer import cake_gdp_backend as cake

    sm_count = torch.cuda.get_device_properties(0).multi_processor_count
    plan = cake._sm90_plan(
        "sm_90a", tuple(cu_cpu), cu_cpu[-1], num_heads, N, sm_count, True, False, False
    )
    return plan[0] == cake.cake_jit.ROUTE_BODY_P3


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9,
    "FlashInfer's Cake GDP prefill runs on SM90",
)
class TestGDPCakePrefillSegments(CustomTestCase):
    """With host lengths, no Cake launch may run the merged body (slow on H200),
    and the segmented result must match the V6 recurrence bitwise."""

    def _run(self, gdp, seq_lens, num_heads, *, host_lens, pool, slots):
        total = sum(seq_lens)
        gen = torch.Generator(device="cuda").manual_seed(total + num_heads)
        q = torch.randn(total, num_heads, K, device="cuda", generator=gen)
        k = torch.randn(total, N, num_heads, K, device="cuda", generator=gen)
        v = torch.randn(total, N, num_heads, V, device="cuda", generator=gen)
        alpha = torch.rand(total, num_heads, device="cuda", generator=gen) * 0.1 + 0.9
        beta = torch.rand(total * N, num_heads, device="cuda", generator=gen)
        cu = [0]
        for length in seq_lens:
            cu.append(cu[-1] + length)
        out = gdp.gdp_prefill_flashinfer(
            query=q.bfloat16(),
            key=k.bfloat16(),
            value=v.bfloat16(),
            alpha=alpha,
            beta=beta,
            ssm_states=pool,
            cache_indices=slots,
            query_start_loc=torch.tensor(cu, device="cuda", dtype=torch.int32),
            backend="cake",
            seq_lens_cpu=seq_lens if host_lens else None,
        )
        return out, (q.bfloat16(), k.bfloat16(), v.bfloat16(), alpha, beta), cu

    def _v6_reference(self, inputs, cu, pool, slots, step=2048):
        # Each row alone in sequential 2048-token launches, all V6-class.
        from flashinfer import chunk_gated_delta_product

        q, k, v, alpha, beta = inputs
        num_heads = q.shape[1]
        outs = []
        for row in range(len(cu) - 1):
            for s in range(cu[row], cu[row + 1], step):
                e = min(s + step, cu[row + 1])
                outs.append(
                    chunk_gated_delta_product(
                        q=q[s:e],
                        k=k[s:e].reshape(-1, num_heads, K),
                        v=v[s:e].reshape(-1, num_heads, V),
                        g=alpha[s:e],
                        beta=beta[s * N : e * N],
                        num_householder=N,
                        initial_state=pool,
                        output_final_state=True,
                        output_state=pool,
                        cu_seqlens=torch.tensor([0, e - s], device="cuda").int(),
                        use_qk_l2norm_in_kernel=True,
                        state_indices=slots[row : row + 1],
                        backend="cake",
                    )[0]
                )
        return torch.cat(outs)

    def test_long_sequences_skip_merged_body_and_match_v6(self):
        import flashinfer

        from sglang.srt.layers.attention.linear import gdp_backend as gdp

        cases = [
            ([4096], 5),
            ([8150], 5),
            ([8200], 5),
            ([11776], 5),
            ([4096, 8192, 64], 5),
            ([8192], 10),
        ]
        real_call = flashinfer.chunk_gated_delta_product
        for seq_lens, num_heads in cases:
            with self.subTest(seq_lens=seq_lens, num_heads=num_heads):
                rows = len(seq_lens)
                init = torch.randn(2 * rows + 1, num_heads, V, K, device="cuda") * 0.05
                slots = torch.arange(2 * rows, 0, -2, device="cuda", dtype=torch.int32)
                launches = []

                def spy(*args, **kwargs):
                    cu_cpu = kwargs["cu_seqlens"].tolist()
                    launches.append(_cake_launches_merged_body(cu_cpu, num_heads))
                    return real_call(*args, **kwargs)

                pool = init.clone()
                flashinfer.chunk_gated_delta_product = spy
                try:
                    out, inputs, cu = self._run(
                        gdp, seq_lens, num_heads, host_lens=True, pool=pool, slots=slots
                    )
                finally:
                    flashinfer.chunk_gated_delta_product = real_call
                self.assertNotIn(True, launches)

                uncut_pool = init.clone()
                uncut, _, _ = self._run(
                    gdp,
                    seq_lens,
                    num_heads,
                    host_lens=False,
                    pool=uncut_pool,
                    slots=slots,
                )
                if not _cake_launches_merged_body(cu, num_heads):
                    # FlashInfer already avoids the merged body: one launch, as before.
                    self.assertEqual(len(launches), 1)
                    self.assertTrue(torch.equal(out, uncut))
                    self.assertTrue(torch.equal(pool, uncut_pool))
                    continue
                self.assertGreater(len(launches), 1)
                ref_pool = init.clone()
                ref = self._v6_reference(inputs, cu, ref_pool, slots)
                self.assertTrue(torch.equal(out, ref))
                self.assertTrue(torch.equal(pool, ref_pool))
                # The merged body warms each cut up from a zero state.
                self.assertLess(_rel(out, uncut), TOL)
                self.assertLess(_rel(pool, uncut_pool), TOL)

    def _assert_one_uncut_call(self, init):
        # 8192 tokens at 5 heads: FlashInfer would run the merged body (FP32 pool).
        import flashinfer

        from sglang.srt.layers.attention.linear import gdp_backend as gdp

        real_call = flashinfer.chunk_gated_delta_product
        calls = []

        def spy(*args, **kwargs):
            calls.append(1)
            return real_call(*args, **kwargs)

        slots = torch.tensor([2], device="cuda", dtype=torch.int32)
        pool = init.clone()
        flashinfer.chunk_gated_delta_product = spy
        try:
            out, _, _ = self._run(
                gdp, [8192], 5, host_lens=True, pool=pool, slots=slots
            )
        finally:
            flashinfer.chunk_gated_delta_product = real_call
        self.assertEqual(len(calls), 1)
        uncut_pool = init.clone()
        uncut, _, _ = self._run(
            gdp, [8192], 5, host_lens=False, pool=uncut_pool, slots=slots
        )
        self.assertTrue(torch.equal(out, uncut))
        self.assertTrue(torch.equal(pool, uncut_pool))

    def test_half_state_pool_stays_one_call(self):
        self._assert_one_uncut_call(
            (torch.randn(3, 5, V, K, device="cuda") * 0.05).half()
        )

    def test_prefill_graph_capture_stays_one_call(self):
        from sglang.srt.runtime_context import get_flags

        flags = get_flags().dp
        flags.capturing_prefill_graph = True
        try:
            self._assert_one_uncut_call(torch.randn(3, 5, V, K, device="cuda") * 0.05)
        finally:
            flags.capturing_prefill_graph = False


if __name__ == "__main__":
    unittest.main()
