"""GDP target-verify glue kernels against the torch ops they replace (GPU)."""

import types
import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

register_cuda_ci(est_time=30, stage="extra-b", runner_config="4-gpu-b200")

DEV = "cuda"
H, K, V, N = 8, 128, 64, 3  # heads, key dim, value dim, householder steps
_SM = torch.cuda.get_device_capability()[0] if torch.cuda.is_available() else 0


def _unfused_verify(layer, q, k, v, a, b, ssm, slots, scratch, rows, T):
    """The verify call as it was before the glue kernels (torch index ops)."""
    from flashinfer import cake_gated_delta_product_mtp

    batch = q.shape[0] // T
    flat = scratch.view(-1, *scratch.shape[2:])
    base = rows[:batch].to(torch.int64) * T
    slots = slots[:batch]
    flat[base] = ssm[slots.clamp(min=0).long()]
    steps = torch.arange(T, device=base.device)
    out, _ = cake_gated_delta_product_mtp(
        q=q.view(batch, T, H, K),
        k=k.view(batch, T, N, H, K),
        v=v.view(batch, T, N, H, V),
        initial_state=flat,
        initial_state_indices=torch.where(slots >= 0, base, -1).to(torch.int32),
        A_log=layer.A_log,
        a=a.view(batch, T, H),
        dt_bias=layer.dt_bias,
        b=b.view(batch, T, N, H),
        ssm_state_indices=(base[:, None] + steps).to(torch.int32),
        disable_state_update=False,
        use_qk_l2norm=True,
    )
    return out.view(q.shape[0], H, V)


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA GPU")
class TestVerifyGlue(CustomTestCase):
    def setUp(self):
        from sglang.srt.layers.attention.linear import gdp_verify_glue

        self.glue = gdp_verify_glue
        torch.manual_seed(0)

    def test_verify_rows_match_torch_tables(self):
        slots = torch.tensor([5, 2, -1, 7], dtype=torch.int32, device=DEV)
        rows = torch.tensor([1, 0, 3, 2], dtype=torch.int32, device=DEV)
        T = 4
        read, write = self.glue.verify_rows(slots, rows, T)
        base = rows.to(torch.int64) * T
        steps = torch.arange(T, device=DEV)
        self.assertTrue(torch.equal(read, torch.where(slots >= 0, base, -1).int()))
        self.assertTrue(torch.equal(write, (base[:, None] + steps).int()))

    def test_seed_state_copies_live_state_and_skips_padding(self):
        slots = torch.tensor([5, 2, -1, 7], dtype=torch.int32, device=DEV)
        rows = torch.tensor([1, 0, 3, 2], dtype=torch.int32, device=DEV)
        T = 3
        ssm = torch.randn(8, 2, 16, 128, dtype=torch.float32, device=DEV)
        flat0 = torch.randn(4 * T, 2, 16, 128, dtype=torch.float32, device=DEV)
        flat = flat0.clone()
        self.glue.seed_state(ssm, flat, slots, rows, T)
        want = flat0.clone()
        for b in (0, 1, 3):
            want[int(rows[b]) * T] = ssm[int(slots[b])]
        self.assertTrue(torch.equal(flat, want))

    def test_gates_prep_matches_clamp_and_copy(self):
        M, H, n = 12, 8, 3
        a = torch.randn(M, H + 5, dtype=torch.bfloat16, device=DEV)[:, :H]
        b = torch.randn(M, n * H + 5, dtype=torch.bfloat16, device=DEV)[:, : n * H]
        upper = torch.randn(H, dtype=torch.float32, device=DEV)
        a_out, b_out = self.glue.gates_prep(a, b, upper)
        want_a = torch.minimum(a.float(), upper).to(a.dtype)
        self.assertTrue(torch.equal(a_out, want_a))
        self.assertTrue(torch.equal(b_out, b))
        self.assertTrue(a_out.is_contiguous() and b_out.is_contiguous())

    @unittest.skipUnless(_SM in (9, 10), "FlashInfer GDP kernels need SM90 or SM100")
    def test_verify_matches_unfused_path_bitwise(self):
        from sglang.srt.layers.attention.linear import gdp_backend

        B, T, pool = 4, 3, 10
        M = B * T
        bf = dict(device=DEV, dtype=torch.bfloat16)
        q = torch.randn(M, H, K, **bf)
        k = torch.randn(M, N, H, K, **bf)
        v = torch.randn(M, N, H, V, **bf)
        a = torch.randn(M, H, **bf)
        b = torch.randn(M, N * H, **bf)
        layer = types.SimpleNamespace(
            A_log=torch.empty(H, device=DEV).uniform_(0.0, 16.0).clamp_min(1e-3).log(),
            dt_bias=torch.randn(H, device=DEV) * 0.5 - 3.0,
        )
        ssm = torch.randn(pool, H, V, K, device=DEV) * 0.05
        slots = torch.tensor([3, 1, -1, 5], device=DEV, dtype=torch.int32)
        rows = torch.tensor([2, 0, 6, 4], device=DEV, dtype=torch.int32)
        scratch = torch.zeros(pool + 1, T, H, V, K, device=DEV)
        scratch_ref = scratch.clone()
        args = (q, k, v, a, b)
        out = gdp_backend.gdp_verify_flashinfer(
            layer=layer,
            query=q,
            key=k,
            value=v,
            a=a,
            b=b,
            ssm_states=ssm.clone(),
            cache_indices=slots,
            scratch=scratch,
            scratch_rows=rows,
            num_draft_tokens=T,
        )
        want = _unfused_verify(layer, *args, ssm.clone(), slots, scratch_ref, rows, T)
        real = [0, 1, 3]  # the padded request (slot -1) is discarded
        for i in real:
            self.assertTrue(
                torch.equal(out[i * T : (i + 1) * T], want[i * T : (i + 1) * T])
            )
            self.assertTrue(torch.equal(scratch[rows[i]], scratch_ref[rows[i]]))


if __name__ == "__main__":
    unittest.main()
