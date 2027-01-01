"""gfx1250 raw-FP8 sparse MLA prefill routing to AITER FlyDSL.

Guards the eligibility boundary and numerical parity of routing raw 576-byte
FP8 E4M3FN sparse MLA prefill (single-bank via ``triton_sparse_mla_fwd`` and
single-launch dual-bank via ``flydsl_dual_bank_sparse_mla_gfx1250``) to
``aiter.mla.mla_prefill_sparse_fp8`` on AMD gfx1250:
- short sequences (<= 64), ``bf16_dot=True``, ``kv_page_bounds``, non-CUDA or
  bad-rank tensors, non-multiple-of-16 head counts, BF16 KV, and active
  CUDA/HIP graph capture decline FlyDSL cleanly;
- missing ``aiter.mla.mla_prefill_sparse_fp8`` returns ``None`` from the
  dual-bank helper so callers fall back to Triton;
- on gfx1250, ``triton_sparse_mla_fwd`` (with ``return_lse=True`` and ``-1``
  masked slots) matches both an FP32 reference and the Triton FP8-dot fallback
  on ``seq=128, H=16, topk=2048``, and ``flydsl_dual_bank_sparse_mla_gfx1250``
  matches an FP32 dual-bank reference including exact zero output and ``-inf``
  LSE on ``valid_rows=False`` rows.
"""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsa import triton_sparse_mla as mod
from sglang.srt.utils import is_gfx1250_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=15, suite="base-b-test-1-gpu-small-amd")


def _flydsl_gfx1250_available() -> bool:
    return (
        is_gfx1250_supported()
        and mod._get_aiter_flydsl_sparse_mla_gfx1250() is not None
    )


def _fp32_sparse_mla_ref(
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv_a: torch.Tensor,
    idx_a: torch.Tensor,
    sm_scale: float,
    *,
    kv_b: torch.Tensor | None = None,
    idx_b: torch.Tensor | None = None,
    valid_rows: torch.Tensor | None = None,
    chunk_rows: int = 16,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked FP32 sparse MLA reference supporting single/dual banks, -1 masks, and valid_rows."""
    seq, heads, d_v = q_nope.shape
    q_cat = torch.cat([q_nope.float(), q_rope.float()], dim=-1)
    kv_a_2d = kv_a.reshape(-1, kv_a.shape[-1])
    idx_a_2d = idx_a.squeeze(1) if idx_a.ndim == 3 else idx_a
    kv_b_2d = kv_b.reshape(-1, kv_b.shape[-1]) if kv_b is not None else None
    idx_b_2d = (
        (idx_b.squeeze(1) if idx_b.ndim == 3 else idx_b) if idx_b is not None else None
    )

    out = torch.empty((seq, heads, d_v), dtype=torch.float32, device=q_nope.device)
    lse = torch.empty((seq, heads), dtype=torch.float32, device=q_nope.device)
    for start in range(0, seq, chunk_rows):
        end = min(start + chunk_rows, seq)
        ia = idx_a_2d[start:end]
        va = ia >= 0
        ka = kv_a_2d[ia.clamp(min=0).long()].float()
        if kv_b_2d is not None and idx_b_2d is not None:
            ib = idx_b_2d[start:end]
            vb = ib >= 0
            kb = kv_b_2d[ib.clamp(min=0).long()].float()
            k_all = torch.cat([ka, kb], dim=1)
            v_all = torch.cat([va, vb], dim=1)
        else:
            k_all = ka
            v_all = va
        if valid_rows is not None:
            v_all = v_all & valid_rows[start:end, None]

        scores = torch.einsum("bhd,bkd->bhk", q_cat[start:end], k_all) * sm_scale
        scores = scores.masked_fill(~v_all[:, None, :], float("-inf"))
        row_lse = torch.logsumexp(scores, dim=-1)
        has_any = torch.isfinite(row_lse)
        probs = torch.where(
            has_any[:, :, None],
            torch.softmax(
                torch.where(has_any[:, :, None], scores, torch.zeros_like(scores)),
                dim=-1,
            ),
            torch.zeros_like(scores),
        )
        probs = torch.where(v_all[:, None, :], probs, torch.zeros_like(probs))
        out[start:end] = torch.einsum("bhk,bkd->bhd", probs, k_all[:, :, :d_v])
        lse[start:end] = row_lse
    return out, lse


def _rel_l2(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm().clamp(min=1e-12)).item()


class TestGfx1250FlydslSparseMlaGuards(CustomTestCase):
    def _make_inputs(
        self,
        seq: int = 128,
        heads: int = 16,
        topk: int = 2048,
        q_dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
    ):
        q_nope = torch.zeros((seq, heads, 512), dtype=q_dtype, device=device)
        q_rope = torch.zeros((seq, heads, 64), dtype=q_dtype, device=device)
        kv = torch.zeros((256, 1, 576), dtype=torch.float8_e4m3fn, device=device)
        idx = torch.zeros((seq, 1, topk), dtype=torch.int32, device=device)
        return q_nope, q_rope, kv, idx

    @unittest.skipUnless(torch.cuda.is_available(), "requires a GPU")
    def test_eligibility_guards(self):
        q_nope, q_rope, kv, idx = self._make_inputs(seq=128, heads=16)

        with (
            patch.object(mod, "is_gfx1250_supported", return_value=True),
            patch.object(
                mod, "_get_aiter_flydsl_sparse_mla_gfx1250", return_value=object()
            ),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
        ):
            self.assertTrue(
                mod._supports_aiter_flydsl_sparse_mla_gfx1250(
                    q_nope, q_rope, kv, idx, 512
                )
            )
            # Short sequence (<= 64), bf16_dot, kv_page_bounds, non-multiple-of-16
            # heads, BF16 KV, bad index rank, and CPU tensors must decline.
            self.assertFalse(
                mod._supports_aiter_flydsl_sparse_mla_gfx1250(
                    q_nope[:64], q_rope[:64], kv, idx[:64], 512
                )
            )
            self.assertFalse(
                mod._supports_aiter_flydsl_sparse_mla_gfx1250(
                    q_nope, q_rope, kv, idx, 512, bf16_dot=True
                )
            )
            self.assertFalse(
                mod._supports_aiter_flydsl_sparse_mla_gfx1250(
                    q_nope, q_rope, kv, idx, 512, kv_page_bounds=(0, 128)
                )
            )
            self.assertFalse(
                mod._supports_aiter_flydsl_sparse_mla_gfx1250(
                    q_nope[:, :12, :], q_rope[:, :12, :], kv, idx, 512
                )
            )
            self.assertFalse(
                mod._supports_aiter_flydsl_sparse_mla_gfx1250(
                    q_nope, q_rope, kv.to(torch.bfloat16), idx, 512
                )
            )
            self.assertFalse(
                mod._supports_aiter_flydsl_sparse_mla_gfx1250(
                    q_nope, q_rope, kv, idx.reshape(-1), 512
                )
            )
            q_cpu, qr_cpu, kv_cpu, idx_cpu = self._make_inputs(device="cpu")
            self.assertFalse(
                mod._supports_aiter_flydsl_sparse_mla_gfx1250(
                    q_cpu, qr_cpu, kv_cpu, idx_cpu, 512
                )
            )

        # Graph capture must decline FlyDSL to prevent cold JIT mid-capture.
        with (
            patch.object(mod, "is_gfx1250_supported", return_value=True),
            patch.object(
                mod, "_get_aiter_flydsl_sparse_mla_gfx1250", return_value=object()
            ),
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
        ):
            self.assertFalse(
                mod._supports_aiter_flydsl_sparse_mla_gfx1250(
                    q_nope, q_rope, kv, idx, 512
                )
            )

        # Missing aiter op makes the dual-bank helper return None for Triton fallback.
        kv_b = torch.zeros((256, 1, 576), dtype=torch.float8_e4m3fn, device="cuda")
        idx_b = torch.zeros((128, 64), dtype=torch.int32, device="cuda")
        with (
            patch.object(mod, "is_gfx1250_supported", return_value=True),
            patch.object(
                mod, "_get_aiter_flydsl_sparse_mla_gfx1250", return_value=None
            ),
        ):
            self.assertIsNone(
                mod.flydsl_dual_bank_sparse_mla_gfx1250(
                    q_nope, q_rope, kv, idx, kv_b, idx_b, 0.125
                )
            )


@unittest.skipUnless(
    _flydsl_gfx1250_available(),
    "requires AMD gfx1250 GPU with AITER FlyDSL mla_prefill_sparse_fp8",
)
class TestGfx1250FlydslSparseMlaGpu(CustomTestCase):
    def test_single_bank_triton_sparse_mla_fwd_parity(self):
        torch.manual_seed(0)
        seq, heads, topk, num_pages = 128, 16, 2048, 4096
        sm_scale = 576**-0.5

        q_nope = (
            torch.randn((seq, heads, 512), device="cuda", dtype=torch.bfloat16) * 0.5
        )
        q_rope = (
            torch.randn((seq, heads, 64), device="cuda", dtype=torch.bfloat16) * 0.5
        )
        kv = (
            torch.randn((num_pages, 1, 576), device="cuda", dtype=torch.bfloat16) * 0.5
        ).to(torch.float8_e4m3fn)
        idx = torch.randint(
            0, num_pages, (seq, 1, topk), device="cuda", dtype=torch.int32
        )
        # Exercise -1 masking on trailing slots and a fully masked empty row.
        idx[:, :, -17:] = -1
        idx[3, :, :] = -1

        out_flydsl, lse_flydsl = mod.triton_sparse_mla_fwd(
            q_nope, q_rope, kv, idx, sm_scale=sm_scale, return_lse=True
        )
        self.assertEqual(tuple(out_flydsl.shape), (1, seq, heads, 512))
        self.assertEqual(out_flydsl.dtype, torch.bfloat16)
        self.assertEqual(tuple(lse_flydsl.shape), (seq, heads))
        self.assertEqual(lse_flydsl.dtype, torch.float32)

        # Compare against the Triton FP8-dot fallback on the exact same inputs.
        with patch.object(
            mod, "_get_aiter_flydsl_sparse_mla_gfx1250", return_value=None
        ):
            out_triton, lse_triton = mod.triton_sparse_mla_fwd(
                q_nope, q_rope, kv, idx, sm_scale=sm_scale, return_lse=True
            )

        ref_out, ref_lse = _fp32_sparse_mla_ref(q_nope, q_rope, kv, idx, sm_scale)

        # Empty row: exact 0.0 output and -inf LSE.
        self.assertTrue((out_flydsl[0, 3] == 0).all())
        self.assertTrue(torch.isneginf(lse_flydsl[3]).all())

        valid_mask = torch.arange(seq, device="cuda") != 3
        self.assertTrue(torch.isfinite(out_flydsl[0, valid_mask]).all())
        self.assertTrue(torch.isfinite(lse_flydsl[valid_mask]).all())

        rel_vs_ref = _rel_l2(out_flydsl[0, valid_mask], ref_out[valid_mask])
        rel_vs_triton = _rel_l2(out_flydsl[0, valid_mask], out_triton[0, valid_mask])
        lse_diff_ref = (lse_flydsl[valid_mask] - ref_lse[valid_mask]).abs().max().item()
        lse_diff_triton = (
            (lse_flydsl[valid_mask] - lse_triton[valid_mask]).abs().max().item()
        )
        self.assertLess(rel_vs_ref, 0.05, f"FlyDSL vs FP32 ref rel_l2={rel_vs_ref}")
        self.assertLess(rel_vs_triton, 0.05, f"FlyDSL vs Triton rel_l2={rel_vs_triton}")
        self.assertLess(lse_diff_ref, 0.15, f"LSE vs FP32 ref max_diff={lse_diff_ref}")
        self.assertLess(
            lse_diff_triton, 0.15, f"LSE vs Triton max_diff={lse_diff_triton}"
        )

    def test_dual_bank_with_valid_rows_parity(self):
        torch.manual_seed(1)
        seq, heads = 128, 16
        topk_a, topk_b = 128, 64
        num_pages_a, num_pages_b = 1024, 512
        sm_scale = 576**-0.5

        q_nope = (
            torch.randn((seq, heads, 512), device="cuda", dtype=torch.bfloat16) * 0.5
        ).to(torch.float8_e4m3fn)
        q_rope = (
            torch.randn((seq, heads, 64), device="cuda", dtype=torch.bfloat16) * 0.5
        ).to(torch.float8_e4m3fn)
        kv_a = (
            torch.randn((num_pages_a, 1, 576), device="cuda", dtype=torch.bfloat16)
            * 0.5
        ).to(torch.float8_e4m3fn)
        kv_b = (
            torch.randn((num_pages_b, 1, 576), device="cuda", dtype=torch.bfloat16)
            * 0.5
        ).to(torch.float8_e4m3fn)
        idx_a = torch.randint(
            0, num_pages_a, (seq, 1, topk_a), device="cuda", dtype=torch.int32
        )
        idx_b = torch.randint(
            0, num_pages_b, (seq, topk_b), device="cuda", dtype=torch.int32
        )
        idx_a[:, :, -5:] = -1
        idx_b[:, -3:] = -1

        valid_rows = torch.ones((seq,), device="cuda", dtype=torch.bool)
        valid_rows[0] = False
        valid_rows[77] = False

        res = mod.flydsl_dual_bank_sparse_mla_gfx1250(
            q_nope,
            q_rope,
            kv_a,
            idx_a,
            kv_b,
            idx_b,
            sm_scale,
            valid_rows=valid_rows,
            return_lse=True,
        )
        self.assertIsNotNone(res)
        out, lse = res
        self.assertEqual(tuple(out.shape), (seq, heads, 512))
        self.assertEqual(out.dtype, torch.bfloat16)
        self.assertEqual(tuple(lse.shape), (seq, heads))
        self.assertEqual(lse.dtype, torch.float32)

        ref_out, ref_lse = _fp32_sparse_mla_ref(
            q_nope,
            q_rope,
            kv_a,
            idx_a,
            sm_scale,
            kv_b=kv_b,
            idx_b=idx_b,
            valid_rows=valid_rows,
        )

        # Invalid rows must produce exact 0.0 output and -inf LSE.
        self.assertTrue((out[~valid_rows] == 0).all())
        self.assertTrue(torch.isneginf(lse[~valid_rows]).all())

        self.assertTrue(torch.isfinite(out[valid_rows]).all())
        self.assertTrue(torch.isfinite(lse[valid_rows]).all())
        rel = _rel_l2(out[valid_rows], ref_out[valid_rows])
        lse_diff = (lse[valid_rows] - ref_lse[valid_rows]).abs().max().item()
        self.assertLess(rel, 0.05, f"Dual-bank FlyDSL vs FP32 ref rel_l2={rel}")
        self.assertLess(
            lse_diff, 0.15, f"Dual-bank LSE vs FP32 ref max_diff={lse_diff}"
        )


if __name__ == "__main__":
    unittest.main()
