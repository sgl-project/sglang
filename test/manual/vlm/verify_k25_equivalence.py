"""Prove the fused K2.5 vision RoPE equals the torch complex reference."""

import torch

from sglang.kernels.ops.attention.vision_rope import (
    apply_fused_qk_complex_rope_inplace,
    prepare_fused_qk_complex_rope_inplace,
)


def reference_rope(xq, xk, freqs_cis):
    freqs_cis = freqs_cis.unsqueeze(-2)
    xq_ = torch.view_as_complex(xq.float().view(*xq.shape[:-1], -1, 2))
    xk_ = torch.view_as_complex(xk.float().view(*xk.shape[:-1], -1, 2))
    xq_out = torch.view_as_real(xq_ * freqs_cis).flatten(-2)
    xk_out = torch.view_as_real(xk_ * freqs_cis).flatten(-2)
    return xq_out.type_as(xq), xk_out.type_as(xk)


def check_rope():
    print("== fused vision RoPE vs the torch complex reference ==")
    torch.manual_seed(0)
    ok = True
    for dtype, tol in ((torch.bfloat16, 8e-3), (torch.float16, 2e-3)):
        for tokens, heads, head_dim in ((1024, 16, 72), (4096, 8, 128), (37, 4, 64)):
            xq = torch.randn(tokens, heads, head_dim, device="cuda", dtype=dtype)
            xk = torch.randn(tokens, heads, head_dim, device="cuda", dtype=dtype)
            angle = torch.randn(tokens, head_dim // 2, device="cuda")
            freqs_cis = torch.polar(torch.ones_like(angle), angle)

            ref_q, ref_k = reference_rope(xq, xk, freqs_cis)
            prepared = prepare_fused_qk_complex_rope_inplace(freqs_cis)
            got_q, got_k = apply_fused_qk_complex_rope_inplace(
                xq.clone(), xk.clone(), prepared
            )

            dq = (got_q.float() - ref_q.float()).abs().max().item()
            dk = (got_k.float() - ref_k.float()).abs().max().item()
            good = dq < tol and dk < tol
            ok &= good
            print(
                f"  {'PASS' if good else 'FAIL'}  {str(dtype):16s} "
                f"t={tokens:5d} h={heads:2d} d={head_dim:3d}  "
                f"max|dq|={dq:.2e} max|dk|={dk:.2e}"
            )
    return ok


if __name__ == "__main__":
    results = [check_rope()]
    print()
    print("ALL PASS" if all(results) else "SOME CHECKS FAILED")
    raise SystemExit(0 if all(results) else 1)
