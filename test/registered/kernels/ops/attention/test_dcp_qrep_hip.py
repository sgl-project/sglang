"""Unit tests for --dcp-replicate-q-proj on the ROCm MLA decode path.

Covers:
1. Project-before-merge math with ``a16w16_bmm`` and the transposed ``w_vc_qrep``
   layout produced by ``model_runner.py``.
2. ``a16w16_linear`` (``q_b``) and ``a16w16_bmm`` (``w_kc`` / ``w_vc`` absorbs)
   against ``F.linear`` / ``torch.bmm`` across the operand layouts passed by
   ``forward_mla.py`` and ``forward_mla_rocm.py`` (including ``out=`` views and
   non-bf16 fallback), at decode rows and past the gfx1250 Gluon row limit, and
   inside a piecewise CUDA graph scope.
"""

import pytest
import torch
import torch.nn.functional as F

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")

if not torch.cuda.is_available():
    pytest.skip("GPU required", allow_module_level=True)

from sglang.srt.layers.quantization.unquant_hip import a16w16_bmm, a16w16_linear
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    enable_tc_piecewise_cuda_graph,
)

H = 64
KV_LORA_RANK = 512
V_HEAD_DIM = 256
QK_NOPE_HEAD_DIM = 128
QK_ROPE_HEAD_DIM = 64
Q_LORA_RANK = 1536
# Decode rows, and one batch past the gfx1250 Gluon row limit (256) that keeps torch.
ROWS = [8, 16, 32, 320]


def _rel_err(a: torch.Tensor, b: torch.Tensor) -> float:
    return ((a.float() - b.float()).norm() / b.float().norm()).item()


@pytest.mark.parametrize("N", [2, 4])
@pytest.mark.parametrize("B", [3, 144])
def test_project_before_merge_matches_merge_then_project(N, B):
    from sglang.kernels.ops.attention.dcp_kernels import dcp_lse_combine_triton

    torch.manual_seed(2)
    H_local = H // N
    partials = torch.randn(N, B, H_local, KV_LORA_RANK, device="cuda").bfloat16()
    lses = torch.randn(N, B, H_local, device="cuda") * 3
    # model_runner.py's gfx1250 storage layout: [heads, N, K] row-major viewed as [heads, K, N].
    w_vc = (
        (torch.randn(H_local, V_HEAD_DIM, KV_LORA_RANK, device="cuda") * 0.04)
        .bfloat16()
        .transpose(1, 2)
    )

    merged, _ = dcp_lse_combine_triton(partials, lses, is_lse_base_on_e=False)
    ref = torch.bmm(merged.transpose(0, 1).float(), w_vc.float()).transpose(0, 1)

    projected = partials.new_empty(N, B, H_local, V_HEAD_DIM)
    for i in range(N):
        # Same expression as _dcp_project_partials: token-major out view via a16w16_bmm.
        a16w16_bmm(partials[i].transpose(0, 1), w_vc, out=projected[i].transpose(0, 1))
    pbm, _ = dcp_lse_combine_triton(projected, lses, is_lse_base_on_e=False)

    assert pbm.shape == (B, H_local, V_HEAD_DIM)
    assert _rel_err(pbm, ref) < 1e-2


@pytest.mark.parametrize("M", ROWS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_a16w16_linear_q_b_matches_ref(M, dtype):
    torch.manual_seed(7)
    # Kimi-K2 full-head q_b shape: N = 64 * (128 + 64) = 12288, K = 1536.
    N = H * (QK_NOPE_HEAD_DIM + QK_ROPE_HEAD_DIM)
    K = Q_LORA_RANK
    x = (torch.randn(M, K, device="cuda") * 0.1).to(dtype)
    weight = (torch.randn(N, K, device="cuda") * 0.04).to(dtype)

    out = a16w16_linear(x, weight)
    ref = F.linear(x, weight)

    assert out.shape == (M, N)
    assert out.dtype == dtype
    assert _rel_err(out, ref) < 1e-2


@pytest.mark.parametrize(
    "K,N",
    [
        (QK_NOPE_HEAD_DIM, KV_LORA_RANK),  # w_kc absorb: B=64, K=128, N=512
        (KV_LORA_RANK, QK_NOPE_HEAD_DIM),  # w_vc absorb: B=64, K=512, N=128
    ],
)
@pytest.mark.parametrize("M", ROWS)
@pytest.mark.parametrize("transposed_weight", [True, False])
@pytest.mark.parametrize("out_mode", ["none", "token_major", "padded_slice"])
def test_a16w16_bmm_qrep_absorbs_match_ref(K, N, M, transposed_weight, out_mode):
    torch.manual_seed(11)
    # Token-major activation [M, H, K] passed as [H, M, K] view (stride(-1) == 1).
    x_tok = (torch.randn(M, H, K, device="cuda") * 0.1).bfloat16()
    x = x_tok.transpose(0, 1)
    if transposed_weight:
        # Layout produced by model_runner.py: [H, N, K] contiguous viewed as [H, K, N].
        weight = (torch.randn(H, N, K, device="cuda") * 0.04).bfloat16().transpose(1, 2)
    else:
        weight = (torch.randn(H, K, N, device="cuda") * 0.04).bfloat16()

    ref = torch.bmm(x, weight)

    if out_mode == "none":
        out = a16w16_bmm(x, weight)
    elif out_mode == "token_major":
        buf = x_tok.new_empty(M, H, N)
        out = a16w16_bmm(x, weight, out=buf.transpose(0, 1))
        assert out.data_ptr() == buf.data_ptr()
    else:
        # Matches _absorb_q writing into q_all[..., :kv_lora_rank].
        buf = x_tok.new_empty(M, H, N + QK_ROPE_HEAD_DIM)
        out = a16w16_bmm(x, weight, out=buf.transpose(0, 1)[..., :N])
        assert out.data_ptr() == buf.data_ptr()

    assert out.shape == (H, M, N)
    assert out.dtype == torch.bfloat16
    assert _rel_err(out, ref) < 1e-2


def test_a16w16_bmm_in_piecewise_cuda_graph_matches_ref():
    torch.manual_seed(17)
    M, K, N = 8, QK_NOPE_HEAD_DIM, KV_LORA_RANK
    x = (torch.randn(M, H, K, device="cuda") * 0.1).bfloat16().transpose(0, 1)
    weight = (torch.randn(H, N, K, device="cuda") * 0.04).bfloat16().transpose(1, 2)

    with enable_tc_piecewise_cuda_graph():
        out = a16w16_bmm(x, weight)
    ref = torch.bmm(x, weight)

    assert out.dtype == torch.bfloat16
    # torch.bmm on both sides: the piecewise scope keeps the AITER launch out.
    assert torch.equal(out, ref)


def test_a16w16_bmm_fp16_fallback():
    torch.manual_seed(13)
    M, K, N = 8, QK_NOPE_HEAD_DIM, KV_LORA_RANK
    x = (torch.randn(M, H, K, device="cuda") * 0.1).half().transpose(0, 1)
    weight = (torch.randn(H, N, K, device="cuda") * 0.04).half().transpose(1, 2)

    out = a16w16_bmm(x, weight)
    ref = torch.bmm(x, weight)

    assert out.dtype == torch.float16
    assert _rel_err(out, ref) < 1e-2


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
