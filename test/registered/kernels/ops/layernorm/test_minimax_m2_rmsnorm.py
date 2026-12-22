import sys

import pytest
import torch

from sglang.srt.models.minimax_m2 import rms_apply_serial, rms_sumsq_serial
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

B, D = 8, 64


def _rel(a, b):
    a, b = a.float(), b.float()
    return ((a - b).abs().max() / b.abs().max().clamp_min(1e-6)).item()


def _inputs():
    torch.manual_seed(0)
    x1 = torch.randn(B, D, device="cuda", dtype=torch.bfloat16) * 0.5
    x2 = torch.randn(B, D, device="cuda", dtype=torch.bfloat16) * 0.5
    w1 = torch.rand(D, device="cuda", dtype=torch.bfloat16) * 0.5 + 0.5
    return x1, x2, w1, w1.clone()


def test_sumsq_reads_transposed_rows_through_inner_stride():
    x1, x2, _, _ = _inputs()
    x1_t = torch.randn(D, B, device="cuda", dtype=torch.bfloat16).t()
    assert x1_t.stride(1) != 1

    got = rms_sumsq_serial(x1_t, x2)
    ref = torch.cat(
        [x1_t.contiguous().float().pow(2).sum(-1), x2.float().pow(2).sum(-1)]
    )
    assert _rel(got[: 2 * B], ref) < 1e-4


def test_apply_reads_strided_weight():
    x1, x2, w1, w2 = _inputs()
    sq = rms_sumsq_serial(x1, x2)
    pool = torch.randn(2 * D, device="cuda", dtype=torch.bfloat16) * 0.3
    w1_s = pool[::2][:D]
    assert not w1_s.is_contiguous()

    out1_s, _ = rms_apply_serial(x1, x2, w1_s, w2, sq)
    out1_ref, _ = rms_apply_serial(x1, x2, w1_s.contiguous(), w2, sq)
    assert _rel(out1_s, out1_ref) < 1e-4


def test_apply_reads_strided_sum_sq():
    x1, x2, w1, w2 = _inputs()
    sq = rms_sumsq_serial(x1, x2)
    pool = torch.zeros(2 * sq.numel(), device="cuda", dtype=torch.float32)
    pool[::2] = sq
    sq_s = pool[::2]
    assert not sq_s.is_contiguous()

    out1_s, _ = rms_apply_serial(x1, x2, w1, w2, sq_s)
    out1_ref, _ = rms_apply_serial(x1, x2, w1, w2, sq)
    assert _rel(out1_s, out1_ref) < 1e-4


def test_apply_row_strided_input_writes_dense_output():
    x1, x2, w1, w2 = _inputs()
    sq = rms_sumsq_serial(x1, x2)
    padded = torch.zeros(B, D + 8, device="cuda", dtype=torch.bfloat16)
    padded[:, :D] = x1
    x1_rs = padded[:, :D]
    assert x1_rs.stride(0) == D + 8 and x1_rs.stride(1) == 1

    out1_rs, _ = rms_apply_serial(x1_rs, x2, w1, w2, sq)
    out1_ref, _ = rms_apply_serial(x1, x2, w1, w2, sq)
    assert _rel(out1_rs, out1_ref) < 1e-4


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
