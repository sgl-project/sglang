"""Unit tests for mean_batch_invariant multi-dim, empty-dim, scalar, and dtype parity."""

import sys

import pytest
import torch

from sglang.srt.batch_invariant_ops import set_batch_invariant_mode
from sglang.srt.batch_invariant_ops.batch_invariant_ops import mean_batch_invariant
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")


def test_mean_bi_cpu_matches_torch_mean():
    """Direct CPU calls delegate cleanly to native torch.ops.aten.mean.dim."""
    torch.manual_seed(0)
    for dtype in (torch.float32, torch.bfloat16):
        x = torch.randn((2, 3, 4), device="cpu", dtype=dtype)
        for dim in (None, [], [1], (1, 2), -1):
            for keepdim in (False, True):
                for out_dtype in (None, torch.float32):
                    got = mean_batch_invariant(
                        x, dim=dim, keepdim=keepdim, dtype=out_dtype
                    )
                    expected = torch.mean(x, dim=dim, keepdim=keepdim, dtype=out_dtype)
                    assert got.shape == expected.shape
                    assert got.dtype == expected.dtype
                    assert got.device == expected.device
                    assert torch.equal(got, expected)

    s = torch.tensor(3.5, device="cpu", dtype=torch.bfloat16)
    for dim in (None, [], [0]):
        got_s = mean_batch_invariant(s, dim=dim)
        expected_s = torch.mean(s, dim=dim)
        assert got_s.dtype == expected_s.dtype
        assert torch.equal(got_s, expected_s)

    e = torch.empty((2, 0), device="cpu", dtype=torch.float32)
    got_e = mean_batch_invariant(e, dim=[1])
    expected_e = torch.mean(e, dim=[1])
    assert got_e.shape == expected_e.shape
    assert torch.isnan(got_e).all() and torch.isnan(expected_e).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_mean_bi_dim_validation_matches_native_pytorch():
    dev = "cuda"
    x = torch.randn((2, 3, 4), device=dev, dtype=torch.bfloat16)

    # Confirm native PyTorch exception types first, then assert identical errors under BI mode.
    for bad_dim, expected_exc, match in [
        ((1, 1), RuntimeError, "appears multiple times"),
        ((1, -2), RuntimeError, "appears multiple times"),
        ((3,), IndexError, "Dimension out of range"),
        ((-4,), IndexError, "Dimension out of range"),
    ]:
        with pytest.raises(expected_exc, match=match):
            torch.mean(x, dim=bad_dim)
        with set_batch_invariant_mode(True), pytest.raises(expected_exc, match=match):
            torch.mean(x, dim=bad_dim)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_mean_bi_0d_scalar_matches_native_pytorch():
    dev = "cuda"
    s = torch.tensor(3.5, device=dev, dtype=torch.bfloat16)

    with set_batch_invariant_mode(True):
        for valid_dim in [(), [], (0,), (-1,)]:
            for keepdim in [False, True]:
                y = torch.mean(s, dim=valid_dim, keepdim=keepdim)
                assert y.shape == ()
                assert y.dtype == torch.bfloat16
                assert torch.equal(y, s)
                y32 = torch.mean(s, dim=valid_dim, keepdim=keepdim, dtype=torch.float32)
                assert y32.shape == ()
                assert y32.dtype == torch.float32
                assert y32.item() == pytest.approx(3.5)

        for dup_dim in [(0, 0), (0, -1)]:
            with pytest.raises(RuntimeError, match="appears multiple times"):
                torch.mean(s, dim=dup_dim)

        for oob_dim in [(1,), (-2,)]:
            with pytest.raises(IndexError, match="Dimension out of range"):
                torch.mean(s, dim=oob_dim)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_mean_bi_empty_dim_and_dtype_preservation():
    dev = "cuda"
    ones = torch.ones((2, 3), device=dev, dtype=torch.bfloat16)

    with set_batch_invariant_mode(True):
        # dim=[] reduces all dimensions (1.0, not sum 6.0).
        for actual in (ones.mean(), ones.mean(dim=None), ones.mean(dim=())):
            assert actual.dtype == ones.dtype
            assert actual.shape == ()
            assert actual.item() == 1.0
        y_empty = torch.mean(ones, dim=[])
        assert y_empty.shape == ()
        assert y_empty.dtype == torch.bfloat16
        assert y_empty.item() == pytest.approx(1.0)

        y_empty_kd = torch.mean(ones, dim=[], keepdim=True)
        assert y_empty_kd.shape == (1, 1)
        assert y_empty_kd.dtype == torch.bfloat16
        assert y_empty_kd.item() == pytest.approx(1.0)

        # Multi-dim bf16 preserves bf16 when dtype=None, and honors explicit dtype=fp32.
        x = torch.randn((4, 8, 16), device=dev, dtype=torch.bfloat16)
        m_multi = torch.mean(x, dim=(1, 2))
        assert m_multi.dtype == torch.bfloat16
        m_multi_fp32 = torch.mean(x, dim=(1, 2), dtype=torch.float32)
        assert m_multi_fp32.dtype == torch.float32

        # Single-dim bf16 preserves bf16 on fast path and honors explicit dtype=fp32.
        m_single = torch.mean(x, dim=-1)
        assert m_single.dtype == torch.bfloat16
        m_single_fp32 = torch.mean(x, dim=-1, dtype=torch.float32)
        assert m_single_fp32.dtype == torch.float32

    torch.testing.assert_close(
        m_multi_fp32, x.double().mean(dim=(1, 2)).float(), rtol=1e-4, atol=1e-4
    )
    torch.testing.assert_close(
        m_single_fp32, x.double().mean(dim=-1).float(), rtol=1e-4, atol=1e-4
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_mean_bi_dtype_rejection_and_empty_tensors():
    dev = "cuda"

    with set_batch_invariant_mode(True):
        # Integer and boolean inputs without explicit dtype must raise RuntimeError.
        for bad_dtype in (torch.int64, torch.int32, torch.bool):
            x_bad = torch.ones((2, 3), device=dev, dtype=bad_dtype)
            with pytest.raises(RuntimeError, match="could not infer output dtype"):
                torch.mean(x_bad, dim=1)

        # Float64 must not be silently downcast to float32.
        x_f64 = torch.ones((2, 3), device=dev, dtype=torch.float64)
        with pytest.raises(RuntimeError, match="float64"):
            torch.mean(x_f64, dim=1)
        x_bf16 = torch.ones((2, 3), device=dev, dtype=torch.bfloat16)
        with pytest.raises(RuntimeError, match="float64"):
            torch.mean(x_bf16, dim=1, dtype=torch.float64)

        # Empty tensors must never launch a zero-block Triton grid.
        e04 = torch.empty((0, 4), device=dev, dtype=torch.bfloat16)
        y_e04_d0 = torch.mean(e04, dim=0)
        assert y_e04_d0.shape == (4,)
        assert y_e04_d0.dtype == torch.bfloat16
        assert torch.isnan(y_e04_d0).all()

        y_e04_d1 = torch.mean(e04, dim=1)
        assert y_e04_d1.shape == (0,)
        assert y_e04_d1.dtype == torch.bfloat16

        e20 = torch.empty((2, 0), device=dev, dtype=torch.bfloat16)
        y_e20_d1 = torch.mean(e20, dim=1)
        assert y_e20_d1.shape == (2,)
        assert y_e20_d1.dtype == torch.bfloat16
        assert torch.isnan(y_e20_d1).all()

        y_e20_d1_kd = torch.mean(e20, dim=1, keepdim=True)
        assert y_e20_d1_kd.shape == (2, 1)
        assert torch.isnan(y_e20_d1_kd).all()

        y_e20_all = torch.mean(e20, dim=[], dtype=torch.float32)
        assert y_e20_all.shape == ()
        assert y_e20_all.dtype == torch.float32
        assert torch.isnan(y_e20_all).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
def test_mean_bi_batch_invariance_multidim():
    torch.manual_seed(7)
    dev = "cuda"
    x = torch.randn((65, 13, 37), device=dev, dtype=torch.bfloat16)

    with set_batch_invariant_mode(True):
        y1 = torch.mean(x[:1], dim=(1, 2))
        y7 = torch.mean(x[:7], dim=(1, 2))
        y65 = torch.mean(x[:65], dim=(1, 2))

    assert torch.equal(y1[0], y7[0]), "multi-dim mean B=1 vs B=7 diverged"
    assert torch.equal(y1[0], y65[0]), "multi-dim mean B=1 vs B=65 diverged"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires CUDA GPU")
@pytest.mark.parametrize(
    "dtype, val", [(torch.float16, 2049.0), (torch.bfloat16, 257.0)]
)
def test_mean_cast_before_reduction(dtype, val):
    x = torch.tensor([[val, 1 - val], [val, 1 - val]], device="cuda").t()
    for dim in (0, (0, 1)):
        expected = x.mean(dim=dim, dtype=dtype)
        with set_batch_invariant_mode(True):
            actual = x.mean(dim=dim, dtype=dtype)
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
