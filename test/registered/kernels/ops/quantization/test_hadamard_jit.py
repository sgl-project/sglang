import itertools
import math
import sys
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from scipy.linalg import hadamard

from sglang.kernels.jit.utils import get_ci_test_range
from sglang.kernels.ops.quantization.hadamard import (
    hadamard_transform,
    hadamard_transform_12n,
    hadamard_transform_20n,
    hadamard_transform_28n,
    hadamard_transform_40n,
    precompile_hadamard,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=32, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_cuda_ci(est_time=128, stage="nightly", runner_config="1-gpu-small")

# Exact M×N Hadamard matrices (±1 entries) copied from
# python/sglang/kernels/jit/csrc/fast-hadamard-transform/code_gen.py.
# These are non-power-of-2 Hadamard matrices constructed via Paley/Williamson methods.
# "+" = +1, "-" = -1.  Used by the _12n/_20n/_28n/_40n kernel variants.

_HAD_12_STR = """
+-++++++++++
--+-+-+-+-+-
+++-++----++
+---+--+-++-
+++++-++----
+-+---+--+-+
++--+++-++--
+--++---+--+
++----+++-++
+--+-++---+-
++++----+++-
+-+--+-++---
"""

_HAD_20_STR = """
+----+----++--++-++-
-+----+---+++---+-++
--+----+---+++-+-+-+
---+----+---+++++-+-
----+----++--++-++-+
-+++++-----+--+++--+
+-+++-+---+-+--+++--
++-++--+---+-+--+++-
+++-+---+---+-+--+++
++++-----++--+-+--++
--++-+-++-+-----++++
---++-+-++-+---+-+++
+---++-+-+--+--++-++
++---++-+----+-+++-+
-++---++-+----+++++-
-+--+--++-+----+----
+-+-----++-+----+---
-+-+-+---+--+----+--
--+-+++------+----+-
+--+--++------+----+
"""

_HAD_28_STR = """
+------++----++-+--+-+--++--
-+-----+++-----+-+--+-+--++-
--+-----+++---+-+-+----+--++
---+-----+++---+-+-+-+--+--+
----+-----+++---+-+-+++--+--
-----+-----++++--+-+--++--+-
------++----++-+--+-+--++--+
--++++-+-------++--+++-+--+-
---++++-+-----+-++--+-+-+--+
+---+++--+----++-++--+-+-+--
++---++---+----++-++--+-+-+-
+++---+----+----++-++--+-+-+
++++--------+-+--++-++--+-+-
-++++--------+++--++--+--+-+
-+-++-++--++--+--------++++-
+-+-++--+--++--+--------++++
-+-+-++--+--++--+----+---+++
+-+-+-++--+--+---+---++---++
++-+-+-++--+------+--+++---+
-++-+-+-++--+------+-++++---
+-++-+---++--+------+-++++--
-++--++-+-++-+++----++------
+-++--++-+-++-+++-----+-----
++-++---+-+-++-+++-----+----
-++-++-+-+-+-+--+++-----+---
--++-++++-+-+----+++-----+--
+--++-+-++-+-+----+++-----+-
++--++-+-++-+-+----++------+
"""

_HAD_40_STR = """
+-------------------+-------------------
++-++----+-+-++++--+++-++----+-+-++++--+
+++-++----+-+-++++--+++-++----+-+-++++--
+-++-++----+-+-++++-+-++-++----+-+-++++-
+--++-++----+-+-+++++--++-++----+-+-++++
++--++-++----+-+-+++++--++-++----+-+-+++
+++--++-++----+-+-+++++--++-++----+-+-++
++++--++-++----+-+-+++++--++-++----+-+-+
+++++--++-++----+-+-+++++--++-++----+-+-
+-++++--++-++----+-++-++++--++-++----+-+
++-++++--++-++----+-++-++++--++-++----+-
+-+-++++--++-++----++-+-++++--++-++----+
++-+-++++--++-++----++-+-++++--++-++----
+-+-+-++++--++-++---+-+-+-++++--++-++---
+--+-+-++++--++-++--+--+-+-++++--++-++--
+---+-+-++++--++-++-+---+-+-++++--++-++-
+----+-+-++++--++-+++----+-+-++++--++-++
++----+-+-++++--++-+++----+-+-++++--++-+
+++----+-+-++++--++-+++----+-+-++++--++-
+-++----+-+-++++--+++-++----+-+-++++--++
+--------------------+++++++++++++++++++
++-++----+-+-++++--+--+--++++-+-+----++-
+++-++----+-+-++++-----+--++++-+-+----++
+-++-++----+-+-++++--+--+--++++-+-+----+
+--++-++----+-+-++++-++--+--++++-+-+----
++--++-++----+-+-+++--++--+--++++-+-+---
+++--++-++----+-+-++---++--+--++++-+-+--
++++--++-++----+-+-+----++--+--++++-+-+-
+++++--++-++----+-+------++--+--++++-+-+
+-++++--++-++----+-+-+----++--+--++++-+-
++-++++--++-++----+---+----++--+--++++-+
+-+-++++--++-++----+-+-+----++--+--++++-
++-+-++++--++-++------+-+----++--+--++++
+-+-+-++++--++-++----+-+-+----++--+--+++
+--+-+-++++--++-++---++-+-+----++--+--++
+---+-+-++++--++-++--+++-+-+----++--+--+
+----+-+-++++--++-++-++++-+-+----++--+--
++----+-+-++++--++-+--++++-+-+----++--+-
+++----+-+-++++--++----++++-+-+----++--+
+-++----+-+-++++--++-+--++++-+-+----++--
"""


def _parse_hadamard_str(s):
    """Parse a ±1 string matrix definition into a numpy array."""
    s = s.strip().replace("+", "1").replace("-", "-1").split()
    return np.stack(
        [np.fromstring(" ".join(s[i]), dtype=np.int32, sep=" ") for i in range(len(s))]
    )


# Parsed M×M special Hadamard matrices, keyed by M (the "multiple").
# Copied from python/sglang/kernels/jit/csrc/fast-hadamard-transform/code_gen.py
# (had_12_paley, had_20_will, had_28_will, had_40_tpal)
_SPECIAL_MATRICES = {
    12: _parse_hadamard_str(_HAD_12_STR),
    20: _parse_hadamard_str(_HAD_20_STR),
    28: _parse_hadamard_str(_HAD_28_STR),
    40: _parse_hadamard_str(_HAD_40_STR),
}


def _hadamard_butterfly_ref(x):
    """Use an independent PyTorch butterfly reference with O(batch * dim) memory."""
    out = x.clone()
    width = 1
    while width < x.shape[-1]:
        blocks = out.reshape(*x.shape[:-1], -1, 2, width)
        left, right = blocks.unbind(dim=-2)
        out = torch.stack((left + right, left - right), dim=-2).reshape_as(x)
        width *= 2
    return out


def hadamard_transform_ref(x, scale=1.0):
    """Pad to a power of two, using dense matrices only for small dimensions."""
    x_shape = x.shape
    dim = x.shape[-1]
    x = x.reshape(-1, dim)
    log_dim = math.ceil(math.log2(dim)) if dim > 0 else 0
    dim_padded = 2**log_dim if dim > 0 else 1
    if dim != dim_padded:
        x = F.pad(x, (0, dim_padded - dim))
    if dim_padded <= 1024:
        H = torch.tensor(
            hadamard(dim_padded, dtype=float), dtype=x.dtype, device=x.device
        )
        out = F.linear(x, H)
    else:
        out = _hadamard_butterfly_ref(x)
    out = out * scale
    return out[..., :dim].reshape(*x_shape)


def hadamard_transform_mn_ref(x, multiple, scale=1.0):
    """Reference impl for the M×N hadamard variants (_12n, _20n, _28n, _40n).

    The kernel computes (H_M ⊗ H_N) · x via two steps:
      1) H_N (power-of-2 Hadamard) along the N dimension
      2) H_M (special ±1 matrix) along the M dimension
    where dim = M * N, M = `multiple`, N = power of 2.
    """
    x_shape = x.shape
    dim = x.shape[-1]
    x = x.reshape(-1, dim)

    # The kernel requires dim % (4*M) == 0 (for vectorized memory access).
    # See python/sglang/kernels/ops/attention/hadamard.py: pad_multiple = 4 * 12 / 4 * 20 / etc.
    pad_multiple = 4 * multiple
    if dim % pad_multiple != 0:
        pad_size = pad_multiple - dim % pad_multiple
        x = F.pad(x, (0, pad_size))
        dim_padded = dim + pad_size
    else:
        dim_padded = dim

    # N = dim_padded / M, must be a power of 2
    n = dim_padded // multiple
    log_n = int(math.log2(n))
    assert 2**log_n == n, f"n={n} is not a power of 2"

    batch = x.shape[0]
    x = x.reshape(batch, multiple, n)  # (batch, M, N)

    # Step 1: apply H_N (standard power-of-2 Hadamard) along the N dimension
    H_n = torch.tensor(hadamard(n, dtype=float), dtype=x.dtype, device=x.device)
    x = torch.einsum("bmn,kn->bmk", x, H_n)

    # Step 2: apply H_M (special ±1 matrix) along the M dimension
    H_m = torch.tensor(
        _SPECIAL_MATRICES[multiple].astype(float), dtype=x.dtype, device=x.device
    )
    x = torch.einsum("bmn,km->bkn", x, H_m)

    x = x.reshape(batch, -1) * scale
    return x[..., : x_shape[-1]].reshape(*x_shape)


@pytest.mark.parametrize("dim", [1, 2, 8, 137, 500, 1000, 2048])
def test_hadamard_reference_matches_dense_on_cpu(dim):
    torch.manual_seed(0)
    x = torch.randn(2, dim, 3, dtype=torch.float64).transpose(1, 2)
    original = x.clone()
    dim_padded = 1 << (dim - 1).bit_length()
    padded = F.pad(x, (0, dim_padded - dim))
    H = torch.tensor(hadamard(dim_padded, dtype=float), dtype=x.dtype)
    expected = F.linear(padded, H)[..., :dim] / math.sqrt(dim)
    actual = hadamard_transform_ref(x, scale=1.0 / math.sqrt(dim))
    torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(x, original, rtol=0, atol=0)


def test_hadamard_reference_maximum_dimension_avoids_dense_matrix():
    torch.manual_seed(0)
    dim = 32768
    x = torch.randn(2, dim)
    original = x.clone()
    scale = 1.0 / math.sqrt(dim)
    with patch(
        f"{__name__}.hadamard",
        side_effect=AssertionError("Dense matrices must not be constructed"),
    ):
        out = hadamard_transform_ref(x, scale=scale)
        restored = hadamard_transform_ref(out, scale=scale)
    torch.testing.assert_close(restored, x, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(x, original, rtol=0, atol=0)


_DTYPES = [torch.float32, torch.float16, torch.bfloat16]
_POWER_OF_TWO_DIMS = [
    1,
    2,
    4,
    8,
    16,
    32,
    64,
    128,
    256,
    512,
    1024,
    2048,
    4096,
    8192,
    16384,
    32768,
]
_POWER_OF_TWO_CASES = get_ci_test_range(
    list(itertools.product(_POWER_OF_TWO_DIMS, _DTYPES)),
    [
        (1, torch.float32),
        (2, torch.float16),
        (4, torch.bfloat16),
        (32, torch.bfloat16),
        (256, torch.float32),
        (2048, torch.float16),
        (8192, torch.bfloat16),
        (16384, torch.float32),
        (32768, torch.float16),
    ],
)


@pytest.mark.parametrize("dim,dtype", _POWER_OF_TWO_CASES)
def test_hadamard_transform(dim, dtype):
    device = "cuda"

    # Tolerances from python/sglang/kernels/aot/tests/test_hadamard.py (old AOT test)
    if dtype == torch.float32:
        rtol, atol = 3e-4, 3e-3
    elif dtype == torch.bfloat16:
        rtol, atol = 1e-2, 5e-2
    else:  # float16
        rtol, atol = 3e-3, 5e-3

    torch.random.manual_seed(0)
    batch_size = 15

    x = torch.randn(batch_size, dim, device=device, dtype=dtype)
    scale = 1.0 / math.sqrt(dim)

    out = hadamard_transform(x, scale=scale)
    # Compute reference in float32 from a detached copy to avoid precision loss
    out_ref = hadamard_transform_ref(x.detach().clone().float(), scale=scale)

    torch.testing.assert_close(out.float(), out_ref, rtol=rtol, atol=atol)


_NON_POWER_OF_TWO_CASES = get_ci_test_range(
    list(itertools.product([137, 500, 1000], _DTYPES)),
    [
        (137, torch.float32),
        (137, torch.bfloat16),
        (500, torch.float16),
        (1000, torch.bfloat16),
    ],
)


@pytest.mark.parametrize("dim,dtype", _NON_POWER_OF_TWO_CASES)
def test_hadamard_transform_non_power_of_two(dim, dtype):
    device = "cuda"

    if dtype == torch.float32:
        rtol, atol = 3e-4, 3e-3
    elif dtype == torch.bfloat16:
        rtol, atol = 1e-2, 5e-2
    else:
        rtol, atol = 3e-3, 5e-3

    torch.random.manual_seed(42)
    batch_size = 15

    x = torch.randn(batch_size, dim, device=device, dtype=dtype)
    scale = 1.0 / math.sqrt(dim)

    out = hadamard_transform(x, scale=scale)
    out_ref = hadamard_transform_ref(x.detach().clone().float(), scale=scale)

    torch.testing.assert_close(out.float(), out_ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_hadamard_transform_3d_input(dtype):
    device = "cuda"

    if dtype == torch.bfloat16:
        rtol, atol = 1e-2, 5e-2
    else:
        rtol, atol = 3e-3, 5e-3

    torch.random.manual_seed(0)

    x = torch.randn(4, 8, 256, device=device, dtype=dtype)
    scale = 1.0 / math.sqrt(256)

    out = hadamard_transform(x, scale=scale)
    assert out.shape == x.shape

    out_ref = hadamard_transform_ref(x.detach().clone().float(), scale=scale)
    torch.testing.assert_close(out.float(), out_ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_hadamard_transform_scale_one(dtype):
    device = "cuda"

    if dtype == torch.bfloat16:
        rtol, atol = 1e-2, 5e-2
    else:
        rtol, atol = 3e-3, 5e-3

    torch.random.manual_seed(0)

    x = torch.randn(8, 64, device=device, dtype=dtype)

    out = hadamard_transform(x, scale=1.0)
    out_ref = hadamard_transform_ref(x.detach().clone().float(), scale=1.0)

    torch.testing.assert_close(out.float(), out_ref, rtol=rtol, atol=atol)


# Test dimensions for M×N variants: dim = M * N where N = 2^k.
# M = 12/20/28/40 are the non-power-of-2 Hadamard sizes registered in
# python/sglang/kernels/ops/quantization/hadamard.py (hadamard_transform_12n, ..., _40n).
# range(2,9) gives N = 4,8,...,256 so dims cover a practical range.
_12N_DIMS = [12 * (2**k) for k in range(2, 9)]  # 48, 96, ... , 3072
_20N_DIMS = [20 * (2**k) for k in range(2, 9)]  # 80, 160, ... , 5120
_28N_DIMS = [28 * (2**k) for k in range(2, 9)]  # 112, 224, ... , 7168
_40N_DIMS = [40 * (2**k) for k in range(2, 9)]  # 160, 320, ... , 10240


def _mn_cases(dims):
    return get_ci_test_range(
        list(itertools.product(dims, _DTYPES)),
        [
            (dims[0], torch.float32),
            (dims[len(dims) // 2], torch.float16),
            (dims[-1], torch.bfloat16),
        ],
    )


@pytest.fixture(scope="module", autouse=True)
def _prebuild_modules() -> None:
    """Build every (dtype, variant, size) module the cases reach at once; one at a
    time they take minutes."""
    from functools import partial

    from sglang.kernels.jit.utils import parallel_compile

    cases = {(d, t, 1) for d, t in _POWER_OF_TWO_CASES + _NON_POWER_OF_TWO_CASES}
    cases |= {(d, t, 1) for d in (64, 256) for t in (torch.float16, torch.bfloat16)}
    for m, dims in ((12, _12N_DIMS), (20, _20N_DIMS), (28, _28N_DIMS), (40, _40N_DIMS)):
        cases |= {(d, t, m) for d, t in _mn_cases(dims)}
    parallel_compile(
        partial(precompile_hadamard, t, d, m, 8 if m == 1 else 4 * m)
        for d, t, m in sorted(cases, key=str)
    )


@pytest.mark.parametrize("dim,dtype", _mn_cases(_12N_DIMS))
def test_hadamard_transform_12n(dim, dtype):
    device = "cuda"

    if dtype == torch.float32:
        rtol, atol = 3e-4, 3e-3
    elif dtype == torch.bfloat16:
        rtol, atol = 1e-2, 5e-2
    else:
        rtol, atol = 3e-3, 5e-3

    torch.random.manual_seed(0)
    batch_size = 15

    x = torch.randn(batch_size, dim, device=device, dtype=dtype)
    scale = 1.0 / math.sqrt(dim)

    out = hadamard_transform_12n(x, scale=scale)
    out_ref = hadamard_transform_mn_ref(x.detach().clone().float(), 12, scale=scale)

    torch.testing.assert_close(out.float(), out_ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dim,dtype", _mn_cases(_20N_DIMS))
def test_hadamard_transform_20n(dim, dtype):
    device = "cuda"

    if dtype == torch.float32:
        rtol, atol = 3e-4, 3e-3
    elif dtype == torch.bfloat16:
        rtol, atol = 1e-2, 5e-2
    else:
        rtol, atol = 3e-3, 5e-3

    torch.random.manual_seed(0)
    batch_size = 15

    x = torch.randn(batch_size, dim, device=device, dtype=dtype)
    scale = 1.0 / math.sqrt(dim)

    out = hadamard_transform_20n(x, scale=scale)
    out_ref = hadamard_transform_mn_ref(x.detach().clone().float(), 20, scale=scale)

    torch.testing.assert_close(out.float(), out_ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dim,dtype", _mn_cases(_28N_DIMS))
def test_hadamard_transform_28n(dim, dtype):
    device = "cuda"

    if dtype == torch.float32:
        rtol, atol = 3e-4, 3e-3
    elif dtype == torch.bfloat16:
        rtol, atol = 1e-2, 5e-2
    else:
        rtol, atol = 3e-3, 5e-3

    torch.random.manual_seed(0)
    batch_size = 15

    x = torch.randn(batch_size, dim, device=device, dtype=dtype)
    scale = 1.0 / math.sqrt(dim)

    out = hadamard_transform_28n(x, scale=scale)
    out_ref = hadamard_transform_mn_ref(x.detach().clone().float(), 28, scale=scale)

    torch.testing.assert_close(out.float(), out_ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("dim,dtype", _mn_cases(_40N_DIMS))
def test_hadamard_transform_40n(dim, dtype):
    device = "cuda"

    if dtype == torch.float32:
        rtol, atol = 3e-4, 3e-3
    elif dtype == torch.bfloat16:
        rtol, atol = 1e-2, 5e-2
    else:
        rtol, atol = 3e-3, 5e-3

    torch.random.manual_seed(0)
    batch_size = 15

    x = torch.randn(batch_size, dim, device=device, dtype=dtype)
    scale = 1.0 / math.sqrt(dim)

    out = hadamard_transform_40n(x, scale=scale)
    out_ref = hadamard_transform_mn_ref(x.detach().clone().float(), 40, scale=scale)

    torch.testing.assert_close(out.float(), out_ref, rtol=rtol, atol=atol)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
