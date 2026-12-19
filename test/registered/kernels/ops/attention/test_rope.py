import itertools
import sys

import pytest
import torch
import triton

from sglang.kernels.jit.utils import get_ci_test_range
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=24, stage="base-b-kernel-unit", runner_config="1-gpu-small")
# Nightly is not redundant here: it sets SGLANG_JIT_KERNEL_RUN_FULL_TESTS=1 to expand get_ci_test_range sweeps.
register_cuda_ci(est_time=390, stage="nightly", runner_config="1-gpu-small")
register_amd_ci(est_time=64, suite="base-a-jit-kernel-unit-test-amd")

DEVICE = "cuda"
DTYPE = torch.bfloat16
MAX_SEQ_LEN = 131072  # common seq length
ROPE_BASE = 10000.0
CACHE_SIZE = 1024 * 128


def create_cos_sin_cache(
    rotary_dim: int,
    max_position: int = MAX_SEQ_LEN,
    base: float = ROPE_BASE,
) -> torch.Tensor:
    """Create cos/sin cache compatible with SGLang layout: [max_pos, rotary_dim]."""
    inv_freq = 1.0 / (
        base
        ** (
            torch.arange(0, rotary_dim, 2, dtype=torch.float32, device=DEVICE)
            / rotary_dim
        )
    )
    t = torch.arange(max_position, dtype=torch.float32, device=DEVICE)
    freqs = torch.einsum("i,j->ij", t, inv_freq)
    cos = freqs.cos()
    sin = freqs.sin()
    cache = torch.cat((cos, sin), dim=-1)  # [max_pos, rotary_dim]
    return cache


# ---------------------------------------------------------------------------
# Implementation wrappers
# ---------------------------------------------------------------------------


def sglang_jit_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    is_neox: bool,
) -> None:
    from sglang.kernels.ops.attention.rope import apply_rope_inplace

    apply_rope_inplace(q, k, cos_sin_cache, positions, is_neox=is_neox)


def flashinfer_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    is_neox: bool,
) -> None:
    from flashinfer.rope import apply_rope_with_cos_sin_cache_inplace

    head_size = q.shape[-1]
    # flashinfer expects [nnz, num_heads * head_size]
    q_2d = q.view(q.shape[0], -1)
    k_2d = k.view(k.shape[0], -1)
    apply_rope_with_cos_sin_cache_inplace(
        positions=positions,
        query=q_2d,
        key=k_2d,
        head_size=head_size,
        cos_sin_cache=cos_sin_cache,
        is_neox=is_neox,
    )


def _rope_rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, is_neox: bool):
    """Rotate the first ``rotary_dim`` channels of ``x`` in place.

    ``x``: [nnz, num_heads, head_size]; ``cos``/``sin``: [nnz, rotary_dim // 2].
    Matches flashinfer's ``apply_rope_with_cos_sin_cache_inplace`` convention:
    NeoX splits the rotary block into halves; non-NeoX (GPT-J) uses interleaved
    even/odd pairs. Channels beyond ``rotary_dim`` are left untouched.
    """
    rotary_dim = cos.shape[-1] * 2
    xf = x[..., :rotary_dim].to(torch.float32)
    cos = cos[:, None, :]  # [nnz, 1, rotary_dim // 2]
    sin = sin[:, None, :]
    if is_neox:
        x1, x2 = xf[..., : rotary_dim // 2], xf[..., rotary_dim // 2 :]
        out1 = x1 * cos - x2 * sin
        out2 = x2 * cos + x1 * sin
        rotated = torch.cat((out1, out2), dim=-1)
    else:
        x1, x2 = xf[..., 0::2], xf[..., 1::2]
        out1 = x1 * cos - x2 * sin
        out2 = x2 * cos + x1 * sin
        rotated = torch.stack((out1, out2), dim=-1).flatten(-2)
    x[..., :rotary_dim] = rotated.to(x.dtype)


def torch_impl_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    is_neox: bool,
) -> None:
    """Pure-PyTorch RoPE reference (in place), used as the ROCm fallback."""
    rotary_dim = cos_sin_cache.shape[-1]
    half = rotary_dim // 2
    gathered = cos_sin_cache[positions.long()]
    cos, sin = gathered[:, :half], gathered[:, half:]
    _rope_rotate(q, cos, sin, is_neox)
    _rope_rotate(k, cos, sin, is_neox)


def reference_rope(
    q: torch.Tensor,
    k: torch.Tensor,
    cos_sin_cache: torch.Tensor,
    positions: torch.Tensor,
    is_neox: bool,
) -> None:
    # NVIDIA uses flashinfer (the reference); flashinfer is CUDA-only, so on
    # ROCm fall back to the torch reference (matches flashinfer's cos/sin-cache
    # application semantics).
    if is_hip():
        torch_impl_rope(q, k, cos_sin_cache, positions, is_neox)
    else:
        flashinfer_rope(q, k, cos_sin_cache, positions, is_neox)


# ---------------------------------------------------------------------------
# Test parameters
# ---------------------------------------------------------------------------

_FULL_BS_LIST = [2**x for x in range(12)]
_FULL_BS_LIST += [x + 1 for x in _FULL_BS_LIST]  # stress non-aligned paths
_FULL_NUM_KV_HEADS_LIST = [1, 2, 8]
_FULL_GQA_RATIO_LIST = [1, 4, 8]
_FULL_ROPE_DIM_LIST = [64, 128, 256, 512]
IS_NEOX_LIST = [False, True]
_FULL_DTYPE_LIST = [torch.bfloat16, torch.float16]
_FULL_PARTIAL_ROPE_DIM_LIST = [64, 80, 96, 128]
_FULL_HEAD_DIM_LIST = [64, 128, 256]

ROPE_CASES = get_ci_test_range(
    list(
        itertools.product(
            _FULL_BS_LIST,
            _FULL_GQA_RATIO_LIST,
            _FULL_NUM_KV_HEADS_LIST,
            _FULL_ROPE_DIM_LIST,
            IS_NEOX_LIST,
            _FULL_DTYPE_LIST,
        )
    ),
    [
        (1, 1, 1, 64, False, torch.bfloat16),
        (129, 8, 1, 256, True, torch.float16),
        (2048, 1, 8, 64, True, torch.float16),
        (2049, 8, 8, 256, False, torch.bfloat16),
        (1, 8, 8, 64, True, torch.bfloat16),
        (129, 1, 1, 256, False, torch.float16),
        (2048, 8, 1, 256, False, torch.bfloat16),
        (2049, 1, 8, 64, True, torch.float16),
    ],
)
PARTIAL_ROPE_CASES = get_ci_test_range(
    list(
        itertools.product(
            _FULL_BS_LIST,
            IS_NEOX_LIST,
            _FULL_PARTIAL_ROPE_DIM_LIST,
            _FULL_HEAD_DIM_LIST,
        )
    ),
    [
        (1, False, 64, 64),
        (129, True, 96, 256),
        (2048, False, 96, 128),
        (2049, True, 64, 256),
    ],
)
FUSED_ROPE_STORE_CASES = get_ci_test_range(
    list(
        itertools.product(
            _FULL_BS_LIST,
            _FULL_GQA_RATIO_LIST,
            _FULL_NUM_KV_HEADS_LIST,
            _FULL_ROPE_DIM_LIST,
            IS_NEOX_LIST,
        )
    ),
    [
        (1, 1, 1, 64, False),
        (129, 8, 1, 256, True),
        (2048, 1, 8, 64, True),
        (2049, 8, 8, 256, False),
        (1, 8, 8, 64, True),
        (129, 1, 1, 256, False),
        (2048, 8, 1, 256, False),
        (2049, 1, 8, 64, True),
    ],
)


@pytest.mark.parametrize(
    "batch_size,gqa_ratio,num_kv_heads,rope_dim,is_neox,dtype", ROPE_CASES
)
def test_rope(
    batch_size: int,
    gqa_ratio: int,
    num_kv_heads: int,
    rope_dim: int,
    is_neox: bool,
    dtype: torch.dtype,
) -> None:
    num_qo_heads = num_kv_heads * gqa_ratio
    q = torch.randn(batch_size, num_qo_heads, rope_dim, device=DEVICE, dtype=dtype)
    k = torch.randn(batch_size, num_kv_heads, rope_dim, device=DEVICE, dtype=dtype)
    positions = torch.randint(
        0, MAX_SEQ_LEN, (batch_size,), device=DEVICE, dtype=torch.int64
    )
    cos_sin_cache = create_cos_sin_cache(rope_dim)

    q_fi, k_fi = q.clone(), k.clone()
    q_jit, k_jit = q.clone(), k.clone()

    reference_rope(q_fi, k_fi, cos_sin_cache, positions, is_neox)
    sglang_jit_rope(q_jit, k_jit, cos_sin_cache, positions, is_neox)

    atol = rtol = 1e-2
    triton.testing.assert_close(q_fi, q_jit, atol=atol, rtol=rtol)
    triton.testing.assert_close(k_fi, k_jit, atol=atol, rtol=rtol)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_rope_position_dtypes(dtype: torch.dtype) -> None:
    """Ensure both int32 and int64 position tensors work correctly."""
    batch_size, num_qo_heads, num_kv_heads, rope_dim = 16384, 16, 2, 128
    is_neox = True

    q = torch.randn(batch_size, num_qo_heads, rope_dim, device=DEVICE, dtype=DTYPE)
    k = torch.randn(batch_size, num_kv_heads, rope_dim, device=DEVICE, dtype=DTYPE)
    positions = torch.randint(0, MAX_SEQ_LEN, (batch_size,), device=DEVICE, dtype=dtype)
    cos_sin_cache = create_cos_sin_cache(rope_dim)

    q_fi, k_fi = q.clone(), k.clone()
    q_jit, k_jit = q.clone(), k.clone()

    reference_rope(q_fi, k_fi, cos_sin_cache, positions.long(), is_neox)
    sglang_jit_rope(q_jit, k_jit, cos_sin_cache, positions, is_neox)

    atol = rtol = 1e-2
    triton.testing.assert_close(q_fi, q_jit, atol=atol, rtol=rtol)
    triton.testing.assert_close(k_fi, k_jit, atol=atol, rtol=rtol)


@pytest.mark.parametrize("is_neox", IS_NEOX_LIST)
@pytest.mark.parametrize("rope_dim", get_ci_test_range([64, 128], [64]))
def test_rope_mixed_q_dtype(is_neox: bool, rope_dim: int) -> None:
    """fp16 q + bf16 k (a fused QK-norm may emit q in a different dtype):
    q must match the all-fp16 kernel bitwise, k the all-bf16 kernel bitwise."""
    batch_size, num_kv_heads, gqa_ratio = 129, 4, 8
    num_qo_heads = num_kv_heads * gqa_ratio
    q16 = torch.randn(
        batch_size, num_qo_heads, rope_dim, device=DEVICE, dtype=torch.float16
    )
    kbf = torch.randn(
        batch_size, num_kv_heads, rope_dim, device=DEVICE, dtype=torch.bfloat16
    )
    positions = torch.randint(
        0, MAX_SEQ_LEN, (batch_size,), device=DEVICE, dtype=torch.int64
    )
    cos_sin_cache = create_cos_sin_cache(rope_dim)

    q_mixed, k_mixed = q16.clone(), kbf.clone()
    sglang_jit_rope(q_mixed, k_mixed, cos_sin_cache, positions, is_neox)

    q_ref, k_f16 = q16.clone(), kbf.to(torch.float16)
    sglang_jit_rope(q_ref, k_f16, cos_sin_cache, positions, is_neox)
    q_bf16, k_ref = q16.to(torch.bfloat16), kbf.clone()
    sglang_jit_rope(q_bf16, k_ref, cos_sin_cache, positions, is_neox)

    assert torch.equal(q_mixed, q_ref)
    assert torch.equal(k_mixed, k_ref)


@pytest.mark.parametrize("is_neox", IS_NEOX_LIST)
def test_rope_store_mixed_q_dtype(is_neox: bool) -> None:
    """Fused RoPE + KV store with fp16 q + bf16 k: q bitwise vs the all-fp16
    kernel; k, k_cache, v_cache bitwise vs the all-bf16 kernel."""
    from sglang.kernels.ops.attention.rope import apply_rope_inplace_with_kvcache

    batch_size, num_kv_heads, gqa_ratio, rope_dim = 129, 4, 8, 64
    num_qo_heads = num_kv_heads * gqa_ratio
    row_size = num_kv_heads * rope_dim
    q16 = torch.randn(
        batch_size, num_qo_heads, rope_dim, device=DEVICE, dtype=torch.float16
    )
    kbf = torch.randn(
        batch_size, num_kv_heads, rope_dim, device=DEVICE, dtype=torch.bfloat16
    )
    vbf = torch.randn(
        batch_size, num_kv_heads, rope_dim, device=DEVICE, dtype=torch.bfloat16
    )
    positions = torch.randint(
        0, MAX_SEQ_LEN, (batch_size,), device=DEVICE, dtype=torch.int64
    )
    out_loc = (
        torch.randperm(CACHE_SIZE - 1, device=DEVICE, dtype=torch.int64)[:batch_size]
        + 1
    )
    cos_sin_cache = create_cos_sin_cache(rope_dim)

    def run(q, k, v):
        k_cache = torch.zeros(CACHE_SIZE, row_size, device=DEVICE, dtype=k.dtype)
        v_cache = torch.zeros(CACHE_SIZE, row_size, device=DEVICE, dtype=k.dtype)
        apply_rope_inplace_with_kvcache(
            q,
            k,
            v,
            k_cache,
            v_cache,
            cos_sin_cache,
            positions,
            out_loc,
            is_neox=is_neox,
        )
        return k_cache, v_cache

    q_mixed = q16.clone()
    k_mixed, v_mixed = kbf.clone(), vbf.clone()
    kc_mixed, vc_mixed = run(q_mixed, k_mixed, v_mixed)

    q_ref = q16.clone()
    kc16, _ = run(q_ref, kbf.to(torch.float16), vbf.to(torch.float16))
    q_bf16 = q16.to(torch.bfloat16)
    kc_ref, vc_ref = run(q_bf16, kbf.clone(), vbf.clone())

    assert torch.equal(q_mixed, q_ref)
    assert torch.equal(kc_mixed, kc_ref)
    assert torch.equal(vc_mixed, vc_ref)


@pytest.mark.parametrize("batch_size,is_neox,rope_dim,head_dim", PARTIAL_ROPE_CASES)
def test_partial_rope(batch_size: int, is_neox: bool, rope_dim: int, head_dim: int):
    if head_dim < rope_dim:
        pytest.skip("Invalid config: head_dim must be >= rope_dim.")
    num_qo_heads, num_kv_heads = 8, 2

    q = torch.randn(batch_size, num_qo_heads, head_dim, device=DEVICE, dtype=DTYPE)
    k = torch.randn(batch_size, num_kv_heads, head_dim, device=DEVICE, dtype=DTYPE)
    positions = torch.randint(0, MAX_SEQ_LEN, (batch_size,), device=DEVICE)
    cos_sin_cache = create_cos_sin_cache(rope_dim)

    q_fi, k_fi = q.clone(), k.clone()
    q_jit, k_jit = q.clone(), k.clone()
    rope = ..., slice(rope_dim)  # NOTE: flashinfer by default apply to first rope_dim

    reference_rope(q_fi, k_fi, cos_sin_cache, positions.long(), is_neox)
    sglang_jit_rope(q_jit[rope], k_jit[rope], cos_sin_cache, positions, is_neox)

    atol = rtol = 1e-2
    triton.testing.assert_close(q_fi, q_jit, atol=atol, rtol=rtol)
    triton.testing.assert_close(k_fi, k_jit, atol=atol, rtol=rtol)


@pytest.mark.parametrize(
    "batch_size,gqa_ratio,num_kv_heads,rope_dim,is_neox", FUSED_ROPE_STORE_CASES
)
def test_fused_rope_store(
    batch_size: int,
    gqa_ratio: int,
    num_kv_heads: int,
    rope_dim: int,
    is_neox: bool,
) -> None:
    """Test fused RoPE + KV cache store against separate RoPE + manual store."""
    from sglang.kernels.ops.attention.rope import apply_rope_inplace_with_kvcache

    num_qo_heads = num_kv_heads * gqa_ratio
    dtype = DTYPE

    q = torch.randn(batch_size, num_qo_heads, rope_dim, device=DEVICE, dtype=dtype)
    k = torch.randn(batch_size, num_kv_heads, rope_dim, device=DEVICE, dtype=dtype)
    v = torch.randn(batch_size, num_kv_heads, rope_dim, device=DEVICE, dtype=dtype)
    positions = torch.randint(
        0, MAX_SEQ_LEN, (batch_size,), device=DEVICE, dtype=torch.int64
    )
    out_loc = (
        torch.randperm(CACHE_SIZE - 1, device=DEVICE, dtype=torch.int64)[:batch_size]
        + 1
    )
    cos_sin_cache = create_cos_sin_cache(rope_dim)

    row_size = num_kv_heads * rope_dim
    k_cache_ref = torch.zeros(CACHE_SIZE, row_size, device=DEVICE, dtype=dtype)
    v_cache_ref = torch.zeros(CACHE_SIZE, row_size, device=DEVICE, dtype=dtype)
    k_cache_fused = torch.zeros(CACHE_SIZE, row_size, device=DEVICE, dtype=dtype)
    v_cache_fused = torch.zeros(CACHE_SIZE, row_size, device=DEVICE, dtype=dtype)

    # --- reference: separate RoPE then manual scatter ---
    q_ref, k_ref = q.clone(), k.clone()
    reference_rope(q_ref, k_ref, cos_sin_cache, positions, is_neox)
    k_cache_ref[out_loc] = k_ref.view(batch_size, -1)
    v_cache_ref[out_loc] = v.view(batch_size, -1)

    # --- fused kernel ---
    q_fused, k_fused = q.clone(), k.clone()
    v_fused = v.clone()
    apply_rope_inplace_with_kvcache(
        q_fused,
        k_fused,
        v_fused,
        k_cache_fused,
        v_cache_fused,
        cos_sin_cache,
        positions,
        out_loc,
        is_neox=is_neox,
    )

    atol = rtol = 1e-2
    # q should match RoPE-only result
    triton.testing.assert_close(q_ref, q_fused, atol=atol, rtol=rtol)
    # k_cache should contain the rotated k
    triton.testing.assert_close(
        k_cache_ref[out_loc], k_cache_fused[out_loc], atol=atol, rtol=rtol
    )
    # v_cache should be an exact copy
    assert torch.all(v_cache_ref[out_loc] == v_cache_fused[out_loc]), "v_cache mismatch"


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("is_neox", IS_NEOX_LIST)
def test_fused_rope_store_reserved_skip_index(
    index_dtype: torch.dtype, is_neox: bool
) -> None:
    """Padded tokens (out_loc == 0) must not clobber the reserved cache slot 0.

    The padded k/v rows carry NaN, so any leaked store poisons slot 0. The fused
    kernel has to skip only the cache stores and still rotate k in place.
    """
    from sglang.kernels.ops.attention.rope import apply_rope_inplace_with_kvcache

    batch_size, num_kv_heads, gqa_ratio, rope_dim = 4, 2, 4, 64
    cache_size, live_loc = 32, 20
    num_qo_heads = num_kv_heads * gqa_ratio
    row_size = num_kv_heads * rope_dim
    dtype = DTYPE

    positions = torch.randint(
        0, MAX_SEQ_LEN, (batch_size,), device=DEVICE, dtype=index_dtype
    )
    out_loc = torch.tensor([live_loc, 0, 0, 0], device=DEVICE, dtype=index_dtype)
    cos_sin_cache = create_cos_sin_cache(rope_dim)

    def make_inputs(nan_padded: bool):
        q = torch.randn(batch_size, num_qo_heads, rope_dim, device=DEVICE, dtype=dtype)
        k = torch.randn(batch_size, num_kv_heads, rope_dim, device=DEVICE, dtype=dtype)
        v = torch.randn(batch_size, num_kv_heads, rope_dim, device=DEVICE, dtype=dtype)
        if nan_padded:
            k[1:] = float("nan")
            v[1:] = float("nan")
        # Slot 0 is the reserved zero-initialized padding sink.
        k_cache = torch.randn(cache_size, row_size, device=DEVICE, dtype=dtype)
        v_cache = torch.randn(cache_size, row_size, device=DEVICE, dtype=dtype)
        k_cache[0].zero_()
        v_cache[0].zero_()
        return q, k, v, k_cache, v_cache

    def run(q, k, v, k_cache, v_cache):
        q_run, k_run, v_run = q.clone(), k.clone(), v.clone()
        apply_rope_inplace_with_kvcache(
            q_run,
            k_run,
            v_run,
            k_cache,
            v_cache,
            cos_sin_cache,
            positions,
            out_loc,
            is_neox=is_neox,
        )
        return q_run, k_run, v_run

    # NaN padded rows: the reserved slot must stay bit-exact, live slots update.
    q, k, v, k_cache, v_cache = make_inputs(nan_padded=True)
    k_slot0, v_slot0 = k_cache[0].clone(), v_cache[0].clone()
    q_fused, k_fused, v_fused = run(q, k, v, k_cache, v_cache)

    assert torch.equal(k_cache[0], k_slot0), "reserved k_cache slot 0 was modified"
    assert torch.equal(v_cache[0], v_slot0), "reserved v_cache slot 0 was modified"
    assert torch.equal(k_cache[live_loc], k_fused[0].view(-1))
    assert torch.equal(v_cache[live_loc], v_fused[0].view(-1))

    q_ref, k_ref = q.clone(), k.clone()
    reference_rope(q_ref, k_ref, cos_sin_cache, positions.long(), is_neox)
    triton.testing.assert_close(q_fused, q_ref, atol=1e-2, rtol=1e-2)
    triton.testing.assert_close(k_fused[0], k_ref[0], atol=1e-2, rtol=1e-2)

    # Finite padded rows: k must still rotate in place even though its cache
    # store is skipped (k_out is null for the padded tokens).
    q, k, v, k_cache, v_cache = make_inputs(nan_padded=False)
    k_slot0, v_slot0 = k_cache[0].clone(), v_cache[0].clone()
    q_fused, k_fused, v_fused = run(q, k, v, k_cache, v_cache)
    q_ref, k_ref = q.clone(), k.clone()
    reference_rope(q_ref, k_ref, cos_sin_cache, positions.long(), is_neox)

    assert torch.equal(k_cache[0], k_slot0), "reserved k_cache slot 0 was modified"
    assert torch.equal(v_cache[0], v_slot0), "reserved v_cache slot 0 was modified"
    triton.testing.assert_close(q_fused, q_ref, atol=1e-2, rtol=1e-2)
    triton.testing.assert_close(k_fused, k_ref, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("is_neox", IS_NEOX_LIST)
def test_fused_rope_store_zero_index_can_be_written_when_skip_disabled(
    index_dtype: torch.dtype, is_neox: bool
) -> None:
    """reserved_skip_index=-1 disables skipping, so slot 0 is written normally."""
    from sglang.kernels.ops.attention.rope import apply_rope_inplace_with_kvcache

    batch_size, num_kv_heads, gqa_ratio, rope_dim = 2, 2, 4, 64
    cache_size, zero_loc, other_loc = 32, 0, 7
    num_qo_heads = num_kv_heads * gqa_ratio
    row_size = num_kv_heads * rope_dim
    dtype = DTYPE

    q = torch.randn(batch_size, num_qo_heads, rope_dim, device=DEVICE, dtype=dtype)
    k = torch.randn(batch_size, num_kv_heads, rope_dim, device=DEVICE, dtype=dtype)
    v = torch.randn(batch_size, num_kv_heads, rope_dim, device=DEVICE, dtype=dtype)
    positions = torch.randint(
        0, MAX_SEQ_LEN, (batch_size,), device=DEVICE, dtype=index_dtype
    )
    out_loc = torch.tensor([other_loc, zero_loc], device=DEVICE, dtype=index_dtype)
    cos_sin_cache = create_cos_sin_cache(rope_dim)

    k_cache = torch.zeros(cache_size, row_size, device=DEVICE, dtype=dtype)
    v_cache = torch.zeros(cache_size, row_size, device=DEVICE, dtype=dtype)
    q_fused, k_fused, v_fused = q.clone(), k.clone(), v.clone()
    apply_rope_inplace_with_kvcache(
        q_fused,
        k_fused,
        v_fused,
        k_cache,
        v_cache,
        cos_sin_cache,
        positions,
        out_loc,
        is_neox=is_neox,
        reserved_skip_index=-1,
    )

    assert torch.equal(k_cache[zero_loc], k_fused[1].view(-1))
    assert torch.equal(v_cache[zero_loc], v_fused[1].view(-1))
    assert torch.equal(k_cache[other_loc], k_fused[0].view(-1))
    assert torch.equal(v_cache[other_loc], v_fused[0].view(-1))

    q_ref, k_ref = q.clone(), k.clone()
    reference_rope(q_ref, k_ref, cos_sin_cache, positions.long(), is_neox)
    triton.testing.assert_close(q_fused, q_ref, atol=1e-2, rtol=1e-2)
    triton.testing.assert_close(k_fused, k_ref, atol=1e-2, rtol=1e-2)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
