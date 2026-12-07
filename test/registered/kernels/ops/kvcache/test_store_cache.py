import itertools
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.jit.utils import get_ci_test_range
from sglang.kernels.ops.kvcache.cache_move import store_k_slots
from sglang.kernels.ops.kvcache.kvcache import can_use_store_cache, store_cache
from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
from sglang.srt.mem_cache.hisparse_memory_pool import HiSparseMHAMainPool
from sglang.srt.mem_cache.memory_pool import MiniMaxSparseKVPool, _has_dense_kv_rows
from sglang.srt.utils import get_device_sm, is_hip
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=34, stage="base-b-kernel-unit", runner_config="1-gpu-small")
# Nightly is not redundant here: it sets SGLANG_JIT_KERNEL_RUN_FULL_TESTS=1 to expand get_ci_test_range sweeps.
register_cuda_ci(est_time=46, stage="nightly", runner_config="1-gpu-small")
register_amd_ci(est_time=62, stage="base-a-jit-kernel-unit", runner_config="amd")

BS_LIST = [2**n for n in range(0, 15)]
BS_LIST += [x + 1 + i for i, x in enumerate(BS_LIST)]
BS_LIST = get_ci_test_range(BS_LIST, [1, 9, 256, 16399])
HIDDEN_DIMS = get_ci_test_range(
    [64, 128, 256, 512, 1024, 96, 97, 100], [64, 512, 1024, 97]
)
CACHE_SIZE = 1024 * 1024
DTYPE = torch.bfloat16
DEVICE = "cuda"


@pytest.fixture
def async_assert_off(monkeypatch):
    # Pool stores probe `loc` only when this is set (CI sets it); the in-kernel
    # bounds must hold without it.
    monkeypatch.setenv("SGLANG_ENABLE_ASYNC_ASSERT", "false")


@pytest.mark.parametrize(
    "batch_size,element_dim",
    list(itertools.product(BS_LIST, HIDDEN_DIMS)),
)
def test_store_cache(batch_size: int, element_dim: int) -> None:
    k = torch.randn((batch_size, element_dim), dtype=DTYPE, device=DEVICE)
    v = torch.randn((batch_size, element_dim), dtype=DTYPE, device=DEVICE)
    k_cache = torch.randn((CACHE_SIZE, element_dim), dtype=DTYPE, device=DEVICE)
    v_cache = torch.randn((CACHE_SIZE, element_dim), dtype=DTYPE, device=DEVICE)
    indices = torch.randperm(CACHE_SIZE - 1, device=DEVICE)[:batch_size] + 1

    store_cache(k, v, k_cache, v_cache, indices)

    assert torch.all(k_cache[indices] == k)
    assert torch.all(v_cache[indices] == v)


# Smaller subset for targeted tests below
REPR_BS = get_ci_test_range([1, 7, 128], [1, 128])
REPR_DIMS = get_ci_test_range([64, 128, 512, 1024, 96], [64, 1024, 96])
SMALL_CACHE = 4096


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "batch_size,element_dim",
    list(itertools.product(REPR_BS, REPR_DIMS)),
)
def test_store_cache_dtypes(
    batch_size: int, element_dim: int, dtype: torch.dtype
) -> None:
    k = torch.randn((batch_size, element_dim), dtype=dtype, device=DEVICE)
    v = torch.randn((batch_size, element_dim), dtype=dtype, device=DEVICE)
    k_cache = torch.randn((SMALL_CACHE, element_dim), dtype=dtype, device=DEVICE)
    v_cache = torch.randn((SMALL_CACHE, element_dim), dtype=dtype, device=DEVICE)
    indices = torch.randperm(SMALL_CACHE - 1, device=DEVICE)[:batch_size] + 1

    store_cache(k, v, k_cache, v_cache, indices)

    assert torch.all(k_cache[indices] == k)
    assert torch.all(v_cache[indices] == v)


@pytest.mark.parametrize(
    "batch_size,element_dim",
    list(itertools.product(REPR_BS, REPR_DIMS)),
)
def test_store_cache_int32_indices(batch_size: int, element_dim: int) -> None:
    k = torch.randn((batch_size, element_dim), dtype=DTYPE, device=DEVICE)
    v = torch.randn((batch_size, element_dim), dtype=DTYPE, device=DEVICE)
    k_cache = torch.randn((SMALL_CACHE, element_dim), dtype=DTYPE, device=DEVICE)
    v_cache = torch.randn((SMALL_CACHE, element_dim), dtype=DTYPE, device=DEVICE)
    # int32 indices exercise a different CUDA template instantiation than default int64
    indices = (torch.randperm(SMALL_CACHE - 1, device=DEVICE)[:batch_size] + 1).to(
        torch.int32
    )

    store_cache(k, v, k_cache, v_cache, indices)

    assert torch.all(k_cache[indices.long()] == k)
    assert torch.all(v_cache[indices.long()] == v)


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_store_cache_reserved_skip_index(index_dtype: torch.dtype) -> None:
    element_dim = 1024
    k = torch.randn((4, element_dim), dtype=DTYPE, device=DEVICE)
    v = torch.randn((4, element_dim), dtype=DTYPE, device=DEVICE)
    # Model kernels may leave CUDA-graph padding rows undefined. Reproduce the
    # dangerous case directly instead of requiring a full model checkpoint.
    k[[0, 2]] = torch.nan
    v[[0, 2]] = torch.nan
    k_cache = torch.randn((SMALL_CACHE, element_dim), dtype=DTYPE, device=DEVICE)
    v_cache = torch.randn((SMALL_CACHE, element_dim), dtype=DTYPE, device=DEVICE)
    reserved_k_before = k_cache[0].clone()
    reserved_v_before = v_cache[0].clone()
    indices = torch.tensor([0, 7, 0, 9], dtype=index_dtype, device=DEVICE)

    store_cache(
        k,
        v,
        k_cache,
        v_cache,
        indices,
    )

    torch.testing.assert_close(k_cache[0], reserved_k_before, rtol=0.0, atol=0.0)
    torch.testing.assert_close(v_cache[0], reserved_v_before, rtol=0.0, atol=0.0)
    torch.testing.assert_close(k_cache[indices[1].long()], k[1], rtol=0.0, atol=0.0)
    torch.testing.assert_close(v_cache[indices[1].long()], v[1], rtol=0.0, atol=0.0)
    torch.testing.assert_close(k_cache[indices[3].long()], k[3], rtol=0.0, atol=0.0)
    torch.testing.assert_close(v_cache[indices[3].long()], v[3], rtol=0.0, atol=0.0)


def test_store_cache_zero_index_can_be_written_when_skip_disabled() -> None:
    element_dim = 64
    k = torch.randn((1, element_dim), dtype=DTYPE, device=DEVICE)
    v = torch.randn((1, element_dim), dtype=DTYPE, device=DEVICE)
    k_cache = torch.randn((SMALL_CACHE, element_dim), dtype=DTYPE, device=DEVICE)
    v_cache = torch.randn((SMALL_CACHE, element_dim), dtype=DTYPE, device=DEVICE)
    indices = torch.zeros(1, dtype=torch.int64, device=DEVICE)

    store_cache(k, v, k_cache, v_cache, indices, reserved_skip_index=-1)

    torch.testing.assert_close(k_cache[0], k[0], rtol=0.0, atol=0.0)
    torch.testing.assert_close(v_cache[0], v[0], rtol=0.0, atol=0.0)


# Asymmetric K/V (head_dim != v_head_dim): different row widths AND cache strides.
# MiMoV2 is 192/128. Both orderings, since nothing may assume K is the wider one.
ASYM_DIM_PAIRS = get_ci_test_range(
    [(192, 128), (128, 192), (1024, 512), (512, 1024), (96, 64), (2048, 1024)],
    [(192, 128), (512, 1024)],
)


# The kernel is a byte copier specialized on (k_row_bytes, v_row_bytes) -- no dtype
# in its template args -- so equal-itemsize dtypes share one instantiation. bf16 and
# fp32 are the two distinct itemsizes; fp16 would just re-run the bf16 one.
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("k_dim,v_dim", ASYM_DIM_PAIRS)
def test_store_cache_asymmetric(k_dim: int, v_dim: int, dtype: torch.dtype) -> None:
    batch_size = 128
    k = torch.randn((batch_size, k_dim), dtype=dtype, device=DEVICE)
    v = torch.randn((batch_size, v_dim), dtype=dtype, device=DEVICE)
    k_cache = torch.randn((SMALL_CACHE, k_dim), dtype=dtype, device=DEVICE)
    v_cache = torch.randn((SMALL_CACHE, v_dim), dtype=dtype, device=DEVICE)
    k_before, v_before = k_cache.clone(), v_cache.clone()
    indices = torch.randperm(SMALL_CACHE - 1, device=DEVICE)[:batch_size] + 1

    store_cache(k, v, k_cache, v_cache, indices)

    assert torch.all(k_cache[indices] == k)
    assert torch.all(v_cache[indices] == v)
    # Applying K's stride to V (or vice versa) would corrupt neighbouring slots,
    # which the target-slot assertions above cannot see.
    untouched = torch.ones(SMALL_CACHE, dtype=torch.bool, device=DEVICE)
    untouched[indices] = False
    assert torch.all(k_cache[untouched] == k_before[untouched])
    assert torch.all(v_cache[untouched] == v_before[untouched])


def test_can_use_store_cache() -> None:
    assert can_use_store_cache(128)
    assert can_use_store_cache(256)
    assert can_use_store_cache(1024)
    assert can_use_store_cache(2048)
    # asymmetric widths, and the documented default (v falls back to k)
    assert can_use_store_cache(384, 256)
    assert can_use_store_cache(256, 384)
    assert can_use_store_cache(1024, 0) == can_use_store_cache(1024)


GUARD = 4
# Slots outside [0, SMALL_CACHE) that stay inside _guarded's sentinel rows.
OUT_OF_RANGE_SLOTS = [-1, -GUARD, SMALL_CACHE, SMALL_CACHE + GUARD - 1]


def _guarded(shape: tuple, dtype: torch.dtype) -> tuple:
    """``(backing, view)``: ``view`` has ``shape``, with GUARD sentinel rows around it.

    An unchecked slot in ``[-GUARD, shape[0] + GUARD)`` lands in a sentinel row, so a
    missing bound shows up as corruption rather than an illegal memory access.
    """
    full = (shape[0] + 2 * GUARD, *shape[1:])
    if dtype == torch.uint8:
        backing = torch.randint(0, 256, full, dtype=dtype, device=DEVICE)
    else:
        backing = torch.randn(full, dtype=dtype, device=DEVICE)
    return backing, backing[GUARD : GUARD + shape[0]]


# (head_num, head_dim) pairs put ROW_DIM = head_num * head_dim below, on and above the
# kernel's block width, including a non-multiple.
K_SLOT_SHAPES = get_ci_test_range(
    [(1, 64), (2, 64), (1, 128), (4, 128), (8, 128), (1, 96), (3, 100), (16, 128)],
    [(1, 64), (4, 128), (3, 100)],
)


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("head_num,head_dim", K_SLOT_SHAPES)
def test_store_k_slots(head_num: int, head_dim: int, index_dtype: torch.dtype) -> None:
    # Matches `k_buffer[loc] = src` on in-range slots, the first and last included,
    # and skips out-of-range ones, its only bound when async asserts are off.
    backing, k_buffer = _guarded((SMALL_CACHE, head_num, head_dim), DTYPE)
    in_range = torch.cat(
        [torch.tensor([0, SMALL_CACHE - 1]), torch.randperm(SMALL_CACHE - 2)[:126] + 1]
    ).to(DEVICE)
    loc = torch.cat([in_range, torch.tensor(OUT_OF_RANGE_SLOTS, device=DEVICE)])
    src = torch.randn((loc.numel(), head_num, head_dim), dtype=DTYPE, device=DEVICE)
    # A padded or stale row may hold anything; NaN makes an erroneous write visible.
    src[in_range.numel() :] = torch.nan
    expected = backing.clone()
    expected[in_range + GUARD] = src[: in_range.numel()]

    store_k_slots(k_buffer, src, loc.to(index_dtype))

    torch.testing.assert_close(backing, expected, rtol=0.0, atol=0.0)


KV_HEAD_NUM, KV_HEAD_DIM = 2, 64


def _kv_rows(layout: str) -> torch.Tensor:
    """Eight tokens of K in a layout a store can be handed."""
    n, h, d = 8, KV_HEAD_NUM, KV_HEAD_DIM
    if layout == "qkv_slice":  # a K column slice of the fused QKV output
        qkv = torch.zeros((n, 3 * h * d), dtype=DTYPE, device=DEVICE)
        return qkv[:, h * d : 2 * h * d]
    if layout == "token_strided":
        return torch.zeros((2 * n, h, d), dtype=DTYPE, device=DEVICE)[::2]
    if layout == "head_dim_sliced":
        return torch.zeros((n, h, 2 * d), dtype=DTYPE, device=DEVICE)[..., :d]
    return torch.zeros((n, h, d), dtype=DTYPE, device=DEVICE)


# Holding more rows than loc is rejected: reshape_and_cache_flash sizes its grid from
# shape[0] and would read loc past its end.
@pytest.mark.parametrize(
    "layout,num_tokens,dense",
    [
        ("contiguous", 8, True),
        ("qkv_slice", 8, True),
        ("token_strided", 8, True),
        ("contiguous", 4, False),
        ("qkv_slice", 4, False),
        ("token_strided", 4, False),
        ("head_dim_sliced", 8, False),
    ],
)
def test_dense_kv_rows(layout: str, num_tokens: int, dense: bool) -> None:
    t = _kv_rows(layout)
    assert t.numel() == 8 * KV_HEAD_NUM * KV_HEAD_DIM
    assert t.is_contiguous() == (layout == "contiguous")
    assert _has_dense_kv_rows(t, KV_HEAD_NUM, KV_HEAD_DIM, num_tokens) == dense


def _minimax_sparse_pool(dtype: torch.dtype = fp8_dtype) -> MiniMaxSparseKVPool:
    # One sparse layer whose index branch keeps only K, with one KV head of 128.
    pool = MiniMaxSparseKVPool(
        size=SMALL_CACHE - 128,
        page_size=128,
        dtype=dtype,
        head_num=1,
        head_dim=128,
        idx_head_dim=128,
        dense_layer_ids=[],
        sparse_layer_ids=[0],
        disable_value_sparse_layer_ids=[0],
        device=DEVICE,
        start_layer=0,
        end_layer=1,
    )
    # On CUDA, the store that also writes index K would otherwise run first.
    pool.use_minimax_fused_kv_index_store = False
    return pool


@pytest.mark.parametrize(
    "attr,value,scale,ok",
    [
        (None, None, None, True),
        (None, None, 1.0, True),
        (None, None, 0.5, False),
        # A tensor scale cannot be inspected without a sync, so it must divide.
        (None, None, "tensor", False),
        # Triton saturates an E5M2 overflow, where `.to()` keeps infinity.
        ("dtype", torch.float8_e5m2, None, False),
        ("v_head_dim", 64, None, False),
        ("kv_cache_layout", "hnd", None, False),
        ("use_hnd", True, None, False),
        ("quant_method", object(), None, False),  # a quantized KV cache
        ("store_dtype", DTYPE, None, False),
        # CUDA below sm89, where the Triton cast to float8_e4m3fn does not compile.
        ("_triton_casts_fp8_e4m3", False, None, False),
        # A paged buffer, which store_kv_fused_cast's page-size-1 view would mis-index.
        ("k_buffer", "paged", None, False),
    ],
)
def test_can_store_kv_fused_cast(attr, value, scale, ok: bool) -> None:
    main = _minimax_sparse_pool().main_pool
    main._triton_casts_fp8_e4m3 = True
    if attr == "k_buffer":
        main.k_buffer = [buffer.unsqueeze(1) for buffer in main.k_buffer]
    elif attr is not None:
        setattr(main, attr, value)
    if scale == "tensor":
        scale = torch.ones(1, device=DEVICE)
    k = torch.zeros((8, 1, 128), dtype=DTYPE, device=DEVICE)
    loc = torch.arange(8, device=DEVICE)
    assert (
        main.can_store_kv_fused_cast(0, loc, k, k, k_scale=scale, v_scale=scale) == ok
    )


def test_hisparse_main_pool_opts_out_of_the_fused_cast() -> None:
    # The fused store would skip HiSparse's logical-to-device slot translation.
    main = _minimax_sparse_pool().main_pool
    main._triton_casts_fp8_e4m3 = True
    k = torch.zeros((8, 1, 128), dtype=DTYPE, device=DEVICE)
    args = (0, torch.arange(8, device=DEVICE), k, k)
    assert main.can_store_kv_fused_cast(*args)
    assert not HiSparseMHAMainPool.can_store_kv_fused_cast(main, *args)
    with pytest.raises(NotImplementedError):
        HiSparseMHAMainPool.store_kv_fused_cast(main, *args)


FP8_KV_DTYPES = [
    torch.float8_e4m3fn,
    pytest.param(
        torch.float8_e4m3fnuz,
        marks=pytest.mark.skipif(
            not is_hip(), reason="float8_e4m3fnuz is the ROCm gfx942 KV-cache dtype"
        ),
    ),
]
# Mirrors `MHATokenToKVPool._triton_casts_fp8_e4m3`.
requires_triton_fp8_cast = pytest.mark.skipif(
    not is_hip() and get_device_sm() < 89,
    reason="Triton casts to float8_e4m3fn on CUDA only from sm89",
)


def _every_bf16_value() -> torch.Tensor:
    """All 65536 bf16 bit patterns, NaN and inf included, as 512 tokens of 1 x 128."""
    bits = torch.arange(-(2**15), 2**15, dtype=torch.int32, device=DEVICE)
    return bits.to(torch.int16).view(DTYPE).view(-1, 1, 128)


def _assert_fp8_bytes(
    got: torch.Tensor, src: torch.Tensor, dtype: torch.dtype, saturates: bool
) -> None:
    """Asserts ``got`` holds the bytes of ``src.to(dtype)``.

    Where ``.to()`` overflows to NaN, a saturating store may hold the fp8 maximum
    instead, and fnuz may keep NaN; a NaN source must stay NaN.
    """
    want = src.to(dtype).view(torch.uint8)
    if not saturates:
        torch.testing.assert_close(got, want, rtol=0.0, atol=0.0)
        return
    got_nan, want_nan = (t.view(dtype).float().isnan() for t in (got, want))
    torch.testing.assert_close(got[~want_nan], want[~want_nan], rtol=0.0, atol=0.0)
    fp8_max = torch.finfo(dtype).max
    saturated = torch.where(src < 0, -fp8_max, fp8_max).to(dtype).view(torch.uint8)
    overflow_ok = (got == saturated) | (got_nan & (dtype == torch.float8_e4m3fnuz))
    overflow = want_nan & ~src.isnan()
    assert torch.all(overflow_ok[overflow]), "unexpected byte where .to() overflows"
    assert torch.all(got_nan[src.isnan()]), "NaN must stay NaN"


@pytest.mark.parametrize("dtype", FP8_KV_DTYPES)
@pytest.mark.parametrize(
    "branch,layout",
    [
        pytest.param("fused_cast", "qkv_split", marks=requires_triton_fp8_cast),
        pytest.param("fused_cast", "unit_head_stride", marks=requires_triton_fp8_cast),
        ("set_kv_buffer", "qkv_split"),
    ],
)
def test_minimax_sparse_pool_stores_kv_and_index_k(
    branch: str, layout: str, dtype: torch.dtype
) -> None:
    pool = _minimax_sparse_pool(dtype)
    values = _every_bf16_value()
    num_tokens = values.shape[0]
    if layout == "qkv_split":
        # Slices of one projection output keep its row stride, as the model passes them.
        qkv = torch.empty((num_tokens, 4, 128), dtype=DTYPE, device=DEVICE)
        cache_k, cache_v, idx_k = qkv[:, 1:2], qkv[:, 2:3], qkv[:, 3:4]
    else:
        # Dense, though the size-1 head dim has stride 1, which is_contiguous() ignores.
        shape = (num_tokens, 128, 1)
        cache_k, cache_v, idx_k = (
            torch.empty(shape, dtype=DTYPE, device=DEVICE).transpose(1, 2)
            for _ in range(3)
        )
    cache_k.copy_(values)
    cache_v.copy_(values.flip(0))
    idx_k.copy_(values)
    # Only the set_kv_buffer branch divides by a host scale other than 1.0.
    scale = 2.0 if branch == "set_kv_buffer" else None
    scales = {"k_scale": scale, "v_scale": scale}
    fused = branch == "fused_cast"
    main = pool.main_pool
    # Slot 0 is the reserved padding slot, which both branches skip.
    loc = torch.randperm(pool.size, device=DEVICE)[:num_tokens] + 1
    assert main.can_store_kv_fused_cast(0, loc, cache_k, cache_v, **scales) == fused
    divisor = scale or 1.0
    caches = (
        (main.k_buffer[0], cache_k / divisor, fused),
        (main.v_buffer[0], cache_v / divisor, fused),
        (pool.index_k_pool.k_buffer[0], idx_k.clone(), False),
    )
    before = [buffer.clone() for buffer, _, _ in caches]

    pool.set_fused_kv_index_buffer(
        SimpleNamespace(layer_id=0), loc, cache_k, cache_v, idx_k, None, **scales
    )

    for (buffer, src, saturates), old in zip(caches, before):
        _assert_fp8_bytes(buffer[loc], src, dtype, saturates)
        old[loc] = buffer[loc]
        torch.testing.assert_close(buffer, old, rtol=0.0, atol=0.0)


@pytest.mark.parametrize("scale_kind", ["host_one", "host", "tensor"])
def test_set_kv_buffer_divides_unless_scale_is_host_one(scale_kind: str) -> None:
    # A host 1.0 is never divided, so the caller's K/V stay untouched and are stored
    # as `.to()` casts them, NaN included; host and tensor scales divide in place.
    main = _minimax_sparse_pool().main_pool
    cache_k = _every_bf16_value()
    cache_v = cache_k.flip(0)
    scales = {"host_one": 1.0, "host": 2.0, "tensor": torch.tensor(2.0, device=DEVICE)}
    scale = scales[scale_kind]
    divides = scale_kind != "host_one"
    expected = [
        (src / 2.0 if divides else src).to(main.dtype).view(torch.uint8)
        for src in (cache_k, cache_v)
    ]
    versions = (cache_k._version, cache_v._version)
    loc = torch.randperm(main.size, device=DEVICE)[: cache_k.shape[0]] + 1

    main.set_kv_buffer(
        SimpleNamespace(layer_id=0), loc, cache_k, cache_v, k_scale=scale, v_scale=scale
    )

    torch.testing.assert_close(main.k_buffer[0][loc], expected[0], rtol=0.0, atol=0.0)
    torch.testing.assert_close(main.v_buffer[0][loc], expected[1], rtol=0.0, atol=0.0)
    assert ((cache_k._version, cache_v._version) != versions) == divides


@requires_triton_fp8_cast
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_store_kv_fused_cast_skips_slot_zero_and_out_of_range_slots(
    index_dtype: torch.dtype, async_assert_off
) -> None:
    main = _minimax_sparse_pool().main_pool
    shape = tuple(main.k_buffer[0].shape)
    assert shape[0] == main.size + main.page_size == SMALL_CACHE
    k_backing, main.k_buffer[0] = _guarded(shape, torch.uint8)
    v_backing, main.v_buffer[0] = _guarded(shape, torch.uint8)
    in_range = [1, SMALL_CACHE - 1]
    loc = torch.tensor(
        [*in_range, 0, *OUT_OF_RANGE_SLOTS], dtype=index_dtype, device=DEVICE
    )
    sources, expected = [], []
    for backing in (k_backing, v_backing):
        src = torch.randn((loc.numel(), *shape[1:]), dtype=DTYPE, device=DEVICE)
        # Padded rows target slot 0 and may hold anything; NaN makes a stray write visible.
        src[len(in_range) :] = torch.nan
        want = backing.clone()
        written = src[: len(in_range)].to(main.dtype).view(torch.uint8)
        want[[GUARD + slot for slot in in_range]] = written
        sources.append(src)
        expected.append(want)

    main.store_kv_fused_cast(0, loc, *sources)

    torch.testing.assert_close(k_backing, expected[0], rtol=0.0, atol=0.0)
    torch.testing.assert_close(v_backing, expected[1], rtol=0.0, atol=0.0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
