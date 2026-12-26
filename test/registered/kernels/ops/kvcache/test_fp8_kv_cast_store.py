"""An fp8 MHA pool fed bf16/fp16 K/V stores what the eager div + cast + scatter does.

Every case goes through ``MHATokenToKVPool.set_kv_buffer``, so the pool's gate and
launch arguments are covered with the kernel.
"""

import subprocess
import sys
from unittest import mock

import pytest
import torch

from sglang.srt.mem_cache import memory_pool
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.utils.device import is_hip
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")
# backend-specific: ROCm E4M3FNUZ conversion and overflow saturation differ from CUDA.
register_amd_ci(est_time=45, stage="base-a-jit-kernel-unit", runner_config="amd")

DEVICE = "cuda"
E4M3, E4M3_FNUZ, E5M2 = torch.float8_e4m3fn, torch.float8_e4m3fnuz, torch.float8_e5m2
SRC_DTYPES = [torch.bfloat16, torch.float16]
LAYERS, LAYER = 2, 1


def _scale(kind, value, src_dtype):
    """The kinds of k/v scale ``x.div_(scale)`` treats differently."""
    if kind == "none":
        return None
    if kind == "float":
        return value
    if kind == "cpu0d":
        return torch.tensor(value)
    if kind == "cuda0d":  # what a checkpoint's KV scale is
        return torch.tensor(value, device=DEVICE)
    if kind == "cuda1d":
        return torch.tensor([value], device=DEVICE)
    assert kind == "cuda0d_src"
    return torch.tensor(value, device=DEVICE, dtype=src_dtype)


def _eager_rows(x, scale, loc, cache_dtype, slots, kv_cache_layout="nhd", page_size=1):
    rows = torch.full((slots, *x.shape[1:]), 0x55, dtype=torch.uint8, device=DEVICE)
    x = x.clone()
    if scale is not None:
        x.div_(scale)
    if is_hip() and cache_dtype in (E4M3, E4M3_FNUZ):
        limit = torch.finfo(cache_dtype).max
        x = x.clamp(-limit, limit)
    keep = loc != 0
    rows[loc[keep].long()] = x[keep].to(cache_dtype).view(torch.uint8)
    if kv_cache_layout == "hnd":
        return rows.view(-1, page_size, *x.shape[1:]).transpose(1, 2)
    return rows


def _assert_same(got, ref, what):
    assert got.shape == ref.shape, (what, got.shape, ref.shape)
    diff = (got != ref).nonzero()
    assert diff.numel() == 0, (
        f"{what}: {diff.shape[0]} bytes differ, first at {diff[0].tolist()}: "
        f"pool {got[tuple(diff[0])].item():#x} eager {ref[tuple(diff[0])].item():#x}"
    )


def _check_store(
    k,
    v,
    k_scale,
    v_scale,
    loc,
    *,
    fused,
    cache_dtype=E4M3,
    size=256,
    kv_cache_layout="nhd",
    page_size=1,
):
    """Store through a pool, check every byte of the layer (and that the other
    layer is untouched) against the eager reference, and which path ran."""
    pool = MHATokenToKVPool(
        size=size,
        page_size=page_size,
        kv_cache_layout=kv_cache_layout,
        head_num=k.shape[1],
        head_dim=k.shape[2],
        v_head_dim=v.shape[2],
        dtype=cache_dtype,
        layer_num=LAYERS,
        device=DEVICE,
        enable_memory_saver=False,
    )
    for buf in (*pool.k_buffer, *pool.v_buffer):
        buf.fill_(0x55)
    slots = size + page_size
    k_ref = _eager_rows(k, k_scale, loc, cache_dtype, slots, kv_cache_layout, page_size)
    v_ref = _eager_rows(v, v_scale, loc, cache_dtype, slots, kv_cache_layout, page_size)
    with mock.patch.object(
        memory_pool, "store_cache_fp8", wraps=memory_pool.store_cache_fp8
    ) as store:
        pool.set_kv_buffer(None, loc, k, v, k_scale, v_scale, layer_id_override=LAYER)
    assert store.called == fused
    _assert_same(pool.k_buffer[LAYER], k_ref, "k")
    _assert_same(pool.v_buffer[LAYER], v_ref, "v")
    assert torch.all(pool.k_buffer[0] == 0x55) and torch.all(pool.v_buffer[0] == 0x55)
    return pool


def _randn(n, heads, head_dim, dtype):
    # strided source rows, as when K/V are views into a fused qkv projection
    x = torch.randn(n, heads, head_dim, device=DEVICE, dtype=dtype) * 3
    return torch.cat([x, x], dim=-1)[..., :head_dim]


@pytest.mark.parametrize("src_dtype", SRC_DTYPES)
@pytest.mark.parametrize("heads,head_dim", [(4, 256), (1, 512), (8, 128), (6, 128)])
@pytest.mark.parametrize(
    "scale_kind", ["none", "float", "cpu0d", "cuda0d", "cuda0d_src"]
)
@pytest.mark.parametrize("loc_dtype", [torch.int32, torch.int64])
def test_cast_store_matches_eager(src_dtype, heads, head_dim, scale_kind, loc_dtype):
    torch.manual_seed(0)
    n, size = 777, 64 * 20
    k, v = (_randn(n, heads, head_dim, src_dtype) for _ in range(2))
    # up to the last valid slot, `size` (page_size padding slots come first)
    loc = (torch.randperm(size, device=DEVICE)[:n] + 1).to(loc_dtype)
    loc[0] = 0  # reserved padding slot: must stay untouched
    loc[1] = size
    loc[2:][loc[2:] == size] = 0
    _check_store(
        k,
        v,
        _scale(scale_kind, 0.37, src_dtype),
        _scale(scale_kind, 0.21, src_dtype),
        loc,
        fused=True,
        size=size,
    )


@pytest.mark.parametrize("src_dtype", SRC_DTYPES)
@pytest.mark.parametrize("k_kind,v_kind", [("cuda0d", "none"), ("float", "cuda0d")])
def test_cast_store_mixed_scale_kinds(src_dtype, k_kind, v_kind):
    torch.manual_seed(1)
    k, v = (_randn(65, 2, 128, src_dtype) for _ in range(2))
    loc = torch.arange(1, 66, device=DEVICE)
    k_scale, v_scale = _scale(k_kind, 0.37, src_dtype), _scale(v_kind, 0.21, src_dtype)
    _check_store(k, v, k_scale, v_scale, loc, fused=True)


def test_cast_store_asymmetric_head_dims():
    torch.manual_seed(2)
    k, v = _randn(65, 2, 128, torch.bfloat16), _randn(65, 2, 64, torch.bfloat16)
    loc = torch.arange(1, 66, device=DEVICE)
    scale = _scale("cuda0d", 0.37, torch.bfloat16)
    _check_store(k, v, scale, scale, loc, fused=True)


@pytest.mark.parametrize(
    "page_size,src_dtype,scale_kind,loc_dtype",
    [
        (16, torch.bfloat16, "cuda0d", torch.int32),
        (1, torch.float16, "none", torch.int64),
    ],
)
def test_hnd_cast_store_matches_eager(page_size, src_dtype, scale_kind, loc_dtype):
    torch.manual_seed(6)
    size = 64
    slots = [0, 3, 15, 16, 31, 32, size + page_size - 1]
    loc = torch.tensor(slots, device=DEVICE, dtype=loc_dtype)
    k, v = (_randn(loc.numel(), 6, d, src_dtype) for d in (128, 64))
    _check_store(
        k,
        v,
        _scale(scale_kind, 0.37, src_dtype),
        _scale(scale_kind, 0.21, src_dtype),
        loc,
        fused=True,
        size=size,
        kv_cache_layout="hnd",
        page_size=page_size,
    )


def test_cast_store_source_rows_past_int32():
    """BUG REGRESSION. K/V are views into the qkv output, so a long prompt puts
    token * row stride past 2**31 elements, where an int32 offset overflows."""
    stride = 2**30
    qkv = torch.empty(2 * stride + 256, device=DEVICE, dtype=torch.bfloat16)
    k = qkv.as_strided((3, 1, 128), (stride, 128, 1))
    v = qkv.as_strided((3, 1, 128), (stride, 128, 1), 128)
    torch.manual_seed(5)
    k.copy_(torch.randn_like(k))
    v.copy_(torch.randn_like(v))
    _check_store(k, v, None, None, torch.tensor([3, 1, 2], device=DEVICE), fused=True)


def test_cast_store_rounds_a_0d_tensor_scale_like_eager():
    """BUG REGRESSION. ``x.div_(scale)`` with a 0-dim CUDA scale rounds the scale
    to x's dtype first. Dividing by the fp32 scale stored 3.5 for this key where
    eager stores 3.75."""
    k = torch.full((1, 1, 128), 1.34375, device=DEVICE, dtype=torch.bfloat16)
    scale = torch.tensor(0.37, device=DEVICE)
    loc = torch.tensor([1], device=DEVICE)
    pool = _check_store(k, k.clone(), scale, scale, loc, fused=True)
    stored = pool.k_buffer[LAYER][1].view(E4M3).float()
    assert torch.all(stored == 3.75), stored.flatten()[:4]


@pytest.mark.parametrize("cache_dtype", [E4M3, E5M2])
@pytest.mark.parametrize("src_dtype", SRC_DTYPES)
def test_out_of_range_and_special_values(cache_dtype, src_dtype):
    """Overflow, infinities, NaN and subnormals convert as the eager cast does.
    An e5m2 cache must not take the fused store: eager overflows to inf there,
    the kernel saturates."""
    limit = torch.finfo(cache_dtype).max
    edge = [0.0, -0.0, 1e-3, 2e-3, 0.0137, 0.0195, limit, limit * 1.03, limit * 1.07]
    edge += [limit * 1.1, limit * 2, 6e4, float("inf"), float("nan")]
    values = torch.tensor(edge + [-x for x in edge], device=DEVICE, dtype=src_dtype)
    n = values.numel()
    k = values[:, None, None].expand(n, 1, 128).contiguous()
    loc = torch.arange(1, n + 1, device=DEVICE)
    _check_store(
        k,
        k.clone(),
        None,
        None,
        loc,
        fused=cache_dtype == E4M3,
        cache_dtype=cache_dtype,
    )


@pytest.mark.skipif(not is_hip(), reason="ROCm E4M3FNUZ conversion")
@pytest.mark.parametrize(
    "src_dtype,kv_cache_layout,scale_kind",
    [
        (torch.bfloat16, "hnd", "cuda0d"),
        (torch.float16, "nhd", "cuda0d"),
        (torch.bfloat16, "hnd", "cuda1d"),
    ],
)
def test_fnuz_cast_store_matches_eager(src_dtype, kv_cache_layout, scale_kind):
    values = torch.tensor(
        [
            -0.0,
            0.75,
            120.0,
            124.0,
            256.0,
            -256.0,
            float("inf"),
            -float("inf"),
            float("nan"),
        ],
        device=DEVICE,
        dtype=src_dtype,
    )
    k = values[:, None, None].expand(-1, 2, 64).contiguous()
    scale = _scale(scale_kind, 0.5, src_dtype)
    loc = torch.arange(15, 15 + values.numel(), device=DEVICE)
    _check_store(
        k,
        k.flip(0),
        scale,
        scale,
        loc,
        fused=scale_kind == "cuda0d",
        cache_dtype=E4M3_FNUZ,
        kv_cache_layout=kv_cache_layout,
        page_size=16,
    )


def test_an_out_of_range_slot_fails_fast():
    """The pool holds slots 0..size; a write past them must trap, not land in
    another allocation. In a child process: the trap poisons the CUDA context."""
    code = """
import torch
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
pool = MHATokenToKVPool(size=64, page_size=1, head_num=1, head_dim=64,
    dtype=torch.float8_e4m3fn, layer_num=1, device="cuda", enable_memory_saver=False)
k = torch.ones(1, 1, 64, device="cuda", dtype=torch.bfloat16)
pool.set_kv_buffer(None, torch.tensor([64], device="cuda"), k, k.clone(), layer_id_override=0)
torch.cuda.synchronize()
print("valid")
pool.set_kv_buffer(None, torch.tensor([65], device="cuda"), k, k.clone(), layer_id_override=0)
torch.cuda.synchronize()
print("stored")
"""
    child = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert (
        child.returncode != 0
        and "valid" in child.stdout
        and "stored" not in child.stdout
    ), child.stderr[-2000:]
    assert "ASSERT" in child.stderr or "hipErrorLaunchFailure" in child.stderr, (
        child.stderr[-2000:]
    )


def test_a_1d_scale_keeps_the_eager_path():
    # a 1-D scale promotes the eager division to fp32, which the kernel does not do
    torch.manual_seed(3)
    k, v = (_randn(65, 2, 128, torch.bfloat16) for _ in range(2))
    scale = _scale("cuda1d", 0.37, torch.bfloat16)
    loc = torch.arange(1, 66, device=DEVICE)
    _check_store(k, v, scale, scale, loc, fused=False)


def test_pre_sm89_keeps_the_eager_path():
    torch.manual_seed(4)
    k, v = (_randn(65, 2, 128, torch.bfloat16) for _ in range(2))
    loc = torch.arange(1, 66, device=DEVICE)
    with mock.patch.object(
        memory_pool, "_fp8_fused_prefix_valid_supported", return_value=False
    ):
        _check_store(k, v, None, None, loc, fused=False)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
