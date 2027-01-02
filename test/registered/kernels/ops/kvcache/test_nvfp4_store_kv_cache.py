"""SM120 byte-exact parity tests for fused NVFP4 KV quantization and indexed store."""

import functools
import sys

import pytest
import torch

from sglang.kernels.jit.utils import parallel_compile
from sglang.kernels.ops.kvcache.nvfp4_store_kv_cache import (
    _jit_module,
    nvfp4_store_kv_cache,
)
from sglang.srt.layers.quantization.fp4_kv_cache_quant_method import (
    NVFP4KVCacheMethod,
)
from sglang.srt.layers.quantization.kvfp4_tensor import NVFP4KVQuantizeUtil
from sglang.srt.layers.quantization.nvfp4_kv_cache import store_nvfp4_kv_cache
from sglang.srt.utils.device import is_sm120
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not is_sm120(), reason="fused nvfp4_store_kv_cache requires SM120"
)

HEAD_DIMS = (64, 128, 256)
CANARY = 0xA5


@pytest.fixture(scope="module", autouse=True)
def _build_all():
    parallel_compile(functools.partial(_jit_module, d) for d in HEAD_DIMS)


def _eager_reference(
    k_dst, v_dst, ks_dst, vs_dst, loc, k, v, k_scale, v_scale, page_size=16
):
    ck, ck_sf, _ = NVFP4KVQuantizeUtil.quantize(k.contiguous(), k_scale)
    cv, cv_sf, _ = NVFP4KVQuantizeUtil.quantize(v.contiguous(), v_scale)
    store_nvfp4_kv_cache(
        ck.view(torch.uint8),
        cv.view(torch.uint8),
        ck_sf.view(torch.uint8),
        cv_sf.view(torch.uint8),
        loc,
        k_dst,
        v_dst,
        ks_dst,
        vs_dst,
        None,
        None,
        page_size,
    )


def _make_poisoned_method_buffers(method, num_slots, heads, head_dim):
    bufs = method.create_buffers(num_slots, heads, head_dim, layer_num=1, device="cuda")
    for key in ("k_buffer", "v_buffer", "k_scale_buffer", "v_scale_buffer"):
        bufs[key][0].fill_(CANARY)
    return bufs


@pytest.mark.parametrize("head_dim", HEAD_DIMS)
@pytest.mark.parametrize("num_tokens,heads", [(0, 4), (1, 1), (7, 2), (33, 8)])
@pytest.mark.parametrize("loc_dtype,loc_stride", [(torch.int32, 1), (torch.int64, 3)])
@torch.inference_mode()
def test_nvfp4_store_kv_cache_matches_eager_bit_exact(
    head_dim, num_tokens, heads, loc_dtype, loc_stride
):
    torch.manual_seed(17 + head_dim + num_tokens)
    device = "cuda"
    method = NVFP4KVCacheMethod(
        num_layers=1, device=device, page_size=16, native_scale_layout=False
    )
    method.configure_attention_backends("flashinfer", "trtllm_mha")
    num_slots = max(num_tokens + 29, 64)
    buf_ref = _make_poisoned_method_buffers(method, num_slots, heads, head_dim)
    buf_got = _make_poisoned_method_buffers(method, num_slots, heads, head_dim)

    # Distinct K/V outer strides from a wider QKV projection slice.
    qkv = torch.randn(
        num_tokens, 3 * heads, head_dim, dtype=torch.bfloat16, device=device
    )
    k = qkv[:, heads : 2 * heads, :]
    v = qkv[:, 2 * heads : 3 * heads, :]
    if num_tokens >= 3:
        k[0].zero_()
        v[0].fill_(-0.0)
        k[1].fill_(1e-7)  # E4M3 scale underflow
        v[1].fill_(1e4)  # E4M3 saturation
        midpoints = torch.tensor(
            [
                0.0,
                -0.0,
                0.25,
                0.5,
                0.75,
                1.0,
                1.25,
                1.5,
                1.75,
                2.0,
                2.5,
                3.0,
                3.5,
                4.0,
                5.0,
                6.0,
            ],
            dtype=torch.bfloat16,
            device=device,
        )
        k[2] = midpoints.repeat(heads, head_dim // 16)
        v[2] = -midpoints.repeat(heads, head_dim // 16)

    if num_tokens == 0:
        loc = torch.empty((0,), dtype=loc_dtype, device=device)
    else:
        perm = torch.randperm(num_slots, device=device, dtype=loc_dtype)[:num_tokens]
        if loc_stride > 1:
            storage = torch.full(
                (num_tokens, loc_stride), 999999, dtype=loc_dtype, device=device
            )
            storage[:, 0] = perm
            loc = storage[:, 0]
        else:
            loc = perm

    k_scale = torch.tensor([0.025], dtype=torch.float32, device=device)
    v_scale = torch.tensor(0.03125, dtype=torch.float32, device=device)

    if num_tokens > 0:
        _eager_reference(
            buf_ref["k_buffer"][0],
            buf_ref["v_buffer"][0],
            buf_ref["k_scale_buffer"][0],
            buf_ref["v_scale_buffer"][0],
            loc,
            k,
            v,
            k_scale,
            v_scale,
        )
    method.quantize_and_store(
        buf_got["k_buffer"][0],
        buf_got["v_buffer"][0],
        buf_got["k_scale_buffer"][0],
        buf_got["v_scale_buffer"][0],
        loc,
        k,
        v,
        k_scale=k_scale,
        v_scale=v_scale,
    )
    for key in ("k_buffer", "v_buffer", "k_scale_buffer", "v_scale_buffer"):
        assert torch.equal(
            buf_ref[key][0].view(torch.uint8), buf_got[key][0].view(torch.uint8)
        )


@torch.inference_mode()
def test_nvfp4_store_kv_cache_distinct_load_widths_and_misaligned_scales():
    """Exercise 32B/16B/2B input load paths and unaligned 1-byte scale stores."""
    torch.manual_seed(23)
    device = "cuda"
    tokens, heads, head_dim, slots = 19, 3, 128, 48

    # K is 16B-aligned (not 32B-aligned across odd rows); V is 2B-misaligned.
    k_raw = torch.randn(
        tokens, heads * head_dim + 8, dtype=torch.bfloat16, device=device
    )
    v_raw = torch.randn(
        tokens, heads * head_dim + 3, dtype=torch.bfloat16, device=device
    )
    k = k_raw[:, : heads * head_dim].view(tokens, heads, head_dim)
    v = v_raw[:, 1 : 1 + heads * head_dim].view(tokens, heads, head_dim)

    k_dst = torch.full(
        (slots, heads, head_dim // 2), CANARY, dtype=torch.uint8, device=device
    )
    v_dst = torch.full_like(k_dst, CANARY)
    # Odd starting byte offset + padded scale row stride forces scalar scale writes.
    scale_dim = head_dim // 16
    ks_backing = torch.full(
        (slots, heads * scale_dim + 5), CANARY, dtype=torch.uint8, device=device
    )
    vs_backing = torch.full_like(ks_backing, CANARY)
    ks_dst = ks_backing[:, 1 : 1 + heads * scale_dim].view(slots, heads, scale_dim)
    vs_dst = vs_backing[:, 1 : 1 + heads * scale_dim].view(slots, heads, scale_dim)

    loc = torch.randperm(slots, device=device, dtype=torch.int32)[:tokens]
    ks = torch.tensor([0.025], dtype=torch.float32, device=device)
    vs = torch.tensor([0.03125], dtype=torch.float32, device=device)

    ref_k = torch.full_like(k_dst, CANARY)
    ref_v = torch.full_like(v_dst, CANARY)
    ref_ks = torch.full(
        (slots, heads, scale_dim), CANARY, dtype=torch.uint8, device=device
    )
    ref_vs = torch.full_like(ref_ks, CANARY)
    _eager_reference(ref_k, ref_v, ref_ks, ref_vs, loc, k, v, ks, vs)

    nvfp4_store_kv_cache(k, v, loc, k_dst, v_dst, ks_dst, vs_dst, ks, vs)
    assert torch.equal(k_dst, ref_k)
    assert torch.equal(v_dst, ref_v)
    assert torch.equal(ks_dst, ref_ks)
    assert torch.equal(vs_dst, ref_vs)
    # Padding bytes outside the misaligned scale slice must remain untouched.
    assert (ks_backing[:, 0] == CANARY).all()
    assert (ks_backing[:, 1 + heads * scale_dim :] == CANARY).all()


@torch.inference_mode()
def test_nvfp4_store_kv_cache_skips_reserved_padding_and_oob_slots():
    """Repeated CUDA-graph padding slots (0) and OOB/negative indices must not write."""
    torch.manual_seed(31)
    device = "cuda"
    heads, head_dim, slots = 4, 128, 32
    k = torch.randn(7, heads, head_dim, dtype=torch.bfloat16, device=device)
    v = torch.randn_like(k)
    # Live slots [5, 19], repeated padding slot 0, plus negative and OOB indices.
    loc = torch.tensor([5, 0, 19, 0, -1, slots, 0], dtype=torch.int64, device=device)
    ks = torch.tensor([0.025], dtype=torch.float32, device=device)
    vs = torch.tensor([0.03125], dtype=torch.float32, device=device)

    k_dst = torch.full(
        (slots, heads, head_dim // 2), CANARY, dtype=torch.uint8, device=device
    )
    v_dst = torch.full_like(k_dst, CANARY)
    ks_dst = torch.full(
        (slots, heads, head_dim // 16), CANARY, dtype=torch.uint8, device=device
    )
    vs_dst = torch.full_like(ks_dst, CANARY)

    ref_k = torch.full_like(k_dst, CANARY)
    ref_v = torch.full_like(v_dst, CANARY)
    ref_ks = torch.full_like(ks_dst, CANARY)
    ref_vs = torch.full_like(vs_dst, CANARY)
    live_idx = torch.tensor([0, 2], device=device)
    _eager_reference(
        ref_k, ref_v, ref_ks, ref_vs, loc[live_idx], k[live_idx], v[live_idx], ks, vs
    )

    nvfp4_store_kv_cache(
        k, v, loc, k_dst, v_dst, ks_dst, vs_dst, ks, vs, reserved_skip_index=0
    )
    assert torch.equal(k_dst, ref_k)
    assert torch.equal(v_dst, ref_v)
    assert torch.equal(ks_dst, ref_ks)
    assert torch.equal(vs_dst, ref_vs)
    assert (k_dst[0] == CANARY).all()
    assert (ks_dst[0] == CANARY).all()


@torch.inference_mode()
def test_nvfp4_store_kv_cache_cuda_graph_mutated_replay():
    torch.manual_seed(41)
    device = "cuda"
    tokens, heads, head_dim, slots = 32, 8, 128, 128
    method = NVFP4KVCacheMethod(
        num_layers=1, device=device, page_size=16, native_scale_layout=False
    )
    method.configure_attention_backends("flashinfer", "trtllm_mha")
    buf_got = _make_poisoned_method_buffers(method, slots, heads, head_dim)
    buf_ref = _make_poisoned_method_buffers(method, slots, heads, head_dim)

    qkv = torch.randn(tokens, 3 * heads, head_dim, dtype=torch.bfloat16, device=device)
    k = qkv[:, heads : 2 * heads, :]
    v = qkv[:, 2 * heads : 3 * heads, :]
    loc = torch.arange(1, tokens + 1, dtype=torch.int32, device=device)
    ks = torch.tensor([0.025], dtype=torch.float32, device=device)
    vs = torch.tensor([0.03125], dtype=torch.float32, device=device)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        method.quantize_and_store(
            buf_got["k_buffer"][0],
            buf_got["v_buffer"][0],
            buf_got["k_scale_buffer"][0],
            buf_got["v_scale_buffer"][0],
            loc,
            k,
            v,
            k_scale=ks,
            v_scale=vs,
            reserved_skip_index=0,
        )

    # Mutate inputs, locations (including duplicate padding slot 0), and scales in place.
    qkv.normal_()
    new_loc = torch.randperm(slots - 1, dtype=torch.int32, device=device)[:tokens] + 1
    new_loc[-4:] = 0
    loc.copy_(new_loc)
    ks.fill_(0.04)
    vs.fill_(0.02)
    for key in ("k_buffer", "v_buffer", "k_scale_buffer", "v_scale_buffer"):
        buf_got[key][0].fill_(CANARY)

    graph.replay()
    live = loc != 0
    _eager_reference(
        buf_ref["k_buffer"][0],
        buf_ref["v_buffer"][0],
        buf_ref["k_scale_buffer"][0],
        buf_ref["v_scale_buffer"][0],
        loc[live],
        k[live],
        v[live],
        ks,
        vs,
    )
    for key in ("k_buffer", "v_buffer", "k_scale_buffer", "v_scale_buffer"):
        assert torch.equal(
            buf_ref[key][0].view(torch.uint8), buf_got[key][0].view(torch.uint8)
        )


@torch.inference_mode()
def test_nvfp4_quantize_and_store_rejects_noncontiguous_destinations():
    """Incompatible destination layouts must fail fast instead of falling back."""
    device = "cuda"
    tokens, heads, head_dim, slots = 4, 2, 128, 16
    method = NVFP4KVCacheMethod(
        num_layers=1, device=device, page_size=16, native_scale_layout=False
    )
    method.configure_attention_backends("flashinfer", "trtllm_mha")
    bufs = _make_poisoned_method_buffers(method, slots, heads, head_dim)

    k = torch.randn(tokens, heads, head_dim, dtype=torch.bfloat16, device=device)
    v = torch.randn_like(k)
    loc = torch.arange(1, tokens + 1, dtype=torch.int32, device=device)
    ks = torch.tensor([0.025], dtype=torch.float32, device=device)
    vs = torch.tensor([0.03125], dtype=torch.float32, device=device)

    noncontig_k_dst = torch.full(
        (slots, heads, head_dim // 2 + 4), CANARY, dtype=torch.uint8, device=device
    )[..., : head_dim // 2]
    noncontig_ks_dst = torch.full(
        (slots, heads, head_dim // 16 + 2), CANARY, dtype=torch.uint8, device=device
    )[..., : head_dim // 16]

    with pytest.raises(ValueError, match="contiguous"):
        method.quantize_and_store(
            noncontig_k_dst,
            bufs["v_buffer"][0],
            bufs["k_scale_buffer"][0],
            bufs["v_scale_buffer"][0],
            loc,
            k,
            v,
            k_scale=ks,
            v_scale=vs,
        )

    with pytest.raises(ValueError, match="contiguous"):
        method.quantize_and_store(
            bufs["k_buffer"][0],
            bufs["v_buffer"][0],
            noncontig_ks_dst,
            bufs["v_scale_buffer"][0],
            loc,
            k,
            v,
            k_scale=ks,
            v_scale=vs,
        )

    # Direct Triton scatter helper must also reject non-contiguous destinations.
    ck, ck_sf, _ = NVFP4KVQuantizeUtil.quantize(k, ks)
    cv, cv_sf, _ = NVFP4KVQuantizeUtil.quantize(v, vs)
    with pytest.raises(ValueError, match="contiguous"):
        store_nvfp4_kv_cache(
            ck.view(torch.uint8),
            cv.view(torch.uint8),
            ck_sf.view(torch.uint8),
            cv_sf.view(torch.uint8),
            loc,
            noncontig_k_dst,
            bufs["v_buffer"][0],
            bufs["k_scale_buffer"][0],
            bufs["v_scale_buffer"][0],
            None,
            None,
            16,
        )


@pytest.mark.parametrize(
    "dtype,head_dim,use_float_scale",
    [
        (torch.float16, 128, False),
        (torch.bfloat16, 128, True),
        (torch.bfloat16, 96, False),
    ],
)
@torch.inference_mode()
def test_nvfp4_quantize_and_store_fallback_honors_reserved_skip_and_oob(
    dtype, head_dim, use_float_scale
):
    """Fallback paths must suppress reserved padding slot 0 and OOB/negative slots."""
    torch.manual_seed(53 + head_dim)
    device = "cuda"
    heads, slots = 4, 32
    method = NVFP4KVCacheMethod(
        num_layers=1, device=device, page_size=16, native_scale_layout=False
    )
    method.configure_attention_backends("flashinfer", "trtllm_mha")
    buf_got = _make_poisoned_method_buffers(method, slots, heads, head_dim)
    buf_ref = _make_poisoned_method_buffers(method, slots, heads, head_dim)

    k = torch.randn(7, heads, head_dim, dtype=dtype, device=device)
    v = torch.randn_like(k)
    loc = torch.tensor([5, 0, 19, 0, -1, slots, 0], dtype=torch.int64, device=device)
    if use_float_scale:
        ks, vs = 0.025, 0.03125
    else:
        ks = torch.tensor([0.025], dtype=torch.float32, device=device)
        vs = torch.tensor([0.03125], dtype=torch.float32, device=device)

    live_idx = torch.tensor([0, 2], device=device)
    _eager_reference(
        buf_ref["k_buffer"][0],
        buf_ref["v_buffer"][0],
        buf_ref["k_scale_buffer"][0],
        buf_ref["v_scale_buffer"][0],
        loc[live_idx],
        k[live_idx],
        v[live_idx],
        ks,
        vs,
    )
    method.quantize_and_store(
        buf_got["k_buffer"][0],
        buf_got["v_buffer"][0],
        buf_got["k_scale_buffer"][0],
        buf_got["v_scale_buffer"][0],
        loc,
        k,
        v,
        k_scale=ks,
        v_scale=vs,
        reserved_skip_index=0,
    )
    for key in ("k_buffer", "v_buffer", "k_scale_buffer", "v_scale_buffer"):
        assert torch.equal(
            buf_ref[key][0].view(torch.uint8), buf_got[key][0].view(torch.uint8)
        )
        assert (buf_got[key][0][0] == CANARY).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
