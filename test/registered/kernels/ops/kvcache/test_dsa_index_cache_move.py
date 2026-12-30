"""DSA relocation must move token keys and scales, preserving neighboring slots."""

import sys

import pytest
import torch

from sglang.kernels.ops.kvcache.dsv4_fp4_index_k_cache import store_fp4_index_k_cache
from sglang.kernels.ops.quantization.fp4_indexer_quant import (
    quantize_fp4_indexer_tensor,
)
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@pytest.mark.parametrize(
    "source_slots",
    [[], [1, 2], [64, 127, 128, 255, 256, 319]],
    ids=["empty", "small_ids", "cross_page_swap"],
)
@pytest.mark.parametrize("use_fp4_indexer", [False, True])
def test_dsa_cache_move(source_slots, use_fp4_indexer):
    with get_parallel().override(attn_dcp_size=1):
        pool = DSATokenToKVPool(
            size=256,
            page_size=64,
            kv_lora_rank=512,
            dtype=torch.bfloat16,
            qk_rope_head_dim=64,
            layer_num=2,
            device="cuda",
            index_head_dim=128,
            enable_memory_saver=False,
            kv_cache_dim=576,
            skip_topk_layers=[False, True],
            use_fp4_indexer=use_fp4_indexer,
        )
    torch.manual_seed(0)
    slots = torch.arange(320, device="cuda")
    if use_fp4_indexer:
        raw_keys = torch.randn(320, 128, device="cuda", dtype=torch.bfloat16)
        keys, scales = quantize_fp4_indexer_tensor(raw_keys, rne=True)
        scales = scales.unsqueeze(-1)
        store_fp4_index_k_cache(
            raw_keys,
            pool.get_index_k_with_scale_buffer(0),
            slots,
            page_size=64,
            rne=True,
        )
    else:
        keys = torch.randn(320, 128, device="cuda").to(torch.float8_e4m3fn)
        scales = (slots.float() + 1).unsqueeze(1)
        pool.set_index_k_scale_buffer(0, slots, keys, scales)
    for kv in pool.kv_buffer:
        kv.copy_(torch.randn_like(kv))
    original_kv = [kv.clone() for kv in pool.kv_buffer]
    source = torch.tensor(source_slots, device="cuda", dtype=torch.int64)
    target = source.flip(0)
    expected_keys = keys.view(torch.uint8).clone()
    expected_scales = scales.clone()
    expected_keys[target] = expected_keys[source]
    expected_scales[target] = expected_scales[source]
    pool.move_kv_cache(target, source)
    actual_keys, actual_scales = pool.get_index_k_scale_buffer(
        0,
        torch.tensor([320], device="cuda", dtype=torch.int32),
        torch.arange(5, device="cuda", dtype=torch.int32).unsqueeze(0),
        320,
        320,
    )
    torch.testing.assert_close(actual_keys, expected_keys, rtol=0, atol=0)
    torch.testing.assert_close(
        actual_scales.view(scales.dtype), expected_scales, rtol=0, atol=0
    )
    for actual, expected in zip(pool.kv_buffer, original_kv, strict=True):
        expected[target] = expected[source]
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert pool.index_key_cache.buffer[1].shape[0] == 0
    # Retract/resume must preserve packed payload and exponent bytes together.
    saved = pool.index_key_cache.cpu_copy(slots)
    expected = pool.get_index_k_with_scale_buffer(0).clone()
    pool.get_index_k_with_scale_buffer(0).zero_()
    pool.index_key_cache.load_cpu_copy(saved, slots)
    torch.testing.assert_close(pool.get_index_k_with_scale_buffer(0), expected)


@pytest.mark.parametrize(
    "fp4, vmm, kv_dim, tile, base_warps",
    [
        (False, False, 576, 128, 4),
        (False, True, 576, 128, 4),
        (True, False, 576, 128, 4),
        (False, False, 2048, 256, 4),
        (False, False, 4096, 512, 8),
    ],
    ids=["bf16", "bf16-vmm", "fp4", "bf16-4096B", "bf16-8192B"],
)
def test_mla_move_cycle(fp4, vmm, kv_dim, tile, base_warps):
    """Padded slots count toward launch size, and warp overrides must stay local."""
    from unittest.mock import patch

    from sglang.kernels.ops.kvcache import cache_move
    from sglang.srt.mem_cache import memory_pool as mp

    cls = mp.MLATokenToKVPoolFP4 if fp4 else mp.MLATokenToKVPool
    pool = cls(
        size=256,
        page_size=64,
        dtype=torch.float4_e2m1fn_x2 if fp4 else torch.bfloat16,
        kv_lora_rank=kv_dim - 64,
        qk_rope_head_dim=64,
        layer_num=2,
        device="cuda",
        enable_memory_saver=False,
        post_capture_active=vmm,
    )
    buffers = pool.kv_buffer + (pool.kv_scale_buffer or [])
    for buf in buffers:
        buf.view(torch.uint8).random_(256)
    kernel = cache_move.copy_all_layer_kv_cache_tiled
    if tile == 128:
        cases = (
            (64, 64, 64, base_warps),
            (32, 65, 128, 8),
            (65, 65, 128, 8),
            (128, 128, 128, 8),
            (129, 129, None, None),
            (64, 64, 64, base_warps),
        )
    else:
        cases = ((64, 64, 64, base_warps), (65, 65, None, None))
    for real, n, upper, warps in cases:
        src = torch.arange(1, real + 1, device="cuda", dtype=torch.int32)
        dst = src.roll(-1).long()
        expected = [buf.view(torch.uint8).clone() for buf in buffers]
        for buf in expected:
            buf[dst] = buf[src]
        if real < n:
            src = torch.cat((src, src.new_zeros(n - real)))
            dst = torch.cat((dst, dst.new_zeros(n - real)))
        with patch.object(kernel, "run", wraps=kernel.run) as launch:
            pool.move_kv_cache(dst, src)
        if warps is None:
            launch.assert_not_called()
        else:
            launch.assert_called_once()
            args, kwargs = launch.call_args
            assert args[4:6] == (n, upper)
            assert kwargs["BYTES_PER_TILE"] == tile
            assert kwargs["num_warps"] == warps
            assert kwargs["SNAPSHOT"] is True
        for buf, want in zip(buffers, expected, strict=True):
            assert torch.equal(buf.view(torch.uint8), want)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
