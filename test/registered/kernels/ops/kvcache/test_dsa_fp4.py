import heapq
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops._cuda_arch_guard import SM100_SM103_CAPABILITIES, is_cuda_sm_in
from sglang.kernels.ops.kvcache.dsa_fp4 import gather_dsa_fp4, store_dsa_fp4
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-large")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


def _refined_row_reference(latent, rope):
    """Encode one CPU row by repeatedly bisecting the widest remaining interval."""
    edges = [0.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 6.0]
    amax = latent.float().view(32, 16).abs().amax(-1)
    exponents = (amax / 6).clamp_min(1e-10).log2().ceil().int()
    scales = torch.exp2(exponents.float()).repeat_interleave(16)
    magnitude = latent.float().abs() / scales
    codes = torch.bucketize(magnitude, torch.tensor(edges[1:-1]), right=True)
    lo = torch.tensor(edges)[codes]
    width = torch.tensor(edges)[codes + 1] - lo
    signed = codes | ((latent < 0).long() << 3)
    packed = (signed[::2] | (signed[1::2] << 4)).to(torch.uint8)

    raw_exp = (exponents + 127).tolist()
    minimum = min(raw_exp)
    bits = max(1, (max(raw_exp) - minimum).bit_length())
    if bits > 3 or not 95 <= minimum <= 158:
        bits = 8
        tag = 0xC0
        exp_field = bytes(raw_exp)
    else:
        tag = ((bits - 1) << 6) | (minimum - 95)
        exp_field = sum(
            (e - minimum) << (i * bits) for i, e in enumerate(raw_exp)
        ).to_bytes(4 * bits, "little")

    # Each 64-channel tile has the same number of bits (row budget / 8).
    budget = 127 - len(exp_field)
    refinements, offset = 0, 0
    restored = torch.empty_like(latent)
    for start in range(0, 512, 64):
        steps = [0] * 64
        absolute_widths = (scales * width)[start : start + 64].tolist()
        queue = [(-w, i) for i, w in enumerate(absolute_widths)]
        heapq.heapify(queue)
        for _ in range(budget):
            priority, i = heapq.heappop(queue)
            steps[i] += 1
            if steps[i] < 12:
                heapq.heappush(queue, (priority / 2, i))
        for i, nbits in enumerate(steps, start):
            bins = 1 << nbits
            fraction = ((magnitude[i] - lo[i]) / width[i]).item()
            code = min(int(fraction * bins), bins - 1)
            refinements |= code << offset
            offset += nbits
            value = scales[i] * (lo[i] + width[i] * ((code + 0.5) / bins))
            restored[i] = -value if latent[i] < 0 else value
    # An entirely zero-magnitude block decodes to zero, even in the escape tier.
    restored.view(-1, 16)[codes.view(-1, 16).amax(-1) == 0] = 0
    stream = refinements.to_bytes(offset // 8, "little")
    row = (
        packed.numpy().tobytes()
        + exp_field
        + stream
        + bytes([tag])
        + rope.view(torch.uint8).numpy().tobytes()
    )
    return torch.tensor(list(row), dtype=torch.uint8), torch.cat((restored, rope))


def test_scatter_gather_graph():
    # Projected latent / RoPE inputs can share a strided source row. Include
    # exact rounding midpoints, signed underflow, +/- zero and a zero-scale block.
    n = 13
    # Attention DP can pad the projection batch beyond the number of write slots.
    src = torch.randn(n + 2, 1, 1184, dtype=torch.bfloat16, device="cuda")
    latent = src[:, :, 0:1024:2]
    rope = src[:, :, 1024:1152:2]
    latent[0, :, :16] = latent.new_tensor(
        [
            0,
            -0.0,
            0.125,
            -0.125,
            0.25,
            -0.25,
            0.75,
            -1.25,
            1.75,
            -2.5,
            3.5,
            -5,
            6,
            -6,
            1,
            2,
        ]
    )
    latent[1, :, 32:48] = 0
    # Exercise each exponent width with an exact block maximum.
    for i, span in enumerate((2, 4, 8, 16), start=2):
        groups = latent[i].view(32, 16)
        groups.clamp_(-6, 6)
        groups[:, 0] = 6
        groups.mul_(2.0 ** (torch.arange(32, device="cuda")[:, None] % span - 4))
    slots = torch.tensor([11, 5, 1, 4, 2, 10, 12, 8, 7, 6, 3, -1, 0], device="cuda")
    read = torch.tensor([11, 7, -1, 12, 1, 11, 0], dtype=torch.int32, device="cuda")
    ids = torch.empty(n, 2, dtype=torch.int64, device="cuda")[:, 1]
    ids.copy_(slots)
    backing = torch.full((15, 1, 528), 31, dtype=torch.uint8, device="cuda")
    cache = backing[..., 8:520]
    encoded = [
        _refined_row_reference(key, pos)
        for key, pos in zip(latent[:n, 0].cpu(), rope[:n, 0].cpu())
    ]
    packed, rows = (torch.stack(field).cuda().unsqueeze(1) for field in zip(*encoded))
    assert (packed[2:6, 0, 383] >> 6).tolist() == [0, 1, 2, 3]
    cache[0] = packed[1]

    store_dsa_fp4(cache, ids, latent, rope)
    gather_dsa_fp4(cache, read)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        store_dsa_fp4(cache, ids, latent, rope)
        output = gather_dsa_fp4(cache, read)

    for loc in (slots, slots.roll(3)):
        ids.copy_(loc)
        cache[1:].fill_(31)
        graph.replay()
        live = loc > 0
        expected = torch.full_like(cache, 31)
        expected[0] = packed[1]
        expected[loc[live]] = packed[live]
        torch.testing.assert_close(cache, expected, rtol=0, atol=0)
        assert (backing[..., :8] == 31).all() and (backing[..., 520:] == 31).all()
        dense = torch.zeros((15, 1, 576), dtype=latent.dtype, device="cuda")
        dense[loc[live]] = rows[live]
        torch.testing.assert_close(output, dense[read.clamp_min(0)], rtol=0, atol=0)

    store_dsa_fp4(cache, ids[:0], latent[:0], rope[:0])
    assert gather_dsa_fp4(cache, read[:0]).shape == (0, 1, 576)


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_large_gather_replays_strided_indices(index_dtype):
    if not is_cuda_sm_in(SM100_SM103_CAPABILITIES):
        pytest.skip("the large CUDA gather targets SM100/SM103")
    from sglang.kernels.ops.kvcache.dsa_fp4 import _cuda_gather_module

    assert _cuda_gather_module() is not None
    kv = torch.empty((65, 1, 512), dtype=torch.uint8, device="cuda")
    loc = torch.arange(65, device="cuda")
    x = torch.randn(65, 576, dtype=torch.bfloat16, device="cuda")
    for i, span in enumerate((2, 4, 8, 16)):
        blocks = x[i::4, :512].reshape(-1, 32, 16)
        blocks.mul_(torch.exp2(-(loc[:32] % span).float())[:, None])
    store_dsa_fp4(kv, loc, x[:, :512], x[:, 512:])
    kv[0].copy_(kv[1])
    reference = gather_dsa_fp4(kv, loc)
    storage = torch.randint(-1, 65, (8193, 2), device="cuda", dtype=index_dtype)
    ids = storage[:, 1]
    graph = torch.cuda.CUDAGraph()
    gather_dsa_fp4(kv, ids)
    with torch.cuda.graph(graph):
        result = gather_dsa_fp4(kv, ids)
    for _ in range(2):
        ids.random_(-1, 65)
        graph.replay()
        assert torch.equal(
            result.view(torch.int16),
            reference[ids.long().clamp_min(0)].view(torch.int16),
        )


def test_pool_value_view_contains_the_full_latent():
    from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
    from sglang.srt.runtime_context import get_parallel

    with get_parallel().override(dcp_enabled=False, attn_dcp_size=1, attn_dcp_rank=0):
        pool = MLATokenToKVPool(
            size=4,
            page_size=2,
            dtype=torch.float4_e2m1fn_x2,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            layer_num=1,
            start_layer=3,
            end_layer=3,
            device="cuda",
            enable_memory_saver=False,
            use_dsa=True,
            override_kv_cache_dim=512,
        )
        layer = SimpleNamespace(layer_id=3)
        kv, value = pool.get_kv_buffer(layer.layer_id)
        assert pool.get_kv_buffer_shape() == ((6, 1, 512), (6, 1, 384))
        assert value.data_ptr() == kv.data_ptr() and value.stride(0) == kv.stride(0)

        loc = torch.tensor([0, 1, 3], device="cuda")
        latent = torch.randn(1, 1, 512, device="cuda", dtype=torch.bfloat16).expand(
            3, -1, -1
        )
        rope = torch.full((3, 1, 64), 2.0, device="cuda", dtype=torch.bfloat16)
        rope[2].neg_()
        pool.set_mla_kv_buffer(layer, loc, latent, rope)
        expected, _ = _refined_row_reference(latent[1, 0].cpu(), rope[1, 0].cpu())
        torch.testing.assert_close(value[1, 0], expected[:384].cuda(), rtol=0, atol=0)
        assert torch.equal(value[1], value[3]) and not value[0].any()
        assert torch.equal(kv[loc[1:], :, 384:].view(torch.bfloat16), rope[1:])

        # Writing the complete V view must leave the destination RoPE unchanged.
        value[2].copy_(value[1])
        decoded, pos = pool.get_mla_kv_buffer(
            layer, torch.tensor([1, 2], device="cuda")
        )
        assert torch.equal(decoded[1], decoded[0]) and not pos[1].any()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
