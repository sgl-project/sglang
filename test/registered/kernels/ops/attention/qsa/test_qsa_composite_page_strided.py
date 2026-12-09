"""QSA cached-prefix prefill over independently strided 4D cache pages."""

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_4d_cached_prefix_prefill_with_independent_kv_strides(dtype):
    from sglang.srt.layers.attention.qsa.sparse_attn import (
        pack_qsa_prefill_kv,
        sparse_gqa_paged_prefill_triton,
    )

    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(54731)
    device = "cuda"
    page, heads, dim, q_heads = 16, 2, 128, 8
    prefixes, suffixes = (32, 16), (5, 7)
    lengths = [p + s for p, s in zip(prefixes, suffixes)]
    # Each request traverses disjoint, nonconsecutive physical pages. K and V
    # have different page AND token pitches, with poisoned gaps between them.
    k = torch.full((36, 32, heads, dim), float("nan"), device=device, dtype=dtype)[
        ::3, ::2
    ]
    v = torch.full((60, 48, heads, dim), float("nan"), device=device, dtype=dtype)[
        ::5, ::3
    ]
    assert k.stride()[:2] != v.stride()[:2]
    pages = torch.tensor([[7, 2, 9], [1, 8, 4]], device=device)
    slots = (pages[:, :, None] * page + torch.arange(page, device=device)).flatten(1)
    req_indices = torch.tensor([2, 0], device=device, dtype=torch.int32)
    mapping = torch.zeros((3, 48), device=device, dtype=torch.int32)
    mapping[req_indices.long()] = slots.int()
    sources = []
    for cache in (k, v):
        source = torch.randn(2, 48, heads, dim, device=device).to(dtype)
        cache[slots // page, slots % page] = source
        sources.append(source.to(torch.bfloat16))
    cu_k = torch.tensor([0, lengths[0], sum(lengths)], device=device, dtype=torch.int32)
    actual_k, actual_v = pack_qsa_prefill_kv(
        k=k,
        v=v,
        req_to_token=mapping,
        req_indices=req_indices,
        cu_k=cu_k,
        total_k=sum(lengths),
        max_k=max(lengths),
        output_dtype=torch.bfloat16,
    )
    for actual, source in zip((actual_k, actual_v), sources):
        expected = torch.cat([source[b, :n] for b, n in enumerate(lengths)])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    q = torch.randn(sum(suffixes), q_heads, dim, device=device, dtype=torch.bfloat16)
    cu_q = torch.tensor(
        [0, suffixes[0], sum(suffixes)], device=device, dtype=torch.int32
    )
    indices = torch.full((sum(suffixes), 48), -1, device=device, dtype=torch.int32)
    expected = torch.empty_like(q)
    offset = 0
    scale = dim**-0.5
    for batch, (prefix, suffix) in enumerate(zip(prefixes, suffixes)):
        for step in range(suffix):
            # Sparse selections cross a cached-page boundary and include the
            # current suffix token; the reference uses logical source tensors.
            selected = torch.arange(0, prefix + step + 1, 2, device=device)
            if int(selected[-1]) != prefix + step:
                selected = torch.cat((selected, selected.new_tensor([prefix + step])))
            row = offset + step
            indices[row, : selected.numel()] = selected.int()
            keys = (
                sources[0][batch, selected]
                .float()
                .repeat_interleave(q_heads // heads, 1)
            )
            values = (
                sources[1][batch, selected]
                .float()
                .repeat_interleave(q_heads // heads, 1)
            )
            scores = torch.einsum("hd,nhd->hn", q[row].float(), keys) * scale
            expected[row] = torch.einsum("hn,nhd->hd", scores.softmax(-1), values)
        offset += suffix
    actual = sparse_gqa_paged_prefill_triton(
        q,
        k,
        v,
        mapping[req_indices.long()],
        indices,
        cu_q,
        torch.tensor(lengths, device=device, dtype=torch.int32),
        scale,
        max_q=max(suffixes),
    )
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
