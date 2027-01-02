"""Short prefill and target verification preserve the unified reduction."""

import sys
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.attention import extend_attention as ea
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or torch.cuda.get_device_capability() != (12, 0),
    reason="Requires SM120",
)


@pytest.mark.parametrize(
    "head_dim,width,window", [(256, 6, 64), (512, 16, -1), (256, 17, -1)]
)
def test_unified_verify_matches_extend(head_dim, width, window):
    """Verify must match ordinary extend bitwise, including the first width above one tile."""
    rng = torch.Generator(device="cuda").manual_seed(17)
    prefix = 192
    start = prefix - window if window > 0 else 0
    cached = prefix - start
    length = cached + width

    def randn(rows, heads):
        return torch.randn(
            rows, heads, head_dim, generator=rng, device="cuda", dtype=torch.bfloat16
        )

    def i32(*values):
        return torch.tensor(values, device="cuda", dtype=torch.int32)

    q = randn(width, 8)
    k, v = randn(length, 2), randn(length, 2)
    mask = None
    if window > 0:
        # Siblings share only the root. Mask columns include the evicted prefix.
        mask = torch.ones(width, prefix + width, device="cuda", dtype=torch.bool)
        mask[:, prefix:] = torch.eye(width, device="cuda", dtype=torch.bool)
        mask[:, prefix] = True

    def run(verify, *, bound=width):
        out = torch.full_like(q, float("nan"))
        kernel = ea._fwd_kernel_unified
        with patch.object(kernel, "run", wraps=kernel.run) as launch:
            ea.extend_attention_fwd_unified(
                q,
                out,
                k,
                v,
                1.0,
                1.0,
                qo_indptr=i32(0, width),
                kv_indptr=i32(0, length),
                kv_indices=torch.arange(length, device="cuda", dtype=torch.int32),
                prefix_lens=i32(cached),
                max_len_extend=bound,
                custom_mask=mask.flatten() if mask is not None else None,
                mask_indptr=i32(0, mask.numel()) if mask is not None else None,
                sliding_window_size=window,
                window_start_pos=i32(start) if window > 0 else None,
                page_size=64 if window > 0 else 1,
                is_target_verify=verify,
                is_prefill=not verify,
            )
        assert torch.isfinite(out).all()
        return out, launch.call_args.kwargs["BLOCK_M"]

    # An upper bound above both fast paths forces the original row tile.
    ref, default_rows = run(False, bound=65)
    actual, verify_rows = run(True)
    assert default_rows > 16
    assert verify_rows == (16 if width <= 16 else default_rows)
    assert torch.equal(actual.view(torch.int16), ref.view(torch.int16))
    if mask is not None:
        ordinary, rows = run(False)
        assert rows == default_rows
        assert torch.equal(ordinary.view(torch.int16), ref.view(torch.int16))
        v[cached + 1].fill_(1024)
        changed, _ = run(True)
        assert not torch.equal(actual[1], changed[1])
        assert torch.equal(actual[-1], changed[-1])


@pytest.mark.parametrize(
    "dim,width,window,page,rows",
    [
        (256, 1, 63, 1, 16),
        (256, 16, 63, 64, 16),
        (256, 17, -1, 1, 32),
        (256, 32, 63, 64, 32),
        (256, 33, -1, 1, 64),
        (512, 16, -1, 64, 16),
        (512, 17, -1, 1, 32),
    ],
)
def test_short_prefill_ragged(dim, width, window, page, rows):
    """Keep GQA and window boundaries intact across a short tile and an empty row."""
    rng = torch.Generator(device="cuda").manual_seed(397)
    prefixes = (128, 0, 65)
    widths = (width, 0, 1)
    count = sum(widths)
    slots = sum(prefixes) + count

    def offsets(lengths):
        return torch.tensor((0, *lengths), device="cuda").cumsum(0, dtype=torch.int32)

    def randn(n, heads):
        return torch.randn(
            n, heads, dim, device="cuda", dtype=torch.bfloat16, generator=rng
        )

    q = randn(count, 9)[:, :8]
    k, v = randn(slots, 2), randn(slots, 2)
    indices = torch.randperm(slots, generator=rng, device="cuda", dtype=torch.int64)
    qo = offsets(widths)
    kv = offsets([p + w for p, w in zip(prefixes, widths)])
    prefix_lens = torch.tensor(prefixes, device="cuda", dtype=torch.int32)

    def run(bound, *, prefill=True):
        out = torch.full_like(q, float("nan"))
        kernel = ea._fwd_kernel_unified
        with patch.object(kernel, "run", wraps=kernel.run) as launch:
            ea.extend_attention_fwd_unified(
                q,
                out,
                k,
                v,
                1.0,
                1.0,
                qo_indptr=qo,
                kv_indptr=kv,
                kv_indices=indices,
                prefix_lens=prefix_lens,
                max_len_extend=bound,
                page_size=page,
                sliding_window_size=window,
                is_prefill=prefill,
            )
        assert torch.isfinite(out).all()
        meta = launch.call_args.kwargs
        return out, (meta["BLOCK_M"], meta["BLOCK_N"], meta["num_warps"])

    ref, old = run(65)
    direct, unmarked = run(width, prefill=False)
    assert unmarked == old
    assert torch.equal(direct.view(torch.int16), ref.view(torch.int16))
    out, new = run(width)
    assert new == (rows, old[1], old[2])
    assert torch.equal(out.view(torch.int16), ref.view(torch.int16))

    # The final query is alone after an empty member. Its first legal key
    # must contribute even if the preceding request moved to a different tile.
    q.zero_()
    v.zero_()
    length = prefixes[-1] + 1
    if window > 0:
        length = min(length, window + 1)
    v[indices[-length]].fill_(length)
    if length <= prefixes[-1]:
        v[indices[-length - 1]].fill_(128)
    marker, _ = run(width)
    assert torch.equal(marker[-1], torch.ones_like(marker[-1]))
    assert torch.count_nonzero(marker[:-1]) == 0


def test_prefill_fallback_preserves_bidirectional_attention():
    """Each query in a noncausal chunk can see the last key."""
    q = torch.zeros(8, 8, 256, device="cuda", dtype=torch.bfloat16)
    k = torch.zeros_like(q[:, :2])
    v = torch.zeros_like(k)
    v[-1].fill_(8)
    out = torch.full_like(q, float("nan"))
    indptr = torch.tensor([0, 8], device="cuda", dtype=torch.int32)
    kernel = ea._fwd_kernel_unified
    with patch.object(kernel, "run", wraps=kernel.run) as launch:
        ea.extend_attention_fwd_unified(
            q,
            out,
            k,
            v,
            1.0,
            1.0,
            qo_indptr=indptr,
            kv_indptr=indptr,
            kv_indices=torch.arange(8, device="cuda", dtype=torch.int32),
            prefix_lens=indptr[:1],
            max_len_extend=8,
            is_causal=False,
            is_prefill=True,
        )
    assert torch.equal(out, torch.ones_like(out))
    assert launch.call_args.kwargs["BLOCK_M"] == 64


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
