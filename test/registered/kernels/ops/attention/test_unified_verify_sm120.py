"""Short target verification must preserve the unified attention reduction."""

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

    def run(verify):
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
                max_len_extend=width,
                custom_mask=mask.flatten() if mask is not None else None,
                mask_indptr=i32(0, mask.numel()) if mask is not None else None,
                sliding_window_size=window,
                window_start_pos=i32(start) if window > 0 else None,
                page_size=64 if window > 0 else 1,
                is_target_verify=verify,
            )
        assert torch.isfinite(out).all()
        return out, launch.call_args.kwargs["BLOCK_M"]

    ref, default_rows = run(False)
    actual, verify_rows = run(True)
    assert default_rows > 16
    assert verify_rows == (16 if width <= 16 else default_rows)
    assert torch.equal(actual.view(torch.int16), ref.view(torch.int16))
    if mask is not None:
        v[cached + 1].fill_(1024)
        changed, _ = run(True)
        assert not torch.equal(actual[1], changed[1])
        assert torch.equal(actual[-1], changed[-1])


@pytest.mark.parametrize("width", [8, 9])
def test_d512_packed_head_boundary(width):
    """The second query head must read its own mask rows and stay in its KV group."""
    sms = torch.cuda.get_device_properties("cuda").multi_processor_count
    # Put the grid above half an SM wave so eight rows can pack but nine cannot.
    batch = sms // 16 + 1
    prefix = 65
    length = prefix + width
    rng = torch.Generator(device="cuda").manual_seed(37)

    def randn(n, heads):
        return torch.randn(
            n, heads, 512, device="cuda", dtype=torch.bfloat16, generator=rng
        )

    q = randn(batch * width, 8)
    k, v = randn(batch * length, 2), randn(batch * length, 2)
    offsets = torch.arange(batch + 1, device="cuda", dtype=torch.int32)
    mask = torch.ones(batch, width, length, device="cuda", dtype=torch.bool)
    mask[:, :, prefix:] = torch.eye(width, device="cuda", dtype=torch.bool)
    mask[:, :, prefix] = True

    def run(verify):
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
                qo_indptr=offsets * width,
                kv_indptr=offsets * length,
                kv_indices=torch.arange(batch * length, device="cuda"),
                prefix_lens=torch.full_like(offsets[:-1], prefix),
                max_len_extend=width,
                custom_mask=mask.flatten(),
                mask_indptr=offsets * (width * length),
                is_target_verify=verify,
            )
        assert torch.isfinite(out).all()
        return out, launch.call_args.kwargs["PACK_HEADS"]

    ref, _ = run(False)
    actual, packed = run(True)
    assert packed == (2 if width == 8 else 1)
    assert torch.equal(actual.view(torch.int16), ref.view(torch.int16))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
