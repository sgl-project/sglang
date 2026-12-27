import pytest
import torch

from sglang.kernels.ops.attention.glm_loop_fp8_sparse_decode import (
    _jit_fp8_sparse_decode_module,
    _toolchain_supported,
    fp8_sparse_decode_supported,
    sparse_mla_decode_fp8,
)
from sglang.kernels.ops.attention.glm_loop_sparse_decode import (
    SparseDecodeWorkspace,
    sparse_mla_decode,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not _toolchain_supported(),
    reason="the fused FP8 sparse decode needs SM100 / SM103 / SM107 and a CUDA 13.0+ JIT toolchain",
)

D_LATENT, D_ROPE = 512, 64
KV_DIM = D_LATENT + D_ROPE
TOPK, WINDOW = 2048, 128
SM_SCALE = 256**-0.5
CONTEXT = 32768


def _kv_pool(*, slots: int, gen: torch.Generator, pad: int = 0) -> torch.Tensor:
    """[slots, 1, 576] fp8; with pad > 0 a view into wider rows, as a strided pool."""
    full = torch.randn(slots, 1, KV_DIM + pad, generator=gen, device="cuda") * 0.5
    return full.to(torch.float8_e4m3fn)[..., :KV_DIM]


def _call(*, rows: int, heads: int, dual: bool, gen: torch.Generator, kv_pad: int = 0):
    slots = CONTEXT + 64
    call = dict(
        q=torch.randn(rows, heads, D_LATENT, generator=gen, device="cuda").bfloat16(),
        q_rope=torch.randn(
            rows, heads, D_ROPE, generator=gen, device="cuda"
        ).bfloat16(),
        kv_a=_kv_pool(slots=slots, gen=gen, pad=kv_pad),
        idx_a=torch.stack(
            [
                torch.randperm(CONTEXT, generator=gen, device="cuda")[:TOPK]
                for _ in range(rows)
            ]
        ).to(torch.int32),
        kv_b=None,
        idx_b=None,
        valid_rows=None,
    )
    if dual:
        # Row r is position CONTEXT - rows + r; its window ends there.
        pos = torch.arange(CONTEXT - rows, CONTEXT, device="cuda")
        off = torch.arange(-(WINDOW - 1), 1, device="cuda")
        call["kv_b"] = _kv_pool(slots=slots, gen=gen, pad=kv_pad)
        call["idx_b"] = (pos[:, None] + off[None, :]).to(torch.int32)
        call["valid_rows"] = torch.ones(rows, dtype=torch.bool, device="cuda")
    return call


def _reference(call) -> torch.Tensor:
    """fp32 softmax over both banks' keys; rows with valid_rows False are zero."""
    q = torch.cat([call["q"], call["q_rope"]], dim=-1).float()
    outs = []
    for r in range(q.shape[0]):
        banks = [(call["kv_a"], call["idx_a"])]
        if call["idx_b"] is not None:
            banks.append((call["kv_b"], call["idx_b"]))
        k = torch.cat([kv[idx[r].clamp(min=0).long(), 0].float() for kv, idx in banks])
        mask = torch.cat([idx[r] >= 0 for _, idx in banks])
        s = (q[r] @ k.T * SM_SCALE).masked_fill(~mask[None, :], float("-inf"))
        o = torch.softmax(s, dim=-1) @ k[:, :D_LATENT]
        valid = call["valid_rows"] is None or bool(call["valid_rows"][r])
        outs.append(o if valid else torch.zeros_like(o))
    return torch.stack(outs)


def _run(call, heads: int) -> torch.Tensor:
    return sparse_mla_decode_fp8(num_heads=heads, sm_scale=SM_SCALE, **call)


@pytest.mark.parametrize("rows", [1, 4, 16])
@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("dual", [False, True])
def test_matches_fp32_reference(rows, heads, dual):
    gen = torch.Generator(device="cuda").manual_seed(rows * 100 + heads + dual)
    call = _call(rows=rows, heads=heads, dual=dual, gen=gen)
    torch.testing.assert_close(
        _run(call, heads).float(), _reference(call), atol=5e-4, rtol=0
    )


@pytest.mark.parametrize(
    "heads_per_group,cluster", [(8, 16), (16, 16), (8, 8), (16, 8), (8, 4), (16, 4)]
)
def test_every_launch_config_matches_reference(heads_per_group, cluster):
    # The dispatcher picks one config per shape, so each kernel instance is pinned here.
    gen = torch.Generator(device="cuda").manual_seed(heads_per_group + cluster)
    call = _call(rows=8, heads=16, dual=True, gen=gen)
    out = torch.empty(8, 16, D_LATENT, dtype=torch.bfloat16, device="cuda")
    _jit_fp8_sparse_decode_module(heads_per_group, cluster).run(
        call["q"],
        call["q_rope"],
        call["kv_a"][:, 0],
        call["idx_a"],
        call["kv_b"][:, 0],
        call["idx_b"],
        call["valid_rows"].view(torch.uint8),
        out,
        SM_SCALE,
    )
    torch.testing.assert_close(out.float(), _reference(call), atol=5e-4, rtol=0)


def test_masked_keys_and_invalid_rows():
    gen = torch.Generator(device="cuda").manual_seed(1)
    call = _call(rows=4, heads=8, dual=True, gen=gen)
    call["idx_a"][:, ::7] = -1
    call["idx_a"][0, :1024] = -1
    call["idx_b"][:, :5] = -1
    call["valid_rows"][2] = False
    out = _run(call, 8)
    assert torch.isfinite(out.float()).all()
    assert (out[2] == 0).all()
    torch.testing.assert_close(out.float(), _reference(call), atol=5e-4, rtol=0)


def test_strided_kv_pool_is_read_in_place():
    gen = torch.Generator(device="cuda").manual_seed(3)
    call = _call(rows=4, heads=8, dual=True, gen=gen, kv_pad=64)
    assert not call["kv_a"].is_contiguous()
    torch.testing.assert_close(
        _run(call, 8).float(), _reference(call), atol=5e-4, rtol=0
    )


def test_padded_query_heads_are_read_in_place():
    # A head-padded 576-dim query, as the FlashMLA path assembles it.
    gen = torch.Generator(device="cuda").manual_seed(4)
    call = _call(rows=4, heads=8, dual=False, gen=gen)
    padded = torch.zeros(4, 64, KV_DIM, dtype=torch.bfloat16, device="cuda")
    padded[:, :8, :D_LATENT] = call["q"]
    padded[:, :8, D_LATENT:] = call["q_rope"]
    out = sparse_mla_decode_fp8(
        q=padded,
        q_rope=padded[..., D_LATENT:],
        num_heads=8,
        kv_a=call["kv_a"],
        idx_a=call["idx_a"],
        kv_b=None,
        idx_b=None,
        sm_scale=SM_SCALE,
    )
    torch.testing.assert_close(out.float(), _reference(call), atol=5e-4, rtol=0)


def test_dispatch_runs_the_fused_kernel_only_for_fp8():
    assert fp8_sparse_decode_supported(kv_dtype=torch.float8_e4m3fn, num_heads=8)
    assert not fp8_sparse_decode_supported(kv_dtype=torch.bfloat16, num_heads=8)
    gen = torch.Generator(device="cuda").manual_seed(6)
    call = _call(rows=4, heads=8, dual=True, gen=gen)
    common = dict(
        q=call["q"],
        q_rope=call["q_rope"],
        num_heads=8,
        kv_a=call["kv_a"],
        idx_a=call["idx_a"],
        kv_b=call["kv_b"],
        idx_b=call["idx_b"],
        sm_scale=SM_SCALE,
        d_v=D_LATENT,
        workspace=SparseDecodeWorkspace(),
        valid_rows=call["valid_rows"],
    )
    fused = sparse_mla_decode(**common, fused_fp8=True)
    split_k = sparse_mla_decode(**common)
    ref = _reference(call)
    torch.testing.assert_close(fused.float(), ref, atol=5e-4, rtol=0)
    torch.testing.assert_close(split_k.float(), ref, atol=5e-4, rtol=0)


@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("dual", [False, True])
def test_pdl_and_empty_warp_skip_match_reference_under_cuda_graph(heads, dual):
    """PDL launch and empty-warp skipping stay exact with sparse/half-masked indices in CUDA graph."""
    gen = torch.Generator(device="cuda").manual_seed(70 + heads + int(dual))
    call = _call(rows=4, heads=heads, dual=dual, gen=gen)
    # Mask the upper half of bank A so half of cluster ranks have all-empty warps.
    call["idx_a"][:, TOPK // 2 :] = -1
    if dual:
        call["idx_b"][:, WINDOW // 2 :] = -1
    ref = _reference(call)
    out = torch.empty(4, heads, D_LATENT, dtype=torch.bfloat16, device="cuda")

    def run_once():
        # Write q_rope immediately before sparse decode to exercise PDL ordering.
        call["q_rope"].mul_(1.0)
        sparse_mla_decode_fp8(num_heads=heads, sm_scale=SM_SCALE, out=out, **call)

    run_once()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run_once()
    g.replay()
    torch.cuda.synchronize()
    first = out.clone()
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(out, first)
    torch.testing.assert_close(out.float(), ref, atol=5e-4, rtol=0)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
