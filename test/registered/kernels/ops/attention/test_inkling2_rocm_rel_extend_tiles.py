"""SGLANG_OPT_INKLING2_ROCM_REL_EXTEND_TILES: rel_extend_attention (Inkling2's ROCm
relative-bias extend attention) takes MI300X-swept tiles. Every query row must see the
same key tiles in the same loops as with the default tiles, so the output and LSE stay
bitwise equal, including across the far / near key split of long full-attention
prefixes, on padded full-graph buckets, and run to run."""

import os
import subprocess
import sys

import pytest
import torch
import triton

from sglang.test.ci.ci_register import register_amd_ci, register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")
register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

_ON_ROCM = torch.cuda.is_available() and torch.version.hip is not None
_ON_GFX942 = _ON_ROCM and "gfx942" in torch.cuda.get_device_properties(0).gcnArchName
D, EXTENT = 128, 1024
TILES = {256: (128, 4), 64: (32, 4)}
GFX942_LDS = 64 * 1024


# gfx942 only: the flag has no effect on gfx950, CUDA or CPU
@pytest.mark.parametrize(
    "value,expected", [(None, "None"), ("1", str(TILES) if _ON_GFX942 else "None")]
)
def test_flag_read_at_import(value, expected):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_OPT_")}
    if value is not None:
        env["SGLANG_OPT_INKLING2_ROCM_REL_EXTEND_TILES"] = value
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "from sglang.kernels.ops.attention import inkling2_attn_hip as a;"
            "print(a.REL_EXTEND_TILES)",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == expected


def compile_rel_extend(block_m, warps, far_bm, window, arch="gfx942"):
    """_rel_extend_fwd compiled offline (no GPU) as rel_extend_attention launches it
    for Inkling2's 12 / 2 heads."""
    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    from sglang.kernels.ops.attention import inkling2_attn_hip as attention_hip

    kernel = attention_hip._rel_extend_fwd
    names = kernel.arg_names
    signature = dict.fromkeys(names, "i32")
    signature.update(dict.fromkeys(names[:6], "*bf16"))
    signature.update(dict.fromkeys(["O", "LSE"], "*fp32"))
    signature.update(dict.fromkeys(["qo_indptr", "kv_indptr", "kv_indices"], "*i64"))
    signature["scale_log2"] = "fp32"
    constexprs = dict(
        GROUP=6, D=D, PAGE=1, EXTENT=EXTENT, WINDOW=window,
        BM=block_m, BN=32, FAR_BM=far_bm,
    )  # fmt: skip
    signature.update(dict.fromkeys(constexprs, "constexpr"))
    attrs = {(i,): [["tt.divisibility", 16]] for i in range(11)}
    return triton.compile(
        ASTSource(kernel, signature, constexprs, attrs),
        target=GPUTarget("hip", arch, 64),
        options={"num_warps": warps, "num_stages": 1},
    )


@pytest.mark.skipif(
    "amd" not in __import__("triton.backends").backends.backends,
    reason="Triton was built without the AMD backend",
)
@pytest.mark.parametrize("window", [-1, 1023])
@pytest.mark.parametrize("default_bm", sorted(TILES))
def test_rel_extend_tiles_fit_gfx942_lds(default_bm, window):
    block_m, warps = TILES[default_bm]
    kernel = compile_rel_extend(block_m, warps, default_bm, window)
    assert kernel.metadata.shared <= GFX942_LDS, kernel.metadata.shared


def _problem(prefix, ext, heads, kv_heads, window, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    seq = [p + e for p, e in zip(prefix, ext)]
    slots = sum(seq) + 64
    perm = torch.randperm(slots, device="cuda", generator=g)
    k_cache = torch.randn(slots, kv_heads, D, device="cuda", generator=g)
    k_cache = k_cache.to(torch.bfloat16)
    v_cache = torch.randn(slots, kv_heads, D, device="cuda", generator=g)
    v_cache = v_cache.to(torch.bfloat16)
    ids, base = [], 0
    for n in seq:
        ids.append(perm[base : base + n])
        base += n
    tokens = sum(ext)
    q = torch.randn(tokens, heads, D, device="cuda", generator=g) * 2
    q = q.to(torch.bfloat16)
    bias = torch.randn(tokens, heads, EXTENT, device="cuda", generator=g)
    bias = bias.to(torch.bfloat16)
    k_ext = torch.cat([k_cache[ids[b][p:]] for b, p in enumerate(prefix)])
    v_ext = torch.cat([v_cache[ids[b][p:]] for b, p in enumerate(prefix)])
    kv_lens = [p if window < 0 else min(p, window) for p in prefix]
    qo = torch.tensor([0, *torch.tensor(ext).cumsum(0).tolist()], device="cuda")
    kvp = torch.tensor([0, *torch.tensor(kv_lens).cumsum(0).tolist()], device="cuda")
    kvi = torch.cat(
        [ids[b][p - n : p] for b, (p, n) in enumerate(zip(prefix, kv_lens))]
    )
    return q, k_ext, v_ext, k_cache, v_cache, bias, qo, kvp, kvi


def _run(attention_hip, tiles, args, max_ext, window, rows=None):
    q = args[0]
    rows = rows or q.shape[0]
    o = torch.full(q.shape, 1e3, device="cuda", dtype=torch.float32)
    lse = torch.full(q.shape[:2], 1e3, device="cuda", dtype=torch.float32)
    saved = attention_hip.REL_EXTEND_TILES
    attention_hip.REL_EXTEND_TILES = tiles
    try:
        q, k_ext, v_ext, kc, vc, bias, qo, kvp, kvi = args
        attention_hip.rel_extend_attention(
            q, k_ext, v_ext, kc, vc, bias, o, lse, qo, kvp, kvi, max_ext, D**-0.5,
            window=window,
        )  # fmt: skip
    finally:
        attention_hip.REL_EXTEND_TILES = saved
    return o[:rows], lse[:rows]


@pytest.mark.skipif(not _ON_ROCM, reason="Requires a ROCm GPU")
@pytest.mark.parametrize("window", [-1, 1023])
@pytest.mark.parametrize("heads,kv_heads", [(12, 2), (6, 1)])
@pytest.mark.parametrize(
    "prefix,ext",
    [
        ((0,), (4096,)),  # one 4K chunk, no prefix
        ((3000,), (2000,)),  # far / near split moves with the block height
        ((0, 300, 2000, 5000), (7, 129, 600, 1100)),  # mixed batch
        ((6000, 20), (96, 120)),  # short extends (64-row tiles)
    ],
)
def test_rel_extend_tiles_bitwise(prefix, ext, heads, kv_heads, window):
    from sglang.kernels.ops.attention import inkling2_attn_hip as attention_hip

    args = _problem(prefix, ext, heads, kv_heads, window)
    o_off, lse_off = _run(attention_hip, None, args, max(ext), window)
    o_on, lse_on = _run(attention_hip, TILES, args, max(ext), window)
    assert torch.equal(o_on, o_off)
    assert torch.equal(lse_on, lse_off)
    for _ in range(3):
        again, _ = _run(attention_hip, TILES, args, max(ext), window)
        assert torch.equal(again, o_on)


@pytest.mark.skipif(not _ON_ROCM, reason="Requires a ROCm GPU")
@pytest.mark.parametrize("window", [-1, 1023])
def test_rel_extend_tiles_padded_bucket(window):
    """A full-graph prefill bucket (padded rows, empty request slots, the bucket's token
    count as max_extend_len) leaves the real rows bitwise equal to the default tiles."""
    from sglang.kernels.ops.attention import inkling2_attn_hip as attention_hip

    prefix, ext, pad, slots = (0, 300, 2000), (7, 129, 600), 37, 16
    args = _problem(prefix, ext, 12, 2, window)
    o_off, lse_off = _run(attention_hip, None, args, max(ext), window)
    q, k_ext, v_ext, kc, vc, bias, qo, kvp, kvi = args
    rows = q.shape[0]
    padded = lambda t: torch.cat([t, torch.randn_like(t[:pad])])  # noqa: E731
    empty = lambda t: torch.cat([t, t[-1:].expand(slots - len(ext))])  # noqa: E731
    bucket = (padded(q), padded(k_ext), padded(v_ext), kc, vc, padded(bias))
    bucket += (empty(qo), empty(kvp), kvi)
    o_on, lse_on = _run(attention_hip, TILES, bucket, rows + pad, window, rows)
    assert torch.equal(o_on, o_off)
    assert torch.equal(lse_on, lse_off)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
