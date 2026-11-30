"""SGLANG_OPT_INKLING2_ROCM_VERIFY_WINDOW_SPLITS: rel_verify_attention (Inkling2's
ROCm MTP verify and draft attention) sizes a sliding-window layer's key splits by the
batch. Results must match the float64 reference and the default split count, full-
attention layers must stay bitwise unchanged, and the kernel must stay deterministic."""

import os
import subprocess
import sys

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci, register_cpu_ci

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
register_amd_ci(est_time=90, suite="base-b-test-1-gpu-small-amd-mi35x")
register_amd_ci(est_time=90, suite="base-b-test-1-gpu-small-amd")

_ON_ROCM = torch.cuda.is_available() and torch.version.hip is not None
_ON_GFX942 = _ON_ROCM and "gfx942" in torch.cuda.get_device_properties(0).gcnArchName
H, D, EXTENT, WINDOW = 12, 128, 1024, 1023


def test_verify_window_splits_values():
    from sglang.kernels.ops.attention.inkling2_attn_hip import verify_window_splits

    for kv_heads in (1, 2, 4, 8):
        prev = 32
        for batch in range(1, 257):
            s = verify_window_splits(batch, kv_heads)
            assert 2 <= s <= 32 and s & (s - 1) == 0
            assert s <= prev
            prev = s
    # TP4 (2 KV heads per rank): the MI300X sweep's best split counts
    got = [verify_window_splits(b, 2) for b in (1, 4, 8, 12, 16, 24, 32, 48, 64)]
    assert got == [32, 32, 16, 8, 8, 4, 4, 2, 2]


@pytest.mark.parametrize("kv_heads", [1, 2, 8])
def test_verify_window_splits_edges(kv_heads):
    from sglang.kernels.ops.attention.inkling2_attn_hip import verify_window_splits

    # an empty batch (no requests) must not divide by zero
    assert verify_window_splits(0, kv_heads) == 32
    assert verify_window_splits(1, 1) == 32  # TP8: 1 KV head per rank
    for batch in (1024, 4096, 1 << 20):
        assert verify_window_splits(batch, kv_heads) == 2


# gfx942 only: the flag has no effect on gfx950, CUDA or CPU
@pytest.mark.parametrize("value,expected", [(None, False), ("1", _ON_GFX942)])
def test_flag_read_at_import(value, expected):
    env = {k: v for k, v in os.environ.items() if not k.startswith("SGLANG_OPT_")}
    if value is not None:
        env["SGLANG_OPT_INKLING2_ROCM_VERIFY_WINDOW_SPLITS"] = value
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "from sglang.kernels.ops.attention import inkling2_attn_hip as a;"
            "print(a.VERIFY_WINDOW_SPLITS)",
        ],
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )
    assert out.stdout.strip() == str(expected)


def _reference(q, k, v, bias, q_pos, window):
    kk = k.double().repeat_interleave(H // k.shape[1], 1)
    vv = v.double().repeat_interleave(H // k.shape[1], 1)
    s = torch.einsum("qhd,khd->hqk", q.double(), kk) * D**-0.5
    key_pos = torch.arange(k.shape[0], device=q.device)
    dist = q_pos[:, None] - key_pos[None, :]
    rel = torch.where(
        (dist >= 0) & (dist < EXTENT),
        bias.double()
        .permute(1, 0, 2)
        .gather(2, dist.clamp(0, EXTENT - 1)[None].expand(H, -1, -1)),
        0.0,
    )
    keep = dist >= 0
    if window >= 0:
        keep &= dist <= window
    s = torch.where(keep[None], s + rel, float("-inf"))
    return torch.einsum("hqk,khd->qhd", torch.softmax(s, -1), vv)


def _problem(batch, ext, window, kv_heads=2, seed=0):
    """batch requests of ext tokens after prefixes of 1500-4500 keys, page size 1;
    a window layer lists only its window (as the Triton backend lays it out)."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    prefix = [1500 + (977 * b) % 3000 for b in range(batch)]
    seq = [p + ext for p in prefix]
    slots, base = [], 0
    perm = torch.randperm(sum(seq), device="cuda", generator=g)
    for s in seq:
        slots.append(perm[base : base + s])
        base += s
    k_cache = torch.randn(sum(seq), kv_heads, D, device="cuda", generator=g)
    k_cache = k_cache.bfloat16()
    v_cache = torch.randn(sum(seq), kv_heads, D, device="cuda", generator=g)
    v_cache = v_cache.bfloat16()
    q = (torch.randn(batch * ext, H, D, device="cuda", generator=g) * 2).bfloat16()
    bias = torch.randn(batch * ext, H, EXTENT, device="cuda", generator=g).bfloat16()
    qo = torch.arange(0, batch * ext + 1, ext, device="cuda", dtype=torch.int32)
    k_ext = torch.cat([k_cache[slots[b][p:]] for b, p in enumerate(prefix)])
    v_ext = torch.cat([v_cache[slots[b][p:]] for b, p in enumerate(prefix)])
    lens = [p if window < 0 else min(p, window) for p in prefix]
    kvp = torch.tensor(
        [0, *torch.tensor(lens).cumsum(0).tolist()], device="cuda", dtype=torch.int32
    )
    kvi = torch.cat([slots[b][p - n : p] for b, (p, n) in enumerate(zip(prefix, lens))])
    args = (q, k_ext, v_ext, k_cache, v_cache, bias)
    return args, qo, kvp, kvi.long(), prefix, slots


def _run(attention_hip, args, qo, kvp, kvi, ext, window, causal=True):
    q = args[0]
    o = torch.full(q.shape, 1e3, device="cuda", dtype=torch.float32)
    lse = torch.full(q.shape[:2], 1e3, device="cuda", dtype=torch.float32)
    attention_hip.rel_verify_attention(
        *args, o, lse, qo, kvp, kvi, ext, D**-0.5, window=window, causal=causal
    )
    return o, lse


@pytest.mark.skipif(not _ON_ROCM, reason="Requires a ROCm GPU")
@pytest.mark.parametrize("window", [WINDOW, -1])
@pytest.mark.parametrize(
    "batch,kv_heads", [(1, 2), (8, 2), (16, 2), (48, 2), (1, 1), (96, 1)]
)
def test_window_splits_match_reference(monkeypatch, batch, kv_heads, window):
    from sglang.kernels.ops.attention import inkling2_attn_hip as attention_hip

    ext = 8
    args, qo, kvp, kvi, prefix, slots = _problem(batch, ext, window, kv_heads)
    monkeypatch.setattr(attention_hip, "VERIFY_WINDOW_SPLITS", False)
    o_off, lse_off = _run(attention_hip, args, qo, kvp, kvi, ext, window)
    monkeypatch.setattr(attention_hip, "VERIFY_WINDOW_SPLITS", True)
    o_on, lse_on = _run(attention_hip, args, qo, kvp, kvi, ext, window)
    if window < 0:
        # full-attention layers keep their split count: bitwise unchanged
        assert torch.equal(o_on, o_off) and torch.equal(lse_on, lse_off)
        return
    q, _, _, k_cache, v_cache, bias = args
    for b in range(batch):
        rows = slice(b * ext, (b + 1) * ext)
        q_pos = torch.arange(prefix[b], prefix[b] + ext, device="cuda")
        ref = _reference(
            q[rows], k_cache[slots[b]], v_cache[slots[b]], bias[rows], q_pos, window
        )
        err_on = ((o_on[rows].double() - ref).norm() / ref.norm()).item()
        err_off = ((o_off[rows].double() - ref).norm() / ref.norm()).item()
        # the default split count and rel_extend_attention meet the same bound
        assert err_on < 2e-3 and err_off < 2e-3
    assert (lse_on - lse_off).abs().max().item() < 1e-4
    for _ in range(5):
        again, _ = _run(attention_hip, args, qo, kvp, kvi, ext, window)
        assert torch.equal(again, o_on)


@pytest.mark.skipif(not _ON_ROCM, reason="Requires a ROCm GPU")
@pytest.mark.parametrize("window", [WINDOW, -1])
@pytest.mark.parametrize("batch,kv_heads", [(1, 2), (16, 2), (48, 1)])
def test_window_splits_bidirectional_draft(monkeypatch, batch, kv_heads, window):
    """causal=False (DSpark draft blocks: the extend's keys are bidirectional): the
    batch-sized splits agree with the default 32 and stay deterministic."""
    from sglang.kernels.ops.attention import inkling2_attn_hip as attention_hip

    ext = 8
    args, qo, kvp, kvi, _, _ = _problem(batch, ext, window, kv_heads, seed=1)
    run = lambda: _run(attention_hip, args, qo, kvp, kvi, ext, window, causal=False)
    monkeypatch.setattr(attention_hip, "VERIFY_WINDOW_SPLITS", False)
    o_off, lse_off = run()
    monkeypatch.setattr(attention_hip, "VERIFY_WINDOW_SPLITS", True)
    o_on, lse_on = run()
    if window < 0:
        assert torch.equal(o_on, o_off) and torch.equal(lse_on, lse_off)
        return
    assert torch.isfinite(o_on).all() and torch.isfinite(lse_on).all()
    err = ((o_on.double() - o_off.double()).norm() / o_off.double().norm()).item()
    assert err < 2e-3, err  # the bound the causal reference test uses
    assert (lse_on - lse_off).abs().max().item() < 1e-4
    for _ in range(3):
        again, _ = run()
        assert torch.equal(again, o_on)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
