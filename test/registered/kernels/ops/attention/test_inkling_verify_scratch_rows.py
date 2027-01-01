"""Inkling's verify conv-window writers address the scratch row each sequence is
given, not its batch position.

Each writer saves the same windows at rows that differ from batch positions and
state slots, into scratch whose rows sit a whole request entry apart (the last
past 2**31 elements), bitwise equal to its positional output into compact
scratch. A padded sequence writes the sink row 0, and the rows no sequence names
stay untouched. A captured writer reads, on replay, the rows its buffer then
holds.
"""

import math
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=90, stage="base-a-jit-kernel-unit", runner_config="amd")

hopper_or_blackwell = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="Requires a Hopper or Blackwell GPU",
)

W = 4
# Sequence 0 writes row 3, sequence 1 row 1; sequence 2 is padding on the sink.
UNITS = (3, 1, 0)
LIVE = 2
SCRATCH_ROWS = 4


def _skip_without_memory(gib):
    if torch.cuda.mem_get_info()[0] < gib * 2**30:
        pytest.skip(f"needs {gib} GiB of free device memory")


def _scratch(inner, dtype, far):
    """[SCRATCH_ROWS, *inner] zeros whose rows are a whole entry apart: the last
    row starts past 2**31 elements when ``far``. Rows stay 16-byte aligned."""
    n = math.prod(inner)
    entry = (2**31 // (SCRATCH_ROWS - 1) // n + 1) * n if far else n + 64
    raw = torch.zeros(SCRATCH_ROWS * entry, dtype=dtype, device="cuda")
    scratch = raw.as_strided(
        (SCRATCH_ROWS, *inner), (entry, *torch.empty(inner).stride())
    )
    assert not far or (SCRATCH_ROWS - 1) * scratch.stride(0) > 2**31
    return scratch


def _rows(units=UNITS):
    return torch.tensor(units, dtype=torch.int32, device="cuda")


def _assert_rows(scratch, compact, units=UNITS):
    for seq in range(LIVE):
        assert torch.equal(scratch[units[seq]], compact[seq]), seq
    for row in set(range(1, SCRATCH_ROWS)) - set(units):
        assert not scratch[row].any(), row


def _bits_equal(a, b):
    a, b = a.contiguous(), b.contiguous()
    return a.dtype == b.dtype and torch.equal(a.view(torch.uint8), b.view(torch.uint8))


# --- Inkling: save_intermediate_conv_windows (Triton) -------------------------


def _v1_triton_inputs(seed):
    torch.manual_seed(seed)
    batch, steps, d = 3, 4, 256
    cache = torch.randn(8, W - 1, d, device="cuda").bfloat16()
    hidden = torch.randn(batch, steps, d, device="cuda").bfloat16()
    slots = torch.tensor([5, 2, 0], dtype=torch.int32, device="cuda")
    return cache, hidden, slots


@pytest.mark.parametrize("far", [False, True])
def test_v1_triton_writer(far):
    from sglang.kernels.ops.mamba.inkling_sconv_triton import (
        save_intermediate_conv_windows,
    )

    _skip_without_memory(8 if far else 1)
    cache, hidden, slots = _v1_triton_inputs(0)
    batch, steps, d = hidden.shape
    compact = torch.zeros(batch, steps, W - 1, d, device="cuda").bfloat16()
    save_intermediate_conv_windows(cache, hidden, slots, compact, batch, steps)
    scratch = _scratch((steps, W - 1, d), torch.bfloat16, far)
    save_intermediate_conv_windows(
        cache, hidden, slots, scratch, batch, steps, out_rows=_rows()
    )
    _assert_rows(scratch, compact)


def test_v1_triton_writer_replays_its_rows():
    from sglang.kernels.ops.mamba.inkling_sconv_triton import (
        save_intermediate_conv_windows,
    )

    cache, hidden, slots = _v1_triton_inputs(1)
    batch, steps, d = hidden.shape
    rows = _rows()
    scratch = _scratch((steps, W - 1, d), torch.bfloat16, far=False)

    def write():
        save_intermediate_conv_windows(
            cache, hidden, slots, scratch, batch, steps, out_rows=rows
        )

    write()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        write()
    replayed = (2, 3, 0)
    rows.copy_(_rows(replayed))
    hidden.copy_(torch.randn_like(hidden))
    scratch.zero_()
    graph.replay()
    compact = torch.zeros(batch, steps, W - 1, d, device="cuda").bfloat16()
    save_intermediate_conv_windows(cache, hidden, slots, compact, batch, steps)
    _assert_rows(scratch, compact, replayed)


# --- Inkling: the fused attention prologue's verify (CUDA) --------------------


def _v1_prologue_verify(k_inter, v_inter, inter_rows=None, seed=2):
    from sglang.kernels.ops.attention.inkling_attn_prologue import (
        inkling_attn_prologue_verify,
    )

    torch.manual_seed(seed)
    batch, steps, dq, dkv, head = 3, 4, 2048, 256, 128
    tokens = batch * steps
    qkvr = torch.randn(tokens, dq + 2 * dkv + 64, device="cuda").bfloat16()
    k_cache = torch.randn(16, W - 1, dkv, device="cuda").bfloat16()
    v_cache = torch.randn(16, W - 1, dkv, device="cuda").bfloat16()
    slots = torch.tensor([5, 2, 0], dtype=torch.int32, device="cuda")
    mask = torch.tensor([True, False, True], device="cuda")
    kw = (torch.randn(dkv, W, device="cuda") * 0.3).bfloat16()
    vw = (torch.randn(dkv, W, device="cuda") * 0.3).bfloat16()
    qg = torch.randn(head, device="cuda").bfloat16()
    kg = torch.randn(head, device="cuda").bfloat16()
    loc = torch.arange(tokens, device="cuda", dtype=torch.int64) * 3 + 1
    k_buf = torch.zeros(64, dkv // head, head, device="cuda").bfloat16()
    v_buf = torch.zeros_like(k_buf)
    q, k, v, _ = inkling_attn_prologue_verify(
        qkvr, k_cache, v_cache, slots, mask, kw, vw, k_inter, v_inter, qg, kg,
        1e-6, loc, k_buf, v_buf, 0, dq, dq + dkv, dq, dkv, steps,
        inter_rows=inter_rows,
    )  # fmt: skip
    return q, k, v, k_buf, v_buf


@pytest.mark.parametrize("far", [False, True])
def test_v1_prologue_writer(far):
    _skip_without_memory(14 if far else 1)
    inner = (4, W - 1, 256)
    compact = [torch.zeros(3, *inner, device="cuda").bfloat16() for _ in range(2)]
    expected = _v1_prologue_verify(*compact)
    scratch = [_scratch(inner, torch.bfloat16, far) for _ in range(2)]
    actual = _v1_prologue_verify(*scratch, inter_rows=_rows())
    for a, b in zip(actual, expected):
        assert torch.equal(a, b)
    for s, c in zip(scratch, compact):
        _assert_rows(s, c)


def test_v1_prologue_rejects_unaligned_windows():
    """The vectorized window stores need 16-byte rows; the caller's predicate
    keeps other layouts on the unfused convolutions."""
    inner = (4, W - 1, 256)
    entry = math.prod(inner) + 4  # an 8-byte row pitch
    raw = torch.zeros(SCRATCH_ROWS * entry, device="cuda").bfloat16()
    windows = [
        raw.as_strided((SCRATCH_ROWS, *inner), (entry, *torch.empty(inner).stride()))
        for _ in range(2)
    ]
    with pytest.raises(Exception, match="16B"):
        _v1_prologue_verify(*windows, inter_rows=_rows())


def test_window_alignment_predicate():
    from sglang.srt.layers.attention.linear.inkling_sconv_backend import (
        InklingShortConvAttnBackend,
    )

    inner = (4, W - 1, 256)
    aligned = _scratch(inner, torch.bfloat16, far=False)
    raw = torch.zeros(2 * SCRATCH_ROWS * math.prod(inner), device="cuda").bfloat16()
    cases = {
        "aligned": (aligned, True),
        "offset base": (
            raw[4 : 4 + SCRATCH_ROWS * math.prod(inner)].view(SCRATCH_ROWS, *inner),
            False,
        ),
        "odd pitch": (
            raw.as_strided(
                (SCRATCH_ROWS, *inner),
                (math.prod(inner) + 4, *torch.empty(inner).stride()),
            ),
            False,
        ),
    }
    for name, (window, expected) in cases.items():
        backend = InklingShortConvAttnBackend.__new__(InklingShortConvAttnBackend)
        backend._mamba_alignment_cache = {}
        # One stream holding an aligned layer, then the case's layer.
        backend._mamba_cache = SimpleNamespace(
            intermediate_conv_window=[[aligned, window]]
        )
        assert backend.sconv_intermediate_windows_aligned(16) is expected, name
        assert backend.sconv_intermediate_windows_aligned(2) is True, name


# --- Inkling2: the routed sconv epilogue and the attention prologue -----------


def _cuda_taken(monkeypatch, module, name):
    taken = []
    real = getattr(module, name)

    def record(*args, **kwargs):
        taken.append(real(*args, **kwargs))
        return taken[-1]

    monkeypatch.setattr(module, name, record)
    return taken


def _inkling2_sconv_case(seed):
    torch.manual_seed(seed)
    seqs, steps, hidden = 3, 8, 4608
    tokens = seqs * steps
    meta = {
        "safe_idx": torch.tensor([5, 2, 0], device="cuda"),
        # Inkling2 saves windows of pooled sequences only.
        "cache_mask": torch.ones(3, 1, 1, dtype=torch.bool, device="cuda"),
        "cu": torch.arange(0, tokens + 1, steps, device="cuda"),
        "si": torch.arange(seqs, device="cuda", dtype=torch.int32).repeat_interleave(
            steps
        ),
    }
    return SimpleNamespace(
        steps=steps,
        hidden=hidden,
        meta=meta,
        rows=torch.randn(tokens, hidden, device="cuda").bfloat16(),
        weight=torch.randn(hidden, 1, W, device="cuda")[:, 0],
        cache=torch.randn(8, W - 1, hidden, device="cuda").bfloat16(),
        attention=torch.randn(tokens, hidden, device="cuda").bfloat16(),
        partial=torch.randn(tokens, hidden, device="cuda").bfloat16(),
    )


def _inkling2_sconv(case, window, window_rows=None):
    from sglang.kernels.ops.mamba.inkling2_sconv import routed_sconv_epilogue

    return routed_sconv_epilogue(
        case.rows, None, 0, case.weight, case.cache, case.meta, case.attention,
        case.partial, window=window, window_rows=window_rows,
    )  # fmt: skip


@hopper_or_blackwell
@pytest.mark.parametrize("cuda", [True, False])
@pytest.mark.parametrize("far", [False, True])
def test_inkling2_sconv_writer(monkeypatch, cuda, far):
    from sglang.kernels.ops.mamba import inkling2_sconv as sconv

    _skip_without_memory(8 if far else 1)
    if cuda:
        taken = _cuda_taken(monkeypatch, sconv, "_cuda_sconv")
    else:
        monkeypatch.setattr(sconv, "_cuda_sconv", lambda *a, **k: False)
    case = _inkling2_sconv_case(3)
    inner = (case.steps, W - 1, case.hidden)
    compact = torch.zeros(3, *inner, device="cuda").bfloat16()
    expected = _inkling2_sconv(case, compact)
    scratch = _scratch(inner, torch.bfloat16, far)
    actual = _inkling2_sconv(case, scratch, _rows())
    assert _bits_equal(actual, expected)
    _assert_rows(scratch, compact)
    if cuda:
        assert taken == [True, True]


@hopper_or_blackwell
def test_inkling2_sconv_writer_replays_its_rows(monkeypatch):
    from sglang.kernels.ops.mamba import inkling2_sconv as sconv

    taken = _cuda_taken(monkeypatch, sconv, "_cuda_sconv")
    case = _inkling2_sconv_case(4)
    inner = (case.steps, W - 1, case.hidden)
    rows = _rows()
    scratch = _scratch(inner, torch.bfloat16, far=False)
    _inkling2_sconv(case, scratch, rows)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _inkling2_sconv(case, scratch, rows)
    replayed = (2, 3, 0)
    rows.copy_(_rows(replayed))
    case.rows.copy_(torch.randn_like(case.rows))
    scratch.zero_()
    graph.replay()
    compact = torch.zeros(3, *inner, device="cuda").bfloat16()
    _inkling2_sconv(case, compact)
    _assert_rows(scratch, compact, replayed)
    assert all(taken)


def _inkling2_prologue(windows, window_rows=None, seed=5):
    from sglang.kernels.ops.attention import inkling2_attn_prologue as P

    torch.manual_seed(seed)
    m, steps, D, DR, H, KVH = 3, 8, 128, 16, 6, 1
    tokens = m * steps
    sizes = [H * D, KVH * D, KVH * D, H * DR]
    proj = (torch.randn(tokens, sum(sizes) + 8, device="cuda") * 3).bfloat16()
    q, k, v, r = proj[:, : sum(sizes)].split(sizes, dim=1)
    meta = {
        "safe_idx": torch.tensor([5, 2, 0], device="cuda"),
        # Inkling2 saves windows of pooled sequences only.
        "cache_mask": torch.ones(3, 1, 1, dtype=torch.bool, device="cuda"),
        "cu": torch.arange(0, tokens + 1, steps, device="cuda"),
        "si": torch.arange(m, device="cuda", dtype=torch.int32).repeat_interleave(
            steps
        ),
    }
    kw = torch.randn(KVH * D, 1, W, device="cuda")[:, 0].bfloat16()
    vw = torch.randn(KVH * D, 1, W, device="cuda")[:, 0].bfloat16()
    kc = torch.randn(8, W - 1, KVH * D, device="cuda").bfloat16()
    vc = torch.randn(8, W - 1, KVH * D, device="cuda").bfloat16()
    q_scale = (torch.rand(H, D, device="cuda") * 2).bfloat16()
    r_scale = (torch.rand(H, DR, device="cuda") * 2).bfloat16()
    rel_proj = (torch.randn(DR, 1024, device="cuda") * 3).bfloat16()
    out = P.attention_prologue(
        q, k, v, r, H, KVH, DR, 6, kw, vw, kc, vc, meta, q_scale, r_scale,
        rel_proj, None, True, 22.627416997969522, 8.0, 1e-6, 1e-6,
        tau_floor=128000, tau_alpha=0.1, verify_windows=tuple(windows),
        verify_window_rows=window_rows,
    )  # fmt: skip
    return (*out, kc, vc)


@hopper_or_blackwell
@pytest.mark.parametrize("cuda", [True, False])
@pytest.mark.parametrize("far", [False, True])
def test_inkling2_prologue_writer(monkeypatch, cuda, far):
    from sglang.kernels.ops.attention import inkling2_attn_prologue as P

    _skip_without_memory(14 if far else 1)
    if cuda:
        taken = _cuda_taken(monkeypatch, P, "_cuda_prologue")
    else:
        monkeypatch.setattr(P, "_cuda_prologue", lambda *a, **k: False)
    inner = (8, W - 1, 128)
    compact = [torch.zeros(3, *inner, device="cuda").bfloat16() for _ in range(2)]
    expected = _inkling2_prologue(compact)
    scratch = [_scratch(inner, torch.bfloat16, far) for _ in range(2)]
    actual = _inkling2_prologue(scratch, _rows())
    for name, a, b in zip(("q", "k", "v", "rel", "kc", "vc"), actual, expected):
        assert _bits_equal(a, b), name
    for s, c in zip(scratch, compact):
        _assert_rows(s, c)
    if cuda:
        assert taken == [True, True]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
