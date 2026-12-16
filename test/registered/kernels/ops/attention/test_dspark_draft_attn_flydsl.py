"""ROCm gfx950: the FlyDSL DSpark draft attention against the Triton extend kernel the
triton draft backend runs today (same rail, BF16 dots), eager and under graph replay.

``python test_dspark_draft_attn_flydsl.py --bench`` also times both per call
(graph replay of 5 layers, the draft's shape) for the decision to A/B end to end.
"""

import argparse
import sys

import pytest
import torch

from sglang.kernels.ops.attention import dspark_draft_attn_flydsl as F
from sglang.kernels.ops.attention.dspark_draft_attn_flydsl import (
    verify_gqa_draft_fwd_flydsl,
)
from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci

# backend-specific: the kernel is gfx950 only (MI35x runners)
register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(
    not (is_hip() and is_gfx95_supported()), reason="ROCm gfx950 kernel"
)

H_Q, H_KV, D = 12, 2, 64
WINDOW_LEFT = 2047
FP8 = torch.float8_e4m3fn


def _problem(rail_lens, rows, *, fp8, idx_dtype=torch.int64, seed=0):
    torch.manual_seed(seed)
    dev = "cuda"
    bs = len(rail_lens)
    pool = max(sum(rail_lens) + 64, 4096)
    q = torch.randn(bs * rows, H_Q, D, dtype=torch.bfloat16, device=dev)
    ke = torch.randn(bs * rows, H_KV, D, dtype=torch.bfloat16, device=dev)
    ve = torch.randn(bs * rows, H_KV, D, dtype=torch.bfloat16, device=dev)
    kb = torch.randn(pool, H_KV, D, dtype=torch.bfloat16, device=dev) * 0.5
    vb = torch.randn(pool, H_KV, D, dtype=torch.bfloat16, device=dev) * 0.5
    if fp8:
        kb, vb = kb.to(FP8), vb.to(FP8)
    qo = torch.arange(bs + 1, dtype=idx_dtype, device=dev) * rows
    kvp = torch.tensor(
        [0] + torch.tensor(rail_lens).cumsum(0).tolist(), dtype=idx_dtype, device=dev
    )
    # Shuffled slots: the rail is a gather, not a contiguous range.
    kvi = torch.randperm(pool, device=dev)[: max(sum(rail_lens), 1)].to(idx_dtype)
    return dict(q=q, ke=ke, ve=ve, kb=kb, vb=vb, qo=qo, kvp=kvp, kvi=kvi, rows=rows)


def _triton(p, o):
    extend_attention_fwd(
        p["q"], p["ke"], p["ve"], o, p["kb"], p["vb"], p["qo"], p["kvp"], p["kvi"],
        None, True, None, p["rows"], 1.0, 1.0, D**-0.5,
        sliding_window_size=WINDOW_LEFT, bf16_dot=True,
    )  # fmt: skip


def _flydsl(p, o, max_bs=None):
    return verify_gqa_draft_fwd_flydsl(
        p["q"], p["ke"], p["ve"], o, p["kb"], p["vb"], p["qo"], p["kvp"], p["kvi"],
        None, True, None, p["rows"], 1.0, 1.0, D**-0.5,
        sliding_window_size=WINDOW_LEFT, max_bs=max_bs, bf16_dot=True,
    )  # fmt: skip


CASES = [
    ([0, 1, 17, 64, 2046, 2047], 7),
    ([2047] * 8, 7),
    ([5, 2047, 300], 5),
    ([2047] * 48, 4),
    ([2047, 1000] * 35, 4),
    ([15, 16, 17, 31, 32, 33], 8),
    ([2047], 16),
]


@pytest.mark.parametrize("fp8", [True, False])
@pytest.mark.parametrize(("rail_lens", "rows"), CASES)
def test_matches_triton_extend(rail_lens, rows, fp8):
    p = _problem(rail_lens, rows, fp8=fp8)
    ref = torch.empty_like(p["q"])
    got = torch.full_like(p["q"], float("nan"))
    _triton(p, ref)
    assert _flydsl(p, got, max_bs=len(rail_lens) + 8)
    # Both use BF16 dots and fp32 softmax; split order and the bf16 P rounding differ.
    torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)
    assert (got.float() - ref.float()).abs().mean() < 2e-3


@pytest.mark.parametrize("idx_dtype", [torch.int32, torch.int64])
def test_index_dtypes(idx_dtype):
    p = _problem([2047, 33], 7, fp8=True, idx_dtype=idx_dtype)
    ref, got = torch.empty_like(p["q"]), torch.empty_like(p["q"])
    _triton(p, ref)
    assert _flydsl(p, got)
    torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)


def _capture(run):
    """Warm up (eager) and capture ``run`` on one side stream, as SGLang's graph
    runner does: the capture uses the partials its warmup reserved there."""
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    stream.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g, stream=stream):
        run()
    return g, stream


def _fused_qkv(p):
    """q / k / v as strided slices of one [tokens, (12 + 2 + 2) x 64] qkv tensor,
    as the backend passes them when the grouped-head verify is enabled."""
    qkv = torch.cat([p[n].flatten(1) for n in ("q", "ke", "ve")], dim=1)
    hq = H_Q * D
    return dict(
        p,
        q=qkv[:, :hq].view(-1, H_Q, D),
        ke=qkv[:, hq : hq + H_KV * D].view(-1, H_KV, D),
        ve=qkv[:, hq + H_KV * D :].view(-1, H_KV, D),
    )


@pytest.mark.parametrize("fp8", [True, False])
def test_strided_draft_kv_matches_triton(fp8):
    p = _problem([0, 17, 2047, 600], 7, fp8=fp8)
    s = _fused_qkv(p)
    assert not s["ke"].is_contiguous() and not s["ve"].is_contiguous()
    ref = torch.empty_like(p["q"])
    got = torch.full_like(p["q"], float("nan"))
    _triton(p, ref)
    assert _flydsl(s, got, max_bs=8)
    torch.testing.assert_close(got, ref, atol=2e-2, rtol=2e-2)


def test_graph_replay_matches_eager():
    """Captured with 1-key rails (as at graph capture), replayed on full windows."""
    p = _problem([2047] * 8, 7, fp8=True)
    full_kvp = p["kvp"].clone()
    p["kvp"].copy_(torch.arange(9, device="cuda", dtype=full_kvp.dtype))
    o = torch.empty_like(p["q"])

    def run():
        assert _flydsl(p, o, max_bs=16)

    g, _ = _capture(run)
    p["kvp"].copy_(full_kvp)
    g.replay()
    ref = torch.empty_like(p["q"])
    _triton(p, ref)
    torch.cuda.synchronize()
    torch.testing.assert_close(o, ref, atol=2e-2, rtol=2e-2)


def test_graph_replay_after_partials_growth(monkeypatch):
    """A graph captured before the partials grow (more rows per request) keeps
    writing its own pair on replay: nothing allocated after the growth is hit."""
    for name, empty in (
        ("_PARTIALS", {}),
        ("_PARTIALS_CAPTURED", set()),
        ("_RETIRED_PARTIALS", []),
    ):
        monkeypatch.setattr(F, name, empty)
    p = _problem([2047] * 4, 4, fp8=True)
    o = torch.empty_like(p["q"])

    def run():
        assert _flydsl(p, o, max_bs=4)

    g, stream = _capture(run)
    ws = (p["q"].device, stream.cuda_stream)
    old_pair = F._PARTIALS[ws]
    old = [t.numel() for t in old_pair]
    old_ptrs = [t.data_ptr() for t in old_pair]
    del old_pair
    p7 = _problem([2047] * 4, 7, fp8=True, seed=1)
    stream.wait_stream(torch.cuda.current_stream())  # p7 is built on the default stream
    with torch.cuda.stream(stream):  # grows the pair the graph was captured on
        assert _flydsl(p7, torch.empty_like(p7["q"]), max_bs=4)
    torch.cuda.synchronize()
    assert F._PARTIALS[ws][0].numel() > old[0] and len(F._RETIRED_PARTIALS) == 1
    # Same-size blocks: a freed old pair would be handed out here.
    # The captured pointers stay owned by the module ...
    assert [[t.data_ptr() for t in r] for r in F._RETIRED_PARTIALS] == [old_ptrs]
    # ... and same-size blocks on the capture stream (where a freed old pair would
    # be handed out again) are not the graph's.
    with torch.cuda.stream(stream):
        canaries = [torch.full((n,), float("nan"), device="cuda") for n in old]
    torch.cuda.synchronize()
    g.replay()
    ref = torch.empty_like(p["q"])
    _triton(p, ref)
    torch.cuda.synchronize()
    torch.testing.assert_close(o, ref, atol=2e-2, rtol=2e-2)
    assert all(c.isnan().all() for c in canaries)


def _bench(rail, bs_list, rows, fp8, layers=5, iters=200):
    print(f"rows={rows} fp8={fp8} rail={rail}; us per layer (graph replay of {layers})")
    for bs in bs_list:
        p = _problem([rail] * bs, rows, fp8=fp8)
        times = {}
        for name, fn in (("triton", _triton), ("flydsl", _flydsl)):
            outs = [torch.empty_like(p["q"]) for _ in range(layers)]

            def run(fn=fn, outs=outs):
                for o in outs:
                    assert fn(p, o) is not False, f"{name} refused bs={bs}"

            g, _ = _capture(run)
            for _ in range(10):
                g.replay()
            s, e = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            s.record()
            for _ in range(iters):
                g.replay()
            e.record()
            torch.cuda.synchronize()
            times[name] = s.elapsed_time(e) * 1e3 / iters / layers
        print(
            f"  bs={bs:3d} triton {times['triton']:7.1f}  flydsl {times['flydsl']:7.1f}"
            f"  saving/step(5 layers) {5 * (times['triton'] - times['flydsl']) / 1e3:.3f} ms"
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    a = ap.parse_args()
    if not a.bench:
        sys.exit(pytest.main([__file__, "-q"]))
    for rows, bs_list in (
        (7, [1, 2, 4, 6, 8, 12, 16, 24, 32]),
        (5, [40]),
        (4, [48, 56, 64, 70]),
    ):
        _bench(WINDOW_LEFT, bs_list, rows, fp8=True)
