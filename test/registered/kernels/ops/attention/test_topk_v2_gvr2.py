"""DSV4 C4 decode top-k through FlashInfer's gvr_2: ``select_topk_v2_gvr2`` and
``topk_transform_paged_v2(use_gvr2=True)`` on sm_100."""

from __future__ import annotations

import math
import sys

import pytest
import torch
from test_topk_v2 import _assert_topk_values, _invert, _make_page_table

from sglang.kernels.ops.attention.dsv4.topk import (
    TOPK_V2_GVR2_MIN_ROWS,
    plan_topk_v2,
    select_topk_v2_gvr2,
    topk_transform_paged_v2,
    topk_v2_supports_gvr2,
)
from sglang.srt.layers.attention.graph_variants import (
    C4_TOPK_GVR2,
    C4_TOPK_V2,
    C4TopKGraphVariants,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

PAGE_SIZE = 64
TOPK = 512
FULL_WIDTH = 262144

requires_gvr2 = pytest.mark.skipif(
    not torch.cuda.is_available() or not topk_v2_supports_gvr2(),
    reason="needs sm_100 and FlashInfer's gvr_2",
)


@pytest.fixture
def gvr_calls(monkeypatch):
    """Score widths of the gvr_2 launches the operator makes."""
    import flashinfer

    calls = []
    real = flashinfer.top_k_varlen

    def counted(logits, *args, **kwargs):
        calls.append(logits.shape[1])
        return real(logits, *args, **kwargs)

    monkeypatch.setattr(flashinfer, "top_k_varlen", counted)
    return calls


def _check(scores, lengths, out, inv):
    for r in range(scores.shape[0]):
        n = int(lengths[r])
        row = out[r].cpu().tolist()
        if n <= TOPK:
            assert sorted(_invert(row, inv[r])) == list(range(n)), r
            assert row[n:] == [-1] * (TOPK - n), r
            continue
        cols = torch.tensor(_invert(row, inv[r]))
        _assert_topk_values(scores[r, :n], cols, TOPK)


def _batch(lengths, width=FULL_WIDTH, ties=False, seed=0):
    torch.manual_seed(seed)
    rows = len(lengths)
    scores = torch.randn(rows, width, device="cuda")
    if ties:
        scores = torch.floor(scores * 2.0) / 2.0
    lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    # columns past a row's length must never be selected
    past = torch.arange(width, device="cuda")[None] >= lens[:, None]
    scores.masked_fill_(past, 1e30)
    pt, inv = _make_page_table(rows, width // PAGE_SIZE, "perm", "cuda", per_row=True)
    out = torch.full((rows, TOPK), -2, dtype=torch.int32, device="cuda")
    return scores, lens, pt, inv, out


def test_select_gvr2_needs_supported_flashinfer(monkeypatch) -> None:
    import sglang.kernels.ops.attention.dsv4.topk as topk_ops

    monkeypatch.setattr(topk_ops, "topk_v2_supports_gvr2", lambda: False)
    for rows, max_len in [(34, 4096), (128, 65536), (256, 262144)]:
        assert not select_topk_v2_gvr2(rows, max_len, rows * max_len)


def test_gvr2_gated_on_flashinfer_version(monkeypatch) -> None:
    """Only the version differs: a stub FlashInfer with paged gvr_2 on sm_100."""
    import types

    import sglang.kernels.ops.attention.dsv4.topk as topk_ops

    def top_k_varlen(logits, lengths, k, *, page_table=None, backend=None):
        raise AssertionError("not called")

    top_k_varlen.is_backend_supported = lambda backend, cc: backend == "gvr_2"
    flashinfer = types.ModuleType("flashinfer")
    flashinfer.top_k_varlen = top_k_varlen
    cute_dsl = types.ModuleType("flashinfer.cute_dsl")
    cute_dsl.is_cute_dsl_available = lambda: True
    monkeypatch.setitem(sys.modules, "flashinfer", flashinfer)
    monkeypatch.setitem(sys.modules, "flashinfer.cute_dsl", cute_dsl)
    sm100 = types.SimpleNamespace(is_sm=lambda major, minor: (major, minor) == (10, 0))
    monkeypatch.setattr(
        topk_ops, "current_arch", lambda: types.SimpleNamespace(cuda=sm100)
    )
    monkeypatch.setattr(topk_ops, "is_xpu", lambda: False)
    monkeypatch.setattr(topk_ops, "is_hip_runtime", lambda: False)
    monkeypatch.setattr(topk_ops.envs.SGLANG_TOPK_V2_MODE, "get", lambda: 0)

    supports = topk_ops.topk_v2_supports_gvr2.__wrapped__  # uncached
    for version, want in [
        ("0.0.0+unknown", False),
        ("0.7.8", False),
        (f"{topk_ops._GVR2_MIN_FLASHINFER}rc1", False),
        (topk_ops._GVR2_MIN_FLASHINFER, True),
        (f"{topk_ops._GVR2_MIN_FLASHINFER}+cu13", True),
    ]:
        flashinfer.__version__ = version
        assert supports() is want, version
    for version in ("not a version", None):
        flashinfer.__version__ = version
        assert supports() is False, version
    del flashinfer.__version__
    assert supports() is False


def test_select_gvr2(monkeypatch) -> None:
    import sglang.kernels.ops.attention.dsv4.topk as topk_ops

    monkeypatch.setattr(topk_ops, "topk_v2_supports_gvr2", lambda: True)
    rows = TOPK_V2_GVR2_MIN_ROWS
    assert not select_topk_v2_gvr2(rows - 1, 131072, (rows - 1) * 131072)
    assert select_topk_v2_gvr2(rows, 131072, rows * 131072)
    # short rows, any row count from 34
    assert select_topk_v2_gvr2(rows, 4096, rows * 4096)
    assert select_topk_v2_gvr2(64, 16384, 64 * 16384)
    assert select_topk_v2_gvr2(64, 32768, 8 * 32768 + 56 * 2048)
    # a few rows past 64K among short ones stay on v2's clusters
    assert not select_topk_v2_gvr2(128, 262144, 262144 + 127 * 4096)
    assert not select_topk_v2_gvr2(128, 262144, 32 * 262144 + 96 * 4096)
    assert select_topk_v2_gvr2(128, 65536, 16 * 65536 + 112 * 4096)
    assert select_topk_v2_gvr2(128, 262144, 128 * 140000)
    # boundaries: the 65536-column long row and the 0.4 fill
    assert select_topk_v2_gvr2(128, 65536, 65536 + 127 * 1024)
    assert not select_topk_v2_gvr2(128, 65537, 65537 + 127 * 1024)
    # up to 74 rows with the longest in (16K, 25K] stay on v2
    assert select_topk_v2_gvr2(rows, 16384, rows * 16384)
    assert not select_topk_v2_gvr2(rows, 16385, rows * 16385)
    assert not select_topk_v2_gvr2(74, 25600, 74 * 25600)
    assert select_topk_v2_gvr2(74, 25601, 74 * 25601)
    assert select_topk_v2_gvr2(75, 20480, 75 * 20480)
    fill = math.ceil(0.4 * 262144 * 128)
    assert select_topk_v2_gvr2(128, 262144, fill)
    assert not select_topk_v2_gvr2(128, 262144, fill - 1)


def test_graph_variant_selects_from_host_lengths() -> None:
    variants = C4TopKGraphVariants(compress_ratio=4)
    assert variants.capture_labels == (C4_TOPK_V2, C4_TOPK_GVR2)
    rows = TOPK_V2_GVR2_MIN_ROWS
    assert variants.variant_batch_sizes([1, rows - 1, rows, 160]) == {rows, 160}

    class Batch:
        seq_lens_cpu = None
        max_seq_len_host = None
        sum_seq_len_host = None
        batch_size = 0

    batch = Batch()
    assert variants.select(batch) == C4_TOPK_V2
    batch.seq_lens_cpu = torch.full((rows - 1,), 4 * 131072)
    assert variants.select(batch) == C4_TOPK_V2
    want = C4_TOPK_GVR2 if topk_v2_supports_gvr2() else C4_TOPK_V2
    batch.seq_lens_cpu = torch.full((rows,), 4 * 131072)
    assert variants.select(batch) == want
    # plain decode never reads the spec-decoding host estimates
    batch.seq_lens_cpu = None
    batch.batch_size = rows
    batch.max_seq_len_host = 4 * 131072
    batch.sum_seq_len_host = rows * 4 * 131072
    assert variants.select(batch) == C4_TOPK_V2


def test_graph_variant_selects_for_target_verify() -> None:
    """Fixed-width verify: request i ranks d rows of seq_lens[i] + 1 .. + d
    tokens; without the CPU mirror the scheduler's estimates decide."""
    d = 4
    variants = C4TopKGraphVariants(compress_ratio=4, verify_tokens=d)
    assert variants.rows_per_request == d
    reqs = -(-TOPK_V2_GVR2_MIN_ROWS // d)
    assert variants.variant_batch_sizes([1, reqs - 1, reqs, 64]) == {reqs, 64}

    class Batch:
        seq_lens_cpu = None
        max_seq_len_host = None
        sum_seq_len_host = None
        batch_size = 0

    batch = Batch()
    assert variants.select(batch) == C4_TOPK_V2
    want = C4_TOPK_GVR2 if topk_v2_supports_gvr2() else C4_TOPK_V2
    batch.seq_lens_cpu = torch.full((reqs,), 4 * 131072 - d)
    assert variants.select(batch) == want
    # too few rows: reqs - 1 requests are 4 * (reqs - 1) < MIN_ROWS rows
    batch.seq_lens_cpu = torch.full((reqs - 1,), 4 * 131072 - d)
    assert variants.select(batch) == C4_TOPK_V2
    # without the mirror: the host estimates of the final lengths and their sum
    batch.seq_lens_cpu = None
    batch.batch_size = reqs
    batch.max_seq_len_host = 4 * 131072
    batch.sum_seq_len_host = reqs * 4 * 131072
    assert variants.select(batch) == want
    # one long request among short ones
    batch.sum_seq_len_host = 4 * 262144 + (reqs - 1) * 4096
    batch.max_seq_len_host = 4 * 262144
    assert variants.select(batch) == C4_TOPK_V2
    batch.sum_seq_len_host = None
    assert variants.select(batch) == C4_TOPK_V2


def _backend(**overrides):
    from types import SimpleNamespace

    from sglang.srt.model_executor.forward_mode import ForwardMode

    fields = dict(
        is_draft_runner=False,
        speculative_num_draft_tokens=4,
        has_c4=True,
        index_topk=512,
        hisparse_coordinator=None,
        dsa_topk_backend=SimpleNamespace(should_use_topk_v2=lambda: True),
    )
    fields.update(overrides)
    return SimpleNamespace(**fields), ForwardMode


@pytest.mark.parametrize(
    "case",
    [
        "decode",
        "verify",
        "ragged_verify",
        "draft_runner",
        "verify_width",
        "multi_token_decode",
        "no_c4",
        "topk_2048",
        "hisparse",
        "indexer_capturer",
        "deterministic",
        "no_topk_v2",
        "no_gvr2",
    ],
)
def test_decode_graph_variants_gating(case, monkeypatch) -> None:
    """The backend offers the gvr_2 graph only where every decode or fixed-width
    verify caller of the C4 top-k can take it."""
    from types import SimpleNamespace

    import sglang.kernels.ops.attention.dsv4.topk as topk_ops
    import sglang.srt.layers.attention.deepseek_v4_backend as backend_mod
    import sglang.srt.speculative.ragged_verify as ragged_verify
    import sglang.srt.state_capturer.indexer_topk as indexer_topk

    overrides = {
        "draft_runner": dict(is_draft_runner=True),
        "no_c4": dict(has_c4=False),
        "topk_2048": dict(index_topk=2048),
        "hisparse": dict(hisparse_coordinator=object()),
        "no_topk_v2": dict(
            dsa_topk_backend=SimpleNamespace(should_use_topk_v2=lambda: False)
        ),
    }.get(case, {})
    backend, ForwardMode = _backend(**overrides)
    monkeypatch.setattr(topk_ops, "topk_v2_supports_gvr2", lambda: case != "no_gvr2")
    monkeypatch.setattr(
        indexer_topk,
        "get_global_indexer_capturer",
        lambda: object() if case == "indexer_capturer" else None,
    )
    monkeypatch.setattr(
        ragged_verify,
        "ragged_verify_compact_enabled",
        lambda: case == "ragged_verify",
    )
    deterministic = case == "deterministic"
    monkeypatch.setattr(
        backend_mod,
        "get_exec",
        lambda: SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=deterministic)
        ),
    )
    if case in ("verify", "ragged_verify", "draft_runner", "verify_width"):
        mode, width = ForwardMode.TARGET_VERIFY, 3 if case == "verify_width" else 4
    else:
        mode, width = ForwardMode.DECODE, 2 if case == "multi_token_decode" else 1
    variants = backend_mod.DeepseekV4AttnBackend.get_decode_graph_variants(
        backend, mode, width
    )
    if case == "decode":
        assert variants == C4TopKGraphVariants(compress_ratio=4)
    elif case == "verify":
        assert variants == C4TopKGraphVariants(compress_ratio=4, verify_tokens=4)
    else:
        assert variants is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("use_gvr2", [False, True])
def test_paged_indexer_metadata_plans_only_for_v2(use_gvr2) -> None:
    """The gvr_2 graph's indexer metadata carries no v2 plan."""
    from sglang.srt.layers.attention.dsv4.metadata import PagedIndexerMetadata

    rows = 64
    lens = torch.full((rows,), 4096, dtype=torch.int32, device="cuda")
    page_table = torch.zeros((rows, 64), dtype=torch.int32, device="cuda")
    metadata = PagedIndexerMetadata(
        page_size=256,
        compressed_page_size=64,
        page_table=page_table,
        compressed_seq_lens=lens,
        use_topk_v2=True,
        topk_use_gvr2=use_gvr2,
    )
    assert metadata.topk_use_gvr2 == use_gvr2
    assert (metadata.topk_metadata is None) == use_gvr2


@requires_gvr2
@pytest.mark.parametrize("ties", [False, True])
@pytest.mark.parametrize(
    "lengths",
    [
        [131072 - 7 * i for i in range(64)],
        [262144] * 128,
        [0, 1, 2, 511, 512, 513, 2049, 65536, 131071, 131072] * 8,
        [131072 - (i * 37) % 64 for i in range(96)],
        # target verify rows, 4 per request: (seq_len + j) // 4, j = 1..4
        [(4 * 131072 - 4 * (i // 4 % 3) - 4 + i % 4 + 1) // 4 for i in range(144)],
        # one long row among short ones (v2's case, exact either way)
        [262144] + [4096] * 127,
    ],
    ids=[
        "b64_128K",
        "b128_full",
        "short_rows",
        "partial_pages",
        "verify_rows",
        "outlier",
    ],
)
@torch.inference_mode()
def test_gvr2_matches_v2_contract(lengths, ties, gvr_calls) -> None:
    scores, lens, pt, inv, out = _batch(lengths, ties=ties)
    topk_transform_paged_v2(
        scores, lens, pt, out, PAGE_SIZE, plan_topk_v2(lens), use_gvr2=True
    )
    assert gvr_calls == [FULL_WIDTH]
    _check(scores, lens, out, inv)


@requires_gvr2
@pytest.mark.parametrize("case", ["raw_out", "deterministic", "strided_table"])
@torch.inference_mode()
def test_gvr2_ignored_where_unsupported(case, gvr_calls) -> None:
    """Calls gvr_2 cannot serve keep the v2 kernels."""
    lengths = [200000] * 64
    scores, lens, pt, inv, out = _batch(lengths)
    raw, kwargs = None, {}
    if case == "raw_out":
        raw = torch.full_like(out, -2)
    elif case == "deterministic":
        kwargs["deterministic"] = True
    elif case == "strided_table":
        pt = torch.cat([pt, pt], dim=1)[:, : pt.shape[1]]
    topk_transform_paged_v2(
        scores,
        lens,
        pt,
        out,
        PAGE_SIZE,
        plan_topk_v2(lens),
        raw,
        use_gvr2=True,
        **kwargs,
    )
    assert gvr_calls == []
    _check(scores, lens, out, inv)
    if raw is not None:
        for r in range(4):
            _assert_topk_values(scores[r, :200000], raw[r], TOPK)


@requires_gvr2
@torch.inference_mode()
def test_gvr2_without_plan(gvr_calls) -> None:
    """gvr_2 decode metadata carries no plan; a call that falls back plans itself."""
    scores, lens, pt, inv, out = _batch([150000] * 64)
    topk_transform_paged_v2(scores, lens, pt, out, PAGE_SIZE, None, use_gvr2=True)
    assert gvr_calls == [FULL_WIDTH]
    _check(scores, lens, out, inv)
    out.fill_(-2)
    raw = torch.full_like(out, -2)
    topk_transform_paged_v2(scores, lens, pt, out, PAGE_SIZE, None, raw, use_gvr2=True)
    assert gvr_calls == [FULL_WIDTH]
    _check(scores, lens, out, inv)
    for r in range(scores.shape[0]):
        _assert_topk_values(scores[r, :150000], raw[r], TOPK)


@requires_gvr2
@torch.inference_mode()
def test_gvr2_under_cuda_graph_replay() -> None:
    """Captured once; replays see short, long and mixed lengths, new scores and
    page tables, and repeated replays on one input select the same set."""
    rows = 128
    scores, lens, pt, inv, out = _batch([FULL_WIDTH] * rows)
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())

    def call():
        topk_transform_paged_v2(scores, lens, pt, out, PAGE_SIZE, None, use_gvr2=True)

    lens.fill_(1)  # the decode graph runner warms up and captures with length 1
    with torch.cuda.stream(stream):
        call()  # gvr_2 compiles its geometry eagerly on the capturing stream
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        call()
    cases = [
        [4096 - 13 * i for i in range(rows)],
        [FULL_WIDTH - 977 * (i % 50) for i in range(rows)],
        [FULL_WIDTH if i % 16 == 0 else 1 + 251 * i for i in range(rows)],
    ]
    for seed, lengths in enumerate(cases):
        new = _batch(lengths, seed=seed + 1)
        for dst, src in zip((scores, lens, pt), new[:3]):
            dst.copy_(src)
        graph.replay()
        torch.cuda.synchronize()
        _check(scores, lens, out, new[3])
        first = out.sort(1).values.clone()
        for _ in range(5):
            graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out.sort(1).values, first)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
