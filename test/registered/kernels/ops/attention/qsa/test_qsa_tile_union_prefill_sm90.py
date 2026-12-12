"""The SM90 QSA tile-union prefill must compute what the Triton sparse prefill computes.

Every dispatch path (tiny direct call, Triton union attention with and without the
split over the union walk, CuTe union attention, the device-chosen per-row path) in
both K / V modes (the extend's own rows, KV-pool slots) is held against an fp32
attention over each row's selection: its error must stay within twice the Triton
kernels' error on the same inputs (or 2e-3), rows with one key must equal that key's V
bit for bit, and the persistent scratch must return to all-zero after every call.
Inputs follow the QSA index layout (``sglang.test.kernels.qsa_tile_union``).
"""

from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention.qsa_prefill import _tile_union_sm90_triton as tk
from sglang.kernels.ops.attention.qsa_prefill import tile_union_sm90 as tu
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.qsa_tile_union import (
    HKV,
    HQ,
    TOPK,
    D,
    kv_row,
)
from sglang.test.kernels.qsa_tile_union import qsa_batch as _batch
from sglang.test.kernels.qsa_tile_union import (
    reference,
    tile_union_plan,
    tile_union_run,
    triton_prefill,
)

register_cuda_ci(est_time=270, stage="base-b-kernel-unit", runner_config="1-gpu-large")

SCALE = 0.0625
MAX_TOKENS = 8192
MAX_CONTEXT = 262144

requires_sm90 = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0),
    reason="the kernels are SM90-only",
)
pytestmark = requires_sm90


@pytest.fixture(scope="module")
def prefill():
    """The scratch and the compiled kernels, built once per device like the backend does."""
    scratch = tu.tile_union_scratch(
        max_tokens=MAX_TOKENS,
        max_requests=128,
        max_context_tokens=MAX_CONTEXT,
        device=torch.device("cuda"),
    )
    cute_ready = tu.tile_union_cute_ready(scratch.bitmap.device)
    tu.tile_union_sm90_precompile(scratch=scratch)
    return SimpleNamespace(scratch=scratch, cute_ready=cute_ready)


def _plan(prefill, b):
    return tile_union_plan(b, prefill.scratch, prefill.cute_ready)


def _run(prefill, b, plan=None):
    return tile_union_run(b, prefill.scratch, plan or _plan(prefill, b), SCALE)


def _per_row_call(prefill, plan) -> bool:
    return not plan.direct and int(prefill.scratch.counter) * 2 >= plan.n_tiles


def _check(prefill, b, *, attn, per_row=False, sample=192):
    plan = _plan(prefill, b)
    assert (plan.attn or "direct") == attn, plan
    o = _run(prefill, b, plan)
    torch.cuda.synchronize()
    assert _per_row_call(prefill, plan) == per_row
    assert int(prefill.scratch.bitmap.count_nonzero()) == 0
    assert not o.isnan().any()
    gen = torch.Generator(device="cuda").manual_seed(0)
    rows = torch.randperm(b.T, generator=gen, device="cuda")[:sample]
    single = torch.nonzero((b.idx >= 0).sum(1) == 1).flatten()
    rows = torch.cat([rows, single[:64]]).unique()
    ref = reference(b, rows, SCALE)
    err = (o[rows].float() - ref).abs().max().item()
    err_triton = (triton_prefill(b, SCALE)[rows].float() - ref).abs().max().item()
    assert err <= max(2 * err_triton, 2e-3), (err, err_triton)
    if single.numel():
        key = b.idx[single, 0].long()
        req = torch.searchsorted(b.cu_q, single, right=True) - 1
        v_key = b.v[kv_row(b, req, key)]  # [n, HKV, D]
        assert torch.equal(o[single], v_key.repeat_interleave(HQ // HKV, dim=1))
    return o


# ---------------------------------------------------------------- dispatch paths


@pytest.mark.parametrize("slots", [False, True])
def test_tiny_extend_runs_the_direct_kernel(prefill, slots):
    _check(
        prefill,
        _batch(1, [(92, 92), (40, 200)] if slots else [(92, 92), (100, 100)]),
        attn="direct",
    )


@pytest.mark.parametrize("q_len", [1, 13, 64, 512])
def test_short_extend_over_a_long_prefix_splits_the_union_walk(prefill, q_len):
    _check(prefill, _batch(2, [(q_len, 32768)]), attn="triton_split")


@pytest.mark.parametrize(
    "reqs",
    [[(1, 9000)] * 48, [(1, 30000)] * 16 + [(2048, 2048)]],
    ids=["one_token_extends", "one_token_extends_beside_a_chunk"],
)
def test_one_token_extends_on_long_contexts(prefill, reqs):
    """Decode rows relabelled as one-token extends (DP attention) or mixed into a
    prefill chunk: one-row tiles on long contexts, whichever path the plan picks."""
    b = _batch(7, reqs)
    _check(prefill, b, attn=_plan(prefill, b).attn or "direct")


def test_extend_of_a_few_hundred_tiles_runs_the_triton_union(prefill):
    _check(prefill, _batch(3, [(1024, 1024)]), attn="triton")
    _check(prefill, _batch(3, [(1200, 9000)]), attn="triton")


@pytest.mark.parametrize(
    "reqs", [[(4096, 4096)], [(8192, 32768)], [(2112, 2112), (2000, 30000)]]
)
def test_long_extend_runs_the_cute_union(prefill, reqs):
    _check(prefill, _batch(4, reqs), attn="cute")


def test_cute_union_reads_the_pool_in_place_for_a_fresh_prompt(prefill):
    _check(prefill, _batch(5, [(4096, 4096)], slots=True), attn="cute")


def test_independent_row_selections_take_the_per_row_kernel(prefill):
    _check(prefill, _batch(6, [(2112, 32768)], noise=100.0), attn="cute", per_row=True)
    _check(
        prefill,
        _batch(6, [(512, 32768)], noise=100.0),
        attn="triton_split",
        per_row=True,
    )


def test_mixed_overlap_stays_exact_on_both_sides_of_the_vote(prefill):
    # 40% low-overlap tiles: the union path; 70%: the per-row path. Either must be exact.
    _check(prefill, _batch(7, [(4096, 32768)], random_tiles=0.4), attn="cute")
    _check(
        prefill, _batch(7, [(4096, 32768)], random_tiles=0.7), attn="cute", per_row=True
    )


def test_many_requests_with_partial_tiles(prefill):
    reqs = [
        (33 + (i % 5), 3000 + 517 * i) for i in range(66)
    ]  # 330+ ragged tiles, B = 66
    _check(prefill, _batch(8, reqs), attn="cute")


def test_sharp_softmax_with_rising_scores_matches_the_reference_bound(prefill):
    # keys aligned with q and growing along the context: the running max moves at almost
    # every step (the lazy rescale's worst case), by far more than 2^128 in total
    b = _batch(9, [(2112, 16384)], q_scale=4.0)
    pos = torch.arange(b.k.shape[0], device="cuda", dtype=torch.float32)
    slot_pos = torch.empty_like(pos)
    slot_pos[b.r2t[1, :16384].long()] = torch.arange(
        16384, device="cuda", dtype=torch.float32
    )
    u = torch.nn.functional.normalize(b.q[:, :8].float().mean((0, 1)), dim=0)
    b.k = (b.k.float() * 0.1 + (slot_pos / 16384 * 512)[:, None, None] * u).bfloat16()
    _check(prefill, b, attn="cute")


def test_context_of_256k_tokens(prefill):
    _check(prefill, _batch(10, [(2112, 262144)]), attn="cute", sample=96)


def test_single_key_rows_are_exact(prefill):
    _check(prefill, _batch(11, [(4096, 32768)], single_every=3), attn="cute")
    _check(prefill, _batch(11, [(256, 32768)], single_every=3), attn="triton_split")


@pytest.mark.parametrize(
    "reqs, attn",
    [
        ([(8, 1000)], "triton_split"),
        ([(1024, 9000)], "triton"),
        ([(4096, 16384)], "cute"),
    ],
)
def test_non_finite_v_stays_in_the_rows_that_select_it(prefill, reqs, attn):
    """A NaN V row turned every row of its 8-row tile into NaN (p = 0 times NaN in P.V);
    only the rows that select it may be NaN, the others match the paged Triton prefill."""
    b = _batch(16, reqs)
    b.v[kv_row(b, 0, reqs[0][1] - 1)] = float("nan")  # the extend's last token
    plan = _plan(prefill, b)
    assert plan.attn == attn
    o, ref = _run(prefill, b, plan), triton_prefill(b, SCALE)
    nan_rows = ref.isnan().flatten(1).any(1)
    assert nan_rows.sum() == 1 and torch.equal(o.isnan().flatten(1).any(1), nan_rows)
    assert int(prefill.scratch.flags.count_nonzero()) == 0
    rows = torch.nonzero(~nan_rows).flatten()[-64:]
    err = (o[rows].float() - reference(b, rows, SCALE)).abs().max().item()
    err_triton = (ref[rows].float() - reference(b, rows, SCALE)).abs().max().item()
    assert err <= max(2 * err_triton, 2e-3), (err, err_triton)


# ---------------------------------------------------------------- scratch hygiene


def test_tile_without_keys_writes_zero_rows(prefill):
    b = _batch(12, [(2112, 8192)])
    b.idx[8:16] = -1  # one whole tile selects nothing
    plan = _plan(prefill, b)
    o = _run(prefill, b, plan)
    assert plan.attn == "cute"
    assert torch.equal(o[8:16], torch.zeros_like(o[8:16]))
    assert int(prefill.scratch.bitmap.count_nonzero()) == 0


def test_non_causal_entries_do_not_leak_into_the_next_call(prefill):
    """Entries past a row's position were left in the persistent bitmap and corrupted
    later calls; such entries are ignored and the scratch stays all-zero."""
    dirty = _batch(13, [(2112, 16384)])
    pos = torch.arange(16384 - 2112, 16384, device="cuda")
    dirty.idx[:, -1] = torch.where(pos + 4000 < 16384, pos + 4000, 16383).int()
    _run(prefill, dirty)
    torch.cuda.synchronize()
    assert int(prefill.scratch.bitmap.count_nonzero()) == 0
    assert int(prefill.scratch.counter) * 2 < prefill.scratch.max_tiles
    _check(prefill, _batch(14, [(2112, 16384)]), attn="cute")


def test_no_compile_after_precompile(prefill):
    kernels = [getattr(tk, n) for n in dir(tk) if n.endswith("_kernel")]
    dev = torch.cuda.current_device()

    def compiled():
        return sum(len(k.device_caches[dev][0]) for k in kernels)

    before, cute_before = compiled(), dict(tu._CUTE)
    for b in (
        _batch(20, [(92, 92)]), _batch(20, [(40, 300)]), _batch(21, [(13, 32768)]), _batch(22, [(1024, 1024)]),
        _batch(23, [(2112, 2112)]), _batch(23, [(2112, 9000)]), _batch(24, [(2, 2), (2200, 6000)]),
        _batch(25, [(512, 20000)], noise=100.0), _batch(26, [(2, 2), (1000, 6000)]),
        _batch(26, [(2, 2), (40, 300)]),
    ):  # fmt: skip
        _run(prefill, b)
    torch.cuda.synchronize()
    assert compiled() == before
    assert tu._CUTE == cute_before


def test_graph_replay_matches_eager(prefill):
    for b in (
        _batch(30, [(4096, 16384)]),
        _batch(31, [(64, 16384)]),
        _batch(32, [(2112, 32768)], noise=100.0),
    ):
        eager = _run(prefill, b).clone()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = _run(prefill, b)
        for _ in range(2):
            out.zero_()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(out, eager)
            assert int(prefill.scratch.bitmap.count_nonzero()) == 0


# ---------------------------------------------------------------- CuTe availability


def test_compiled_cute_kernel_matches_the_register_split(prefill):
    if not prefill.cute_ready:
        pytest.skip("CuTe DSL unavailable")
    from sglang.kernels.ops.attention.qsa_prefill import _tile_union_sm90_cute as ck

    # setmaxnreg waits forever when the launch register count differs from the split
    for slots in (False, True):
        assert ck._num_regs(tu._CUTE[slots].__cubin__) == [ck.LAUNCH_REGS]


def test_register_mismatch_disables_the_cute_union(prefill, monkeypatch):
    if not prefill.cute_ready:
        pytest.skip("CuTe DSL unavailable")
    from sglang.kernels.ops.attention.qsa_prefill import _tile_union_sm90_cute as ck

    monkeypatch.setattr(tu, "_CUTE", {})
    monkeypatch.setattr(ck, "_num_regs", lambda cubin: [ck.LAUNCH_REGS + 8])
    assert tu.tile_union_cute_ready(prefill.scratch.bitmap.device) is False
    # without CuTe a call of many tiles takes the Triton union, still exact
    no_cute = SimpleNamespace(scratch=prefill.scratch, cute_ready=False)
    _check(no_cute, _batch(15, [(4096, 32768)]), attn="triton")


# ---------------------------------------------------------------- contract


def test_calls_outside_the_contract_fall_back(prefill):
    b = _batch(40, [(2112, 8192)])
    assert _plan(prefill, b).fallback == ""
    cases = {
        "q_bf16_16x256": dict(q=b.q[:, :8].contiguous()),
        "kv_bf16_2x256_contiguous": dict(k=b.k.to(torch.float8_e4m3fn)),
        "indices_int32_2051": dict(indices=b.idx[:, :2048].contiguous()),
        "tokens_over_reservation": dict(q_lens=[MAX_TOKENS + 8], kv_lens_cpu=[9000]),
        "context_over_reservation": dict(kv_lens_cpu=[MAX_CONTEXT + 8]),
    }
    for reason, change in cases.items():
        kw = dict(
            q_lens=b.q_lens, kv_lens_cpu=b.kv_lens, q=b.q, k=b.k, v=b.v, indices=b.idx, cu_seqlens_q=b.cu_q,
            cu_seqlens_k=b.cu_q, kv_lens=b.kv_lens_t, scratch=prefill.scratch, cute_ready=True,
            req_to_token=b.r2t, req_pool_indices=b.req,
        )  # fmt: skip
        if reason == "tokens_over_reservation":
            kw["q"] = torch.empty(
                (MAX_TOKENS + 8, HQ, D), dtype=torch.bfloat16, device="cuda"
            )
            kw["indices"] = torch.empty(
                (MAX_TOKENS + 8, TOPK), dtype=torch.int32, device="cuda"
            )
        kw.update(change)
        assert tu.tile_union_plan(**kw).fallback == reason


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
