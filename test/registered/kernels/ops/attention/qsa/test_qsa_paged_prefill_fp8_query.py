"""SGLANG_OPTIN_QSA_PREFILL_FP8_QUERY: the FP8-query variant of the QSA chunk
prefill that reads K/V in place from an FP8 KV pool (sparse_gqa_paged_prefill_triton).

The mode tests are device-independent; the kernel tests run on gfx95 (MI35x),
the only arch that takes the path."""

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.qsa import sparse_attn
from sglang.srt.utils.device import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

HQ, HKV, D, TOPK = 24, 2, 256, 2048

_on_gfx95 = pytest.mark.skipif(
    not torch.cuda.is_available() or not is_gfx95_supported(),
    reason="the FP8-query path is measured on gfx95 (MI35x) only",
)


def test_fp8_query_mode_parses_off_and_both_modes():
    assert envs.SGLANG_OPTIN_QSA_PREFILL_FP8_QUERY.default == 0
    for mode in (0, 1, 2):
        with envs.SGLANG_OPTIN_QSA_PREFILL_FP8_QUERY.override(mode):
            assert sparse_attn._fp8_query_mode() == mode


@pytest.mark.parametrize("raw", ["3", "-1", "on"])
def test_fp8_query_mode_rejects_other_values(raw):
    with envs.SGLANG_OPTIN_QSA_PREFILL_FP8_QUERY.override(raw):
        with pytest.raises(ValueError):
            sparse_attn._fp8_query_mode()


def _problem(
    extend_lens, prefix_lens, pool_dtype=torch.float8_e4m3fn, seed=0, slot_rows=None
):
    """A chunk of ``extend_lens`` new rows per entry on top of ``prefix_lens``
    cached tokens, every token in the pool, with each row's selected logical
    positions (valid entries first, -1 after). ``slot_rows=1`` makes every entry
    read one slot-table row, as prefill context parallelism passes them."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    kv_lens = [e + p for e, p in zip(extend_lens, prefix_lens)]
    slots = 1 + sum(kv_lens)
    k_cache = torch.randn(slots, HKV, D, device="cuda", generator=g).to(pool_dtype)
    v_cache = torch.randn(slots, HKV, D, device="cuda", generator=g).to(pool_dtype)
    total_q = sum(extend_lens)
    q = torch.randn(total_q, HQ, D, device="cuda", generator=g).bfloat16()
    rows = slot_rows or len(kv_lens)
    slot_table = torch.zeros(rows, max(kv_lens), dtype=torch.int32, device="cuda")
    perm = torch.randperm(slots - 1, device="cuda", generator=g).to(torch.int32) + 1
    start = 0
    for r in range(rows):
        n = max(kv_lens) if slot_rows else kv_lens[r]
        slot_table[r, :n] = perm[start : start + n]
        start += n
    indices = torch.full((total_q, TOPK), -1, dtype=torch.int32, device="cuda")
    row = 0
    for e, n in zip(extend_lens, kv_lens):
        for i in range(e):
            visible = i + n - e + 1
            take = min(TOPK, visible)
            indices[row, :take] = torch.randperm(visible, device="cuda", generator=g)[
                :take
            ].to(torch.int32)
            row += 1
    cu_q = torch.tensor(
        [0, *torch.tensor(extend_lens).cumsum(0).tolist()],
        dtype=torch.int32,
        device="cuda",
    )
    return dict(
        q=q,
        k_cache=k_cache,
        v_cache=v_cache,
        slot_table=slot_table,
        indices=indices,
        cu_q=cu_q,
        kv_lens=torch.tensor(kv_lens, dtype=torch.int32, device="cuda"),
        scale=D**-0.5,
        max_q=max(extend_lens),
    )


def _reference(p, extend_lens, q=None):
    """Float softmax attention of each row over its selected tokens."""
    q = p["q"] if q is None else q
    out = torch.empty(p["q"].shape, dtype=torch.float32, device="cuda")
    group = HQ // HKV
    row = 0
    for r, e in enumerate(extend_lens):
        for _ in range(e):
            pos = p["indices"][row]
            table_row = p["slot_table"][r % p["slot_table"].shape[0]]
            slots = table_row[pos[pos >= 0].long()].long()
            k = p["k_cache"][slots].float().repeat_interleave(group, dim=1)
            v = p["v_cache"][slots].float().repeat_interleave(group, dim=1)
            s = torch.einsum("hd,nhd->hn", q[row].float(), k) * p["scale"]
            out[row] = torch.einsum("hn,nhd->hd", torch.softmax(s, -1), v)
            row += 1
    return out


def _count_fp8q_launches(monkeypatch):
    launches = []
    launch = sparse_attn._launch_fp8q
    monkeypatch.setattr(
        sparse_attn,
        "_launch_fp8q",
        lambda **kwargs: launches.append(1) or launch(**kwargs),
    )
    return launches


def _fp8_query(q):
    """Q as the FP8-query kernel rounds it (e4m3 per row and head), dequantized."""
    q = q.float()
    amax = q.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    return (q * (448.0 / amax)).to(torch.float8_e4m3fn).float() * (amax / 448.0)


@_on_gfx95
@pytest.mark.parametrize("mode", [1, 2])
@pytest.mark.parametrize(
    "extend_lens,prefix_lens,slot_rows",
    [
        ([700, 129], [9000, 0], None),
        ([1024], [60000], None),
        ([400, 300], [5000, 5400], 1),
    ],
)
def test_fp8_query_prefill_is_close_to_reference(
    monkeypatch, mode, extend_lens, prefix_lens, slot_rows
):
    """Q (and in mode 1 P) is rounded to e4m3, so the output is close to, not
    equal to, the float reference. Rows over a few tokens have outputs of order 1
    that Q's rounding alone moves by about 0.1: the tight bounds are against the
    reference on the kernel's own rounded Q."""
    launches = _count_fp8q_launches(monkeypatch)
    monkeypatch.setattr(sparse_attn, "_FP8Q_MODE", mode)
    p = _problem(extend_lens, prefix_lens, seed=2, slot_rows=slot_rows)
    out = sparse_attn.sparse_gqa_paged_prefill_triton(**p).float()
    assert launches == [1]
    ref = _reference(p, extend_lens)
    cos = torch.nn.functional.cosine_similarity(out.flatten(1), ref.flatten(1), dim=1)
    assert cos.min() > 0.999, cos.min()
    assert ((out - ref).abs() <= 0.15 + 0.15 * ref.abs()).all()
    err = (out - _reference(p, extend_lens, q=_fp8_query(p["q"]))).abs()
    assert err.mean() < 5e-3, err.mean()
    assert err.max() < 0.1, err.max()


@_on_gfx95
@pytest.mark.parametrize("mode", [1, 2])
@pytest.mark.parametrize(
    "extend_lens,pool_dtype", [([512], torch.float8_e4m3fn), ([700], torch.bfloat16)]
)
def test_fp8_query_prefill_is_not_taken_outside_its_scope(
    monkeypatch, mode, extend_lens, pool_dtype
):
    """At most 512 rows, or a BF16 pool, keep the BF16-query kernel bit for bit."""
    p = _problem(extend_lens, [2000], pool_dtype=pool_dtype, seed=3)
    monkeypatch.setattr(sparse_attn, "_FP8Q_MODE", 0)
    plain = sparse_attn.sparse_gqa_paged_prefill_triton(**p)
    monkeypatch.setattr(sparse_attn, "_FP8Q_MODE", mode)
    assert torch.equal(sparse_attn.sparse_gqa_paged_prefill_triton(**p), plain)


@_on_gfx95
@pytest.mark.parametrize("case", ["batch_invariant", "fp16_query"])
def test_fp8_query_prefill_is_not_taken_in_batch_invariant_mode_or_for_fp16(
    monkeypatch, case
):
    """Batch-invariant mode and an FP16 query keep the existing kernel bit for bit."""
    p = _problem([700], [2000], seed=5)
    if case == "fp16_query":
        p["q"] = p["q"].half()
    else:
        monkeypatch.setattr(
            sparse_attn, "is_batch_invariant_mode_enabled", lambda: True
        )
    launches = _count_fp8q_launches(monkeypatch)
    monkeypatch.setattr(sparse_attn, "_FP8Q_MODE", 0)
    plain = sparse_attn.sparse_gqa_paged_prefill_triton(**p)
    monkeypatch.setattr(sparse_attn, "_FP8Q_MODE", 1)
    assert torch.equal(sparse_attn.sparse_gqa_paged_prefill_triton(**p), plain)
    assert not launches


@_on_gfx95
@pytest.mark.parametrize("extend_lens,taken", [([300, 300], True), ([256, 256], False)])
def test_fp8_query_threshold_counts_the_rows_of_the_call(
    monkeypatch, extend_lens, taken
):
    """The 512-row threshold is on the call's rows summed over its requests."""
    launches = _count_fp8q_launches(monkeypatch)
    monkeypatch.setattr(sparse_attn, "_FP8Q_MODE", 1)
    p = _problem(extend_lens, [3000, 0], seed=4)
    sparse_attn.sparse_gqa_paged_prefill_triton(**p)
    assert bool(launches) == taken


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
