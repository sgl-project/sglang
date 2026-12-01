"""CPU checks of the FlyDSL DSpark draft attention host side: gate, sizing, and the
split/combine schedule (emulated in torch) against a dense windowed reference."""

import math

import pytest
import torch

from sglang.kernels.ops.attention import dspark_draft_attn_flydsl as F
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

H_KV, QG, D = 2, 6, 64
WINDOW_LEFT = 2047


def _dense_reference(q, ke, ve, kb, vb, qo, kvp, kvi, window_left, scale):
    """extend_attention_fwd semantics: rail keys, then the block's own keys; causal,
    q_pos - k_pos <= window_left, positions relative to the rail's end."""
    out = torch.zeros_like(q, dtype=torch.float32)
    for r in range(qo.numel() - 1):
        q0, q1 = int(qo[r]), int(qo[r + 1])
        rail = kvi[int(kvp[r]) : int(kvp[r + 1])]
        keys = torch.cat([kb[rail].float(), ke[q0:q1].float()])
        vals = torch.cat([vb[rail].float(), ve[q0:q1].float()])
        keys = keys.repeat_interleave(QG, dim=1)
        vals = vals.repeat_interleave(QG, dim=1)
        k_pos = torch.arange(keys.shape[0])
        for i in range(q1 - q0):
            pos = rail.numel() + i
            ok = (k_pos <= pos) & (pos - k_pos <= window_left)
            s = torch.einsum("thd,hd->ht", keys, q[q0 + i].float()) * scale
            s = s.masked_fill(~ok, -math.inf)
            out[q0 + i] = torch.einsum("ht,thd->hd", torch.softmax(s, -1), vals)
    return out


def _emulate_split_combine(q, ke, ve, kb, vb, qo, kvp, kvi, window_left, scale):
    """The kernel's schedule: 16-key tiles, TPC tiles per split, per-split max/sum,
    then the combine's split count derived from the same metadata."""
    bs = qo.numel() - 1
    rows = int(qo[1] - qo[0])
    W = window_left + 1
    nt, tpc = F._config(rows, bs)
    n_split = F._num_splits(W, rows, tpc)
    out = torch.zeros_like(q, dtype=torch.float32)
    for r in range(bs):
        q0, q_len = int(qo[r]), int(qo[r + 1] - qo[r])
        rail_idx = kvi[int(kvp[r]) : int(kvp[r + 1])]
        L = rail_idx.numel()
        keys = torch.cat([kb[rail_idx].float(), ke[q0 : q0 + q_len].float()])
        vals = torch.cat([vb[rail_idx].float(), ve[q0 : q0 + q_len].float()])
        keys = keys.repeat_interleave(QG, dim=1)
        vals = vals.repeat_interleave(QG, dim=1)
        seq_len = L + q_len
        t_lo = max(L - (W - 1), 0) // 16
        t_hi = (seq_len - 1) // 16
        n_act = max((t_hi - t_lo + tpc) // tpc, 0)
        assert n_act <= n_split
        for i in range(q_len):
            pos = L + i
            parts = []
            for sp in range(n_split):
                t0 = t_lo + sp * tpc
                if t0 > t_hi:
                    continue
                toks = torch.arange(t0 * 16, (t0 + tpc) * 16)
                ok = (toks <= pos) & (toks > pos - W)
                tc = toks.clamp(max=seq_len - 1)
                s = torch.einsum("thd,hd->ht", keys[tc], q[q0 + i].float()) * scale
                s = s.masked_fill(~ok, -math.inf)
                m = s.max(-1).values
                m = torch.where(m > -math.inf, m, torch.zeros_like(m))
                p = torch.exp(s - m[:, None])
                parts.append(
                    (sp, m, p.sum(-1), torch.einsum("ht,thd->hd", p, vals[tc]))
                )
            assert all(sp < n_act for sp, *_ in parts)
            m_max = torch.stack([m for _, m, _, _ in parts]).max(0).values
            ws = [torch.exp(m - m_max) for _, m, _, _ in parts]
            l_sum = sum(w * l for w, (_, _, l, _) in zip(ws, parts))
            acc = sum(w[:, None] * o for w, (_, _, _, o) in zip(ws, parts))
            out[q0 + i] = acc / l_sum[:, None]
    return out


def _problem(rail_lens, rows, seed=0, idx_dtype=torch.int64):
    g = torch.Generator().manual_seed(seed)
    bs = len(rail_lens)
    pool = sum(rail_lens) + 64
    q = torch.randn(bs * rows, H_KV * QG, D, generator=g).bfloat16()
    ke = torch.randn(bs * rows, H_KV, D, generator=g).bfloat16()
    ve = torch.randn(bs * rows, H_KV, D, generator=g).bfloat16()
    kb = (torch.randn(pool, H_KV, D, generator=g) * 0.5).bfloat16()
    vb = (torch.randn(pool, H_KV, D, generator=g) * 0.5).bfloat16()
    qo = torch.arange(bs + 1, dtype=idx_dtype) * rows
    kvp = torch.tensor([0] + list(torch.tensor(rail_lens).cumsum(0)), dtype=idx_dtype)
    kvi = torch.randperm(pool, generator=g)[: sum(rail_lens)].to(idx_dtype)
    return q, ke, ve, kb, vb, qo, kvp, kvi


@pytest.mark.parametrize(
    ("rail_lens", "rows"),
    [([0, 1, 17], 7), ([2047, 600], 7), ([2047], 5), ([30, 2047, 2047, 5, 9, 1], 4)],
)
def test_split_schedule_matches_dense_window(rail_lens, rows):
    args = _problem(rail_lens, rows)
    scale = D**-0.5
    ref = _dense_reference(*args, WINDOW_LEFT, scale)
    got = _emulate_split_combine(*args, WINDOW_LEFT, scale)
    torch.testing.assert_close(got, ref, atol=2e-5, rtol=2e-5)


def test_rail_longer_than_window_is_masked_by_relative_position():
    # A rail with extra leading keys (e.g. tile-aligned) must still see only the window.
    args = _problem([2100], 7, seed=3)
    ref = _dense_reference(*args, 63, D**-0.5)
    got = _emulate_split_combine(*args, 63, D**-0.5)
    torch.testing.assert_close(got, ref, atol=2e-5, rtol=2e-5)


def _gate(**over):
    q, ke, ve, kb, vb, qo, kvp, kvi = _problem([100, 2047], 7)
    kw = dict(
        q_extend=q,
        k_extend=ke,
        v_extend=ve,
        k_buffer=kb.to(torch.float8_e4m3fn),
        v_buffer=vb.to(torch.float8_e4m3fn),
        qo_indptr=qo,
        kv_indptr=kvp,
        kv_indices=kvi,
        custom_mask=None,
        is_causal=True,
        max_len_extend=7,
        k_scale=1.0,
        v_scale=1.0,
        sliding_window_size=WINDOW_LEFT,
        bf16_dot=True,
    )
    kw.update(over)
    pos = [kw.pop(k) for k in list(kw)[:13]]
    return F.can_handle_dspark_draft_attn_flydsl(*pos, **kw)


def test_gate_accepts_the_draft_shape():
    assert _gate() is None


@pytest.mark.parametrize(
    "over",
    [
        dict(is_causal=False),
        dict(sliding_window_size=-1),
        dict(k_scale=0.5),
        dict(bf16_dot=False),
        dict(max_len_extend=17),
        dict(max_len_extend=6),
        dict(custom_mask=torch.ones(1, dtype=torch.bool)),
        dict(kv_indices=torch.empty(0, dtype=torch.int64)),
        dict(q_extend=torch.zeros(14, 8, 64, dtype=torch.bfloat16)),
        dict(k_buffer=torch.zeros(8, 2, 64, dtype=torch.float16)),
    ],
)
def test_gate_refuses_outside_the_slice(over):
    assert _gate(**over) is not None


def test_configs_and_partials_match_vllm_tuning():
    assert F._config(7, 8) == (3, 4)
    assert F._config(5, 4) == (2, 4)
    assert F._config(5, 5) == (2, 8)
    assert F._config(4, 70) == (2, 8)
    assert F._config(16, 1) == (6, 2)
    # 7 rows at a 2048 window: 130 key tiles in 33 splits of 4.
    assert F._num_splits(2048, 7, 4) == 33
    po, pml = F._partial_numel(8, 2, 2048, 7)
    assert po == 8 * 2 * 33 * 3 * 16 * 64 and pml == 8 * 2 * 33 * 2 * 3 * 16


def test_backend_hook_is_opt_in():
    from sglang.srt.environ import envs

    assert envs.SGLANG_OPT_DSPARK_DRAFT_FLYDSL_ATTN.get() is False
