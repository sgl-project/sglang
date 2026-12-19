"""CPU checks of the FlyDSL DSpark draft attention host side: gate, sizing, and the
split/combine schedule (emulated in torch) against a dense windowed reference."""

import math
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.attention import dspark_draft_attn_flydsl as F
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

H_KV, QG, D = 2, 6, 64
WINDOW_LEFT = 2047
CPU_WS = (torch.device("cpu"), 0)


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


def _rows(width, offset=0, rows=14):
    """[rows, 2, 64] bf16 views into rows of ``width`` elements at ``offset``."""
    base = torch.randn(rows * width + 64).bfloat16()
    return base[offset : offset + rows * width].view(rows, width)


ALIGN = "a q/k/v base or token/head stride is not 16-byte aligned"


@pytest.mark.parametrize(
    "over",
    [
        # odd storage offset: the base is off 16 bytes
        dict(k_extend=_rows(128, offset=1)[:, :128].view(14, 2, 64)),
        # token stride of 132 elements (264 bytes)
        dict(v_extend=_rows(132)[:, :128].view(14, 2, 64)),
        # head stride of 68 elements
        dict(k_extend=_rows(136).as_strided((14, 2, 64), (136, 68, 1))),
    ],
)
def test_gate_refuses_unaligned_vectors(over):
    assert _gate(**over) == ALIGN


def test_gate_accepts_fused_qkv_slices():
    # k / v as the production call passes them: strided slices of one qkv row.
    qkv = _rows(16 * 64)
    assert (
        _gate(
            q_extend=qkv[:, :768].view(14, 12, 64),
            k_extend=qkv[:, 768:896].view(14, 2, 64),
            v_extend=qkv[:, 896:].view(14, 2, 64),
        )
        is None
    )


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


@pytest.fixture
def fresh_partials(monkeypatch):
    """Empty workspace state; launches recorded instead of run (no GPU)."""
    for name, empty in (
        ("_PARTIALS", {}),
        ("_PARTIALS_CAPTURED", set()),
        ("_RETIRED_PARTIALS", []),
        ("_COMPILED", {}),
    ):
        monkeypatch.setattr(F, name, empty)
    launches = []
    monkeypatch.setattr(F, "_launch", lambda **kw: launches.append(kw))
    capturing = [False]
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing[0])
    return launches, capturing


def _call(rail_lens, rows, max_bs):
    q, ke, ve, kb, vb, qo, kvp, kvi = _problem(rail_lens, rows)
    return F.verify_gqa_draft_fwd_flydsl(
        q, ke, ve, torch.empty_like(q), kb, vb, qo, kvp, kvi,
        None, True, None, rows, 1.0, 1.0, D**-0.5,
        sliding_window_size=WINDOW_LEFT, max_bs=max_bs, bf16_dot=True,
    )  # fmt: skip


def test_batch_above_the_reservation_falls_back(fresh_partials):
    launches, _ = fresh_partials
    assert _call([100] * 4, 7, max_bs=4)
    reserved = F._PARTIALS[CPU_WS]
    # An eager batch above min(max_bs, 256) is refused; the buffer is not replaced.
    assert not _call([100] * 5, 7, max_bs=4)
    assert F._PARTIALS[CPU_WS] is reserved and len(launches) == 1
    assert F._reserved_requests(300, 1024) == F.MAX_RESERVED_REQS


def test_growth_after_capture_keeps_the_captured_partials(fresh_partials):
    launches, capturing = fresh_partials
    cpu = CPU_WS
    assert _call([100, 200], 4, max_bs=2)  # eager warmup reserves for 4 rows
    old = F._PARTIALS[cpu]
    F._COMPILED[launches[-1]["key"]] = object()
    capturing[0] = True
    assert _call([100, 200], 4, max_bs=2)  # a graph captures the 4-row pointers
    assert launches[-1]["po"] is old[0] and launches[-1]["pml"] is old[1]
    capturing[0] = False
    assert _call([100, 200], 7, max_bs=2)  # more rows per request: the pair grows
    new = F._PARTIALS[cpu]
    assert new[0].numel() > old[0].numel() and launches[-1]["po"] is new[0]
    # The captured graph still writes the old pair on replay: it stays allocated.
    assert any(r[0] is old[0] and r[1] is old[1] for r in F._RETIRED_PARTIALS)
    # A pair no graph captured is simply replaced.
    assert _call([100, 200], 16, max_bs=2)
    assert len(F._RETIRED_PARTIALS) == 1


def test_capture_never_reserves_nor_compiles(fresh_partials):
    launches, capturing = fresh_partials
    capturing[0] = True
    assert not _call([100], 7, max_bs=1)  # nothing reserved before capture
    assert F._PARTIALS == {} and launches == []
    capturing[0] = False
    assert _call([100], 7, max_bs=1)
    capturing[0] = True
    assert not _call([100], 7, max_bs=1)  # reserved, but the config never compiled
    assert len(launches) == 1 and not F._PARTIALS_CAPTURED


def test_each_stream_has_its_own_partials(fresh_partials, monkeypatch):
    launches, capturing = fresh_partials
    stream = ["warmup"]
    monkeypatch.setattr(F, "_workspace", lambda device: (device, stream[0]))
    assert _call([100], 7, max_bs=1)  # eager on one stream
    F._COMPILED[launches[-1]["key"]] = object()
    stream[0], capturing[0] = "capture", True
    # A capture on another stream never takes that stream's pair.
    assert not _call([100], 7, max_bs=1)
    stream[0] = "warmup"
    assert _call([100], 7, max_bs=1)
    assert launches[-1]["po"] is F._PARTIALS[(torch.device("cpu"), "warmup")][0]
    assert list(F._PARTIALS) == [(torch.device("cpu"), "warmup")]


def test_compile_returning_none_is_not_cached(monkeypatch):
    monkeypatch.setattr(F, "_COMPILED", {})
    monkeypatch.setattr(F, "_launcher", lambda *key: None)
    results = [None, "launcher"]
    compiler = SimpleNamespace(compile=lambda *a: results.pop(0))
    monkeypatch.setitem(sys.modules, "flydsl", SimpleNamespace(compiler=compiler))
    monkeypatch.setitem(sys.modules, "flydsl.compiler", compiler)
    F._run_compiled(("k",))
    assert F._COMPILED == {}  # a capture would refuse this config
    F._run_compiled(("k",))
    assert F._COMPILED == {("k",): "launcher"}


def test_partials_past_32bit_offsets_fall_back(fresh_partials, monkeypatch):
    launches, _ = fresh_partials
    monkeypatch.setattr(F, "_partial_numel", lambda *a: (2**29, 1))
    assert not _call([100], 7, max_bs=1)
    assert F._PARTIALS == {} and launches == []


def _init_hook(monkeypatch, *, switch="1", import_error=None, shared_kv=False):
    from sglang.srt.layers.attention import triton_draft_hip

    monkeypatch.setenv("SGLANG_OPT_DSPARK_DRAFT_FLYDSL_ATTN", switch)
    monkeypatch.setattr(F, "flydsl_import_error", lambda: import_error)
    flydsl_calls, then_calls = [], []

    def flydsl(*args, **kwargs):
        flydsl_calls.append(kwargs)
        return kwargs["sliding_window_size"] > 0

    def then(*args, **kwargs):
        then_calls.append(kwargs)
        return True

    monkeypatch.setattr(F, "verify_gqa_draft_fwd_flydsl", flydsl)
    backend = SimpleNamespace(
        use_mla=False,
        topk=1,
        dcp_size=1,
        sliding_window_size=WINDOW_LEFT,
        use_verify_shared_kv=shared_kv,
        use_verify_splitkv=True,
        verify_shared_kv_fwd=then if shared_kv else None,
        verify_splitkv_fwd=None if shared_kv else then,
        verify_mla_draft_fwd=None,
    )
    algorithm = SimpleNamespace(
        is_dflash=lambda: False,
        is_dspark=lambda: True,
        is_dflash_family=lambda: True,
    )
    runner = SimpleNamespace(spec_algorithm=algorithm, model_config=None)
    triton_draft_hip.init_draft_backend(backend, runner)
    return backend, flydsl_calls, then_calls


@pytest.mark.parametrize("shared_kv", [False, True])
def test_init_installs_the_hook_and_chains_refusals(monkeypatch, shared_kv):
    backend, flydsl_calls, then_calls = _init_hook(monkeypatch, shared_kv=shared_kv)
    hook = backend.verify_mla_draft_fwd
    assert hook is not None and backend.draft_bf16_dot
    # Served: the FlyDSL kernel only, with bf16_dot.
    assert hook(None, sliding_window_size=WINDOW_LEFT, max_bs=8, bf16_dot=True)
    assert flydsl_calls[-1]["bf16_dot"] and then_calls == []
    # Refused: the verify kernel the backend runs without the hook, without bf16_dot.
    assert hook(None, sliding_window_size=-1, max_bs=8, bf16_dot=True)
    assert then_calls == [dict(sliding_window_size=-1, max_bs=8)]


@pytest.mark.parametrize(
    "over", [dict(switch="0"), dict(import_error="ImportError: no flydsl")]
)
def test_init_leaves_triton_when_off_or_unavailable(monkeypatch, over):
    backend, _, _ = _init_hook(monkeypatch, **over)
    assert backend.verify_mla_draft_fwd is None


def test_forward_extend_calls_the_hook_as_served(fresh_partials, monkeypatch):
    """TritonAttnBackend.forward_extend's own target-verify call reaches the FlyDSL
    gate with its positional order, the draft K/V as strided slices of a fused qkv
    (the grouped-head path passes them as is) and max_bs = the request pool size.
    The caller guarantees a uniform q_len: DSpark verify blocks are fixed width."""
    from sglang.srt.layers.attention import triton_draft_hip
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
    from sglang.srt.layers.radix_attention import AttentionType

    launches, _ = fresh_partials
    monkeypatch.setattr(F, "flydsl_import_error", lambda: None)
    rows, rails, pool_size = 7, [100, 2047], 64
    q, ke, ve, kb, vb, qo, kvp, kvi = _problem(rails, rows)
    tokens = q.shape[0]
    qkv = torch.cat([q.flatten(1), ke.flatten(1), ve.flatten(1)], dim=1)
    hq = H_KV * QG * D
    k = qkv[:, hq : hq + H_KV * D].view(tokens, H_KV, D)
    v = qkv[:, hq + H_KV * D :].view(tokens, H_KV, D)
    kb8, vb8 = kb.to(torch.float8_e4m3fn), vb.to(torch.float8_e4m3fn)
    shared_kv_calls = []

    b = object.__new__(TritonAttnBackend)
    b.__dict__.update(
        use_mla=False,
        use_verify_shared_kv=True,
        use_verify_splitkv=True,
        verify_shared_kv_fwd=lambda *a, **kw: shared_kv_calls.append(a) or True,
        verify_splitkv_fwd=None,
        sliding_window_size=WINDOW_LEFT,
        draft_bf16_dot=True,
        dcp_size=1,
        enable_deterministic=False,
        use_verify_gfx115=False,
        _use_dflash_draft_verify=False,  # DFlash drafts only, not DSpark
        req_to_token_pool=SimpleNamespace(size=pool_size),
        forward_metadata=SimpleNamespace(
            qo_indptr=qo, max_extend_len=rows, block_boundaries=None
        ),
        token_to_kv_pool=SimpleNamespace(
            layer_router=SimpleNamespace(
                read=lambda i: SimpleNamespace(key=lambda: kb8, value=lambda: vb8)
            )
        ),
        _can_run_dense_fp8_chunked_mha=lambda *a: False,
        full_cg_extend_buffers=None,
        _custom_mask_for_layer=lambda layer: (None, None),
        _window_rail=lambda layer: (kvp, kvi, None),
    )
    triton_draft_hip._init_dspark_draft_flydsl_attn(b)
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=H_KV * QG,
        qk_head_dim=D,
        v_head_dim=D,
        scaling=D**-0.5,
        logit_capping_method="tanh",
        logit_cap=0.0,
        is_cross_attention=False,
        attn_type=AttentionType.DECODER,
        sliding_window_size=WINDOW_LEFT,
        window_anchor_at_start=False,
        k_scale=None,
        v_scale=None,
        xai_temperature_len=-1,
    )
    batch = SimpleNamespace(
        mha_one_shot=False,
        attn_attend_prefix_cache=False,
        forward_mode=SimpleNamespace(is_target_verify=lambda: True),
    )
    q_in = qkv[:, :hq]
    o = b.forward_extend(q_in, k, v, layer, batch, save_kv_cache=False)

    assert shared_kv_calls == [] and len(launches) == 1
    got = launches[0]
    assert got["q"].data_ptr() == q_in.data_ptr() and got["q"].shape == (tokens, 12, D)
    assert got["k_extend"] is k and got["v_extend"] is v  # strided, not copied
    assert got["k_buffer"] is kb8 and got["v_buffer"] is vb8
    assert (
        got["qo_indptr"] is qo and got["kv_indptr"] is kvp and got["kv_indices"] is kvi
    )
    assert got["rows"] == rows and got["window"] == WINDOW_LEFT + 1
    assert got["sm_scale"] == D**-0.5 and got["o"].data_ptr() == o.data_ptr()
    # Reserved for the request pool (below the 256 cap), not for this batch.
    po_n = max(
        F._partial_numel(n, H_KV, WINDOW_LEFT + 1, rows)[0] for n in (pool_size, 4)
    )
    assert F._PARTIALS[CPU_WS][0].numel() == po_n
