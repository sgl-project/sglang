"""The DFLASH named steps a plugin can wrap keep the stock behavior when nobody wraps them."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from sglang.kernels.ops.speculative import fused_kv_materialize as fkm
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.models import dflash as dm
from sglang.srt.speculative import dflash_utils
from sglang.srt.speculative import dflash_worker_v2 as w2
from sglang.srt.speculative.dflash_binding import DFlashBinding, DFlashRoundView
from sglang.srt.speculative.dflash_candidate_topk import (
    CandidateShard,
    candidate_shard_topk,
)
from sglang.srt.speculative.dflash_sparse_verify import (
    DFlashSparseVerify,
    DFlashVerifyTail,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _cpu_default_device():
    # Earlier tests in the same process may leave CUDA as the default device.
    with torch.device("cpu"):
        yield


def _bare_worker(**fields):
    worker = object.__new__(w2.DFlashWorkerV2)
    worker.__dict__.update(fields)
    return worker


# --- the worker's named steps


class _Mode:
    def __init__(self, name):
        self.name = name

    def is_idle(self):
        return self.name == "idle"

    def is_extend(self):
        return self.name == "extend"


@pytest.mark.parametrize(
    "mode, extend_in_batch, extend_lens, expected",
    [
        ("extend", False, [3, 4], ("extend", 7)),
        ("decode", True, [5], ("extend", 5)),
        ("decode", False, None, ("decode", 0)),
        ("idle", True, None, ("idle", 0)),
    ],
)
def test_round_view_names_the_branch_the_round_takes(
    mode, extend_in_batch, extend_lens, expected
):
    batch = SimpleNamespace(
        forward_mode=_Mode(mode),
        is_extend_in_batch=extend_in_batch,
        extend_lens=extend_lens,
        batch_size=lambda: 2,
    )
    worker = _bare_worker(block_size=4)
    view = w2.DFlashWorkerV2._make_round_view(worker, batch)
    assert (view.phase, view.num_extend_tokens) == expected
    assert (view.bs, view.block_size) == (2, 4)

    worker._round_view = view
    assert DFlashBinding(worker, frozenset()).round_view() is view


def test_round_view_is_none_before_the_first_round():
    assert DFlashBinding(_bare_worker(), frozenset()).round_view() is None
    assert isinstance(
        DFlashRoundView(phase="idle", bs=0, block_size=4, num_extend_tokens=0),
        DFlashRoundView,
    )


def test_the_sparse_verify_is_a_verify_tail():
    for name in ("eligible", "support", "prewarm", "accept", "target_argmax"):
        assert callable(getattr(DFlashSparseVerify, name))
        assert callable(getattr(DFlashVerifyTail, name))
    sparse_verify = DFlashSparseVerify(softcap=1.0, vocab_size=8, tp_size=2)
    assert sparse_verify.verify_ct == 0
    # Its simulated-acceptance argmax comes from the shard (deferred_argmax).
    assert sparse_verify.target_argmax((torch.zeros(4, 2), torch.zeros(4, 2))) is None


def test_project_context_is_the_draft_projection():
    hidden = torch.randn(3, 4)
    worker = _bare_worker(
        draft_model=SimpleNamespace(project_target_hidden=lambda h: h * 2)
    )
    torch.testing.assert_close(
        w2.DFlashWorkerV2.project_context(worker, hidden), hidden * 2
    )
    assert (
        w2.DFlashWorkerV2.on_verify_hidden(
            worker, hidden_states=hidden, can_run_cuda_graph=True
        )
        is None
    )


class _Graph:
    def __init__(self):
        self.replays = 0

    def replay(self):
        self.replays += 1


def _aux_worker(**fields):
    return _bare_worker(
        _aux_graphs={},
        _aux_overlap=False,
        _batched_small_copy=False,
        _aux_stream=None,
        **fields,
    )


def test_replay_aux_copies_the_inputs_and_replays_a_captured_key():
    worker = _aux_worker()
    inputs = (torch.randn(2, 4), torch.arange(2), torch.arange(2), torch.ones(2))
    assert not w2.DFlashWorkerV2.replay_aux(worker, "key", inputs)

    static = tuple(torch.zeros_like(t) for t in inputs)
    graph = _Graph()
    worker._aux_graphs["key"] = (static, graph)
    assert w2.DFlashWorkerV2.replay_aux(worker, "key", inputs)
    assert graph.replays == 1
    for dst, src in zip(static, inputs):
        torch.testing.assert_close(dst, src)
    # A hidden-ready event needs the overlapped aux stream.
    assert not w2.DFlashWorkerV2.replay_aux(
        worker, "key", inputs, hidden_ready=object()
    )
    assert graph.replays == 1


class _KVLayer:
    def __init__(self, calls):
        self._calls = calls

    def store_prefix(self, attn, loc, commit_lens, k, v, k_scale, v_scale):
        self._calls.append(("prefix", attn.layer_id, loc.loc, commit_lens, k, v))

    def store(self, attn, loc, k, v, k_scale, v_scale):
        self._calls.append(("store", attn.layer_id, loc.loc, None, k, v))


def _kv_worker(calls, num_layers):
    layers = [
        SimpleNamespace(
            self_attn=SimpleNamespace(
                attn=SimpleNamespace(layer_id=i, k_scale=None, v_scale=None)
            )
        )
        for i in range(num_layers)
    ]
    pool = SimpleNamespace(
        layer_router=SimpleNamespace(layer=lambda layer_id: _KVLayer(calls))
    )
    return _bare_worker(
        draft_model=SimpleNamespace(layers=layers),
        draft_model_runner=SimpleNamespace(token_to_kv_pool=pool),
    )


@pytest.mark.parametrize("prefix", [True, False])
def test_fused_append_stores_each_layer_in_order(monkeypatch, prefix):
    monkeypatch.setattr(w2, "layer_window_locs", lambda *args: None)
    calls = []
    worker = _kv_worker(calls, num_layers=3)
    rows = [(torch.full((2, 1), i), torch.full((2, 1), -i)) for i in range(3)]

    class Helper:
        def materialize(self, *, ctx_hidden, positions, write_layer_kv):
            for i, (k, v) in enumerate(rows):
                write_layer_kv(i, k, v)

    worker._fused_kv_helper = Helper()
    loc, loc_2d, lens = torch.arange(2), torch.arange(2).view(1, 2), torch.ones(1)
    w2.DFlashWorkerV2._append_target_hidden_fused(
        worker,
        ctx_hidden=torch.zeros(2, 4),
        ctx_positions=torch.arange(2),
        ctx_cache_loc=loc,
        ctx_cache_loc_2d=loc_2d if prefix else None,
        commit_lens=lens if prefix else None,
    )
    assert [c[:2] for c in calls] == [
        ("prefix" if prefix else "store", i) for i in range(3)
    ]
    for (_, _, where, commit_lens, k, v), (want_k, want_v) in zip(calls, rows):
        assert where is (loc_2d if prefix else loc)
        assert commit_lens is (lens if prefix else None)
        assert k is want_k and v is want_v


@pytest.mark.parametrize("scale", [1.0, 2.0])
@pytest.mark.parametrize("borrowed", [False, True])
def test_embed_draft_block_matches_the_noise_embedding(scale, borrowed):
    table = torch.randn(10, 4)
    block_ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    embed = nn.Embedding.from_pretrained(table * 3)
    worker = _bare_worker(
        _full_embed_gpu=table if borrowed else None, _noise_embed_scale=scale
    )
    out = w2.DFlashWorkerV2.embed_draft_block(
        worker, block_ids=block_ids, embed_module=embed
    )
    expected = (table if borrowed else table * 3)[block_ids] * scale
    torch.testing.assert_close(out, expected.view(-1, 4))


def test_selector_lattice_hands_the_early_projection_to_the_lattice():
    seen = {}
    projected = torch.ones(1)

    def build_lattice(**kwargs):
        seen.update(kwargs)
        return torch.zeros(1)

    selector = SimpleNamespace(
        early_projection=lambda hidden: projected, build_lattice=build_lattice
    )
    model = SimpleNamespace(
        shift_label=False,
        candidate_selector=selector,
        compute_candidates=lambda h: (h[:, :1].long(), h[:, :1]),
    )
    w2._selector_lattice(model, torch.zeros(1, 3, 2), torch.zeros(1))
    assert seen["projected_hidden"] is projected


def test_build_lattice_projects_unless_given_the_projection(monkeypatch):
    monkeypatch.setattr(dm, "_score_edges", lambda **kwargs: kwargs["hidden"])
    selector = SimpleNamespace(
        hidden_projection=lambda h: h + 1,
        predecessor_codebook=None,
        successor_codebook=None,
        top_k=1,
    )
    hidden = torch.zeros(1, 2, 3)
    common = dict(
        candidate_ids=torch.zeros(1, 2, 1, dtype=torch.long),
        unary_logits=torch.zeros(1, 2, 1),
        hidden_states=hidden,
        anchor_token_ids=torch.zeros(1, dtype=torch.long),
    )
    stock = dm.CandidateSelector.build_lattice(selector, **common)
    torch.testing.assert_close(stock, hidden + 1)
    given = dm.CandidateSelector.early_projection(selector, hidden)
    assert given is None
    projected = torch.full((1, 2, 3), 7.0)
    assert (
        dm.CandidateSelector.build_lattice(
            selector, **common, projected_hidden=projected
        )
        is projected
    )


def test_chain_verify_buffers_are_the_chain_accept_buffers():
    device = torch.device("cpu")
    public = dflash_utils.chain_verify_buffers(bs=2, draft_token_num=3, device=device)
    private = dflash_utils._get_or_create_chain_verify_buffers(
        bs=2, draft_token_num=3, device=device
    )
    for a, b in zip(public, private):
        assert a.data_ptr() == b.data_ptr() and a.shape == b.shape


# --- the fused context-KV materialization


def _helper(num_layers=2, num_kv_heads=1, head_dim=4, hidden=6):
    rotary = SimpleNamespace(
        rotary_dim=head_dim,
        is_neox_style=True,
        cos_sin_cache=torch.zeros(64, head_dim),
    )
    kv = num_kv_heads * head_dim
    layers = [
        SimpleNamespace(
            self_attn=SimpleNamespace(
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                rotary_emb=rotary,
                qkv_proj=SimpleNamespace(weight=torch.randn(4 * kv, hidden)),
                q_size=2 * kv,
                kv_size=kv,
                k_norm=SimpleNamespace(
                    weight=torch.ones(head_dim), variance_epsilon=1e-6
                ),
            )
        )
        for _ in range(num_layers)
    ]
    return fkm.FusedKVMaterializeHelper(
        layers, rotary, num_kv_heads, head_dim, torch.device("cpu")
    )


def _fake_norm_rope(proj_out, *args, k_out=None, v_out=None):
    tokens, n_layers, width = proj_out.shape
    halves = proj_out.view(tokens, n_layers, 2, 1, width // 2)
    k = halves[:, :, 0].transpose(0, 1) + 1
    v = halves[:, :, 1].transpose(0, 1) - 1
    if k_out is not None:
        k_out.copy_(k)
        v_out.copy_(v)
        return k_out, v_out
    return k, v


def test_materialize_is_project_then_materialize_projected(monkeypatch):
    monkeypatch.setattr(fkm, "_fused_norm_rope_stacked", _fake_norm_rope)
    helper = _helper()
    ctx = torch.randn(3, 6)
    positions = torch.arange(3)

    def collect(into):
        return lambda i, k, v: into.append((i, k.clone(), v.clone()))

    whole, split = [], []
    helper.materialize(
        ctx_hidden=ctx, positions=positions, write_layer_kv=collect(whole)
    )
    proj = helper.project(ctx)
    torch.testing.assert_close(proj, ctx @ helper.flat_kv_weight.t())
    helper.materialize_projected(
        proj_out_2d=proj, positions=positions, write_layer_kv=collect(split)
    )
    expected_k, expected_v = _fake_norm_rope(
        (ctx @ helper.flat_kv_weight.t()).view(3, 2, -1)
    )
    assert [i for i, _, _ in whole] == [0, 1]
    for (i, k, v), (_, k2, v2) in zip(whole, split):
        torch.testing.assert_close(k, expected_k[i])
        torch.testing.assert_close(v, expected_v[i])
        torch.testing.assert_close(k, k2)
        torch.testing.assert_close(v, v2)


# --- the LM head GEMM


def test_lm_head_matmul_matches_the_stock_head_gemm():
    hidden = torch.randn(3, 8, dtype=torch.float32)
    weight = torch.randn(5, 8, dtype=torch.bfloat16)
    expected = torch.matmul(hidden.to(torch.bfloat16), weight.T)
    head = LogitsProcessor.lm_head_matmul
    torch.testing.assert_close(
        head(None, hidden_states=hidden, weight=weight), expected
    )
    out = torch.empty(3, 5, dtype=torch.bfloat16)
    result = head(None, hidden_states=hidden, weight=weight, out=out)
    assert result.data_ptr() == out.data_ptr()
    torch.testing.assert_close(result, expected)
    # An out of another dtype is not filled.
    other = torch.empty(3, 5, dtype=torch.float32)
    result = head(None, hidden_states=hidden, weight=weight, out=other)
    assert result.data_ptr() != other.data_ptr()


def test_lm_head_matmul_with_an_output_dtype_is_the_mm(monkeypatch):
    seen = {}

    def fake_mm(a, b, *, out_dtype, out):
        seen.update(out_dtype=out_dtype, out=out, a_dtype=a.dtype)
        return "mm"

    monkeypatch.setattr(torch, "mm", fake_mm)
    out = object()
    assert (
        LogitsProcessor.lm_head_matmul(
            None,
            hidden_states=torch.zeros(2, 4),
            weight=torch.zeros(3, 4, dtype=torch.bfloat16),
            out_dtype=torch.float32,
            out=out,
        )
        == "mm"
    )
    assert seen == dict(out_dtype=torch.float32, out=out, a_dtype=torch.bfloat16)


# --- the FlashAttention extend view (the backend module needs sgl_kernel)


def _fa():
    pytest.importorskip("sgl_kernel")
    from sglang.srt.layers.attention import flashattention_backend

    return flashattention_backend


def _fa_backend(**fields):
    FlashAttentionBackend = _fa().FlashAttentionBackend
    backend = object.__new__(FlashAttentionBackend)
    backend.__dict__.update(
        dict(
            local_attn_builder=None,
            use_sliding_window_kv_pool=False,
            fa_impl_ver=3,
            use_mla=False,
        )
    )
    backend.__dict__.update(fields)
    return backend


def _metadata(**fields):
    base = dict(
        image_token_ranges=None,
        swa_spec_metadata=None,
        page_table=torch.zeros(2, 3, dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 2, 4]),
        cache_seqlens_int32=torch.tensor([5, 6], dtype=torch.int32),
        max_seq_len_q=2,
        cu_seqlens_k=torch.tensor([0, 5, 11]),
    )
    base.update(fields)
    return SimpleNamespace(**base)


def _layer(sliding_window_size=-1):
    return SimpleNamespace(
        sliding_window_size=sliding_window_size,
        head_dim=128,
        v_head_dim=128,
        tp_q_head_num=2,
    )


def test_extend_attention_view_reads_the_forward_metadata():
    md = _metadata()
    out = torch.zeros(4, 256)
    view = _fa_backend(forward_metadata=md).extend_attention_view(
        _layer(), SimpleNamespace(_attn_output=out)
    )
    assert isinstance(view, _fa().ExtendAttnView)
    assert view.ver == 3
    assert view.page_table is md.page_table
    assert view.cu_seqlens_q is md.cu_seqlens_q
    assert view.cache_seqlens is md.cache_seqlens_int32
    assert view.max_seqlen_q == 2
    assert view.cu_seqlens_k is md.cu_seqlens_k
    assert view.out.shape == (4, 2, 128) and view.out.data_ptr() == out.data_ptr()


def test_extend_attention_view_takes_the_spec_window_for_a_sliding_layer():
    spec = SimpleNamespace(
        page_table=torch.ones(2, 1, dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, 1, 2]),
        cache_seqlens_int32=torch.tensor([1, 1], dtype=torch.int32),
        max_seq_len_q=1,
        cu_seqlens_k=torch.tensor([0, 1, 2]),
    )
    view = _fa_backend(
        forward_metadata=_metadata(swa_spec_metadata=spec)
    ).extend_attention_view(_layer(sliding_window_size=8), SimpleNamespace())
    assert view.page_table is spec.page_table
    assert view.cu_seqlens_k is spec.cu_seqlens_k
    assert view.out is None


def test_forward_extend_returns_the_fused_step_when_it_runs():
    sentinel = torch.ones(1)

    class Fused(_fa().FlashAttentionBackend):
        def fused_store_and_attend(self, *, q, k, v, layer, forward_batch):
            return sentinel

    backend = object.__new__(Fused)
    backend.__dict__.update(
        fa_impl_ver=3, use_mla=False, num_splits=0, forward_metadata=_metadata()
    )
    layer = SimpleNamespace(num_splits=None, head_dim=128, v_head_dim=128)
    fb = SimpleNamespace(forward_mode=None)
    q = k = v = torch.zeros(1)
    assert backend.forward_extend(q, k, v, layer, fb) is sentinel
    stock = _fa_backend()
    assert (
        stock.fused_store_and_attend(q=q, k=k, v=v, layer=layer, forward_batch=fb)
        is None
    )


# --- the draft model's named steps


class _Conv:
    def __init__(self, fused=False):
        self.fused = fused

    def prepare(self, h):
        return h + 1, h.sum()

    def finish(self, x, kernel):
        return x + kernel

    def finish_add_norm(self, x, kernel, residual, norm):
        return norm(x + kernel, residual)


class _Norm:
    def __init__(self, calls):
        self.calls = calls

    def __call__(self, x, residual=None, **kwargs):
        self.calls.append(kwargs)
        if residual is None:
            return x * 2
        return (x + residual) * 2, x + residual


class _Sub:
    def __init__(self, scale, calls, proj_name):
        self.scale, self.calls = scale, calls
        setattr(self, proj_name, SimpleNamespace(name=proj_name))

    def __call__(self, hidden_states=None, **kwargs):
        if hidden_states is None:
            hidden_states = kwargs.pop("positions")
        self.calls.append({k: v for k, v in kwargs.items() if k == "skip_all_reduce"})
        return hidden_states * self.scale


class _Attn(_Sub):
    def __call__(self, *, positions, hidden_states, forward_batch, **kwargs):
        self.calls.append(kwargs)
        return hidden_states * self.scale


class _Mlp(_Sub):
    def __call__(self, x, **kwargs):
        self.calls.append(kwargs)
        return x * self.scale


def _decoder_layer(fused=False):
    layer = object.__new__(dm.DFlashDecoderLayer)
    nn.Module.__init__(layer)
    calls = {"norm": [], "attn": [], "mlp": []}
    layer.__dict__.update(
        input_layernorm=_Norm(calls["norm"]),
        post_attention_layernorm=_Norm(calls["norm"]),
        post_self_attn_layernorm=None,
        post_feedforward_layernorm=None,
        attention_conv=_Conv(),
        mlp_conv=_Conv(fused),
        self_attn=_Attn(3.0, calls["attn"], "o_proj"),
        mlp=_Mlp(5.0, calls["mlp"], "down_proj"),
    )
    return layer, calls


def _stock_layer_forward(h, r, fused):
    h1, r1 = (h + r) * 2, h + r
    h2, k_a = h1 + 1, h1.sum()
    a = h2 * 3
    h3, r2 = (a + k_a + r1) * 2, a + k_a + r1
    h4, k_m = h3 + 1, h3.sum()
    m = h4 * 5
    return (m, r2, k_m) if fused else (m + k_m, r2, None)


@pytest.mark.parametrize("fused", [False, True])
def test_decoder_layer_runs_the_stock_sublayers(fused):
    layer, calls = _decoder_layer(fused)
    h, r = torch.randn(2, 3), torch.randn(2, 3)
    hidden, residual, pending = layer(None, h, None, r)
    want_h, want_r, want_k = _stock_layer_forward(h, r, fused)
    torch.testing.assert_close(hidden, want_h)
    torch.testing.assert_close(residual, want_r)
    if fused:
        assert pending.conv is layer.mlp_conv and pending.pending_reduce is None
        torch.testing.assert_close(pending.coefficients, want_k)
    else:
        assert pending is None
    assert calls["attn"] == [{}] and calls["mlp"] == [{}]
    assert all(c == {} for c in calls["norm"])


def test_decoder_layer_defers_the_reduce_to_the_boundary(monkeypatch):
    reduced = []
    monkeypatch.setattr(
        dm,
        "_row_parallel_all_reduce",
        lambda linear, partial: reduced.append(linear.name) or partial,
    )
    layer, calls = _decoder_layer()
    layer.defer_boundary_reduce = lambda h: True
    h, r = torch.randn(2, 3), torch.randn(2, 3)
    hidden, residual, pending = layer(None, h, None, r)
    want_h, want_r, want_k = _stock_layer_forward(h, r, fused=True)
    torch.testing.assert_close(hidden, want_h)
    torch.testing.assert_close(residual, want_r)
    assert calls["attn"] == [{"skip_all_reduce": True}]
    assert calls["mlp"] == [{"skip_all_reduce": True}]
    assert reduced == ["o_proj"]
    assert pending.pending_reduce.name == "down_proj"
    torch.testing.assert_close(pending.coefficients, want_k)

    # The next layer (or the final norm) finishes the pending reduce.
    out, res = layer.sublayer_boundary(
        hidden, boundary=pending, residual=residual, norm=layer.input_layernorm
    )
    assert reduced == ["o_proj", "down_proj"]
    torch.testing.assert_close(res, hidden + want_k + residual)


def test_decoder_layer_asks_each_norm_for_an_entry_trigger():
    layer, calls = _decoder_layer()
    layer.norm_trigger_at_entry = lambda norm, x: norm is layer.input_layernorm
    layer(None, torch.randn(2, 3), None, torch.randn(2, 3))
    assert calls["norm"] == [{"trigger_at_entry": True}, {}]


def test_decoder_layer_stock_answers():
    layer, _ = _decoder_layer(fused=True)
    h = torch.zeros(1)
    assert layer.defers_output(h) is True
    assert layer.defer_boundary_reduce(h) is False
    assert layer.norm_trigger_at_entry(layer.input_layernorm, h) is False


def test_mlp_gate_up_act_is_the_first_half_of_the_mlp():
    mlp = object.__new__(dm.DFlashMLP)
    nn.Module.__init__(mlp)
    seen = []
    mlp.__dict__.update(
        gate_up_on_hipblaslt=False,
        gate_up_proj=lambda x: (x * 2, None),
        act_fn=lambda x: x + 1,
        down_proj=lambda x, **kw: (seen.append(kw) or x * 3, None),
    )
    x = torch.randn(2, 4)
    torch.testing.assert_close(dm.DFlashMLP.gate_up_act(mlp, x), x * 2 + 1)
    torch.testing.assert_close(dm.DFlashMLP.forward(mlp, x), (x * 2 + 1) * 3)
    dm.DFlashMLP.forward(mlp, x, skip_all_reduce=True)
    assert seen == [{}, {"skip_all_reduce": True}]


def test_candidate_shard_topk_is_the_radix_top_k(monkeypatch):
    from sglang.srt.speculative import dflash_candidate_topk as ct

    monkeypatch.setattr(
        ct, "radix_topk", lambda logits, k: torch.topk(logits, k, dim=-1)
    )
    logits = torch.randn(3, 9)
    shard = candidate_shard_topk(logits, 4)
    vals, ids = torch.topk(logits, 4, dim=-1)
    assert isinstance(shard, CandidateShard) and shard.lse is None
    torch.testing.assert_close(shard.vals, vals)
    torch.testing.assert_close(shard.ids, ids)


def test_projection_is_local_only_for_the_stock_unsplit_projection():
    model = SimpleNamespace(fc_tp_columns=None, shards_context_fc=False)
    local = dm.DFlashDraftModel.projection_is_local

    class Own(dm.DFlashDraftModel):
        pass

    class Overridden(dm.DFlashDraftModel):
        def project_target_hidden(self, h):
            return h

    for cls, want in ((Own, True), (Overridden, False)):
        model_of = object.__new__(cls)
        model_of.__dict__.update(model.__dict__)
        assert local(model_of) is want
    split = object.__new__(Own)
    split.__dict__.update(fc_tp_columns=(0, 2), shards_context_fc=False)
    assert local(split) is False


def test_split_fc_projection_is_scatter_then_finish(monkeypatch):
    """Each rank scatters its fc columns into a zero row; the all-reduce of the rows, then the hidden norm,
    is the projection (what an overlapped tail runs in two halves on a side stream)."""
    peer = torch.zeros(2, 6)
    peer[:, :2] = torch.randn(2, 2)
    monkeypatch.setattr(
        dm,
        "get_parallel",
        lambda: SimpleNamespace(
            tp_group=SimpleNamespace(all_reduce=lambda t: t + peer)
        ),
    )
    model = SimpleNamespace(
        fc=lambda x: x[:, :2] * 3,
        fc_tp_columns=(2, 4),
        config=SimpleNamespace(hidden_size=6),
        hidden_norm=lambda x: x - 1,
    )
    x = torch.randn(2, 5)
    full = dm.DFlashDraftModel.scatter_fc_columns(model, x)
    expected = torch.zeros(2, 6)
    expected[:, 2:4] = x[:, :2] * 3
    torch.testing.assert_close(full, expected)
    torch.testing.assert_close(
        dm.DFlashDraftModel.finish_fc_columns(model, full), expected + peer - 1
    )
