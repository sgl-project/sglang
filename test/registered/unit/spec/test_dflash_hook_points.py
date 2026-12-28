"""The DFLASH named steps a plugin can wrap keep the stock behavior when nobody wraps them."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from sglang.kernels.ops.speculative import fused_kv_materialize as fkm
from sglang.srt.kernel_plugins.nvidia.dflash_binding import DFlashBinding
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.models import dflash as dm
from sglang.srt.speculative import dflash_worker_v2 as w2
from sglang.srt.speculative.dflash_aux_graph_runner import DFlashAuxGraphRunner
from sglang.srt.speculative.dflash_sparse_verify import DFlashSparseVerify
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention import flashattention_backend  # noqa: E402

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.fixture(autouse=True)
def _cpu_default_device():
    # Earlier tests in the same process may leave CUDA as the default device.
    with torch.device("cpu"):
        yield


class _WorkerState(SimpleNamespace):
    """The DFlashWorkerV2 state its named steps read (building a worker loads a draft
    model); the tests run the worker's own methods on it."""

    _round_view = w2.DFlashWorkerV2._round_view
    store_draft_kv_all_layers = w2.DFlashWorkerV2.store_draft_kv_all_layers


def _bare_worker(**fields):
    return _WorkerState(**fields)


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


def test_the_kimi_binding_module_still_exports_the_moved_names():
    from sglang.srt.kernel_plugins.nvidia import dflash_binding
    from sglang.srt.kernel_plugins.nvidia import kimi_k31_dflash_binding as kimi
    from sglang.srt.kernel_plugins.nvidia.kimi_k31_dflash_binding import (
        BINDINGS,
        CORRECTOR_BINDINGS,
        GUARDS,
        DFlashGuard,
        RoundAccept,
        RoundSampling,
        RoundVerify,
        SamplingParams,
        WorkerMember,
    )

    assert BINDINGS is dflash_binding.BINDINGS
    assert CORRECTOR_BINDINGS is dflash_binding.CORRECTOR_BINDINGS
    assert GUARDS is dflash_binding.GUARDS
    assert kimi.DFlashBinding is DFlashBinding
    assert DFlashGuard is dflash_binding.DFlashGuard
    assert RoundAccept is dflash_binding.RoundAccept
    assert RoundSampling is dflash_binding.RoundSampling
    assert RoundVerify is dflash_binding.RoundVerify
    assert SamplingParams is dflash_binding.SamplingParams
    assert WorkerMember is dflash_binding.WorkerMember
    assert {
        "BINDINGS",
        "CORRECTOR_BINDINGS",
        "GUARDS",
        "DFlashBinding",
        "DFlashGuard",
        "RoundAccept",
        "RoundSampling",
        "RoundVerify",
        "SamplingParams",
        "WorkerMember",
    } <= set(kimi.__all__)


def test_the_stock_verify_tail_leaves_the_argmax_to_the_shard():
    sparse_verify = DFlashSparseVerify(softcap=1.0, vocab_size=8, tp_size=2)
    # Its simulated-acceptance argmax comes from the shard (deferred_argmax).
    assert sparse_verify.target_argmax((torch.zeros(4, 2), torch.zeros(4, 2))) is None


class _Graph:
    def __init__(self):
        self.replays = 0

    def replay(self):
        self.replays += 1


def _aux_runner():
    runner = DFlashAuxGraphRunner(
        None,
        capture_bs=[2, 4],
        block_size=2,
        hidden_width=4,
        hidden_dtype=torch.float32,
        with_corrector=False,
        device=torch.device("cpu"),
    )
    runner.graphs = {2: _Graph(), 4: _Graph()}
    return runner


def _aux_worker(**fields):
    return _bare_worker(
        _aux_graph_runner=_aux_runner(),
        _aux_overlap=False,
        _aux_stream=None,
        **fields,
    )


def test_replay_aux_loads_the_bucket_and_replays_its_graph():
    worker = _aux_worker()
    runner = worker._aux_graph_runner
    runner.commit_lens.fill_(7)
    inputs = dict(
        target_hidden=torch.randn(2, 4),
        cache_loc=torch.tensor([5, 6]),
        positions=torch.tensor([1, 2]),
        commit_lens=torch.tensor([2], dtype=torch.int32),
    )
    assert w2.DFlashWorkerV2.replay_aux(worker, bs=1, **inputs)
    assert (runner.graphs[2].replays, runner.graphs[4].replays) == (1, 0)
    torch.testing.assert_close(runner.hidden[:2], inputs["target_hidden"])
    torch.testing.assert_close(runner.cache_loc[:2], inputs["cache_loc"])
    torch.testing.assert_close(runner.positions[:2], inputs["positions"])
    # The padded request of the bucket commits nothing.
    assert runner.commit_lens[:2].tolist() == [2, 0]

    # No graph past the largest bucket, and none without a runner.
    wide = dict(
        target_hidden=torch.randn(10, 4),
        cache_loc=torch.zeros(10),
        positions=torch.zeros(10),
        commit_lens=torch.ones(5),
    )
    assert not w2.DFlashWorkerV2.replay_aux(worker, bs=5, **wide)
    assert not w2.DFlashWorkerV2.replay_aux(
        _bare_worker(_aux_graph_runner=None), bs=1, **inputs
    )
    # A hidden-ready event needs the overlapped aux stream.
    assert not w2.DFlashWorkerV2.replay_aux(
        worker, bs=1, **inputs, hidden_ready=object()
    )
    assert runner.graphs[2].replays == 1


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
@pytest.mark.parametrize("learned_mask", [False, True])
def test_embed_draft_block_matches_the_noise_embedding(scale, borrowed, learned_mask):
    table = torch.randn(10, 4)
    block_ids = torch.tensor([[1, 2, 3], [4, 5, 6]])
    embed = nn.Embedding.from_pretrained(table * 3)
    mask = torch.randn(4) if learned_mask else None
    worker = _bare_worker(
        _full_embed_gpu=table if borrowed else None,
        _noise_embed_scale=scale,
        draft_model=SimpleNamespace(mask_embedding=mask),
    )
    out = w2.DFlashWorkerV2.embed_draft_block(
        worker, block_ids=block_ids, embed_module=embed
    )
    expected = (table if borrowed else table * 3)[block_ids] * scale
    if learned_mask:
        expected[:, 1:] = mask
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
        _quantized_hidden_projection=False,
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


def test_the_stock_lm_head_runs_its_plain_gemm_through_lm_head_matmul():
    hidden = torch.randn(3, 8)
    weight = torch.randn(5, 8, dtype=torch.bfloat16)
    calls = []

    def lm_head_matmul(**kwargs):
        calls.append(kwargs)
        return LogitsProcessor.lm_head_matmul(None, **kwargs)

    processor = SimpleNamespace(
        use_fp32_lm_head=False,
        use_fp32_lm_head_output=False,
        rl_on_policy_target=None,
        lm_head_matmul=lm_head_matmul,
    )
    logits = LogitsProcessor._compute_lm_head(
        processor, hidden, SimpleNamespace(weight=weight)
    )
    assert len(calls) == 1 and calls[0]["weight"] is weight
    torch.testing.assert_close(logits, torch.matmul(hidden.to(weight.dtype), weight.T))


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


# --- the FlashAttention extend view


def _fa():
    return flashattention_backend


_FlashAttentionBackend = flashattention_backend.FlashAttentionBackend


class _FAState(SimpleNamespace):
    """The FlashAttentionBackend state its extend path reads (building a backend needs a
    model runner and a CUDA device); the tests run the backend's own methods on it."""

    kv_layers = _FlashAttentionBackend.kv_layers
    _ver_for = _FlashAttentionBackend._ver_for
    _uses_image_mask = _FlashAttentionBackend._uses_image_mask
    extend_attention_view = _FlashAttentionBackend.extend_attention_view
    fused_store_and_attend = _FlashAttentionBackend.fused_store_and_attend
    forward_extend = _FlashAttentionBackend.forward_extend


def _fa_backend(**fields):
    return _FAState(
        **{
            **dict(
                local_attn_builder=None,
                use_sliding_window_kv_pool=False,
                fa_impl_ver=3,
                use_mla=False,
            ),
            **fields,
        }
    )


def _metadata(**fields):
    base = dict(
        image_token_ranges=None,
        swa_spec_metadata=None,
        swa_out_cache_loc=None,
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
    ).extend_attention_view(
        _layer(sliding_window_size=8), SimpleNamespace(_attn_output=None)
    )
    assert view.page_table is spec.page_table
    assert view.cu_seqlens_k is spec.cu_seqlens_k
    assert view.out is None


def _plain_layer():
    return SimpleNamespace(
        num_splits=None,
        head_dim=128,
        v_head_dim=128,
        tp_q_head_num=2,
        tp_k_head_num=2,
        layer_id=0,
        k_scale=None,
        v_scale=None,
        sliding_window_size=-1,
        attn_type=None,
        window_anchor_at_start=False,
        is_cross_attention=False,
        out_dtype=None,
    )


def _fused_backend(cls, **fields):
    return cls(
        **{
            **dict(
                fa_impl_ver=3,
                use_mla=False,
                fa_skip_kv_cache=False,
                topk=1,
                num_splits=0,
                forward_metadata=_metadata(),
            ),
            **fields,
        }
    )


def test_forward_extend_returns_the_fused_step_when_it_runs():
    sentinel = torch.ones(1)

    class Fused(_FAState):
        def fused_store_and_attend(self, *, q, k, v, layer, forward_batch):
            return sentinel

    q = k = v = torch.zeros(1)
    fb = SimpleNamespace(forward_mode=None, batch_size=2, _attn_output=None)
    assert _fused_backend(Fused).forward_extend(q, k, v, _plain_layer(), fb) is sentinel
    stock = _fa_backend()
    assert (
        stock.fused_store_and_attend(
            q=q, k=k, v=v, layer=_plain_layer(), forward_batch=fb
        )
        is None
    )


class _PastTheFusedStep(Exception):
    pass


@pytest.mark.parametrize(
    "case",
    [
        "no_save",
        "skip_kv_cache",
        "mla",
        "context_parallel",
        "image_mask",
        "anchored_window",
        "cross_attention",
        "cascade_verify",
        "output_dtype",
    ],
)
def test_forward_extend_does_not_offer_the_fused_step(monkeypatch, case):
    fa = _fa()
    offered = []

    class Fused(_FAState):
        def fused_store_and_attend(self, **kwargs):
            offered.append(kwargs)
            return torch.ones(1)

        def prepare_paged_mha_query(self, *args, **kwargs):
            raise _PastTheFusedStep

    store = SimpleNamespace(store=lambda *a: None, store_mla=lambda *a: None)
    cp = SimpleNamespace(
        materialize_full_kv=lambda *a, **k: None,
        materialize_full_mla_kv=lambda *a: None,
    )
    monkeypatch.setattr(fa.KVWriteLoc, "for_layer", lambda *a, **k: None)
    monkeypatch.setattr(fa, "window_write_locs", lambda *a: None)
    monkeypatch.setattr(fa, "get_cp_strategy", lambda: cp)
    fields = dict(
        token_to_kv_pool=SimpleNamespace(
            layer_router=SimpleNamespace(layer=lambda i: store)
        ),
        runner_ids=None,
        use_sliding_window_kv_pool=False,
        kv_cache_is_mxfp8=False,
    )
    layer, kwargs = _plain_layer(), {}
    if case == "no_save":
        kwargs["save_kv_cache"] = False
    elif case == "skip_kv_cache":
        fields["fa_skip_kv_cache"] = True
    elif case == "mla":
        fields["use_mla"] = True
    elif case == "context_parallel":
        monkeypatch.setattr(fa, "is_cp_active", lambda forward_batch: True)
    elif case == "image_mask":
        fields["forward_metadata"] = _metadata(
            image_token_ranges=torch.zeros(1), image_mask_sliding_layers_only=False
        )
    elif case == "anchored_window":
        layer.window_anchor_at_start = True
    elif case == "cross_attention":
        layer.is_cross_attention = True
    elif case == "cascade_verify":
        fields["topk"] = 2
    else:
        layer.out_dtype = torch.float32
    q = k = v = torch.zeros(1)
    with pytest.raises(_PastTheFusedStep):
        _fused_backend(Fused, **fields).forward_extend(
            q,
            k,
            v,
            layer,
            SimpleNamespace(forward_mode=None, batch_size=2, _attn_output=None),
            **kwargs,
        )
    assert offered == []


# --- the draft model's named steps


class _Conv:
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


def _decoder_layer():
    calls = {"norm": [], "attn": [], "mlp": []}
    with (
        patch.object(dm, "RMSNorm", lambda hidden_size, eps: _Norm(calls["norm"])),
        patch.object(
            dm, "DFlashMLP", lambda **kwargs: _Mlp(5.0, calls["mlp"], "down_proj")
        ),
    ):
        layer = dm.DFlashDecoderLayer(
            config=SimpleNamespace(hidden_size=3),
            layer_id=0,
            attention_cls=lambda **kwargs: _Attn(3.0, calls["attn"], "o_proj"),
            attention_conv=_Conv(),
            mlp_conv=_Conv(),
        )
    assert layer.post_self_attn_layernorm is None
    assert layer.post_feedforward_layernorm is None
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
    layer, calls = _decoder_layer()
    layer.defers_output = lambda h: fused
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


_LAYER_STEPS = (
    "defers_output",
    "defer_boundary_reduce",
    "sublayer_boundary",
    "norm_pdl_trigger_at_start",
)


def test_pass_through_around_hooks_keep_the_stock_layer(monkeypatch):
    """A plugin wraps the named steps through HookRegistry; the layer must call them
    through self, so every wrapper runs and pass-through wrappers change nothing."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    called = []

    def recorder(name):
        def around(original, *args, **kwargs):
            called.append(name)
            return original(*args, **kwargs)

        return around

    for name in _LAYER_STEPS:
        monkeypatch.setattr(
            dm.DFlashDecoderLayer, name, dm.DFlashDecoderLayer.__dict__[name]
        )
    monkeypatch.setattr(dm.DFlashDecoderLayer, "defers_output", lambda self, h: True)
    HookRegistry.reset()
    try:
        for name in _LAYER_STEPS:
            HookRegistry.register(
                f"sglang.srt.models.dflash.DFlashDecoderLayer.{name}",
                recorder(name),
                HookType.AROUND,
            )
        HookRegistry.apply_hooks()
        layer, _ = _decoder_layer()
        h, r = torch.randn(2, 3), torch.randn(2, 3)
        hidden, residual, pending = layer(None, h, None, r)
        out, res = layer.sublayer_boundary(
            hidden, boundary=pending, residual=residual, norm=layer.input_layernorm
        )
    finally:
        HookRegistry.reset()
    want_h, want_r, want_k = _stock_layer_forward(h, r, fused=True)
    torch.testing.assert_close(hidden, want_h)
    torch.testing.assert_close(residual, want_r)
    torch.testing.assert_close(pending.coefficients, want_k)
    torch.testing.assert_close(out, (hidden + want_k + residual) * 2)
    torch.testing.assert_close(res, hidden + want_k + residual)
    assert set(called) == set(_LAYER_STEPS)


def test_decoder_layer_defers_the_reduce_to_the_boundary():
    reduced = []
    layer, calls = _decoder_layer()
    for proj in (layer.self_attn.o_proj, layer.mlp.down_proj):
        proj.reduce_partial = lambda partial, name=proj.name: (
            reduced.append(name) or partial
        )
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


def test_decoder_layer_asks_each_norm_for_a_pdl_trigger_at_start():
    layer, calls = _decoder_layer()
    layer.norm_pdl_trigger_at_start = lambda norm, x: norm is layer.input_layernorm
    layer(None, torch.randn(2, 3), None, torch.randn(2, 3))
    assert calls["norm"] == [{"pdl_trigger_at_start": True}, {}]


@pytest.mark.parametrize("cast_x_before_out_mul", [False, True])
@pytest.mark.parametrize("with_residual", [False, True])
def test_rmsnorm_forwards_the_pdl_trigger_to_its_jit_kernels(
    monkeypatch, cast_x_before_out_mul, with_residual
):
    from sglang.srt.layers import layernorm

    seen = []
    for name in ("_jit_rmsnorm", "_jit_fused_add_rmsnorm"):
        monkeypatch.setattr(
            layernorm, name, lambda *args, **kwargs: seen.append(kwargs), raising=False
        )
    monkeypatch.setattr(
        layernorm, "_JIT_RMSNORM_DTYPES", (torch.bfloat16,), raising=False
    )
    monkeypatch.setattr(
        layernorm,
        "_is_supported_jit_rmsnorm_hidden_size",
        lambda h: True,
        raising=False,
    )
    norm = layernorm.RMSNorm(8, cast_x_before_out_mul=cast_x_before_out_mul).to(
        torch.bfloat16
    )
    norm.use_jit_rmsnorm = True
    x = torch.randn(2, 8, dtype=torch.bfloat16)
    residual = torch.randn(2, 8, dtype=torch.bfloat16) if with_residual else None
    norm.forward_cuda(x, residual, pdl_trigger_at_start=True)
    norm.forward_cuda(x, residual)
    assert [kwargs["pdl_trigger_at_start"] for kwargs in seen] == [True, False]


@pytest.mark.parametrize("with_residual", [False, True])
def test_a_native_rmsnorm_takes_and_ignores_the_pdl_trigger(with_residual):
    from sglang.srt.layers import layernorm

    norm = layernorm.RMSNorm(8, force_native=True)
    x = torch.randn(2, 8)
    residual = torch.randn(2, 8) if with_residual else None
    stock = norm(x, residual)
    triggered = norm(x, residual, pdl_trigger_at_start=True)
    torch.testing.assert_close(triggered, stock)


def test_mlp_gate_up_act_is_the_first_half_of_the_mlp():
    seen = []
    with (
        patch.object(
            dm, "MergedColumnParallelLinear", lambda *a, **k: lambda x: (x * 2, None)
        ),
        patch.object(
            dm,
            "RowParallelLinear",
            lambda *a, **k: lambda x, **kw: (seen.append(kw) or x * 3, None),
        ),
        patch.object(dm, "SiluAndMul", lambda: lambda x: x + 1),
    ):
        mlp = dm.DFlashMLP(SimpleNamespace(hidden_size=4, intermediate_size=4))
    assert mlp.gate_up_on_hipblaslt is False
    x = torch.randn(2, 4)
    torch.testing.assert_close(dm.DFlashMLP.gate_up_act(mlp, x), x * 2 + 1)
    torch.testing.assert_close(dm.DFlashMLP.forward(mlp, x), (x * 2 + 1) * 3)
    dm.DFlashMLP.forward(mlp, x, skip_all_reduce=True)
    assert seen == [{}, {"skip_all_reduce": True}]


def test_projection_is_local_only_for_the_stock_unsplit_projection():
    local = dm.DFlashDraftModel.projection_is_local

    class Inherits(dm.DFlashDraftModel):
        pass

    # Draft model state whose class keeps (Own) or overrides (Overridden) the stock
    # projection; building a DFlashDraftModel needs a checkpoint config and TP groups.
    class Own(SimpleNamespace):
        project_target_hidden = Inherits.project_target_hidden

    class Overridden(SimpleNamespace):
        def project_target_hidden(self, h):
            return h

    class DFlash2(SimpleNamespace):
        project_target_hidden = dm.DFlash2DraftModel.project_target_hidden

    assert Own.project_target_hidden is dm.DFlashDraftModel.project_target_hidden
    for cls, want in ((Own, True), (DFlash2, True), (Overridden, False)):
        model_of = cls(fc_tp_columns=None, shards_context_fc=False)
        assert local(model_of) is want
    split = Own(fc_tp_columns=(0, 2), shards_context_fc=False)
    assert local(split) is False


def test_split_fc_projection_is_scatter_then_finish(monkeypatch):
    """Each rank projects its fc columns without a collective; their gather, then the hidden norm,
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
        _fc_ag_comm=None,
    )
    model._gather_fc_columns = lambda local: dm.DFlashDraftModel._gather_fc_columns(
        model, local
    )
    x = torch.randn(2, 5)
    local = dm.DFlashDraftModel.scatter_fc_columns(model, x)
    torch.testing.assert_close(local, x[:, :2] * 3)
    expected = torch.zeros(2, 6)
    expected[:, 2:4] = x[:, :2] * 3
    torch.testing.assert_close(
        dm.DFlashDraftModel.finish_fc_columns(model, local), expected + peer - 1
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
