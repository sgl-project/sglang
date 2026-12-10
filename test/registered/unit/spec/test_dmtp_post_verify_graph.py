"""CPU unit tests for DMTP post-verify CUDA graph eligibility, staging, and stream sync."""

from __future__ import annotations

import contextlib
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative.dflash_utils import apply_dflash_simulated_acceptance
from sglang.srt.speculative.dmtp_post_verify_graph import DMTPPostVerifyGraphs, _load
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _make_worker(*, max_bs: int = 16, block_size: int = 8, need_mamba: bool = False):
    runner = SimpleNamespace(
        max_bs=max_bs,
        _replay_graph=lambda shape_key, fb: ("orig_replay", shape_key),
        _publish_read_done=lambda in_graph: None,
        run_in_capture=lambda shape_key: ("inline_capture", shape_key),
        model_runner=SimpleNamespace(shared_read_done_event="stale"),
    )
    mtp = SimpleNamespace(
        cuda_graph_runner_for_draft_extend=runner,
        plan_stream="orig_plan_stream",
        plan_stream_ctx="orig_plan_ctx",
        draft_runtime=SimpleNamespace(in_graph=True),
    )
    return SimpleNamespace(
        block_size=block_size,
        _mtp=mtp,
        _t1_proposer=SimpleNamespace(max_bs=max_bs),
        _selector_sample=None,
        _need_mamba_verify_commit=need_mamba,
        _draft_probs_buf=None,
        _simulated_acc_len_rng=None,
    )


def _make_sampling_info(
    *,
    bs: int = 4,
    is_all_greedy: bool = True,
    need_top_k: bool = False,
    need_top_p: bool = False,
    need_min_p: bool = False,
    sampling_seed=None,
    step_penalties=None,
):
    return SimpleNamespace(
        is_all_greedy=is_all_greedy,
        need_top_k_sampling=need_top_k,
        need_top_p_sampling=need_top_p,
        need_min_p_sampling=need_min_p,
        sampling_seed=sampling_seed,
        step_penalties=step_penalties,
        has_custom_logit_processor=False,
        logit_bias=None,
        watermark=None,
        temperatures=torch.ones((bs, 1), dtype=torch.float32),
        top_ks=torch.full((bs,), 50, dtype=torch.int32),
        top_ps=torch.full((bs,), 0.95, dtype=torch.float32),
    )


def _make_batch(bs: int = 4, *, sampling_info=None, idle: bool = False):
    return SimpleNamespace(
        seq_lens=torch.arange(10, 10 + bs, dtype=torch.int64),
        seq_lens_cpu=torch.arange(10, 10 + bs, dtype=torch.int64),
        req_pool_indices=torch.arange(1, 1 + bs, dtype=torch.int64),
        out_cache_loc=torch.arange(bs * 8, dtype=torch.int64),
        mamba_track_indices=None,
        sampling_info=sampling_info or _make_sampling_info(bs=bs),
        forward_mode=ForwardMode.IDLE if idle else ForwardMode.TARGET_VERIFY,
        has_grammar=False,
        multimodal_inputs=[None] * bs,
    )


def _make_graphs(
    monkeypatch,
    *,
    overlap: int = 2,
    disable_overlap_schedule: bool = False,
    enable_unified_memory: bool = False,
    enable_hierarchical_cache: bool = False,
    worker=None,
):
    monkeypatch.setenv("SGLANG_OPT_DMTP_POST_VERIFY_OVERLAP", str(overlap))
    schedule = SimpleNamespace(disable_overlap_schedule=disable_overlap_schedule)
    memory = SimpleNamespace(
        enable_unified_memory=enable_unified_memory,
        enable_hierarchical_cache=enable_hierarchical_cache,
    )
    with (
        patch(
            "sglang.srt.speculative.dmtp_post_verify_graph.get_schedule",
            return_value=schedule,
        ),
        patch(
            "sglang.srt.speculative.dmtp_post_verify_graph.get_memory",
            return_value=memory,
        ),
    ):
        return DMTPPostVerifyGraphs(worker=worker or _make_worker())


def test_invalid_overlap_mode_is_rejected(monkeypatch):
    """Out-of-range overlap modes must fail fast at init instead of silently running wrong."""
    for bad in (-1, 3):
        with pytest.raises(ValueError, match="SGLANG_OPT_DMTP_POST_VERIFY_OVERLAP"):
            _make_graphs(monkeypatch, overlap=bad)


@pytest.mark.parametrize(
    "flag_kwargs",
    [
        {"disable_overlap_schedule": True},
        {"enable_unified_memory": True},
        {"enable_hierarchical_cache": True},
    ],
    ids=["no-overlap-sched", "unified-memory", "hicache"],
)
def test_side_stream_overlap_falls_back_when_unsafe(monkeypatch, flag_kwargs):
    """Side-stream replay requires overlap scheduling without unified memory or HiCache."""
    graphs = _make_graphs(monkeypatch, overlap=2, **flag_kwargs)
    assert graphs.overlap_mode == 0


def test_eligibility_key_rejects_unsupported_batches_and_tracks_pointers(monkeypatch):
    """Ineligible batches must return None; distinct shapes or buffer addresses must not collide."""
    worker = _make_worker(max_bs=8)
    graphs = _make_graphs(monkeypatch, overlap=0, worker=worker)

    bs = 4
    logits_out = SimpleNamespace(
        next_token_logits=torch.zeros((bs * 8, 32)),
        hidden_states=torch.zeros((bs * 8, 16)),
    )
    draft_tokens = torch.zeros((bs, 8), dtype=torch.int64)
    draft_input = SimpleNamespace(max_top_k=8, uniform_top_k_value=8)
    batch = _make_batch(bs=bs)

    base_key = graphs._key(batch, logits_out, draft_tokens, draft_input)
    assert base_key is not None

    # Distinct buffer pointer produces a distinct key so captured addresses stay valid.
    other_logits = SimpleNamespace(
        next_token_logits=logits_out.next_token_logits.clone(),
        hidden_states=logits_out.hidden_states,
    )
    assert graphs._key(batch, other_logits, draft_tokens, draft_input) != base_key

    # Ineligible cases all return None.
    assert graphs._key(_make_batch(bs=9), logits_out, draft_tokens, draft_input) is None
    assert (
        graphs._key(
            _make_batch(bs=bs, idle=True), logits_out, draft_tokens, draft_input
        )
        is None
    )
    assert (
        graphs._key(
            _make_batch(
                bs=bs, sampling_info=_make_sampling_info(bs=bs, sampling_seed=7)
            ),
            logits_out,
            draft_tokens,
            draft_input,
        )
        is None
    )
    assert (
        graphs._key(
            _make_batch(
                bs=bs, sampling_info=_make_sampling_info(bs=bs, need_min_p=True)
            ),
            logits_out,
            draft_tokens,
            draft_input,
        )
        is None
    )
    assert (
        graphs._key(
            _make_batch(
                bs=bs,
                sampling_info=_make_sampling_info(bs=bs, step_penalties=object()),
            ),
            logits_out,
            draft_tokens,
            draft_input,
        )
        is None
    )
    mm_batch = _make_batch(bs=bs)
    mm_batch.multimodal_inputs = [object(), None, None, None]
    assert graphs._key(mm_batch, logits_out, draft_tokens, draft_input) is None
    assert (
        graphs._key(
            batch,
            SimpleNamespace(
                next_token_logits=None, hidden_states=logits_out.hidden_states
            ),
            draft_tokens,
            draft_input,
        )
        is None
    )


def test_body_accept_copies_aliased_outputs_into_dedicated_slot_buffers(monkeypatch):
    """Non-greedy accept may return fresh/pool tensors; _body_accept must isolate them per slot."""
    bs, block = 3, 8
    worker = _make_worker(max_bs=8, block_size=block)
    shared_pool_accept = torch.empty((bs,), dtype=torch.int32)
    shared_pool_bonus = torch.empty((bs,), dtype=torch.int64)

    def fake_accept_block(
        *,
        candidates,
        next_token_logits,
        sampling_info,
        draft_input,
        prefix_lens,
        bs,
        out_buffers,
        forced_num_accept_tokens,
    ):
        del candidates, next_token_logits, sampling_info, draft_input, prefix_lens
        # Simulate pool-allocated accept_len & bonus that get overwritten next round.
        val = int(forced_num_accept_tokens)
        shared_pool_accept.fill_(val - 1)
        shared_pool_bonus.fill_(100 + val)
        _, commit_buf, _, toks_buf, _ = out_buffers
        commit_buf.fill_(val)
        toks_buf.fill_(200 + val)
        return shared_pool_accept, commit_buf, shared_pool_bonus, toks_buf, None, None

    worker._accept_block = fake_accept_block
    graphs = _make_graphs(monkeypatch, overlap=0, worker=worker)

    logits_out = SimpleNamespace(
        next_token_logits=torch.zeros((bs * block, 16)),
        hidden_states=torch.zeros((bs * block, 8)),
    )
    draft_tokens = torch.zeros((bs, block), dtype=torch.int64)
    draft_input = SimpleNamespace(max_top_k=4, uniform_top_k_value=4)
    batch = _make_batch(bs=bs)
    inputs = {
        "seq_lens": batch.seq_lens,
        "req_pool_indices": batch.req_pool_indices,
        "verify_cache_loc": torch.arange(bs * block, dtype=torch.int64),
        "positions": torch.arange(bs * block, dtype=torch.int64),
    }

    slot0 = graphs._make_slot(
        batch, logits_out, draft_tokens, draft_input, inputs, forced=3
    )
    slot1 = graphs._make_slot(
        batch, logits_out, draft_tokens, draft_input, inputs, forced=5
    )

    out0 = graphs._body_accept(slot0)
    out1 = graphs._body_accept(slot1)

    # Running slot1 must not overwrite slot0's outputs even though fake_accept_block reused shared tensors.
    assert out0[0].tolist() == [2, 2, 2]
    assert out0[1].tolist() == [3, 3, 3]
    assert out0[2].tolist() == [103, 103, 103]
    assert out0[4].tolist() == (batch.seq_lens + 3).tolist()
    assert out1[0].tolist() == [4, 4, 4]
    assert out1[2].tolist() == [105, 105, 105]
    assert out1[4].tolist() == (batch.seq_lens + 5).tolist()


def test_batch_view_does_not_mutate_scheduler_batch(monkeypatch):
    """_batch_view swaps staged tensors and clears seq_lens_cpu without mutating live batch."""
    bs, block = 2, 8
    worker = _make_worker(max_bs=8, block_size=block)
    graphs = _make_graphs(monkeypatch, overlap=0, worker=worker)
    batch = _make_batch(bs=bs)
    orig_seq_lens = batch.seq_lens
    orig_seq_lens_cpu = batch.seq_lens_cpu
    logits_out = SimpleNamespace(
        next_token_logits=torch.zeros((bs * block, 16)),
        hidden_states=torch.zeros((bs * block, 8)),
    )
    inputs = {
        "seq_lens": batch.seq_lens,
        "req_pool_indices": batch.req_pool_indices,
        "verify_cache_loc": torch.arange(bs * block, dtype=torch.int64),
        "positions": torch.arange(bs * block, dtype=torch.int64),
    }
    slot = graphs._make_slot(
        batch,
        logits_out,
        torch.zeros((bs, block), dtype=torch.int64),
        SimpleNamespace(max_top_k=4, uniform_top_k_value=4),
        inputs,
        forced=None,
    )

    view = graphs._batch_view(batch, slot)
    assert view.seq_lens is slot.staged["seq_lens"]
    assert view.seq_lens_cpu is None
    assert batch.seq_lens is orig_seq_lens
    assert batch.seq_lens_cpu is orig_seq_lens_cpu


def test_side_stream_done_and_join_state_machine(monkeypatch):
    """side_stream_done must transitively fence both side streams and clear on join."""
    graphs = _make_graphs(monkeypatch, overlap=2)
    waited = []
    fake_stream = SimpleNamespace(wait_event=lambda ev: waited.append(ev))
    graphs._mtp_done = "mtp_event"
    graphs._mamba_done = "mamba_event"

    assert graphs.side_stream_done() is None

    graphs._mtp_pending = True
    graphs._mamba_pending = True
    # In overlap=2, _mamba_stream waits on _mtp_done, so _mamba_done fences both.
    assert graphs.side_stream_done() == "mamba_event"

    with patch("torch.cuda.current_stream", return_value=fake_stream):
        graphs.join_mtp()
        assert waited == ["mtp_event"]
        assert not graphs._mtp_pending
        assert graphs._mamba_pending
        assert graphs.side_stream_done() == "mamba_event"

        graphs.join_mamba()
        assert waited == ["mtp_event", "mamba_event"]
        assert not graphs._mamba_pending
        assert graphs.side_stream_done() is None

        # Non-Mamba / overlap=1: only _mtp_pending is set.
        graphs._mtp_pending = True
        assert graphs.side_stream_done() == "mtp_event"
        graphs.join_all()
        assert waited == ["mtp_event", "mamba_event", "mtp_event"]
        assert graphs.side_stream_done() is None


def test_mtp_capture_hooks_inline_and_restore_on_error(monkeypatch):
    """Capture hooks must route replay to run_in_capture and restore state on exceptions."""
    worker = _make_worker()
    graphs = _make_graphs(monkeypatch, overlap=0, worker=worker)
    runner = worker._mtp.cuda_graph_runner_for_draft_extend
    orig_replay = runner._replay_graph
    orig_publish = runner._publish_read_done
    slot = SimpleNamespace(mtp_shape_key=None)

    with pytest.raises(RuntimeError, match="boom"):
        with graphs._mtp_capture_hooks(slot):
            assert worker._mtp.plan_stream is None
            assert isinstance(worker._mtp.plan_stream_ctx, contextlib.nullcontext)
            assert runner._replay_graph("k16", None) == ("inline_capture", "k16")
            assert slot.mtp_shape_key == "k16"
            raise RuntimeError("boom")

    assert runner._replay_graph is orig_replay
    assert runner._publish_read_done is orig_publish
    assert worker._mtp.plan_stream == "orig_plan_stream"
    assert worker._mtp.plan_stream_ctx == "orig_plan_ctx"


def test_load_fallback_copies_mixed_dtypes():
    """Fallback _load path must copy every staged tensor across distinct dtypes."""
    slot = SimpleNamespace(
        load_plan=None,
        staged={
            "seq_lens": torch.zeros(4, dtype=torch.int64),
            "top_ks": torch.zeros(4, dtype=torch.int32),
            "temperatures": torch.zeros((4, 1), dtype=torch.float32),
        },
    )
    inputs = {
        "seq_lens": torch.tensor([11, 22, 33, 44], dtype=torch.int64),
        "top_ks": torch.tensor([8, 16, 32, 64], dtype=torch.int32),
        "temperatures": torch.tensor([[0.5], [0.7], [1.0], [1.2]], dtype=torch.float32),
    }
    _load(slot, inputs)
    for k, expected in inputs.items():
        assert torch.equal(slot.staged[k], expected)


def test_apply_dflash_simulated_acceptance_respects_forced_len():
    """Passing forced_num_accept_tokens must pin the commit length without drawing RNG."""
    bs, block, vocab = 2, 8, 16
    candidates = torch.arange(bs * block, dtype=torch.int64).view(bs, block)
    logits = torch.zeros((bs * block, vocab), dtype=torch.float32)
    logits[:, 5] = 10.0
    accept_len = torch.zeros(bs, dtype=torch.int32)
    commit_lens = torch.zeros(bs, dtype=torch.int32)
    bonus = torch.zeros(bs, dtype=torch.int64)
    out_tokens = torch.full((bs, block), -1, dtype=torch.int64)
    prefix_lens = torch.tensor([10, 20], dtype=torch.int64)
    new_seq_lens = torch.zeros(bs, dtype=torch.int64)

    gen = torch.Generator().manual_seed(123)
    state_before = gen.get_state().clone()
    ret = apply_dflash_simulated_acceptance(
        candidates=candidates,
        next_token_logits=logits,
        target_predict=None,
        accept_len=accept_len,
        commit_lens=commit_lens,
        bonus=bonus,
        out_tokens=out_tokens,
        simulate_acc_len=4.5,
        simulate_acc_method="multinomial",
        simulate_acc_token_mode="real-draft-token",
        generator=gen,
        prefix_lens=prefix_lens,
        new_seq_lens=new_seq_lens,
        forced_num_accept_tokens=6,
    )
    assert torch.equal(gen.get_state(), state_before)
    assert accept_len.tolist() == [5, 5]
    assert commit_lens.tolist() == [6, 6]
    assert bonus.tolist() == [5, 5]
    assert ret is None
    assert torch.equal(out_tokens[:, :5], candidates[:, 1:6])
    assert out_tokens[:, 5].tolist() == [5, 5]


def test_presize_isolates_fused_kv_workspace_from_prefill_regrowth(monkeypatch):
    """Captured df_kv graphs must bind a dedicated decode-sized workspace so later
    prefill regrowth on FusedKVMaterializeHelper cannot free captured buffers."""

    class FakeFusedKVHelper:
        def __init__(self):
            self.flat_kv_weight = torch.empty((4, 8), dtype=torch.bfloat16)
            self.rotary_emb = SimpleNamespace(
                cos_sin_cache=torch.zeros((128, 8), dtype=torch.float32)
            )
            self._workspace_capacity = 0
            self._workspace_dtype = None
            self._proj_workspace = None
            self._k_workspace = None
            self._v_workspace = None
            self.alloc_calls = []

        def _ensure_workspace(self, total_ctx: int, dtype: torch.dtype) -> None:
            if (
                self._workspace_capacity >= total_ctx
                and self._workspace_dtype == dtype
                and self._proj_workspace is not None
                and self._k_workspace is not None
                and self._v_workspace is not None
            ):
                return
            cap = max(1, total_ctx)
            if self._workspace_capacity > 0:
                cap = max(cap, self._workspace_capacity * 2)
            self.alloc_calls.append((cap, dtype))
            self._proj_workspace = torch.empty((cap, 4), dtype=dtype)
            self._k_workspace = torch.empty((1, cap, 1, 2), dtype=dtype)
            self._v_workspace = torch.empty_like(self._k_workspace)
            self._workspace_capacity = cap
            self._workspace_dtype = dtype

    helper = FakeFusedKVHelper()
    # Simulate an initial warmup prefill smaller than a later golden prefill.
    helper._ensure_workspace(32, torch.bfloat16)
    orig_prefill_proj = helper._proj_workspace

    worker = _make_worker(max_bs=8, block_size=8)
    worker._fused_kv_helper = helper
    graphs = _make_graphs(monkeypatch, overlap=2, worker=worker)
    logits_out = SimpleNamespace(
        next_token_logits=torch.zeros((8, 16), dtype=torch.float32),
        hidden_states=torch.zeros((8, 8), dtype=torch.bfloat16),
    )

    graphs._presize(logits_out)

    # Prefill workspace is untouched; capture workspace has capacity max_bs * block.
    assert helper._proj_workspace is orig_prefill_proj
    assert helper._workspace_capacity == 32
    assert graphs._df_kv_workspace is not None
    cap, dtype, cap_proj, cap_k, cap_v = graphs._df_kv_workspace
    assert cap == 64
    assert dtype == torch.bfloat16
    assert cap_proj is not orig_prefill_proj
    assert any(t is helper.rotary_emb.cos_sin_cache for t in graphs._keepalive)

    # Capture context binds the dedicated workspace (no regrowth during capture)
    # and restores the prefill workspace even on exception.
    allocs_before = len(helper.alloc_calls)
    with pytest.raises(RuntimeError, match="capture-err"):
        with graphs._df_kv_capture_workspace():
            assert helper._proj_workspace is cap_proj
            assert helper._k_workspace is cap_k
            assert helper._v_workspace is cap_v
            helper._ensure_workspace(64, torch.bfloat16)
            assert len(helper.alloc_calls) == allocs_before
            raise RuntimeError("capture-err")
    assert helper._proj_workspace is orig_prefill_proj

    # A much larger later prefill regrows helper's workspace without affecting the
    # dedicated capture workspace pinned by DMTPPostVerifyGraphs.
    helper._ensure_workspace(4096, torch.bfloat16)
    assert helper._workspace_capacity >= 4096
    assert helper._proj_workspace is not orig_prefill_proj
    assert helper._proj_workspace is not cap_proj

    with graphs._df_kv_capture_workspace():
        assert helper._proj_workspace is cap_proj
        assert helper._k_workspace is cap_k
        assert helper._v_workspace is cap_v
    assert helper._workspace_capacity >= 4096
