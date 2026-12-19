"""DFLASH on DSpark's confidence-scheduled verify: the planner takes the worker's
confidence, acceptance stops at the planned verify length, and the confidence
feature reads the selector row each draft token came from."""

import sys
import types

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.models.dflash import CandidateSelector
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.speculative import dflash_worker_v2 as worker_mod
from sglang.srt.speculative.dspark_components import dspark_planner
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=19, suite="base-a-test-cpu")


def test_greedy_graph_selection_across_verify_steps():
    from types import SimpleNamespace
    from unittest.mock import patch

    from sglang.srt.layers.logits_processor import (
        VERIFY_DFLASH_GREEDY,
        VERIFY_FULL_LOGITS,
        VERIFY_VOCAB_SHARDS,
    )
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )
    from sglang.srt.speculative.dflash_verify_epilogue import DFlashVerifyEpilogue

    class Worker:
        _selector_sample = None
        _can_skip_verify_logits = worker_mod.DFlashWorkerV2._can_skip_verify_logits
        _verify_epilogue = DFlashVerifyEpilogue(
            max_bs=4, block_size=3, device="cpu", logits_processor=None
        )

    worker = Worker()
    runner = SimpleNamespace(
        _dflash_epilogue=worker._verify_epilogue, _verify_logits_processor=None
    )
    facts = SimpleNamespace(all_greedy=True, edits_logits=False)
    batch = SimpleNamespace(
        batch_size=4,
        forward_mode=ForwardMode.TARGET_VERIFY,
        spec_info=SimpleNamespace(),
        sampling_info=SimpleNamespace(facts=facts, sampling_mask_batch_indices=None),
        return_logprob=False,
    )

    def select(layout=None, padded=False):
        batch.spec_info.fold_greedy_accept = (
            worker_mod.DFlashWorkerV2._can_fold_greedy_accept(
                worker, SimpleNamespace(batch=batch), layout
            )
        )
        return DecodeCudaGraphRunner._resolve_logits_variant(
            runner, batch, padded=padded
        )

    assert select() == VERIFY_DFLASH_GREEDY
    facts.all_greedy = False
    assert select() is None
    processor = SimpleNamespace(verify_uses_vocab_shards=lambda _: False)
    with patch.object(runner, "_verify_logits_processor", processor):
        assert select() == VERIFY_FULL_LOGITS
        assert select(padded=True) == VERIFY_VOCAB_SHARDS
        facts.all_greedy = True
        assert select() == VERIFY_FULL_LOGITS
    assert select(padded=True) == VERIFY_DFLASH_GREEDY
    assert select(layout=object()) is None
    for obj, field, value in (
        (facts, "edits_logits", True),
        (batch, "return_logprob", True),
        (batch.sampling_info, "sampling_mask_batch_indices", [0]),
        (worker, "_selector_sample", object()),
        (worker, "_verify_epilogue", None),
        (batch, "forward_mode", ForwardMode.IDLE),
    ):
        with patch.object(obj, field, value):
            assert select() is None, field


def test_kda_verify_uses_allocator_page(monkeypatch):
    """DCP8 must use the 512-token checkpoint grid even with 64-token local pages."""
    from unittest.mock import Mock

    from sglang.srt.layers.attention.hybrid_attn_backend import HybridAttnBackend
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        HybridLinearAttnBackend,
    )

    worker = Mock(
        device="cpu",
        block_size=6,
        page_size=64,
        _need_mamba_verify_commit=True,
        _streaming_session_enabled=False,
    )
    worker._tp_sync.enabled.return_value = False
    runner = worker.target_worker.model_runner
    runner.decode_graph_runner_cls = None
    runner.token_to_kv_pool_allocator.page_size = 512
    runner.attn_backend = Mock(spec=HybridAttnBackend)
    backend = Mock(spec=HybridLinearAttnBackend)
    runner.attn_backend.target_verify_backend.return_value = backend
    pool = types.SimpleNamespace(replayssm_is_kda=True)
    backend.linear_attn_backend = types.SimpleNamespace(state_pool=pool)
    worker._can_capture_kda_commit = lambda b: (
        worker_mod.DFlashWorkerV2._can_capture_kda_commit(worker, b)
    )
    execution = Mock()
    execution.graph.cuda_graph_config.decode = types.SimpleNamespace(
        backend=worker_mod.Backend.FULL, bs=[1, 2, 4]
    )
    execution.mamba.enable_mamba_extra_buffer = True
    monkeypatch.setattr(worker_mod, "get_exec", lambda: execution)
    monkeypatch.setattr(
        worker_mod,
        "get_parallel",
        lambda: types.SimpleNamespace(pp_size=1, attn_dp_enabled=False),
    )
    monkeypatch.setattr(worker_mod, "is_cuda", lambda: True)
    monkeypatch.setattr(worker_mod, "is_dmtp_draft_config", lambda _: False)
    monkeypatch.setattr(worker_mod, "SIMULATE_ACC_LEN", 0)
    monkeypatch.setattr(worker_mod, "mamba_track_grid", lambda page: max(page, 256))
    build = worker_mod.DFlashWorkerV2._maybe_build_verify_epilogue
    flag = envs.SGLANG_ENABLE_SPEC_POST_VERIFY_CUDA_GRAPH
    with envs.SGLANG_OPT_DFLASH_VERIFY_EPILOGUE.override(True):
        with flag.override(False):
            assert not build(worker).fold_kda
        with flag.override(True):
            worker._verify_epilogue = build(worker)
            assert worker._verify_epilogue.fold_kda
            worker._streaming_session_enabled = True
            assert not build(worker).fold_kda
            worker._streaming_session_enabled = False
            runner.attn_backend = backend
            pool.replayssm_is_kda = False
            assert not build(worker).fold_kda
    verify = Mock()
    verify.batch.tree_cache.page_size = 512
    eligible = worker_mod.DFlashWorkerV2._can_fold_greedy_accept
    assert eligible(worker, verify, None)
    verify.batch.tree_cache.page_size = 64
    assert not eligible(worker, verify, None)


@pytest.mark.parametrize("tracking", [False, True])
def test_kda_replay_requires_exact_live_slots(tracking):
    from types import SimpleNamespace
    from unittest.mock import patch

    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.speculative import dflash_verify_epilogue as ve

    epilogue = ve.DFlashVerifyEpilogue(
        max_bs=4,
        block_size=3,
        device="cpu",
        logits_processor=None,
        fold_kda=True,
        track_interval=8 if tracking else None,
    )
    model = SimpleNamespace(attn_backend=object(), enable_elastic_ep=False)
    runner = SimpleNamespace(
        model_runner=model,
        attn_backend=model.attn_backend,
        require_mlp_tp_gather=False,
        enable_two_batch_overlap=False,
    )
    assert epilogue.supports_runner(runner)
    with patch.object(model, "enable_elastic_ep", True):
        assert not epilogue.supports_runner(runner)
    for field in ("attn_backend", "require_mlp_tp_gather", "enable_two_batch_overlap"):
        with patch.object(runner, field, True):
            assert not epilogue.supports_runner(runner)
    ids = torch.arange(4)
    spec = SimpleNamespace(fold_greedy_accept=True, draft_token=torch.arange(12))
    batch = SimpleNamespace(
        batch_size=4,
        forward_mode=ForwardMode.TARGET_VERIFY,
        spec_info=spec,
        mamba_track_indices=ids if tracking else None,
    )
    assert not epilogue.can_replay(batch, padded=False)
    epilogue.captured_bs.add(4)
    assert epilogue.can_replay(batch, padded=False)
    assert not epilogue.can_replay(batch, padded=True)
    for obj, field, value in (
        (spec, "draft_token", spec.draft_token[:-3]),
        (spec, "fold_greedy_accept", False),
        (batch, "mamba_track_indices", ids[:-1]),
        (batch, "mamba_track_indices", None if tracking else ids),
        (ve, "has_replay_hooks", lambda: True),
    ):
        with patch.object(obj, field, value):
            assert not epilogue.can_replay(batch, padded=False), field


def _greedy_accept(candidates, target_predict, cutoff_verify_lens):
    worker = types.SimpleNamespace(
        _selector_sample=None,
        _tp_sync=types.SimpleNamespace(sync=lambda site, tensor: tensor),
        _use_triton_accept_bonus=False,
        block_size=candidates.shape[1],
    )
    return worker_mod.DFlashWorkerV2._accept_block(
        worker,
        candidates=candidates,
        next_token_logits=None,
        sampling_info=SamplingBatchInfo.greedy(
            candidates.shape[0], vocab_size=8, device="cpu"
        ),
        draft_input=None,
        prefix_lens=torch.tensor([10, 20]),
        bs=candidates.shape[0],
        target_predict=target_predict,
        cutoff_verify_lens=cutoff_verify_lens,
    )


def test_greedy_accept_stops_at_planned_verify_len():
    # Row 0's drafts all match; row 1 mismatches at its third draft.
    candidates = torch.tensor([[5, 1, 2, 3, 4], [6, 7, 8, 0, 9]])
    target_predict = torch.tensor([[1, 2, 3, 4, 11], [7, 8, 12, 13, 14]])

    full = _greedy_accept(candidates, target_predict, None)
    assert full.num_correct_drafts.tolist() == [4, 2]
    assert full.cap_trim_lens is None

    accept = _greedy_accept(
        candidates, target_predict, torch.tensor([3, 5], dtype=torch.int32)
    )
    # Row 0 verified 2 drafts: it keeps them and takes the target token after
    # the last verified row as its bonus. Row 1 rejected inside its window.
    assert accept.num_correct_drafts.tolist() == [2, 2]
    assert accept.cap_trim_lens.tolist() == [2, 0]
    assert accept.bonus_tokens.tolist() == [3, 12]
    assert accept.accept_lens.tolist() == [3, 3]
    assert accept.tokens[:, :3].tolist() == [[1, 2, 3], [7, 8, 12]]


class _RecordingEstimator:
    def predict(self, *, logits, temperatures, features_out, predictions_out):
        self.scores, self.temperatures = logits, temperatures
        return logits.amax(dim=-1), logits.amax(dim=-1).sigmoid()


def test_feature_scores_the_selector_row_each_token_was_drawn_from():
    selector = CandidateSelector(hidden_size=4, vocab_size=64, state_rank=2, top_k=4)
    torch.manual_seed(3)
    bs, slots, top_k = 3, 5, 4
    candidate_ids = torch.stack(
        [torch.randperm(64)[: slots * top_k].view(slots, top_k) for _ in range(bs)]
    )
    scores = torch.randn(bs, slots, top_k, top_k)
    temperatures = torch.tensor([0.7, 1.3, 1e-5])
    greedy_mask = torch.tensor([False, False, True])
    tokens, _ = selector.sample_path(
        candidate_ids=candidate_ids,
        scores=scores,
        uniforms=torch.rand(bs, slots),
        temperatures=temperatures,
        greedy_mask=greedy_mask,
    )

    estimator = _RecordingEstimator()
    worker_mod._walked_confidence(
        estimator,
        candidate_ids=candidate_ids,
        scores=scores,
        tokens=tokens,
        temperatures=temperatures,
        greedy_mask=greedy_mask,
    )

    for b in range(bs):
        previous = 0
        for slot in range(slots):
            torch.testing.assert_close(
                estimator.scores[b, slot], scores[b, slot, previous]
            )
            previous = int((candidate_ids[b, slot] == tokens[b, slot]).nonzero())
    # A greedy row is scored at temperature 1, a sampled row at its own.
    torch.testing.assert_close(estimator.temperatures, torch.tensor([0.7, 1.3, 1.0]))


def _patch_planner_context(monkeypatch):
    spec = types.SimpleNamespace(
        speculative_dspark_align_verify_tokens_to_graph_tier=False,
        speculative_dspark_confidence_sts_path=None,
        speculative_dspark_sps_table_path=None,
    )
    monkeypatch.setattr(dspark_planner, "get_spec", lambda: spec)
    monkeypatch.setattr(
        dspark_planner,
        "get_schedule",
        lambda: types.SimpleNamespace(
            launches_before_result=True, max_running_requests=4
        ),
    )
    monkeypatch.setattr(dspark_planner, "is_dp_attention_enabled", lambda: False)


def _planner(*, online_confidence):
    return dspark_planner.DSparkVerifyPlanner(
        draft_model=types.SimpleNamespace(),
        gamma=3,
        model_runner=types.SimpleNamespace(decode_cuda_graph_runner=None),
        device=torch.device("cpu"),
        tp_rank=1,
        verify_num_draft_tokens=4,
        tp_sync=types.SimpleNamespace(sync=lambda site, tensor: tensor),
        online_confidence=online_confidence,
    )


def test_planner_schedules_online_confidence_without_a_head(monkeypatch):
    _patch_planner_context(monkeypatch)
    with envs.SGLANG_RAGGED_VERIFY_MODE.override("cap-accept"):
        with pytest.raises(ValueError, match="confidence head"):
            _planner(online_confidence=False)
        planner = _planner(online_confidence=True)
        assert planner.schedules_verify_budget and planner.carries_confidence

        confidence = torch.tensor(
            [[0.9, 0.9, 0.9], [0.2, 0.9, 0.9], [0.9, 0.8, 0.1]], dtype=torch.float32
        )
        layout = planner.schedule_layout(
            req_pool_indices=torch.tensor([1, 2, 3]),
            prefix_lens=torch.tensor([5, 6, 7]),
            device=torch.device("cpu"),
            confidence=confidence,
            budget=4,
        )
    # The four most likely drafts by survival: request 0's three and request
    # 2's first; each request also verifies its anchor.
    assert layout.verify_lens.tolist() == [4, 1, 2]


def test_compact_plan_on_the_full_block_graph_verifies_every_draft(monkeypatch):
    _patch_planner_context(monkeypatch)
    monkeypatch.setattr(
        dspark_planner,
        "build_sps_cost_table",
        lambda **_: dspark_planner.SpsCostTable(
            sample_batch_tokens=[1, 16],
            sample_steps_per_sec=[2.0, 1.0],
            max_batch_tokens=16,
        ),
    )
    # Compact graphs of 4, 8, 12 and 16 tokens for blocks of 4 tokens.
    runner = types.SimpleNamespace(
        ragged_verify_mode=True, capture_num_tokens=[4, 8, 12, 16], max_bs=4
    )
    with envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"):
        planner = dspark_planner.DSparkVerifyPlanner(
            draft_model=types.SimpleNamespace(),
            gamma=3,
            model_runner=types.SimpleNamespace(decode_cuda_graph_runner=runner),
            device=torch.device("cpu"),
            tp_rank=1,
            verify_num_draft_tokens=4,
            tp_sync=types.SimpleNamespace(sync=lambda site, tensor: tensor),
            online_confidence=True,
        )

        def plan(bs, budget):
            return planner.schedule_layout(
                req_pool_indices=torch.arange(1, bs + 1),
                prefix_lens=torch.full((bs,), 5),
                device=torch.device("cpu"),
                confidence=torch.tensor([[0.9, 0.5, 0.1]] * bs),
                budget=budget,
            )

        # Any plan of a single request replays the 4-token graph of its block.
        assert not planner.plans_verify_budget(num_reqs=1)
        single = plan(1, 0)
        assert single.is_full_block(4) and plan(1, 2) is single

        # Three requests: 9 planned tokens replay the 12-token graph of the
        # full blocks, so every draft is verified; 7 fit the 8-token graph.
        assert planner.plans_verify_budget(num_reqs=3)
        full = plan(3, 6)
        assert full.is_full_block(4) and full.verify_lens.tolist() == [4, 4, 4]
        trimmed = plan(3, 4)
        assert not trimmed.is_full_block(4)
        assert trimmed.graph_num_tokens == 8 and int(trimmed.verify_lens.sum()) == 7


def test_observe_grades_verified_drafts_and_counts_uncapped_correct_drafts():
    class Recorder:
        def observe(self, *, features, num_correct_drafts, num_graded_drafts):
            self.calls.append(
                (features, num_graded_drafts.tolist(), num_correct_drafts.tolist())
            )

    estimator = Recorder()
    estimator.calls = []
    feature = torch.zeros(3, 4)
    worker = types.SimpleNamespace(
        _acceptance_estimator=estimator, _draft_feature=feature, block_size=5
    )
    num_correct_drafts = torch.tensor([2, 4, 0], dtype=torch.int32)
    cap_trim_lens = torch.tensor([1, 0, 0], dtype=torch.int32)
    worker_mod.DFlashWorkerV2._observe_acceptance(
        worker,
        accept=types.SimpleNamespace(
            num_correct_drafts=num_correct_drafts, cap_trim_lens=cap_trim_lens
        ),
        layout=None,
    )
    layout = types.SimpleNamespace(
        verify_lens=torch.tensor([3, 5, 1], dtype=torch.int32)
    )
    worker_mod.DFlashWorkerV2._observe_acceptance(
        worker,
        accept=types.SimpleNamespace(
            num_correct_drafts=num_correct_drafts, cap_trim_lens=None
        ),
        layout=layout,
    )
    # cap-accept verifies the whole block, so the drafts the cutoff trimmed are
    # still correct; compact grades only the verify_lens - 1 drafts it ran.
    assert [call[1:] for call in estimator.calls] == [
        ([4, 4, 4], [3, 4, 0]),
        ([2, 4, 0], [2, 4, 0]),
    ]
    assert all(call[0] is feature for call in estimator.calls)


def test_forced_budget_frac_trims_a_compact_plan_without_a_table(monkeypatch):
    from sglang.srt.managers.scheduler_components import internal_state

    _patch_planner_context(monkeypatch)
    with envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"):
        planner = _planner(online_confidence=True)
    # Compact without a profiled table verifies every draft, unless the
    # profiler pins a budget.
    assert planner.is_verify_all
    planner.set_forced_budget_frac(0.5)
    assert not planner.is_verify_all
    planner.set_forced_budget_frac(None)
    assert planner.is_verify_all

    # A simulated acceptance above 0 could run past the pinned lengths.
    controller = types.SimpleNamespace(
        scheduler=types.SimpleNamespace(
            spec_algorithm=worker_mod.SpeculativeAlgorithm.DFLASH,
            draft_worker=types.SimpleNamespace(set_dspark_forced_budget_frac=None),
        )
    )
    controller._require_dspark_worker = types.MethodType(
        internal_state.SchedulerInternalStateController._require_dspark_worker,
        controller,
    )
    validate = (
        internal_state.SchedulerInternalStateController._validate_dspark_budget_frac
    )
    validate(controller, "dspark_force_budget_frac", 0.5)
    with envs.SGLANG_SIMULATE_ACC_LEN.override(3.0):
        validate(controller, "dspark_force_budget_frac", None)
        with pytest.raises(internal_state.UpdateRejected, match="SIMULATE_ACC_LEN"):
            validate(controller, "dspark_force_budget_frac", 0.5)


def test_compact_is_refused_on_a_target_backend_without_ragged_verify(monkeypatch):
    import contextlib

    monkeypatch.setattr(worker_mod, "draft_pp_context", contextlib.nullcontext)
    monkeypatch.setattr(
        worker_mod, "draft_tp_context", lambda *_: contextlib.nullcontext()
    )
    monkeypatch.setattr(worker_mod, "mambaish_config", lambda _: None)

    def init_backends(supports_ragged_verify_graph):
        worker = types.SimpleNamespace(
            draft_model_runner=types.SimpleNamespace(
                init_attention_backends=lambda: None
            ),
            _hosts_draft=True,
            draft_parallel_layout=None,
            draft_kv_ring=None,
            _maybe_build_verify_epilogue=lambda: None,
            model_runner=types.SimpleNamespace(
                model_config=None,
                attn_backend=types.SimpleNamespace(
                    supports_ragged_verify_graph=supports_ragged_verify_graph
                ),
            ),
        )
        worker_mod.DFlashWorkerV2.init_attention_backends(worker)

    with envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"):
        init_backends(True)
        with pytest.raises(ValueError, match="compact"):
            init_backends(False)
    with envs.SGLANG_RAGGED_VERIFY_MODE.override("cap-accept"):
        init_backends(False)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
