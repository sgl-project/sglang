"""Unit tests for MegaMoE cross-rank token-cap overflow guards and DP
speculative prefill coordination consistency."""

from __future__ import annotations

import sys
from types import SimpleNamespace as NS

import pytest
import torch

from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import (
    DpPaddingMode,
    get_dp_global_num_tokens,
    set_dp_buffer_len_from_batch,
)
from sglang.srt.layers.moe import MoeA2ABackend as A2A
from sglang.srt.layers.moe import mega_moe
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.dp_attn import _update_gather_batch
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.runtime_context import get_forward
from sglang.srt.speculative.dp_spec_prefill_coordination import (
    DPSpecPrefillCoordinationPlan,
)
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockProposer
from sglang.srt.speculative.spec_info import SpecInput, SpecInputType
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _check(cond: bool, msg: str = "") -> None:
    """Assertion helper that stays active under ``python -O``."""
    if not cond:
        raise AssertionError(msg)


def _check_eq(actual, expected, msg: str = "") -> None:
    if actual != expected:
        prefix = f"{msg}: " if msg else ""
        raise AssertionError(f"{prefix}expected {expected!r}, got {actual!r}")


def _make_forbid_hooks(monkeypatch):
    def _forbid(*args, **kwargs):
        raise AssertionError(
            "forbidden collective/sync/item inside MegaMoE runtime guard"
        )

    monkeypatch.setattr(torch.distributed, "all_reduce", _forbid)
    monkeypatch.setattr(torch.cuda, "synchronize", _forbid)

    class _NoItemTensor(torch.Tensor):
        def item(self):
            _forbid()

    return _NoItemTensor


def _make_schedule_batch(**overrides) -> ScheduleBatch:
    batch = ScheduleBatch(
        reqs=[],
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        tree_cache=None,
        model_config=NS(),
        forward_mode=None,
    )
    for key, value in overrides.items():
        setattr(batch, key, value)
    return batch


def _make_forward_batch(local_rows: int, spec_info=None, **overrides) -> ForwardBatch:
    fb = object.__new__(ForwardBatch)
    fb.spec_info = spec_info
    fb.dp_all_num_tokens_cpu = None
    fb.original_global_num_tokens_cpu = None
    fb.global_num_tokens_cpu = None
    fb.global_num_tokens_for_logprob_cpu = None
    fb.global_num_tokens_padded_cpu = None
    fb.global_num_tokens_gpu = None
    fb.global_num_tokens_for_logprob_gpu = None
    fb.global_dp_buffer_len = local_rows
    fb.dp_padding_mode = DpPaddingMode.MAX_LEN
    fb.attn_cp_metadata = None
    fb.dp_spec_prefill_coordination_applied = False
    fb.dp_spec_prefill_coordination_prefills = None
    fb.input_ids = torch.zeros((local_rows,), dtype=torch.int64)
    for key, value in overrides.items():
        setattr(fb, key, value)
    return fb


def test_runtime_should_use_mega_moe_and_run_mega_routed_boundaries(monkeypatch):
    cap = 256
    monkeypatch.setattr(mega_moe, "_is_hip", False)
    monkeypatch.setattr(mega_moe, "_device_sm", 100)
    monkeypatch.setattr(mega_moe, "get_is_capture_mode", lambda: False)
    monkeypatch.setattr(mega_moe, "is_dsa_enable_prefill_cp", lambda: False)
    monkeypatch.setattr(mega_moe, "get_dp_global_num_tokens", lambda: None)
    no_item_cls = _make_forbid_hooks(monkeypatch)

    for sm, expert_flags in (
        (
            100,
            {
                "_mega_moe_sm90_mxfp4": False,
                "_mega_moe_weights_localized": False,
                "_mega_moe_no_fallback": True,
                "_mega_moe_nvfp4": True,
            },
        ),
        (
            100,
            {
                "_mega_moe_sm90_mxfp4": False,
                "_mega_moe_weights_localized": False,
                "_mega_moe_no_fallback": False,
                "_mega_moe_nvfp4": True,
            },
        ),
        (
            100,
            {
                "_mega_moe_sm90_mxfp4": False,
                "_mega_moe_weights_localized": False,
                "_mega_moe_no_fallback": True,
                "_mega_moe_nvfp4": False,
            },
        ),
        (
            100,
            {
                "_mega_moe_sm90_mxfp4": False,
                "_mega_moe_weights_localized": True,
                "_mega_moe_no_fallback": False,
                "_mega_moe_nvfp4": False,
            },
        ),
        (
            90,
            {
                "_mega_moe_sm90_mxfp4": True,
                "_mega_moe_weights_localized": False,
                "_mega_moe_no_fallback": False,
                "_mega_moe_nvfp4": False,
            },
        ),
    ):
        monkeypatch.setattr(mega_moe, "_device_sm", sm)
        experts = NS(_mega_moe_weights_built=True, **expert_flags)
        moe = NS(layer_id=3, moe_a2a_backend=A2A.MEGAMOE, moe_ep_size=8, experts=experts)
        with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(cap):
            _check(
                mega_moe.should_use_mega_moe(
                    moe, torch.empty((cap - 1, 8)).as_subclass(no_item_cls)
                )
                is True
            )
            _check(
                mega_moe.should_use_mega_moe(
                    moe, torch.empty((cap, 8)).as_subclass(no_item_cls)
                )
                is True
            )
            with pytest.raises(RuntimeError, match="exceed"):
                mega_moe.should_use_mega_moe(
                    moe, torch.empty((cap + 1, 8)).as_subclass(no_item_cls)
                )

    # Fallback-capable experts (non-localized, non-NVFP4, non-no_fallback) must
    # still return False cleanly above the token cap instead of raising.
    monkeypatch.setattr(mega_moe, "_device_sm", 100)
    fallback_experts = NS(
        _mega_moe_weights_built=True,
        _mega_moe_sm90_mxfp4=False,
        _mega_moe_weights_localized=False,
        _mega_moe_no_fallback=False,
        _mega_moe_nvfp4=False,
    )
    fallback_moe = NS(
        layer_id=3, moe_a2a_backend=A2A.MEGAMOE, moe_ep_size=8, experts=fallback_experts
    )
    with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(cap):
        _check(
            mega_moe.should_use_mega_moe(
                fallback_moe, torch.empty((cap + 1, 8)).as_subclass(no_item_cls)
            )
            is False
        )

    # run_mega_routed_experts hard RuntimeError guard survives python -O and runs
    # before importing deep_gemm.
    monkeypatch.setitem(sys.modules, "deep_gemm", None)
    with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(cap):
        with pytest.raises(RuntimeError, match=f"num_tokens={cap + 1}"):
            mega_moe.run_mega_routed_experts(
                experts=NS(),
                hidden_states=torch.empty((cap + 1, 8)),
                topk_ids=None,
                topk_weights=None,
                hidden_size=8,
                intermediate_size=16,
                top_k=2,
                num_tokens=cap + 1,
            )


def test_runtime_dp_single_rank_overflow_raises_on_zero_token_ranks(monkeypatch):
    cap = 256
    monkeypatch.setattr(mega_moe, "_is_hip", False)
    monkeypatch.setattr(mega_moe, "_device_sm", 100)
    monkeypatch.setattr(mega_moe, "get_is_capture_mode", lambda: False)
    monkeypatch.setattr(mega_moe, "is_dsa_enable_prefill_cp", lambda: False)
    no_item_cls = _make_forbid_hooks(monkeypatch)

    experts = NS(
        _mega_moe_weights_built=True,
        _mega_moe_sm90_mxfp4=False,
        _mega_moe_weights_localized=False,
        _mega_moe_no_fallback=False,
        _mega_moe_nvfp4=True,
    )
    moe = NS(layer_id=3, moe_a2a_backend=A2A.MEGAMOE, moe_ep_size=8, experts=experts)

    # Rank 0 has cap + 1 tokens; ranks 1..7 have 0 local tokens.
    # Zero-token ranks MUST still raise RuntimeError via get_dp_global_num_tokens().
    monkeypatch.setattr(
        mega_moe, "get_dp_global_num_tokens", lambda: [cap + 1, 0, 0, 0, 0, 0, 0, 0]
    )
    zero_local = torch.empty((0, 8)).as_subclass(no_item_cls)
    with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(cap):
        with pytest.raises(RuntimeError, match=str(cap + 1)):
            mega_moe.should_use_mega_moe(moe, zero_local)

    # Conversely, if local hidden_states exceeds cap even when global_num_tokens is 0,
    # max(max_ep_tokens, local_tokens) still catches it.
    monkeypatch.setattr(mega_moe, "get_dp_global_num_tokens", lambda: [0, 0, 0, 0])
    over_local = torch.empty((cap + 1, 8)).as_subclass(no_item_cls)
    with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(cap):
        with pytest.raises(RuntimeError, match=str(cap + 1)):
            mega_moe.should_use_mega_moe(moe, over_local)


def test_dp_all_num_tokens_end_to_end_plumbing_and_attn_tp_sharding(monkeypatch):
    cap = 1024
    monkeypatch.setattr(mega_moe, "_is_hip", False)
    monkeypatch.setattr(mega_moe, "_device_sm", 100)
    monkeypatch.setattr(mega_moe, "get_is_capture_mode", lambda: False)
    monkeypatch.setattr(mega_moe, "is_dsa_enable_prefill_cp", lambda: False)
    no_item_cls = _make_forbid_hooks(monkeypatch)

    experts = NS(
        _mega_moe_weights_built=True,
        _mega_moe_sm90_mxfp4=False,
        _mega_moe_weights_localized=False,
        _mega_moe_no_fallback=True,
        _mega_moe_nvfp4=True,
    )
    moe = NS(layer_id=3, moe_a2a_backend=A2A.MEGAMOE, moe_ep_size=8, experts=experts)

    def _run_rank(
        dp_all_counts,
        local_raw_count,
        local_rows,
        *,
        attn_tp_size=1,
        moe_input_attn_tp_sliced=None,
        spec_info=None,
        use_batch_copy=False,
        attn_cp_metadata=None,
    ):
        sched_batch = _make_schedule_batch()
        mlp_sync_info = NS(
            global_num_tokens=list(dp_all_counts),
            global_num_tokens_for_logprob=list(dp_all_counts),
            num_tokens=local_raw_count,
            num_tokens_for_logprob=local_raw_count,
            is_extend_in_batch=False,
            tbo_split_seq_index=None,
            global_forward_mode=None,
            can_run_decode_cuda_graph=False,
            can_run_draft_cuda_graph=False,
            can_run_prefill_cuda_graph=False,
            prefill_cuda_graph_max_prefix_len=0,
            tp0_info_cpu=torch.zeros((len(dp_all_counts), 4), dtype=torch.int64),
        )
        # require_mlp_tp_gather=False leaves batch.global_num_tokens as [local_raw_count]
        # while batch.dp_all_num_tokens retains all DP ranks.
        _update_gather_batch(sched_batch, mlp_sync_info, require_mlp_tp_gather=False)
        if use_batch_copy:
            sched_batch = sched_batch.copy()
        _check_eq(sched_batch.global_num_tokens, [local_raw_count])
        _check_eq(sched_batch.dp_all_num_tokens, list(dp_all_counts))

        fb = _make_forward_batch(
            local_rows, spec_info=spec_info, attn_cp_metadata=attn_cp_metadata
        )
        ForwardBatch.init_mlp_sync_metadata(fb, sched_batch)
        _check_eq(fb.dp_all_num_tokens_cpu, list(dp_all_counts))
        set_dp_buffer_len_from_batch(fb)
        _check_eq(len(get_dp_global_num_tokens()), 1)

        monkeypatch.setattr(
            mega_moe, "get_parallel", lambda: NS(attn_tp_size=attn_tp_size)
        )
        sliced_flag = (
            (attn_tp_size > 1)
            if moe_input_attn_tp_sliced is None
            else moe_input_attn_tp_sliced
        )
        hidden = torch.empty((local_rows, 8)).as_subclass(no_item_cls)
        with get_forward().scoped(
            forward_batch=fb, moe_input_attn_tp_sliced=sliced_flag
        ):
            return mega_moe.should_use_mega_moe(moe, hidden)

    with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(cap):
        # 1) DP8 (attn_tp=1), require_mlp_tp_gather=False (including ScheduleBatch.copy()):
        #    Rank 0 has cap+1=1025, idle ranks 1..7 have 0. ALL ranks must raise.
        dp_counts = [cap + 1, 0, 0, 0, 0, 0, 0, 0]
        for copy_flag in (False, True):
            with pytest.raises(RuntimeError, match=str(cap + 1)):
                _run_rank(
                    dp_counts, cap + 1, cap + 1, attn_tp_size=1, use_batch_copy=copy_flag
                )
            with pytest.raises(RuntimeError, match=str(cap + 1)):
                _run_rank(
                    dp_counts, 0, 0, attn_tp_size=1, use_batch_copy=copy_flag
                )

        # 2) Speculative verify (num_tokens_per_req=6): dp_all holds raw request
        #    counts [200, 0, ...], scaling to 1200 > 1024 on active & idle ranks.
        spec_info = NS(num_tokens_per_req=6, num_tokens_for_logprob_per_req=1)
        with pytest.raises(RuntimeError, match="1200"):
            _run_rank([200, 0, 0, 0, 0, 0, 0, 0], 200, 1200, spec_info=spec_info)
        with pytest.raises(RuntimeError, match="1200"):
            _run_rank([200, 0, 0, 0, 0, 0, 0, 0], 0, 0, spec_info=spec_info)

        # 3) attn_tp_size=2 (TP8, DP4):
        #    - 2048 pre-scatter DP tokens -> 1024 per EP rank == cap: must NOT false-reject.
        _check(_run_rank([2048, 0, 0, 0], 2048, 1024, attn_tp_size=2) is True)
        _check(_run_rank([2048, 0, 0, 0], 0, 0, attn_tp_size=2) is True)
        #    - 2049 pre-scatter DP tokens -> ceil(2049/2)=1025 > cap: must raise on all ranks.
        with pytest.raises(RuntimeError, match="1025"):
            _run_rank([2049, 0, 0, 0], 2049, 1025, attn_tp_size=2)
        with pytest.raises(RuntimeError, match="1025"):
            _run_rank([2049, 0, 0, 0], 0, 0, attn_tp_size=2)
        #    - When moe_input_attn_tp_sliced is explicitly False, full DP shard is kept:
        with pytest.raises(RuntimeError, match="1025"):
            _run_rank(
                [1025, 0, 0, 0],
                1025,
                1025,
                attn_tp_size=2,
                moe_input_attn_tp_sliced=False,
            )
        with pytest.raises(RuntimeError, match="1025"):
            _run_rank(
                [1025, 0, 0, 0],
                0,
                0,
                attn_tp_size=2,
                moe_input_attn_tp_sliced=False,
            )

        # 4) Context Parallelism active (attn_cp_metadata present or DSA CP enabled):
        #    uses local shard token count without false rejection from unsharded DP total.
        _check(
            _run_rank(
                [2048, 2048],
                2048,
                512,
                attn_tp_size=1,
                attn_cp_metadata=NS(cp_size=4),
            )
            is True
        )
        monkeypatch.setattr(mega_moe, "is_dsa_enable_prefill_cp", lambda: True)
        _check(_run_rank([2048, 2048], 2048, 512, attn_tp_size=1) is True)


def test_dp_spec_prefill_coordination_2rank_eagle_and_dspark_all_phases(monkeypatch):
    """2-rank heterogeneous verify+prefill/idle across EAGLE and DSpark,
    covering draft/target/draft_extend phases, local_only=True, ForwardBatch
    init_mlp_sync_metadata, and DSpark DraftBlockProposer._fill_dp_moe_sync_metadata."""
    cap = 1024
    monkeypatch.setattr(mega_moe, "_is_hip", False)
    monkeypatch.setattr(mega_moe, "_device_sm", 100)
    monkeypatch.setattr(mega_moe, "get_is_capture_mode", lambda: False)
    monkeypatch.setattr(mega_moe, "is_dsa_enable_prefill_cp", lambda: False)
    monkeypatch.setattr(mega_moe, "get_parallel", lambda: NS(attn_tp_size=1))
    no_item_cls = _make_forbid_hooks(monkeypatch)

    experts = NS(
        _mega_moe_weights_built=True,
        _mega_moe_sm90_mxfp4=False,
        _mega_moe_weights_localized=False,
        _mega_moe_no_fallback=True,
        _mega_moe_nvfp4=True,
    )
    moe = NS(layer_id=3, moe_a2a_backend=A2A.MEGAMOE, moe_ep_size=8, experts=experts)

    def _eval_coordinated_rank(
        plan, phase, rank, local_rows, spec_info, *, use_dspark_draft_fill=False
    ):
        sched_batch = _make_schedule_batch(is_extend_in_batch=True)
        mlp_sync_info = NS(
            global_num_tokens=list(plan.counts),
            global_num_tokens_for_logprob=list(plan.logprob_counts),
            num_tokens=plan.counts[rank],
            num_tokens_for_logprob=plan.logprob_counts[rank],
            is_extend_in_batch=True,
            tbo_split_seq_index=None,
            global_forward_mode=None,
            can_run_decode_cuda_graph=True,
            can_run_draft_cuda_graph=True,
            can_run_prefill_cuda_graph=True,
            prefill_cuda_graph_max_prefix_len=0,
            tp0_info_cpu=torch.zeros((len(plan.counts), 4), dtype=torch.int64),
        )
        _update_gather_batch(sched_batch, mlp_sync_info, require_mlp_tp_gather=False)

        # Simulate EAGLE prefill rank constructing an idle draft_batch before plan.apply
        if phase == "draft" and rank == 1 and not use_dspark_draft_fill:
            draft_batch = _make_schedule_batch()
            draft_batch.global_num_tokens = sched_batch.global_num_tokens
            draft_batch.global_num_tokens_for_logprob = (
                sched_batch.global_num_tokens_for_logprob
            )
            draft_batch.dp_all_num_tokens = sched_batch.dp_all_num_tokens
            sched_batch = draft_batch

        plan.apply(sched_batch, phase, rank, local_only=True)
        expected_phase_tokens, _ = plan.phase_counts(phase)
        _check_eq(sched_batch.global_num_tokens, [expected_phase_tokens[rank]])
        _check_eq(sched_batch.dp_all_num_tokens, expected_phase_tokens)

        fb = _make_forward_batch(local_rows, spec_info=spec_info)
        if use_dspark_draft_fill:
            proposer_stub = NS(
                draft_model_runner=NS(device="cpu"),
                _num_token_non_padded=None,
                _dp_moe_sync=True,
                _draft_block_spec_info=spec_info,
                _stage_dp_meta=lambda gnt, gnt_lp, _dev: (
                    torch.tensor(gnt, dtype=torch.int64),
                    torch.tensor(gnt_lp, dtype=torch.int64),
                ),
            )
            DraftBlockProposer._fill_dp_moe_sync_metadata(
                proposer_stub, fb, sched_batch
            )
        else:
            ForwardBatch.init_mlp_sync_metadata(fb, sched_batch)
        _check_eq(fb.dp_all_num_tokens_cpu, expected_phase_tokens)
        set_dp_buffer_len_from_batch(fb)
        _check_eq(len(get_dp_global_num_tokens()), 1)

        hidden = torch.empty((local_rows, 8)).as_subclass(no_item_cls)
        with get_forward().scoped(forward_batch=fb, moe_input_attn_tp_sliced=False):
            return mega_moe.should_use_mega_moe(moe, hidden)

    with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(cap):
        # 2-rank heterogeneous: rank 0 decode (200 reqs), rank 1 prefill (1000 tokens)
        # draft_width=1 -> draft=[200, 0] (<=1024, MUST PASS on both ranks)
        # verify_width=6 -> target=[1200, 1000] (>1024, MUST RAISE 1200 on BOTH ranks)
        for kind in ("eagle", "dspark"):
            if kind == "eagle":
                plan = DPSpecPrefillCoordinationPlan(
                    counts=[200, 1000],
                    logprob_counts=[200, 1],
                    prefills=torch.tensor([0, 1]),
                    draft_width=1,
                    verify_width=6,
                )
            else:
                plan = DPSpecPrefillCoordinationPlan.for_dspark(
                    counts=[200, 1000],
                    logprob_counts=[200, 1],
                    prefills=torch.tensor([0, 1]),
                    draft_width=1,
                    verify_width=6,
                )

            draft_spec = NS(num_tokens_per_req=2, num_tokens_for_logprob_per_req=1)
            for rank, local_rows in ((0, 200), (1, 0)):
                _check(
                    _eval_coordinated_rank(
                        plan,
                        "draft",
                        rank,
                        local_rows,
                        draft_spec,
                        use_dspark_draft_fill=(kind == "dspark"),
                    )
                    is True,
                    f"{kind} draft rank {rank} must not false-reject",
                )

            # Overflow draft on DSpark & EAGLE: counts=[600, 1000], draft_width=2 -> [1200, 0]
            overflow_draft_plan = (
                DPSpecPrefillCoordinationPlan(
                    counts=[600, 1000],
                    logprob_counts=[600, 1],
                    prefills=torch.tensor([0, 1]),
                    draft_width=2,
                    verify_width=6,
                )
                if kind == "eagle"
                else DPSpecPrefillCoordinationPlan.for_dspark(
                    counts=[600, 1000],
                    logprob_counts=[600, 1],
                    prefills=torch.tensor([0, 1]),
                    draft_width=2,
                    verify_width=6,
                )
            )
            for rank, local_rows in ((0, 1200), (1, 0)):
                with pytest.raises(RuntimeError, match=r"mega MoE: 1200 tokens"):
                    _eval_coordinated_rank(
                        overflow_draft_plan,
                        "draft",
                        rank,
                        local_rows,
                        draft_spec,
                        use_dspark_draft_fill=(kind == "dspark"),
                    )

            # Target & draft_extend phases: rank 0 has 1200 rows, rank 1 has 1000 rows.
            # BOTH ranks MUST consistently raise RuntimeError reporting 1200 (not 7200).
            verify_spec = NS(num_tokens_per_req=6, num_tokens_for_logprob_per_req=1)
            for phase in ("target", "draft_extend"):
                for rank, local_rows in ((0, 1200), (1, 1000)):
                    with pytest.raises(RuntimeError, match=r"mega MoE: 1200 tokens"):
                        _eval_coordinated_rank(
                            plan, phase, rank, local_rows, verify_spec
                        )

            # Safe target case: counts=[100, 1000], verify=[600, 1000] <= 1024.
            # Even with verify_spec.num_tokens_per_req=6, must NOT double-scale to 3600!
            safe_plan = (
                DPSpecPrefillCoordinationPlan(
                    counts=[100, 1000],
                    logprob_counts=[100, 1],
                    prefills=torch.tensor([0, 1]),
                    draft_width=1,
                    verify_width=6,
                )
                if kind == "eagle"
                else DPSpecPrefillCoordinationPlan.for_dspark(
                    counts=[100, 1000],
                    logprob_counts=[100, 1],
                    prefills=torch.tensor([0, 1]),
                    draft_width=1,
                    verify_width=6,
                )
            )
            for rank, local_rows in ((0, 600), (1, 1000)):
                _check(
                    _eval_coordinated_rank(
                        safe_plan, "target", rank, local_rows, verify_spec
                    )
                    is True,
                    f"{kind} safe target rank {rank} must not double-multiply req_width",
                )


def test_spec_input_num_tokens_per_req_sentinels_normalized(monkeypatch):
    """Sentinel SpecInput.num_tokens_per_req values (-1 default, 0, None, bool,
    Tensor) under coord_applied=False must normalize to width=1 across both
    require_mlp_tp_gather=False and require_mlp_tp_gather=True."""
    cap = 1024
    monkeypatch.setattr(mega_moe, "_is_hip", False)
    monkeypatch.setattr(mega_moe, "_device_sm", 100)
    monkeypatch.setattr(mega_moe, "get_is_capture_mode", lambda: False)
    monkeypatch.setattr(mega_moe, "is_dsa_enable_prefill_cp", lambda: False)
    monkeypatch.setattr(
        mega_moe,
        "get_parallel",
        lambda: NS(
            attn_tp_size=1,
            attn_dp_size=2,
            attn_dp_rank=0,
            attn_dp_enabled=True,
            num_dp_ranks=2,
        ),
    )
    monkeypatch.setattr("sglang.srt.layers.dp_attention.dp_slot_in", lambda seq: 0)
    no_item_cls = _make_forbid_hooks(monkeypatch)

    experts = NS(
        _mega_moe_weights_built=True,
        _mega_moe_sm90_mxfp4=False,
        _mega_moe_weights_localized=False,
        _mega_moe_no_fallback=True,
        _mega_moe_nvfp4=True,
    )
    moe = NS(layer_id=3, moe_a2a_backend=A2A.MEGAMOE, moe_ep_size=8, experts=experts)

    default_spec_input = SpecInput(SpecInputType.EAGLE_DRAFT)
    _check_eq(default_spec_input.num_tokens_per_req, -1)

    tensor_sentinel = torch.tensor(6).as_subclass(no_item_cls)
    sentinels = (
        default_spec_input,
        NS(num_tokens_per_req=-1, num_tokens_for_logprob_per_req=1),
        NS(num_tokens_per_req=0, num_tokens_for_logprob_per_req=1),
        NS(num_tokens_per_req=None, num_tokens_for_logprob_per_req=1),
        NS(num_tokens_per_req=False, num_tokens_for_logprob_per_req=1),
        NS(num_tokens_per_req=True, num_tokens_for_logprob_per_req=1),
        NS(num_tokens_per_req=tensor_sentinel, num_tokens_for_logprob_per_req=1),
    )

    with envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.override(cap):
        for spec_bad in sentinels:
            raw_w = getattr(spec_bad, "num_tokens_per_req", None)
            can_run_init_scale = isinstance(raw_w, int) and not isinstance(raw_w, bool)
            gather_modes = (False, True) if can_run_init_scale else (False,)
            for gather_flag in gather_modes:
                for local_raw, local_rows in ((1025, 1025), (0, 0)):
                    sched_batch = _make_schedule_batch()
                    mlp_sync_info = NS(
                        global_num_tokens=[1025, 0],
                        global_num_tokens_for_logprob=[1025, 0],
                        num_tokens=local_raw,
                        num_tokens_for_logprob=local_raw,
                        is_extend_in_batch=False,
                        tbo_split_seq_index=None,
                        global_forward_mode=None,
                        can_run_decode_cuda_graph=False,
                        can_run_draft_cuda_graph=False,
                        can_run_prefill_cuda_graph=False,
                        prefill_cuda_graph_max_prefix_len=0,
                        tp0_info_cpu=torch.zeros((2, 4), dtype=torch.int64),
                    )
                    _update_gather_batch(
                        sched_batch, mlp_sync_info, require_mlp_tp_gather=gather_flag
                    )
                    fb = _make_forward_batch(local_rows, spec_info=spec_bad)
                    if can_run_init_scale:
                        ForwardBatch.init_mlp_sync_metadata(fb, sched_batch)
                    else:
                        fb.dp_all_num_tokens_cpu = sched_batch.dp_all_num_tokens
                        fb.dp_spec_prefill_coordination_applied = False
                        fb.global_num_tokens_cpu = [local_rows]
                    set_dp_buffer_len_from_batch(fb)

                    hidden = torch.empty((local_rows, 8)).as_subclass(no_item_cls)
                    with get_forward().scoped(
                        forward_batch=fb, moe_input_attn_tp_sliced=False
                    ):
                        with pytest.raises(
                            RuntimeError, match=r"mega MoE: 1025 tokens"
                        ):
                            mega_moe.should_use_mega_moe(moe, hidden)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
