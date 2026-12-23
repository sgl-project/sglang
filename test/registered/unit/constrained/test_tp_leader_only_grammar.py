"""Multi-rank Gloo unit tests for TP-leader-only grammar execution."""

import datetime
import tempfile
import unittest
from concurrent.futures import Future
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.constrained.base_grammar_backend import (
    BaseGrammarBackend,
    BaseGrammarObject,
    FollowerGrammarProxy,
    InvalidGrammarObject,
)
from sglang.srt.constrained.grammar_manager import GrammarManager
from sglang.srt.managers.io_struct import AbortReq
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    KeyedReqList,
    ListKind,
    move,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.runtime_context import (
    get_context,
    get_parallel,
    reset_context,
)
from sglang.srt.sampling.grammar_mask import build_grammar_mask
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import release_only_retirer
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

register_cpu_ci(est_time=35, suite="base-a-test-cpu")


class _StepGrammar(BaseGrammarObject):
    """Deterministic grammar that terminates after N accepts or rejects a bad token."""

    def __init__(self, *, terminate_after: int = 2, reject_token: int | None = None):
        super().__init__()
        self.accepted: list[int] = []
        self._terminate_after = terminate_after
        self._reject_token = reject_token

    def accept_token(self, token: int) -> None:
        if self._reject_token is not None and token == self._reject_token:
            raise ValueError(f"rejected token {token}")
        self.accepted.append(token)

    def is_terminated(self) -> bool:
        return len(self.accepted) >= self._terminate_after

    def copy(self) -> "_StepGrammar":
        copied = _StepGrammar(
            terminate_after=self._terminate_after,
            reject_token=self._reject_token,
        )
        copied.accepted = list(self.accepted)
        return copied


class _ScriptedBackend(BaseGrammarBackend):
    """Leader-only grammar backend whose compile outcomes are driven by tests."""

    def __init__(self, *, enable_strict_thinking: bool = False):
        super().__init__()
        self._enable_strict_thinking = enable_strict_thinking
        self.pending: dict[tuple[str, str], Future] = {}

    def get_cached_or_future_value(self, key, require_reasoning):
        value = self.cache.get(key)
        if value is not None:
            return value.copy(), True
        fut: Future = Future()
        self.pending[key] = fut
        return fut, False

    def init_strict_reasoning_grammar(self, reasoning: bool):
        return _StepGrammar(terminate_after=99) if reasoning else None


def _make_req(
    rid: str,
    *,
    json_schema: str | None = None,
    require_reasoning: bool = False,
    max_new_tokens: int = 32,
) -> Req:
    sp = SamplingParams(
        max_new_tokens=max_new_tokens,
        temperature=0.0,
        json_schema=json_schema,
    )
    sp.normalize(None)
    req = Req(
        rid=rid,
        origin_input_text="hi",
        origin_input_ids=[1, 2, 3],
        sampling_params=sp,
    )
    req.require_reasoning = require_reasoning
    return req


def _make_scheduler_stub(
    tp_group,
    *,
    spec_algorithm=SpeculativeAlgorithm.NONE,
    cp_group=None,
    pp_group=None,
    dllm_config=None,
):
    return SimpleNamespace(
        server_args=None,
        tokenizer=None,
        model_config=SimpleNamespace(
            vocab_size=32,
            hf_eos_token_id={0},
            think_end_ids=None,
            request_selectable_think_end_id_sequences=None,
        ),
        dp_tp_group=tp_group,
        dp_tp_cpu_group=tp_group.cpu_group,
        attn_cp_group=cp_group,
        pp_group=pp_group,
        spec_algorithm=spec_algorithm,
        dllm_config=dllm_config,
    )


def _make_processor(
    mgr: GrammarManager,
    *,
    still_in_batch=None,
) -> SchedulerBatchResultProcessor:
    tree_cache = SimpleNamespace(
        supports_mamba=lambda: False,
        supports_swa=lambda: False,
        supports_prefix_sharing=lambda: True,
        request_mamba_only=False,
        checkpoint=lambda *a, **k: None,
        lease_checkpoint_state_slots=lambda _reqs: nullcontext(),
    )
    allocator = SimpleNamespace(
        free_group_begin=lambda: None,
        free_group_end=lambda: None,
    )
    return SchedulerBatchResultProcessor(
        is_generation=True,
        model_config=SimpleNamespace(
            think_end_ids=None,
            think_end_lookahead_id=None,
            self_opened_think_start_ids=None,
        ),
        token_to_kv_pool_allocator=allocator,
        tree_cache=tree_cache,
        hisparse_coordinator=None,
        req_to_token_pool=None,
        kv_weight_version_tracker=None,
        decode_offload_manager=None,
        metrics_collector=None,
        metrics_reporter=SimpleNamespace(
            snapshot_spec_decode_metrics=lambda batch, result: None,
            report_prefill_stats=lambda **kw: None,
        ),
        draft_worker=None,
        model_worker=SimpleNamespace(on_verify_complete_cpu=lambda *a, **k: None),
        logprob_result_processor=None,
        output_streamer=SimpleNamespace(stream_output=lambda *a, **k: None),
        beam_coordinator=SimpleNamespace(),
        request_retirer=release_only_retirer(tree_cache=tree_cache),
        abort_request=lambda *a, **k: None,
        still_in_batch=still_in_batch or (lambda _req: True),
        prefill_launched_reqs=KeyedReqList(ListKind.PREFILL_LAUNCHED),
        grammar_sync_group=mgr.grammar_sync_group,
        grammar_sync_entry=mgr.grammar_sync_entry,
        tp_leader_only_grammar=mgr.tp_leader_only_grammar,
        is_grammar_leader=mgr.is_grammar_leader,
    )


def _make_batch(reqs, *, is_decode: bool, chunked_req=None):
    return SimpleNamespace(
        reqs=reqs,
        has_grammar=any(req.grammar is not None for req in reqs),
        forward_mode=SimpleNamespace(
            is_decode=lambda: is_decode,
            is_extend=lambda: not is_decode,
            is_prebuilt=lambda: False,
            is_mixed=lambda: False,
        ),
        spec_algorithm=SpeculativeAlgorithm.NONE,
        return_logprob=False,
        return_hidden_states=False,
        return_hidden_states_mode=CaptureHiddenMode.NULL,
        spec_info=None,
        is_prefill_only=False,
        chunked_req=chunked_req,
        decoding_reqs=None,
        prefill_stats=None,
        dp_cooperation_info=None,
    )


def _lifecycle_worker(rank: int, rendezvous: str) -> None:
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=4,
        timeout=datetime.timedelta(seconds=45),
    )
    try:
        # Two independent DP-attention TP=2 groups: [0, 1] (leader 0) and [2, 3] (leader 2).
        g0 = dist.new_group([0, 1], backend="gloo")
        g1 = dist.new_group([2, 3], backend="gloo")
        group = g0 if rank < 2 else g1
        first_rank = 0 if rank < 2 else 2
        is_leader = rank == first_rank
        dp_tag = f"dp{rank // 2}"
        tp_coord = SimpleNamespace(
            cpu_group=group,
            world_size=2,
            first_rank=first_rank,
            is_first_rank=is_leader,
        )

        # 1. Init: followers skip create_grammar_backend and receive strict-thinking flag.
        reset_context()
        backend_calls = []

        def _fake_create(*_a, **_kw):
            backend_calls.append(rank)
            return _ScriptedBackend(enable_strict_thinking=True)

        with (
            get_context().override_server_args(
                tp_size=2,
                grammar_backend="xgrammar",
                skip_tokenizer_init=False,
            ),
            get_parallel().override(
                tp_rank=rank % 2,
                attn_dp_enabled=True,
                attn_cp_size=1,
                pp_rank=0,
                pp_size=1,
                pp_async_batch_depth=0,
            ),
            patch(
                "sglang.srt.constrained.grammar_manager.create_grammar_backend",
                side_effect=_fake_create,
            ),
        ):
            mgr = GrammarManager(_make_scheduler_stub(tp_coord))
            mgr.SGLANG_GRAMMAR_POLL_INTERVAL = 0.002
            mgr.SGLANG_GRAMMAR_MAX_POLL_ITERATIONS = 2

            assert mgr.tp_leader_only_grammar is True
            assert mgr.is_grammar_leader is is_leader
            assert mgr._enable_strict_thinking is True
            if is_leader:
                assert backend_calls == [rank]
                assert mgr.grammar_backend is not None
            else:
                assert backend_calls == []
                assert mgr.grammar_backend is None

            # Strict thinking unconstrained request: reasoning=True attaches proxy on followers.
            req_think = _make_req(f"{dp_tag}-think", require_reasoning=True)
            assert mgr.process_req_with_grammar(req_think) is False
            req_plain = _make_req(f"{dp_tag}-plain", require_reasoning=False)
            assert mgr.process_req_with_grammar(req_plain) is False
            assert req_plain.grammar is None
            if is_leader:
                assert isinstance(req_think.grammar, _StepGrammar)
            else:
                assert isinstance(req_think.grammar, FollowerGrammarProxy)

            # Constrained requests: valid, cacheable invalid, exception, timeout, and AbortReq.
            r_ok = _make_req(f"{dp_tag}-ok", json_schema='{"type":"object"}')
            r_inv = _make_req(f"{dp_tag}-inv", json_schema="invalid_schema")
            r_exc = _make_req(f"{dp_tag}-exc", json_schema="boom_schema")
            r_to = _make_req(f"{dp_tag}-to", json_schema="slow_schema")
            r_ab = _make_req(f"{dp_tag}-ab", json_schema="abort_schema")

            for r in (r_ok, r_inv, r_exc, r_to, r_ab):
                assert mgr.process_req_with_grammar(r) is True
            assert len(mgr.grammar_queue) == 5

            # Abort r_ab identically on all ranks before polling.
            mgr.grammar_queue.abort(AbortReq(rid=r_ab.rid))
            assert isinstance(r_ab.to_finish, FINISH_ABORT)
            assert r_ab.grammar is None

            if is_leader:
                backend = mgr.grammar_backend
                backend.pending[("json", '{"type":"object"}')].set_result(
                    _StepGrammar(terminate_after=2)
                )
                backend.pending[("json", "invalid_schema")].set_result(
                    InvalidGrammarObject("bad json schema")
                )
                backend.pending[("json", "boom_schema")].set_exception(
                    RuntimeError("transient failure")
                )
                # slow_schema stays unresolved to exercise timeout on poll #2.

            # Poll 1: ok, inv, ab (ready), exc (failed). slow_schema still pending (wait_ct=1).
            first_ready = mgr.get_ready_grammar_requests()
            assert [r.rid for r in first_ready] == [
                r_ok.rid,
                r_inv.rid,
                r_ab.rid,
                r_exc.rid,
            ]
            assert r_ok.to_finish is None and not r_ok.finished()
            assert isinstance(r_inv.to_finish, FINISH_ABORT) and r_inv.grammar is None
            assert "bad json schema" in r_inv.to_finish.message
            assert isinstance(r_exc.to_finish, FINISH_ABORT) and r_exc.grammar is None
            assert "transient failure" in r_exc.to_finish.message
            assert isinstance(r_ab.to_finish, FINISH_ABORT) and r_ab.grammar is None
            if is_leader:
                assert isinstance(r_ok.grammar, _StepGrammar)
                assert ("json", '{"type":"object"}') in mgr.grammar_backend.cache
                assert ("json", "invalid_schema") in mgr.grammar_backend.cache
                assert ("json", "boom_schema") not in mgr.grammar_backend.cache
            else:
                assert isinstance(r_ok.grammar, FollowerGrammarProxy)
                # Follower proxy must skip build_grammar_mask cleanly.
                assert (
                    build_grammar_mask(
                        [r_ok.grammar, None], vocab_size=32, device="cpu"
                    )
                    is None
                )

            # Move returned items out of grammar_queue; poll 2 times out slow_schema.
            waiting_queue = IndexedReqList(ListKind.WAITING)
            move(first_ready, waiting_queue)
            second_ready = mgr.get_ready_grammar_requests()
            assert [r.rid for r in second_ready] == [r_to.rid]
            assert isinstance(r_to.to_finish, FINISH_ABORT) and r_to.grammar is None
            assert "timed out" in r_to.to_finish.message
            if is_leader:
                assert ("json", "slow_schema") not in mgr.grammar_backend.cache
                assert len(mgr._resolved_futures) == 0

            # Cache-hit valid schema and cached invalid schema: immediate without queuing.
            r_hit = _make_req(f"{dp_tag}-hit", json_schema='{"type":"object"}')
            assert mgr.process_req_with_grammar(r_hit) is False
            assert r_hit.to_finish is None and not r_hit.finished()
            assert r_hit.grammar is not None
            if not is_leader:
                assert isinstance(r_hit.grammar, FollowerGrammarProxy)

            r_inv_hit = _make_req(f"{dp_tag}-inv-hit", json_schema="invalid_schema")
            assert mgr.process_req_with_grammar(r_inv_hit) is False
            assert isinstance(r_inv_hit.to_finish, FINISH_ABORT)
            assert r_inv_hit.grammar is None
            assert "bad json schema" in r_inv_hit.to_finish.message

            # Rank-consensus repr parity across leader and follower.
            reprs = [None, None]
            dist.all_gather_object(reprs, repr(r_hit), group=group)
            assert reprs[0] == reprs[1], f"repr mismatch: {reprs}"

            # 2. BatchResultProcessor decode resolve_output_ids sync (termination + rejection).
            proc = _make_processor(mgr)
            d_term = _make_req(f"{dp_tag}-d-term")
            d_rej = _make_req(f"{dp_tag}-d-rej")
            d_plain = _make_req(f"{dp_tag}-d-plain")
            if is_leader:
                d_term.grammar = _StepGrammar(terminate_after=2)
                d_rej.grammar = _StepGrammar(terminate_after=5, reject_token=9)
            else:
                d_term.grammar = FollowerGrammarProxy()
                d_rej.grammar = FollowerGrammarProxy()

            decode_batch = _make_batch([d_term, d_rej, d_plain], is_decode=True)
            # Step 1: accept valid tokens [4, 5, 6] -> none terminated yet.
            res1 = GenerationBatchResult(
                next_token_ids=torch.tensor([4, 5, 6], dtype=torch.int64)
            )
            out1 = proc.resolve_output_ids(res1, decode_batch)
            assert out1 == [[4], [5], [6]]
            assert res1.grammar_rejected_rows == [False, False, False]
            assert not d_term.grammar.is_terminated()
            assert not d_rej.grammar.is_terminated()

            # Step 2: d_term terminates on token 7, d_rej rejects token 9!
            res2 = GenerationBatchResult(
                next_token_ids=torch.tensor([7, 9, 8], dtype=torch.int64)
            )
            out2 = proc.resolve_output_ids(res2, decode_batch)
            assert out2 == [[7], [], [8]]
            assert res2.grammar_rejected_rows == [False, True, False]
            assert d_term.grammar.is_terminated() is True
            assert isinstance(d_rej.to_finish, FINISH_ABORT)
            assert "rejected token 9" in d_rej.to_finish.message

            # Repr remains identical across leader and follower AFTER termination too.
            d_term.output_ids.extend([4, 7])
            d_term.update_finish_state(1)
            assert d_term.finished()
            reprs_after = [None, None]
            dist.all_gather_object(reprs_after, repr(d_term), group=group)
            assert reprs_after[0] == reprs_after[1]

            # 3. Overlap prefill resolve_output_ids sync (termination + rejection + chunked skip).
            p_term = _make_req(f"{dp_tag}-p-term")
            p_rej = _make_req(f"{dp_tag}-p-rej")
            p_chunk = _make_req(f"{dp_tag}-p-chunk")
            if is_leader:
                p_term.grammar = _StepGrammar(terminate_after=1)
                p_rej.grammar = _StepGrammar(terminate_after=5, reject_token=13)
                p_chunk.grammar = _StepGrammar(terminate_after=1)
            else:
                p_term.grammar = FollowerGrammarProxy()
                p_rej.grammar = FollowerGrammarProxy()
                p_chunk.grammar = FollowerGrammarProxy()
            ov_prefill_batch = _make_batch(
                [p_term, p_rej, p_chunk], is_decode=False, chunked_req=p_chunk
            )
            ov_res = GenerationBatchResult(
                next_token_ids=torch.tensor([3, 13, 1], dtype=torch.int64)
            )
            ov_out = proc.resolve_output_ids(ov_res, ov_prefill_batch)
            assert ov_out == [[3], [13], []]
            assert p_term.grammar.is_terminated() is True
            assert p_chunk.grammar.is_terminated() is False
            assert isinstance(p_rej.to_finish, FINISH_ABORT)
            assert "rejected token 13" in p_rej.to_finish.message

            # 4. Non-overlap process_batch_result_prefill sync (result.output_ids is None).
            np_term = _make_req(f"{dp_tag}-np-term")
            np_rej = _make_req(f"{dp_tag}-np-rej")
            np_plain = _make_req(f"{dp_tag}-np-plain")
            if is_leader:
                np_term.grammar = _StepGrammar(terminate_after=1)
                np_rej.grammar = _StepGrammar(terminate_after=5, reject_token=21)
            else:
                np_term.grammar = FollowerGrammarProxy()
                np_rej.grammar = FollowerGrammarProxy()
            np_batch = _make_batch([np_term, np_rej, np_plain], is_decode=False)
            np_res = GenerationBatchResult(
                next_token_ids=torch.tensor([10, 21, 12], dtype=torch.int64),
                logits_output=None,
            )
            proc.process_batch_result_prefill(np_batch, np_res)
            assert np_term.grammar.is_terminated() is True
            assert isinstance(np_rej.to_finish, FINISH_ABORT)
            assert "rejected token 21" in np_rej.to_finish.message

            # 4b. Leader exceptions before dispatch / strict-thinking / poll broadcasts
            # propagate to followers instead of hanging in the collective.
            r_disp_err = _make_req(
                f"{dp_tag}-disp-err", json_schema='{"type":"number"}'
            )
            with patch.object(
                mgr, "_dispatch_constraint_req", side_effect=ValueError("dispatch boom")
            ):
                try:
                    mgr.process_req_with_grammar(r_disp_err)
                except (ValueError, RuntimeError) as exc:
                    assert "dispatch boom" in str(exc)
                else:
                    raise AssertionError("Expected leader dispatch error on all ranks")

            r_strict_err = _make_req(f"{dp_tag}-strict-err", require_reasoning=True)
            strict_cm = (
                patch.object(
                    mgr.grammar_backend,
                    "init_strict_reasoning_grammar",
                    side_effect=ValueError("strict boom"),
                )
                if is_leader
                else nullcontext()
            )
            with strict_cm:
                try:
                    mgr.process_req_with_grammar(r_strict_err)
                except (ValueError, RuntimeError) as exc:
                    assert "strict boom" in str(exc)
                else:
                    raise AssertionError(
                        "Expected leader strict-thinking error on all ranks"
                    )

            r_poll_err = _make_req(
                f"{dp_tag}-poll-err", json_schema='{"type":"boolean"}'
            )
            move([r_poll_err], mgr.grammar_queue)
            r_poll_err.grammar = (
                object()
            )  # invalid non-Future triggers leader AssertionError
            try:
                mgr.get_ready_grammar_requests()
            except (AssertionError, RuntimeError) as exc:
                assert "AssertionError" in str(exc) or is_leader
            else:
                raise AssertionError("Expected leader poll error on all ranks")
            move([r_poll_err], waiting_queue)

            # 5. Init fallback (leader returns None on unsupported tokenizer) propagates cleanly.
            reset_context()
            with (
                get_context().override_server_args(
                    tp_size=2,
                    grammar_backend="xgrammar",
                    skip_tokenizer_init=False,
                ),
                get_parallel().override(
                    tp_rank=rank % 2,
                    attn_dp_enabled=True,
                    attn_cp_size=1,
                    pp_rank=0,
                    pp_size=1,
                    pp_async_batch_depth=0,
                ),
                patch(
                    "sglang.srt.constrained.grammar_manager.create_grammar_backend",
                    return_value=None,
                ),
            ):
                fallback_mgr = GrammarManager(_make_scheduler_stub(tp_coord))
                assert fallback_mgr._has_grammar_backend is False
                r_fb = _make_req(f"{dp_tag}-fb", json_schema='{"type":"string"}')
                assert fallback_mgr.process_req_with_grammar(r_fb) is False
                assert isinstance(r_fb.to_finish, FINISH_ABORT)
                assert r_fb.grammar is None

            # 6. Init error on leader propagates to followers instead of hanging.
            reset_context()
            with (
                get_context().override_server_args(
                    tp_size=2,
                    grammar_backend="xgrammar",
                    skip_tokenizer_init=False,
                ),
                get_parallel().override(
                    tp_rank=rank % 2,
                    attn_dp_enabled=True,
                    attn_cp_size=1,
                    pp_rank=0,
                    pp_size=1,
                    pp_async_batch_depth=0,
                ),
                patch(
                    "sglang.srt.constrained.grammar_manager.create_grammar_backend",
                    side_effect=ValueError("invalid grammar config"),
                ),
            ):
                try:
                    GrammarManager(_make_scheduler_stub(tp_coord))
                except (ValueError, RuntimeError) as exc:
                    assert "invalid grammar config" in str(exc)
                else:
                    raise AssertionError("Expected leader init error on all ranks")

        dist.barrier()
    finally:
        reset_context()
        dist.destroy_process_group()


class TestTpLeaderOnlyGrammar(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)

    def test_activation_gate_disables_outside_pure_tp(self):
        tp_world2 = SimpleNamespace(
            cpu_group=object(), world_size=2, first_rank=0, is_first_rank=True
        )
        tp_world1 = SimpleNamespace(
            cpu_group=object(), world_size=1, first_rank=0, is_first_rank=True
        )
        cp_world2 = SimpleNamespace(cpu_group=object(), world_size=2)
        cases = (
            ("tp1", tp_world1, {}, {}, SpeculativeAlgorithm.NONE, None, None),
            (
                "pp2",
                tp_world2,
                {},
                {"pp_size": 2},
                SpeculativeAlgorithm.NONE,
                None,
                None,
            ),
            (
                "cp2",
                tp_world2,
                {"tp_size": 4},
                {
                    "attn_tp_size": 2,
                    "attn_dp_size": 1,
                    "attn_dp_enabled": True,
                    "attn_cp_size": 2,
                },
                SpeculativeAlgorithm.NONE,
                cp_world2,
                None,
            ),
            (
                "spec_eagle",
                tp_world2,
                {},
                {},
                SpeculativeAlgorithm.EAGLE,
                None,
                None,
            ),
            (
                "disagg_prefill",
                tp_world2,
                {"disaggregation_mode": "prefill"},
                {},
                SpeculativeAlgorithm.NONE,
                None,
                None,
            ),
            (
                "watermark",
                tp_world2,
                {"enable_watermark": True},
                {},
                SpeculativeAlgorithm.NONE,
                None,
                None,
            ),
            (
                "backend_none",
                tp_world2,
                {"grammar_backend": "none"},
                {},
                SpeculativeAlgorithm.NONE,
                None,
                None,
            ),
            (
                "skip_tokenizer",
                tp_world2,
                {"skip_tokenizer_init": True},
                {},
                SpeculativeAlgorithm.NONE,
                None,
                None,
            ),
            (
                "dllm",
                tp_world2,
                {},
                {},
                SpeculativeAlgorithm.NONE,
                None,
                SimpleNamespace(algorithm="LowConfidence"),
            ),
        )
        for (
            name,
            tp,
            sa_overrides,
            par_overrides,
            spec_algo,
            cp_group,
            dllm_cfg,
        ) in cases:
            with self.subTest(case=name):
                reset_context()
                sa_kw = {"grammar_backend": "xgrammar", "skip_tokenizer_init": False}
                sa_kw.update(sa_overrides)
                par_kw = {
                    "attn_dp_enabled": False,
                    "attn_cp_size": 1,
                    "pp_rank": 0,
                    "pp_size": 1,
                    "pp_async_batch_depth": 0,
                }
                par_kw.update(par_overrides)
                with (
                    get_context().override_server_args(**sa_kw),
                    get_parallel().override(**par_kw),
                    patch(
                        "sglang.srt.constrained.grammar_manager.create_grammar_backend",
                        return_value=None,
                    ),
                ):
                    mgr = GrammarManager(
                        _make_scheduler_stub(
                            tp,
                            spec_algorithm=spec_algo,
                            cp_group=cp_group,
                            dllm_config=dllm_cfg,
                        )
                    )
                    self.assertFalse(mgr.tp_leader_only_grammar)
                    self.assertTrue(mgr.is_grammar_leader)

    def test_unconstrained_request_runs_zero_collectives_in_tp_leader_only(self):
        tp_coord = SimpleNamespace(
            cpu_group=object(), world_size=2, first_rank=0, is_first_rank=False
        )
        with (
            get_context().override_server_args(
                grammar_backend="xgrammar", skip_tokenizer_init=False
            ),
            get_parallel().override(
                attn_dp_enabled=False,
                attn_cp_size=1,
                pp_rank=0,
                pp_size=1,
                pp_async_batch_depth=0,
            ),
            patch(
                "sglang.srt.constrained.grammar_manager.torch.distributed.broadcast_object_list",
                side_effect=lambda obj, **_kw: obj.__setitem__(
                    0, (True, (True, False))
                ),
            ),
        ):
            mgr = GrammarManager(_make_scheduler_stub(tp_coord))
        self.assertTrue(mgr.tp_leader_only_grammar)
        self.assertFalse(mgr.is_grammar_leader)
        with (
            patch(
                "sglang.srt.constrained.grammar_manager.torch.distributed.broadcast_object_list",
                side_effect=AssertionError("Must not broadcast for plain requests"),
            ),
            patch(
                "sglang.srt.constrained.grammar_manager.torch.distributed.broadcast",
                side_effect=AssertionError("Must not broadcast for plain requests"),
            ),
        ):
            req = _make_req("plain-0")
            self.assertFalse(mgr.process_req_with_grammar(req))
            self.assertIsNone(req.grammar)

    def test_real_gloo_tp_leader_only_lifecycle_and_dpa_isolation(self):
        with tempfile.TemporaryDirectory(prefix="tp-leader-grammar-") as folder:
            mp.spawn(
                _lifecycle_worker,
                args=(str(Path(folder) / "rdzv"),),
                nprocs=4,
                join=True,
            )


if __name__ == "__main__":
    unittest.main()
