"""CPU unit tests for Aaronson-Gumbel watermarking with DFLASH speculative decoding."""

import json
import types
import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.serving_hook import handle_watermark_config
from sglang.srt.arg_groups.validation_hook import check_watermark_server_args
from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
    UpdateRejected,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_runner import SamplingPrewarmResult
from sglang.srt.model_executor.model_runner_components import kv_pool_runtime
from sglang.srt.runtime_context import get_exec, get_parallel, publish, reset_context
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.sampling.sampling_pipeline import SamplingPipeline
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.sampling.watermarking.config import parse_watermark_key
from sglang.srt.sampling.watermarking.gumbel.adapter import GumbelEngine, GumbelRows
from sglang.srt.sampling.watermarking.gumbel.state import WatermarkState
from sglang.srt.sampling.watermarking.synthid import adapter as synthid_adapter
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import dflash_worker_v2 as worker_mod
from sglang.srt.speculative.dflash_utils import validate_dflash_request
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.srt.speculative.draft_worker_common import make_draft_input_v2
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_KEY = "0123456789abcdef"
_VOCAB = 32
_BLOCK = 4


def _resolve_watermark_args(watermark_config, **kwargs):
    args = ServerArgs(
        model_path="dummy",
        device="cuda",
        enable_watermark=True,
        watermark_algorithm=kwargs.pop("watermark_algorithm", "gumbel"),
        watermark_config=json.dumps(watermark_config),
        **kwargs,
    )
    with patch.object(synthid_adapter, "is_cuda", return_value=True):
        handle_watermark_config(args)
        check_watermark_server_args(args)
    return args


def _gumbel_rows(enabled_list, context_window=2):
    bs = len(enabled_list)
    return GumbelRows(
        keys=torch.full(
            (bs,), parse_watermark_key(_KEY), dtype=torch.int64, device="cpu"
        ),
        context_windows=torch.full(
            (bs,), context_window, dtype=torch.int32, device="cpu"
        ),
        enabled=torch.tensor(enabled_list, dtype=torch.bool, device="cpu"),
        candidates_host=list(enabled_list),
    )


def _sampling_info(
    *,
    top_ks,
    enabled_list,
    context_window=2,
    return_sampling_mask_rows=None,
):
    bs = len(top_ks)
    top_k_t = torch.tensor(top_ks, dtype=torch.int32)
    any_wm = any(enabled_list)
    rows = _gumbel_rows(enabled_list, context_window=context_window) if any_wm else None
    all_greedy = all(k <= 1 for k in top_ks)
    any_greedy = any(k <= 1 for k in top_ks)
    max_top_k = max(top_ks)
    facts = SamplingFacts(
        all_greedy=all_greedy,
        any_greedy=any_greedy,
        need_top_k=True,
        need_top_p=False,
        need_min_p=False,
        max_top_k=max_top_k,
        watermark=any_wm,
    )
    mask_indices = (
        torch.tensor(return_sampling_mask_rows, dtype=torch.int64)
        if return_sampling_mask_rows is not None
        else None
    )
    mask_top_ks = (
        [top_ks[i] if i in return_sampling_mask_rows else 1 for i in range(bs)]
        if return_sampling_mask_rows is not None
        else None
    )
    return SamplingBatchInfo(
        vocab_size=_VOCAB,
        device="cpu",
        temperatures=torch.ones((bs, 1), dtype=torch.float32),
        top_ps=torch.ones(bs, dtype=torch.float32),
        top_ks=top_k_t,
        min_ps=torch.zeros(bs, dtype=torch.float32),
        watermark=rows,
        sampling_mask_batch_indices=mask_indices,
        sampling_mask_top_ks=mask_top_ks,
        facts=facts,
    )


def _make_dflash_worker(
    *,
    state,
    draft_next,
    target_logits,
    deferred_shard=False,
    runtime=None,
    cutoff_verify_lens=None,
):
    """Build a minimal CPU DFlashWorkerV2 shell exercising the real decode verify path."""
    bs = draft_next.shape[0]
    block_size = draft_next.shape[1] + 1
    engine = GumbelEngine(state) if state is not None else None
    pipeline = SamplingPipeline(sampler=None, watermark=engine)

    class _FakeRunnerIds:
        def plan(self, **kwargs):
            return SimpleNamespace(
                bind=lambda fb, translator: None,
                write_ids=lambda translator, kind=None: kwargs["write_virtual"],
            )

    class _FakeTargetLP:
        def __init__(self, gathered_logits, *, strided_view=False):
            self._gathered = gathered_logits
            self._strided_view = strided_view
            self.gather_called = False
            self.argmax_called = False

        def is_deferred_shard(self, tensor):
            return deferred_shard and tensor is not None

        def deferred_argmax(self, tensor):
            self.argmax_called = True
            return torch.argmax(self._gathered, dim=-1)

        def finish_deferred_gather(self, tensor):
            self.gather_called = True
            if self._strided_view:
                return self._gathered
            return self._gathered.clone()

    target_lp = _FakeTargetLP(
        target_logits, strided_view=not target_logits.is_contiguous()
    )
    embed = torch.nn.Embedding(_VOCAB, 4)
    lm_head = SimpleNamespace(weight=torch.zeros(_VOCAB, 4))
    target_model = SimpleNamespace(
        get_input_embeddings=lambda: embed,
        lm_head=lm_head,
    )
    req_to_token = torch.arange(bs * 32, dtype=torch.int32).view(bs, 32)
    target_runner = SimpleNamespace(
        model=target_model,
        sampling_pipeline=pipeline,
        watermark=engine,
        runner_ids=_FakeRunnerIds(),
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token),
        model_config=SimpleNamespace(vocab_size=_VOCAB),
    )

    def _target_forward(batch=None, forward_batch=None, is_verify=False):
        hidden = torch.zeros(bs * block_size, 4)
        out_logits = (
            torch.zeros(bs * block_size, 4) if deferred_shard else target_logits.clone()
        )
        return GenerationBatchResult(
            logits_output=LogitsProcessorOutput(
                next_token_logits=out_logits, hidden_states=hidden
            ),
            can_run_cuda_graph=False,
        )

    target_worker = SimpleNamespace(
        model_runner=target_runner,
        forward_batch_generation=_target_forward,
        sampling_barrier=None,
    )
    draft_runner = SimpleNamespace(
        runner_ids=_FakeRunnerIds(),
        forward=lambda fb: SimpleNamespace(
            logits_output=LogitsProcessorOutput(
                next_token_logits=None,
                hidden_states=torch.zeros(bs * block_size, 4),
            ),
            can_run_graph=False,
        ),
    )
    worker = SimpleNamespace(
        _hosts_draft=True,
        _runtime=runtime,
        device="cpu",
        block_size=block_size,
        target_worker=target_worker,
        model_runner=target_runner,
        draft_model=SimpleNamespace(),
        draft_model_runner=draft_runner,
        draft_parallel_layout=SimpleNamespace(tp_group=None),
        draft_kv_ring=None,
        use_compact_draft_cache=False,
        selector=None,
        lilicorr=None,
        corrector=None,
        _corrector_sampling_enabled=False,
        _is_domino=False,
        _draft_sampler=None,
        _selector_sample=None,
        _sparse_verify=None,
        _acceptance_estimator=None,
        _verify_planner=None,
        _target_logits_processor=target_lp if deferred_shard else None,
        _sharded_greedy_logits=False,
        _full_embed_gpu=None,
        _noise_embed_scale=1.0,
        _mask_token_id=0,
        _block_pos_offsets=torch.arange(block_size, dtype=torch.int64).unsqueeze(0),
        _draft_block_spec_info=None,
        _draft_block_ids_buf=None,
        _draft_block_positions_buf=None,
        _draft_block_tokens_buf=None,
        _draft_verify_out_cache_loc_buf=None,
        _draft_block_end_buf=None,
        _draft_seq_lens_cpu_buf=None,
        _draft_feature=None,
        _draft_confidence=None,
        _use_triton_prepare_block=False,
        _use_triton_accept_bonus=False,
        _batched_small_copy=False,
        _need_mamba_verify_commit=False,
        _aux_pending=False,
        _aux_done=None,
        _warned_sampling_fallback=True,
        _tp_sync=SimpleNamespace(sync=lambda site, tensor, *, force=False: tensor),
        _info_dumper=SimpleNamespace(begin_step=lambda: None, enabled=False),
    )
    for name in (
        "_validate_phase1_sampling_support",
        "_ensure_draft_block_buffers",
        "_can_skip_verify_logits",
        "_accept_block",
        "_draft_write_ids",
        "_make_next_draft_input_decode",
        "_join_aux",
    ):
        setattr(worker, name, types.MethodType(getattr(DFlashWorkerV2, name), worker))
    worker._greedy_sample_from_vocab_parallel_head = lambda **kw: draft_next.reshape(-1)
    worker._append_target_hidden_decode = lambda **kw: None
    layout = (
        SimpleNamespace(verify_lens=cutoff_verify_lens)
        if cutoff_verify_lens is not None
        else None
    )
    worker._plan_verify = lambda **kw: (None, None, layout)
    return worker, target_lp


def _make_decode_batch(
    *,
    bonus_tokens,
    prefix_lens,
    req_pool_indices,
    sampling_info,
    return_logprob=False,
    spec_info=None,
):
    bs = len(prefix_lens)
    draft_input = (
        spec_info
        if spec_info is not None
        else make_draft_input_v2(
            bonus_tokens=bonus_tokens.to(torch.int64),
            new_seq_lens=prefix_lens.to(torch.int64),
        )
    )
    draft_input.max_top_k = sampling_info.facts.max_top_k
    return SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        is_extend_in_batch=False,
        seq_lens=prefix_lens.to(torch.int64),
        seq_lens_cpu=prefix_lens.to(torch.int32),
        seq_lens_sum=int(prefix_lens.sum().item()),
        req_pool_indices=req_pool_indices.to(torch.int32),
        sampling_info=sampling_info,
        spec_info=draft_input,
        reqs=[SimpleNamespace(rid=f"r{i}") for i in range(bs)],
        return_logprob=return_logprob,
        top_logprobs_nums=[0] * bs,
        token_ids_logprobs=[None] * bs,
        hisparse_coordinator=None,
        can_run_decode_cuda_graph=False,
        out_cache_loc=None,
    )


@contextmanager
def _cpu_dflash_verify_context(compute_logprobs_side_effect=None):
    """Stub only device-only forward/stream boundaries so DFlashWorkerV2 runs on CPU."""
    with (
        patch.object(torch.Tensor, "record_stream", lambda self, stream: None),
        patch.object(
            worker_mod,
            "is_dflash_sampling_verify_available",
            return_value=False,
        ),
        patch.object(
            worker_mod,
            "assign_extend_cache_locs_func",
            side_effect=lambda **kw: torch.arange(
                kw["batch_size"] * kw["draft_token_num"],
                dtype=torch.int64,
                device=kw["device"],
            ),
        ),
        patch.object(
            worker_mod,
            "DFlashVerifyInput",
            side_effect=lambda **kw: SimpleNamespace(
                prepare_for_verify=lambda b, tw, **k: (
                    SimpleNamespace(mark_forward_metadata_ready=lambda: None),
                    False,
                )
            ),
        ),
        patch(
            "sglang.srt.sampling.verify_accept.compute_spec_logprobs",
            side_effect=compute_logprobs_side_effect,
        ),
    ):
        yield


class TestDFlashWatermarkValidation(CustomTestCase):
    def test_startup_validation_admits_strict_gumbel_dflash_and_rejects_invalid(self):
        dflash = {
            "speculative_algorithm": "DFLASH",
            "speculative_draft_model_path": "dummy",
        }
        # Strict Gumbel DFLASH passes.
        _resolve_watermark_args({"key": _KEY}, **dflash)

        # Relaxed accept thresholds fail closed.
        with self.assertRaisesRegex(
            ValueError,
            "speculative-accept-threshold-single=1.0 and "
            "--speculative-accept-threshold-acc=1.0",
        ):
            _resolve_watermark_args(
                {"key": _KEY},
                **dflash,
                speculative_accept_threshold_single=0.8,
            )
        with self.assertRaisesRegex(
            ValueError,
            "speculative-accept-threshold-single=1.0 and "
            "--speculative-accept-threshold-acc=1.0",
        ):
            _resolve_watermark_args(
                {"key": _KEY},
                **dflash,
                speculative_accept_threshold_acc=0.5,
            )

        # Simulated acceptance fails closed for speculative watermarking.
        with envs.SGLANG_SIMULATE_ACC_LEN.override(2.0):
            with self.assertRaisesRegex(ValueError, "SGLANG_SIMULATE_ACC_LEN"):
                _resolve_watermark_args({"key": _KEY}, **dflash)

        # SynthID still refuses DFLASH fail-closed.
        with self.assertRaisesRegex(
            ValueError, "supports speculative decoding only with EAGLE or EAGLE3"
        ):
            _resolve_watermark_args(
                {"keys": [11, 22, 33]},
                watermark_algorithm="synthid",
                **dflash,
            )

    def test_worker_rejects_watermark_when_sampled_verify_unavailable(self):
        worker = SimpleNamespace(
            selector=None,
            _selector_sampling_enabled=False,
            _lilicorr_sampling_enabled=False,
            _corrector_sampling_enabled=False,
        )
        publish(ServerArgs(model_path="dummy", enable_watermark=True), role="test")
        try:
            with patch.object(
                worker_mod,
                "is_dflash_sampling_verify_available",
                return_value=False,
            ):
                with self.assertRaisesRegex(ValueError, "sampled target verification"):
                    DFlashWorkerV2._validate_watermark_sampling_support(worker)

            with patch.object(
                worker_mod,
                "is_dflash_sampling_verify_available",
                return_value=True,
            ):
                DFlashWorkerV2._validate_watermark_sampling_support(worker)

            # Selector-sampled drafts do not depend on the target-only kernel.
            selector_worker = SimpleNamespace(
                selector=object(),
                _selector_sampling_enabled=True,
                _lilicorr_sampling_enabled=False,
                _corrector_sampling_enabled=False,
            )
            with patch.object(
                worker_mod,
                "is_dflash_sampling_verify_available",
                return_value=False,
            ):
                DFlashWorkerV2._validate_watermark_sampling_support(selector_worker)
                worker._corrector_sampling_enabled = True
                DFlashWorkerV2._validate_watermark_sampling_support(worker)
        finally:
            reset_context()

    def test_validate_dflash_request_allows_penalties_when_watermark_bypasses_runtime(
        self,
    ):
        args = _resolve_watermark_args(
            {"key": _KEY},
            speculative_algorithm="DFLASH",
            speculative_draft_model_path="dummy",
        )
        publish(args, role="test")
        try:
            wm_req = SimpleNamespace(
                return_hidden_states=False,
                sampling_params=SamplingParams(
                    temperature=1.0,
                    top_k=50,
                    min_new_tokens=4,
                    watermark={"enabled": True},
                ),
            )
            self.assertIsNone(validate_dflash_request(wm_req, bound_runtime=True))

            # Greedy or disabled requests still use the bound runtime and reject penalties.
            greedy_req = SimpleNamespace(
                return_hidden_states=False,
                sampling_params=SamplingParams(
                    temperature=0.0,
                    min_new_tokens=4,
                    watermark={"enabled": True},
                ),
            )
            self.assertIsNotNone(
                validate_dflash_request(greedy_req, bound_runtime=True)
            )

            unwm_req = SimpleNamespace(
                return_hidden_states=False,
                sampling_params=SamplingParams(
                    temperature=1.0,
                    top_k=50,
                    min_new_tokens=4,
                    watermark={"enabled": False},
                ),
            )
            self.assertIsNotNone(validate_dflash_request(unwm_req, bound_runtime=True))

            # Invalid watermark config returns a scheduler rejection string
            # rather than escaping with an unhandled ValueError.
            bad_wm_req = SimpleNamespace(
                return_hidden_states=False,
                sampling_params=SamplingParams(
                    temperature=1.0,
                    top_k=50,
                    min_new_tokens=4,
                    watermark={"enabled": True, "context_window": 64},
                ),
            )
            err = validate_dflash_request(bad_wm_req, bound_runtime=True)
            self.assertIsNotNone(err)
            self.assertIn("context_window", err)
        finally:
            reset_context()

    def test_runtime_accept_threshold_update_rejected_when_watermark_enabled(self):
        scheduler = SimpleNamespace(
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
            request_lists=lambda: {},
        )
        controller = SchedulerInternalStateController(scheduler, record_step_time=False)

        publish(ServerArgs(model_path="dummy", enable_watermark=True), role="test")
        try:
            # Strict 1.0 stays allowed.
            controller._validate_accept_threshold(
                "speculative_accept_threshold_single", 1.0
            )
            controller._validate_accept_threshold(
                "speculative_accept_threshold_acc", 1.0
            )
            # Relaxing either threshold is rejected.
            for key in (
                "speculative_accept_threshold_single",
                "speculative_accept_threshold_acc",
            ):
                with self.assertRaises(UpdateRejected):
                    controller._validate_accept_threshold(key, 0.7)
        finally:
            reset_context()

        publish(ServerArgs(model_path="dummy", enable_watermark=False), role="test")
        try:
            controller._validate_accept_threshold(
                "speculative_accept_threshold_single", 0.7
            )
        finally:
            reset_context()


class TestDFlashWatermarkVerify(CustomTestCase):
    def setUp(self):
        publish(ServerArgs(model_path="dummy"), role="test")
        self.addCleanup(reset_context)

    def test_can_skip_verify_logits_is_false_for_watermarked_batch(self):
        worker = SimpleNamespace(
            _selector_sample=None,
            _sharded_greedy_logits=False,
        )
        wm_info = _sampling_info(top_ks=[_VOCAB], enabled_list=[True])
        wm_verify = SamplingPipeline(sampler=None, watermark=None).bind_verify(
            SimpleNamespace(return_logprob=False, sampling_info=wm_info),
            VerifyRows.block(torch.empty((1, _BLOCK), dtype=torch.int64)),
        )
        self.assertFalse(DFlashWorkerV2._can_skip_verify_logits(worker, wm_verify))

        greedy_info = _sampling_info(top_ks=[1], enabled_list=[False])
        greedy_verify = SamplingPipeline(sampler=None, watermark=None).bind_verify(
            SimpleNamespace(return_logprob=False, sampling_info=greedy_info),
            VerifyRows.block(torch.empty((1, _BLOCK), dtype=torch.int64)),
        )
        self.assertTrue(DFlashWorkerV2._can_skip_verify_logits(worker, greedy_verify))

    def test_decode_round_forces_chain_and_preserves_logprob_logits(
        self,
    ):
        """A DFLASH verify step commits the expected tokens and context history,
        rolls back rejected suffix rows, gathers deferred vocab shards, and
        keeps unwatermarked logits for logprobs."""
        req_pool_indices = torch.tensor([0], dtype=torch.int32)
        reference = WatermarkState(
            max_num_reqs=2, context_window=2, max_contexts_per_req=8, device="cpu"
        )
        state = WatermarkState(
            max_num_reqs=2, context_window=2, max_contexts_per_req=8, device="cpu"
        )
        for st in (reference, state):
            st.init_from_prompt(req_pool_indices, [[10, 11]])

        gen = torch.Generator().manual_seed(17)
        target_logits = torch.randn((_BLOCK, _VOCAB), generator=gen)
        info = _sampling_info(top_ks=[_VOCAB], enabled_list=[True])
        rows = info.watermark

        # Compute the first two forced tokens via ordinary non-speculative decode.
        forced = []
        for pos in range(2):
            row_logits = target_logits[pos : pos + 1].clone()
            reference.force(
                row_logits,
                req_pool_indices,
                info,
                rows.keys,
                rows.context_windows,
                rows.enabled,
            )
            tok = int(torch.isfinite(row_logits[0]).nonzero().item())
            forced.append(tok)
            reference.append(req_pool_indices, torch.tensor([tok], dtype=torch.int32))

        # Draft matches pos 0 (forced[0]) and misses pos 1 ((forced[1] + 1) % _VOCAB).
        wrong = (forced[1] + 1) % _VOCAB
        draft_next = torch.tensor([[forced[0], wrong, 5]], dtype=torch.long)
        worker, target_lp = _make_dflash_worker(
            state=state,
            draft_next=draft_next,
            target_logits=target_logits,
            deferred_shard=True,
        )
        batch = _make_decode_batch(
            bonus_tokens=torch.tensor([11]),
            prefix_lens=torch.tensor([2]),
            req_pool_indices=req_pool_indices,
            sampling_info=info,
            return_logprob=True,
        )

        observed_logprob_logits = []

        def _capture_logprobs(b, logits_output, *args, **kwargs):
            observed_logprob_logits.append(logits_output.next_token_logits.clone())

        with _cpu_dflash_verify_context(_capture_logprobs):
            result = DFlashWorkerV2.forward_batch_generation(worker, batch)

        self.assertTrue(target_lp.gather_called)
        self.assertFalse(target_lp.argmax_called)
        self.assertEqual(result.accept_lens.tolist(), [2])
        self.assertEqual(result.next_token_ids[:2].tolist(), forced)
        # Watermark state matches 2 non-speculative steps bit-for-bit; rejected
        # positions 2 and 3 never entered context history or ring buffer.
        self.assertTrue(
            torch.equal(
                state.contexts_tail(req_pool_indices)[0],
                reference.contexts_tail(req_pool_indices)[0],
            )
        )
        self.assertEqual(state.num_watermarked_contexts[0].item(), 2)
        self.assertTrue(
            torch.equal(
                state.watermarked_context_hashes[0, :2],
                reference.watermarked_context_hashes[0, :2],
            )
        )
        # Logprob computation received the unwatermarked pre-forcing target logits.
        self.assertEqual(len(observed_logprob_logits), 1)
        self.assertTrue(torch.equal(observed_logprob_logits[0], target_logits))

    def test_mixed_batch_and_cutoff_cap_isolate_requests_and_trim_commits(self):
        """Mixed batch (watermarked, unwatermarked, greedy) with ragged cutoff:
        only the watermarked non-greedy request is forced and recorded, and its
        commit stops at cutoff_verify_lens."""
        req_pool_indices = torch.tensor([0, 1, 2], dtype=torch.int32)
        state = WatermarkState(
            max_num_reqs=3, context_window=2, max_contexts_per_req=8, device="cpu"
        )
        state.init_from_prompt(req_pool_indices, [[10, 11], [20, 21], [30, 31]])

        gen = torch.Generator().manual_seed(23)
        target_logits = torch.randn((3 * _BLOCK, _VOCAB), generator=gen)
        # Pick distinct argmaxes for unwatermarked row 1 and greedy row 2.
        unwm_argmax = target_logits[_BLOCK : 2 * _BLOCK].argmax(dim=-1)
        greedy_argmax = target_logits[2 * _BLOCK : 3 * _BLOCK].argmax(dim=-1)

        # Find row 0's forced tokens at positions 0 and 1 so draft matches both,
        # then cap row 0's verify_len at 2 so position 2 cannot be committed.
        ref = WatermarkState(
            max_num_reqs=1, context_window=2, max_contexts_per_req=8, device="cpu"
        )
        ref_idx = torch.tensor([0], dtype=torch.int32)
        ref.init_from_prompt(ref_idx, [[10, 11]])
        ref_info = _sampling_info(top_ks=[_VOCAB], enabled_list=[True])
        forced0 = []
        for pos in range(2):
            rl = target_logits[pos : pos + 1].clone()
            ref.force(
                rl,
                ref_idx,
                ref_info,
                ref_info.watermark.keys,
                ref_info.watermark.context_windows,
                ref_info.watermark.enabled,
            )
            tok = int(torch.isfinite(rl[0]).nonzero().item())
            forced0.append(tok)
            ref.append(ref_idx, torch.tensor([tok], dtype=torch.int32))

        draft_next = torch.stack(
            [
                torch.tensor([forced0[0], forced0[1], 0], dtype=torch.long),
                torch.tensor(
                    [unwm_argmax[0].item(), unwm_argmax[1].item(), 0], dtype=torch.long
                ),
                torch.tensor(
                    [greedy_argmax[0].item(), greedy_argmax[1].item(), 0],
                    dtype=torch.long,
                ),
            ]
        )
        info = _sampling_info(
            top_ks=[_VOCAB, _VOCAB, 1],
            enabled_list=[True, False, True],
        )
        cutoff = torch.tensor([2, 3, 3], dtype=torch.int32)
        worker, _ = _make_dflash_worker(
            state=state,
            draft_next=draft_next,
            target_logits=target_logits,
            cutoff_verify_lens=cutoff,
        )
        batch = _make_decode_batch(
            bonus_tokens=torch.tensor([11, 21, 31]),
            prefix_lens=torch.tensor([2, 2, 2]),
            req_pool_indices=req_pool_indices,
            sampling_info=info,
            return_logprob=False,
        )

        with _cpu_dflash_verify_context():
            result = DFlashWorkerV2.forward_batch_generation(worker, batch)

        # Row 0 was capped at verify_len=2 (1 draft + 1 bonus = 2 committed).
        self.assertEqual(result.accept_lens[0].item(), 2)
        out_2d = result.next_token_ids.view(3, _BLOCK)
        self.assertEqual(out_2d[0, :2].tolist(), forced0)
        # Only row 0 recorded watermark contexts, capped at 2.
        self.assertEqual(state.num_watermarked_contexts.tolist(), [2, 0, 0])
        self.assertTrue(
            torch.equal(
                state.watermarked_context_hashes[0, :2],
                ref.watermarked_context_hashes[0, :2],
            )
        )
        # Unwatermarked row 1 and greedy row 2 followed the unwatermarked argmax.
        self.assertEqual(out_2d[1, :3].tolist(), unwm_argmax[:3].tolist())
        self.assertEqual(out_2d[2, :3].tolist(), greedy_argmax[:3].tolist())

    def test_sampling_mask_capture_consistent_with_and_without_return_logprob(self):
        """SpeculativeSamplingMaskCapture always reads the watermarked target
        logits, whether or not return_logprob keeps an unwatermarked copy."""
        req_pool_indices = torch.tensor([0, 1], dtype=torch.int32)
        gen = torch.Generator().manual_seed(31)
        target_logits = torch.randn((2 * _BLOCK, _VOCAB), generator=gen)
        draft_next = torch.zeros((2, _BLOCK - 1), dtype=torch.long)

        masks = []
        for return_logprob in (False, True):
            state = WatermarkState(
                max_num_reqs=2, context_window=2, max_contexts_per_req=8, device="cpu"
            )
            state.init_from_prompt(req_pool_indices, [[10, 11], [20, 21]])
            info = _sampling_info(
                top_ks=[8, 8],
                enabled_list=[True, False],
                return_sampling_mask_rows=[0, 1],
            )
            worker, _ = _make_dflash_worker(
                state=state,
                draft_next=draft_next,
                target_logits=target_logits,
            )
            batch = _make_decode_batch(
                bonus_tokens=torch.tensor([11, 21]),
                prefix_lens=torch.tensor([2, 2]),
                req_pool_indices=req_pool_indices,
                sampling_info=info,
                return_logprob=return_logprob,
            )
            with _cpu_dflash_verify_context():
                result = DFlashWorkerV2.forward_batch_generation(worker, batch)
            masks.append(result.logits_output.sampling_mask_output)

        # Row 0 (watermarked) collapses from top_k=8 to 1 token; row 1 (disabled)
        # keeps all 8 tokens. Both return_logprob settings match identically.
        self.assertEqual(masks[0].lengths[0, 0].item(), 1)
        self.assertEqual(masks[0].lengths[1, 0].item(), 8)
        self.assertTrue(torch.equal(masks[0].token_ids, masks[1].token_ids))
        self.assertTrue(torch.equal(masks[0].lengths, masks[1].lengths))
        self.assertTrue(
            torch.equal(masks[0].selected_logprobs, masks[1].selected_logprobs)
        )

    def test_bound_megakernel_runtime_off_on_off_transitions(self):
        """A continuing unwatermarked request runs on a bound megakernel runtime,
        falls through to stock verify when a watermarked neighbor joins, and
        carries its exact next_draft_input back to the bound runtime after the
        watermarked neighbor leaves."""
        runtime_rounds = []

        class _FakeRuntime:
            def decode_round(self, batch, **kwargs):
                runtime_rounds.append(
                    (
                        batch.sampling_info.facts.watermark,
                        batch.spec_info.bonus_tokens.tolist(),
                        batch.seq_lens.tolist(),
                    )
                )
                next_bonus = batch.spec_info.bonus_tokens + 1
                next_lens = batch.seq_lens + 1
                return GenerationBatchResult(
                    logits_output=None,
                    next_token_ids=next_bonus,
                    accept_lens=torch.ones(len(next_lens), dtype=torch.int32),
                    next_draft_input=make_draft_input_v2(
                        bonus_tokens=next_bonus, new_seq_lens=next_lens
                    ),
                    new_seq_lens=next_lens,
                )

        req_pool_indices_single = torch.tensor([0], dtype=torch.int32)
        req_pool_indices_mixed = torch.tensor([0, 1], dtype=torch.int32)
        state = WatermarkState(
            max_num_reqs=2, context_window=2, max_contexts_per_req=8, device="cpu"
        )
        state.init_from_prompt(req_pool_indices_mixed, [[10, 11], [20, 21]])
        gen = torch.Generator().manual_seed(61)
        mixed_logits = torch.randn((2 * _BLOCK, _VOCAB), generator=gen)
        worker, _ = _make_dflash_worker(
            state=state,
            draft_next=torch.zeros((2, _BLOCK - 1), dtype=torch.long),
            target_logits=mixed_logits,
            runtime=_FakeRuntime(),
        )

        # Round 1 (off): continuing unwatermarked slot 0 runs on bound runtime.
        r1_batch = _make_decode_batch(
            bonus_tokens=torch.tensor([11]),
            prefix_lens=torch.tensor([2]),
            req_pool_indices=req_pool_indices_single,
            sampling_info=_sampling_info(top_ks=[_VOCAB], enabled_list=[False]),
        )
        r1_res = DFlashWorkerV2.forward_batch_generation(worker, r1_batch)
        self.assertEqual(runtime_rounds, [(False, [11], [2])])
        self.assertEqual(r1_res.next_draft_input.bonus_tokens.tolist(), [12])
        self.assertEqual(r1_res.next_draft_input.new_seq_lens.tolist(), [3])

        # Round 2 (on): watermarked slot 1 merges into r1_res.next_draft_input ->
        # bypasses bound runtime, commits watermark state only for slot 1, and
        # returns an updated next_draft_input for both slots.
        r2_draft = r1_res.next_draft_input
        r2_draft.merge_batch(
            make_draft_input_v2(
                bonus_tokens=torch.tensor([21], dtype=torch.int64),
                new_seq_lens=torch.tensor([2], dtype=torch.int64),
            )
        )
        r2_batch = _make_decode_batch(
            bonus_tokens=r2_draft.bonus_tokens,
            prefix_lens=r2_draft.new_seq_lens,
            req_pool_indices=req_pool_indices_mixed,
            sampling_info=_sampling_info(
                top_ks=[_VOCAB, _VOCAB], enabled_list=[False, True]
            ),
            spec_info=r2_draft,
        )
        with _cpu_dflash_verify_context():
            r2_res = DFlashWorkerV2.forward_batch_generation(worker, r2_batch)
        self.assertEqual(len(runtime_rounds), 1)
        self.assertEqual(state.num_watermarked_contexts[0].item(), 0)
        slot1_contexts = state.num_watermarked_contexts[1].item()
        self.assertGreaterEqual(slot1_contexts, 1)

        # Round 3 (off): filter watermarked slot 1 out of r2_res.next_draft_input
        # and carry that exact draft input (bonus_tokens + new_seq_lens) back
        # into the bound runtime.
        r3_draft = r2_res.next_draft_input
        r3_draft.filter_batch(torch.tensor([0], dtype=torch.int64))
        carried_bonus = int(r3_draft.bonus_tokens[0].item())
        carried_len = int(r3_draft.new_seq_lens[0].item())
        self.assertGreater(carried_len, 3)
        r3_batch = _make_decode_batch(
            bonus_tokens=r3_draft.bonus_tokens,
            prefix_lens=r3_draft.new_seq_lens,
            req_pool_indices=req_pool_indices_single,
            sampling_info=_sampling_info(top_ks=[_VOCAB], enabled_list=[False]),
            spec_info=r3_draft,
        )
        r3_res = DFlashWorkerV2.forward_batch_generation(worker, r3_batch)
        self.assertEqual(
            runtime_rounds,
            [(False, [11], [2]), (False, [carried_bonus], [carried_len])],
        )
        self.assertEqual(
            r3_res.next_draft_input.bonus_tokens.tolist(), [carried_bonus + 1]
        )
        self.assertEqual(
            r3_res.next_draft_input.new_seq_lens.tolist(), [carried_len + 1]
        )
        self.assertEqual(state.num_watermarked_contexts[1].item(), slot1_contexts)

    def test_strided_padded_logits_preserve_neighbors_and_padding(self):
        """Non-contiguous FP32 slices from padded vocabulary gathers force only
        the enabled rows without touching disabled neighbors or padding columns."""
        req_pool_indices = torch.tensor([0, 1], dtype=torch.int32)
        padded_vocab = _VOCAB + 16
        for return_logprob in (False, True):
            state = WatermarkState(
                max_num_reqs=2, context_window=2, max_contexts_per_req=8, device="cpu"
            )
            state.init_from_prompt(req_pool_indices, [[10, 11], [20, 21]])
            gen = torch.Generator().manual_seed(43)
            storage = torch.randn((2 * _BLOCK, padded_vocab), generator=gen)
            original_storage = storage.clone()
            strided_logits = storage[:, :_VOCAB]
            self.assertFalse(strided_logits.is_contiguous())

            info = _sampling_info(top_ks=[_VOCAB, _VOCAB], enabled_list=[True, False])
            worker, target_lp = _make_dflash_worker(
                state=state,
                draft_next=torch.zeros((2, _BLOCK - 1), dtype=torch.long),
                target_logits=strided_logits,
                deferred_shard=True,
            )
            batch = _make_decode_batch(
                bonus_tokens=torch.tensor([11, 21]),
                prefix_lens=torch.tensor([2, 2]),
                req_pool_indices=req_pool_indices,
                sampling_info=info,
                return_logprob=return_logprob,
            )
            with _cpu_dflash_verify_context():
                DFlashWorkerV2.forward_batch_generation(worker, batch)
            self.assertTrue(target_lp.gather_called)
            # Disabled neighbor rows and padded tail columns remain intact.
            self.assertTrue(
                torch.equal(
                    storage[_BLOCK:, :_VOCAB], original_storage[_BLOCK:, :_VOCAB]
                )
            )
            self.assertTrue(
                torch.equal(storage[:, _VOCAB:], original_storage[:, _VOCAB:])
            )
            if return_logprob:
                self.assertTrue(torch.equal(storage, original_storage))

    def test_block_context_budget_and_entropy_gate_enforce_limits(self):
        """Within a verify block, remaining context budget and max_probability
        skipping match step-by-step CPU reference forcing."""
        req_pool_indices = torch.tensor([0], dtype=torch.int32)
        rows = _gumbel_rows([True], context_window=1)
        info = _sampling_info(top_ks=[_VOCAB], enabled_list=[True], context_window=1)

        # 1) Remaining context budget = 1 across a 4-row chain.
        ref_budget = WatermarkState(
            max_num_reqs=1, context_window=1, max_contexts_per_req=2, device="cpu"
        )
        spec_budget = WatermarkState(
            max_num_reqs=1, context_window=1, max_contexts_per_req=2, device="cpu"
        )
        for st in (ref_budget, spec_budget):
            st.init_from_prompt(req_pool_indices, [[10]])
            st.watermarked_context_hashes[0, 0] = 999
            st.num_watermarked_contexts[0] = 1

        logits = torch.randn(
            (_BLOCK, _VOCAB), generator=torch.Generator().manual_seed(51)
        )
        draft_tokens = torch.tensor([[10, 11, 12, 13]], dtype=torch.int64)
        positions = torch.arange(_BLOCK, dtype=torch.int64).view(1, _BLOCK)

        ref_forced_counts = []
        for idx in range(_BLOCK):
            row_logits = logits[idx : idx + 1].clone()
            ref_budget.force(
                row_logits,
                req_pool_indices,
                info,
                rows.keys,
                rows.context_windows,
                rows.enabled,
            )
            ref_forced_counts.append(int(torch.isfinite(row_logits[0]).sum().item()))
            if idx + 1 < _BLOCK:
                ref_budget.append(
                    req_pool_indices,
                    torch.tensor([draft_tokens[0, idx + 1].item()], dtype=torch.int32),
                )

        spec_verify = GumbelEngine(spec_budget).bind_verify(rows)
        spec_logits = spec_verify.apply(
            logits.clone(),
            sampling_info=info,
            req_pool_indices=req_pool_indices,
            verify_rows=VerifyRows.block(draft_tokens, positions),
            keep_logits=False,
        )
        spec_forced_counts = [
            int(torch.isfinite(spec_logits[idx]).sum().item()) for idx in range(_BLOCK)
        ]
        self.assertEqual(ref_forced_counts, [1, _VOCAB, _VOCAB, _VOCAB])
        self.assertEqual(spec_forced_counts, ref_forced_counts)

        # 2) Entropy gate skips row 0; row 1 repeats context [10] and must be forced.
        ref_gate = WatermarkState(
            max_num_reqs=1,
            context_window=1,
            max_contexts_per_req=8,
            max_probability=0.8,
            device="cpu",
        )
        spec_gate = WatermarkState(
            max_num_reqs=1,
            context_window=1,
            max_contexts_per_req=8,
            max_probability=0.8,
            device="cpu",
        )
        for st in (ref_gate, spec_gate):
            st.init_from_prompt(req_pool_indices, [[10]])

        gate_logits = torch.zeros((_BLOCK, _VOCAB), dtype=torch.float32)
        gate_logits[0, 5] = 20.0  # concentrated (> 0.8) -> skipped
        gate_draft = torch.tensor([[10, 10, 12, 13]], dtype=torch.int64)

        ref_gate_counts = []
        for idx in range(2):
            row_logits = gate_logits[idx : idx + 1].clone()
            ref_gate.force(
                row_logits,
                req_pool_indices,
                info,
                rows.keys,
                rows.context_windows,
                rows.enabled,
            )
            ref_gate_counts.append(int(torch.isfinite(row_logits[0]).sum().item()))
            ref_gate.append(
                req_pool_indices,
                torch.tensor([gate_draft[0, idx + 1].item()], dtype=torch.int32),
            )

        spec_gate_logits = (
            GumbelEngine(spec_gate)
            .bind_verify(rows)
            .apply(
                gate_logits.clone(),
                sampling_info=info,
                req_pool_indices=req_pool_indices,
                verify_rows=VerifyRows.block(gate_draft, positions),
                keep_logits=False,
            )
        )
        spec_gate_counts = [
            int(torch.isfinite(spec_gate_logits[idx]).sum().item()) for idx in range(2)
        ]
        self.assertEqual(ref_gate_counts, [_VOCAB, 1])
        self.assertEqual(spec_gate_counts, ref_gate_counts)

    def test_empty_support_all_neginf_does_not_force_token_zero(self):
        """An all--inf row (empty grammar & penalty intersection) stays untouched."""
        req_pool_indices = torch.tensor([0], dtype=torch.int32)
        state = WatermarkState(
            max_num_reqs=1, context_window=2, max_contexts_per_req=8, device="cpu"
        )
        state.init_from_prompt(req_pool_indices, [[10, 11]])
        rows = _gumbel_rows([True], context_window=2)
        info = _sampling_info(top_ks=[_VOCAB], enabled_list=[True], context_window=2)
        logits = torch.full((_BLOCK, _VOCAB), -torch.inf, dtype=torch.float32)
        logits[1] = torch.linspace(-1.0, 1.0, _VOCAB)
        draft_tokens = torch.tensor([[11, 12, 13, 14]], dtype=torch.int64)
        positions = torch.arange(_BLOCK, dtype=torch.int64).view(1, _BLOCK)

        verify = GumbelEngine(state).bind_verify(rows)
        out = verify.apply(
            logits.clone(),
            sampling_info=info,
            req_pool_indices=req_pool_indices,
            verify_rows=VerifyRows.block(draft_tokens, positions),
            keep_logits=False,
        )
        self.assertFalse(torch.isfinite(out[0]).any())
        self.assertEqual(int(torch.isfinite(out[1]).sum().item()), 1)

    def test_tree_sibling_does_not_consume_another_branch_budget(self):
        """With 2 remaining slots on an EAGLE tree (root 0 -> child 1, child 2),
        distinct sibling children both stay within per-path budget, while
        identical sibling context hashes still deduplicate conservatively."""
        req_pool_indices = torch.tensor([0], dtype=torch.int32)
        rows = _gumbel_rows([True], context_window=1)
        info = _sampling_info(top_ks=[_VOCAB], enabled_list=[True], context_window=1)
        tree_mask = torch.tensor(
            [
                [True, False, False],
                [True, True, False],
                [True, False, True],
            ],
            dtype=torch.bool,
        ).flatten()
        positions = torch.tensor([1, 2, 2], dtype=torch.int64)
        logits = torch.randn((3, _VOCAB), generator=torch.Generator().manual_seed(73))

        # Distinct sibling contexts [11] and [12]: both paths use only 2 slots.
        state_distinct = WatermarkState(
            max_num_reqs=1, context_window=1, max_contexts_per_req=2, device="cpu"
        )
        state_distinct.init_from_prompt(req_pool_indices, [[10]])
        out_distinct = (
            GumbelEngine(state_distinct)
            .bind_verify(rows)
            .apply(
                logits.clone(),
                sampling_info=info,
                req_pool_indices=req_pool_indices,
                verify_rows=VerifyRows(
                    draft_tokens=torch.tensor([[10, 11, 12]], dtype=torch.int32),
                    positions=positions,
                    next_child=torch.tensor([[1, -1, -1]]),
                    next_sibling=torch.tensor([[-1, 2, -1]]),
                    custom_mask=tree_mask,
                    full_mask=False,
                ),
                keep_logits=False,
            )
        )
        self.assertEqual(
            [int(torch.isfinite(out_distinct[i]).sum().item()) for i in range(3)],
            [1, 1, 1],
        )

        # Identical sibling contexts [11] and [11]: sibling 2 stays suppressed.
        state_dup = WatermarkState(
            max_num_reqs=1, context_window=1, max_contexts_per_req=2, device="cpu"
        )
        state_dup.init_from_prompt(req_pool_indices, [[10]])
        out_dup = (
            GumbelEngine(state_dup)
            .bind_verify(rows)
            .apply(
                logits.clone(),
                sampling_info=info,
                req_pool_indices=req_pool_indices,
                verify_rows=VerifyRows(
                    draft_tokens=torch.tensor([[10, 11, 11]], dtype=torch.int32),
                    positions=positions,
                    next_child=torch.tensor([[1, -1, -1]]),
                    next_sibling=torch.tensor([[-1, 2, -1]]),
                    custom_mask=tree_mask,
                    full_mask=False,
                ),
                keep_logits=False,
            )
        )
        self.assertEqual(
            [int(torch.isfinite(out_dup[i]).sum().item()) for i in range(3)],
            [1, 1, _VOCAB],
        )

    def test_prewarm_and_kv_resize_reserve_unborrowed_watermark_headroom(self):
        """DFLASH prewarm rehearses the chunk-bounded watermark sort peak,
        reserves live_bs logits + clone headroom without quadratic scaling, and
        post-capture KV sizing keeps it even while graph-pool borrowing is on."""
        from sglang.kernels.ops.sampling.textseal_selector import (
            watermark_full_sort_chunk_rows,
        )

        self.assertEqual(watermark_full_sort_chunk_rows(None), 256)
        self.assertEqual(watermark_full_sort_chunk_rows(16), 256)
        self.assertEqual(watermark_full_sort_chunk_rows(12), 252)
        self.assertEqual(watermark_full_sort_chunk_rows(300), 300)

        # Rehearsal passes draft_token_num=block_size so block_size > 256 sorts
        # all 300 rows in one chunk, matching live speculative geometry.
        recorded_rehearsal = {}

        def _fake_force(*args, **kwargs):
            recorded_rehearsal["num_rows"] = args[0].shape[0]
            recorded_rehearsal["draft_token_num"] = kwargs["draft_token_num"]
            recorded_rehearsal["num_reqs"] = kwargs["req_pool_indices"].shape[0]

        from sglang.kernels.ops.sampling import textseal_selector

        with patch.object(
            textseal_selector, "force_watermark_tokens_triton", side_effect=_fake_force
        ):
            DFlashWorkerV2._rehearse_watermark_verify(
                SimpleNamespace(
                    block_size=300,
                    model_runner=SimpleNamespace(watermark=None),
                ),
                wm_logits=torch.zeros((300, 32), dtype=torch.float32),
            )
        self.assertEqual(
            recorded_rehearsal,
            {"num_rows": 300, "draft_token_num": 300, "num_reqs": 1},
        )

        # Chunked _new_context_mask matches single-chunk results past 256 rows.
        large_state = WatermarkState(
            max_num_reqs=4, context_window=2, max_contexts_per_req=8, device="cpu"
        )
        large_state.watermarked_context_hashes[1, 0] = 42
        large_state.num_watermarked_contexts[1] = 1
        req_idx_300 = torch.arange(300, dtype=torch.int32) % 4
        hashes_300 = torch.full((300,), 42, dtype=torch.int64)
        hashes_300[::2] = 99
        elig_300 = torch.ones(300, dtype=torch.bool)
        self.assertTrue(
            torch.equal(
                large_state._new_context_mask(req_idx_300, hashes_300, elig_300),
                large_state._new_context_mask_chunk(req_idx_300, hashes_300, elig_300),
            )
        )

        vocab = 1024
        block_size = 16
        # Captured bs=8 (128 rows) < live max_running_requests=48 (768 rows):
        # rehearsal caps at 1 chunk (256 rows), while live logits reserve 48.
        rehearsed_rows = []
        expected_input = 8 * block_size * vocab * 4
        expected_live_logits = 48 * block_size * vocab * 4
        for wm_peak, verify_peak in ((2 << 30, 1 << 30), (1 << 30, 3 << 30)):
            rehearsed_rows.clear()

            def _measure_wm(*, num_rows, vocab_size, device, _p=wm_peak):
                rehearsed_rows.append(num_rows)
                return _p

            worker = SimpleNamespace(
                _hosts_draft=True,
                block_size=block_size,
                device="cpu",
                model_config=SimpleNamespace(vocab_size=vocab),
                model_runner=SimpleNamespace(
                    watermark=object(),
                    max_running_requests=48,
                    sampling_prewarm_result=None,
                ),
                _sparse_verify=None,
                _prewarm_batch_size=lambda bs_arg: 8,
                _measure_watermark_peak=_measure_wm,
                _measure_sampling_peak=lambda _p=verify_peak, **kw: _p,
            )
            with (
                patch.object(worker_mod, "is_cuda", return_value=True),
                patch.object(
                    worker_mod,
                    "is_dflash_sampling_verify_available",
                    return_value=True,
                ),
                patch.object(worker_mod, "_get_or_create_chain_verify_buffers"),
                patch.object(
                    worker_mod, "graph_pool_borrow_enabled", return_value=True
                ),
            ):
                result = DFlashWorkerV2.prewarm_sampling(worker)

            expected_unborrowed = wm_peak + 2 * expected_live_logits
            expected_headroom = max(
                expected_unborrowed,
                verify_peak + expected_input + expected_live_logits,
            )
            self.assertEqual(rehearsed_rows, [256, 256])
            self.assertEqual(result.sampling_input_bytes, expected_input)
            self.assertEqual(
                result.unborrowed_sampling_headroom_bytes, expected_unborrowed
            )
            self.assertEqual(result.sampling_headroom_bytes, expected_headroom)

        # Post-capture KV resize reserves unborrowed_sampling_headroom_bytes
        # even when graph_pool_borrow_enabled() is True.
        budgets = []
        pool = SimpleNamespace(
            backing_owner=object(),
            post_capture_backed_bytes=0,
            post_capture_active=True,
            dtype=torch.bfloat16,
            finalize_backing=lambda cfg: None,
            mem_usage=0.0,
        )

        def _config_from_budget(budget_bytes, *, cap_tokens):
            budgets.append(budget_bytes)
            return SimpleNamespace(
                max_total_num_tokens=1024,
                full_max_total_num_tokens=None,
                swa_max_total_num_tokens=None,
                unified_memory_pool_bytes=None,
            )

        runner = SimpleNamespace(
            device="cuda",
            gpu_id=0,
            pre_model_load_memory=10.0,
            mem_fraction_static=0.9,  # 1 GB default headroom
            max_running_requests=None,
            max_total_num_tokens=1024,
            model_config=SimpleNamespace(is_multimodal=False),
            token_to_kv_pool=pool,
            token_to_kv_pool_allocator=SimpleNamespace(resize=lambda cfg: None),
            req_to_token_pool=SimpleNamespace(reset_aux_cache_allocator=lambda: None),
            kv_cache_configurator=SimpleNamespace(
                config_from_budget=_config_from_budget
            ),
            canary_manager=None,
            sampling_prewarm_result=SamplingPrewarmResult(
                sampling_input_bytes=0,
                sampling_headroom_bytes=4 << 30,
                unborrowed_sampling_headroom_bytes=3 << 30,
            ),
        )
        with (
            get_exec().graph.override(
                cuda_graph_config=SimpleNamespace(
                    decode=SimpleNamespace(backend=Backend.DISABLED, max_bs=0),
                    prefill=SimpleNamespace(
                        backend=Backend.DISABLED, full_prefill_max_req=None
                    ),
                )
            ),
            get_parallel().override(
                world_group=SimpleNamespace(cpu_group=None),
            ),
            patch("torch.cuda.synchronize"),
            patch.object(
                kv_pool_runtime, "get_available_gpu_memory", return_value=20.0
            ),
            patch.object(kv_pool_runtime, "mambaish_config", return_value=None),
            patch.object(
                kv_pool_runtime, "graph_pool_borrow_enabled", return_value=True
            ),
            patch.object(
                kv_pool_runtime, "mm_runtime_reservation_gb", return_value=0.0
            ),
        ):
            kv_pool_runtime.compute_post_capture_kv_resize(runner)
        # 20 GB free - 3 GB unborrowed watermark headroom = 17 GB budget
        # (NOT 20 - 1 = 19 GB).
        self.assertEqual(budgets, [17 << 30])


if __name__ == "__main__":
    unittest.main()
