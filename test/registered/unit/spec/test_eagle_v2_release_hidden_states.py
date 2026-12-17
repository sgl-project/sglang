"""EAGLE v2 must release the target's hidden states as soon as the draft has
consumed them.

The target prefill forward leaves a ``[num_tokens, H]`` hidden-state tensor on
``batch_output.logits_output``. With overlap scheduling that batch_output sits in
the result queue until the next iteration, so unless it is dropped it pins the
whole prefill's hidden states on the GPU. ``return_hidden_states=True`` must
still hand them to the caller untouched.

Also: ``MultiLayerEagleDraftWorker._draft_extend_for_prefill`` must not put
token-level target hidden states on the request-level ``next_draft_input``
(``[num_tokens, H]`` there pollutes ``spec_info`` for ``filter_batch``), while
preserving multi-step ``chain_mtp_hidden_states`` chaining, per-step
``capture_hidden_mode``, and PD+PP metadata/async-D2H paths when
``hidden_states`` is ``None``.
"""

import contextlib
import unittest
from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.utils import MetadataBuffers
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)
from sglang.srt.managers.utils import (
    GenerationBatchResult,
    PrefillDraftHostRows,
    copy_pp_prefill_result_to_host,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.eagle_info import EagleDraftInput
from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2
from sglang.srt.speculative.multi_layer_eagle_worker_v2 import (
    MultiLayerEagleDraftWorker,
    MultiLayerEagleWorkerV2,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.scheduler_test_utils import FakeReq
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODULE = "sglang.srt.speculative.eagle_worker_v2"
ML_MODULE = "sglang.srt.speculative.multi_layer_eagle_worker_v2"
NUM_TOKENS, HIDDEN = 64, 8


def _null_ctx(*args, **kwargs):
    return contextlib.nullcontext()


def _next_draft_input():
    return EagleDraftInput(
        topk_p=torch.zeros(1, 1, device=DEVICE),
        topk_index=torch.zeros(1, 1, dtype=torch.long, device=DEVICE),
        hidden_states=None,
        bonus_tokens=None,
        num_tokens_per_req=1,
        num_tokens_for_logprob_per_req=1,
    )


def _prefill_worker(return_hidden_states, has_draft=True):
    hidden = torch.zeros(NUM_TOKENS, HIDDEN, dtype=torch.float16, device=DEVICE)
    batch_output = SimpleNamespace(
        logits_output=SimpleNamespace(hidden_states=hidden, mm_input_embeds=None),
        next_token_ids=torch.zeros(4, dtype=torch.long, device=DEVICE),
        iteration_ids=None,
    )
    draft = SimpleNamespace(parallel_layout=SimpleNamespace(local_dp=False))
    draft._draft_extend_for_prefill = lambda *a, **k: _next_draft_input()
    target = SimpleNamespace(forward_batch_generation=lambda *a, **k: batch_output)
    worker = SimpleNamespace(
        _draft_worker=draft if has_draft else None,
        draft_worker=draft if has_draft else None,
        _target_worker=target,
        target_worker=target,
        speculative_algorithm=SimpleNamespace(is_standalone=lambda: False),
    )
    batch = SimpleNamespace(
        return_hidden_states=return_hidden_states,
        seq_lens=torch.arange(4),
        global_num_tokens=[NUM_TOKENS],
    )
    return worker, batch, batch_output, hidden


@dataclass
class _FakeForwardBatch:
    input_ids: torch.Tensor
    extend_start_loc: torch.Tensor
    extend_seq_lens: torch.Tensor
    extend_seq_lens_cpu: list[int]
    sampling_info: SimpleNamespace
    capture_hidden_mode: CaptureHiddenMode = CaptureHiddenMode.LAST
    spec_info: object = None
    req_to_token_pool: object = None
    token_to_kv_pool: object = None


class _StubMultiLayerDraftWorker(MultiLayerEagleDraftWorker):
    def __init__(self, runners, *, chain_mtp_hidden_states: bool):
        self.speculative_num_steps = len(runners)
        self.topk = 1
        self.draft_runner_list = runners
        self.use_rejection_sampling = False
        self.use_fused_draft_sample = False
        self.chain_mtp_hidden_states = chain_mtp_hidden_states
        self.model_config = SimpleNamespace(vocab_size=32)
        self.speculative_algorithm = SimpleNamespace(is_standalone=lambda: False)
        self.last_draft_extend_staged = False

    def _apply_deferred_mamba_init_to_draft_pools(self, forward_batch) -> None:
        pass

    def _seed_boundary_kv_stash(self, forward_batch, target_hidden_states) -> None:
        pass


class _StubPrefillScheduler(SchedulerDisaggregationPrefillMixin):
    def __init__(self, *, send_kv):
        self.batch_result_processor = SimpleNamespace(
            snapshot_auxiliary_output_starts=Mock(return_value=[]),
            move_logprobs_to_cpu=Mock(),
            consume_auxiliary_output=Mock(),
            _maybe_collect_customized_info=Mock(),
        )
        self.spec_algorithm = SimpleNamespace(is_eagle=lambda: True)
        self.disagg_prefill_early_send_on = False
        self.disagg_prefill_transfer_queue = IndexedReqList(ListKind.PD_SENDING)
        self.disagg_prefill_result_wait_event = None
        self.checkpoint_disagg_prefill = Mock()
        self.send_kv = send_kv
        self.metrics_reporter = SimpleNamespace(report_prefill_stats=Mock())
        self.maybe_send_health_check_signal = Mock()
        self.chunked_req = None


def _make_fake_forward_batch(
    batch, _runner, *, capture_hidden_mode, **kw
) -> _FakeForwardBatch:
    return _FakeForwardBatch(
        input_ids=torch.zeros(1, device=DEVICE),
        extend_start_loc=torch.zeros(1, dtype=torch.long),
        extend_seq_lens=torch.ones(1, dtype=torch.long),
        extend_seq_lens_cpu=[1],
        sampling_info=SimpleNamespace(temperatures=None, top_ks=None),
        capture_hidden_mode=capture_hidden_mode,
        spec_info=batch.spec_info,
    )


def _make_disagg_req(
    rid: str,
    slot: int,
    *,
    output_ids=None,
    topk_p=None,
    topk_idx=None,
    hidden_states=None,
    dsa_idx=None,
) -> FakeReq:
    return FakeReq(
        rid=rid,
        customized_info=None,
        metadata_buffer_index=slot,
        output_ids=[] if output_ids is None else list(output_ids),
        cached_tokens=0,
        cached_tokens_device=0,
        cached_tokens_host=0,
        cached_tokens_storage=0,
        get_mm_token_counts=lambda: (0, 0, 0),
        return_logprob=False,
        return_sampling_mask=False,
        grammar=None,
        discard_output_reason=None,
        to_finish=None,
        finished_reason=None,
        finished=lambda: False,
        pending_bootstrap=False,
        output_topk_p=topk_p,
        output_topk_index=topk_idx,
        hidden_states_tensor=hidden_states,
        output_dsa_topk_indices=dsa_idx,
        bootstrap_room=123 + slot,
        disagg_kv_sender=SimpleNamespace(_next_send_wait_event=None),
        time_stats=SimpleNamespace(
            set_prefill_finished_time=Mock(),
            set_prefill_transfer_queue_entry_time=Mock(),
        ),
    )


class TestReleaseTargetHiddenStates(CustomTestCase):
    def _run_prefill(self, **kwargs):
        worker, batch, batch_output, hidden = _prefill_worker(**kwargs)
        with (
            patch(f"{MODULE}.draft_tp_context", _null_ctx),
            patch(f"{MODULE}.draft_model_scope", _null_ctx),
            patch(f"{MODULE}.spec_stage_span", _null_ctx),
        ):
            out = EAGLEWorkerV2._forward_prefill_batch(worker, batch)
        return out, batch_output, hidden

    def test_prefill_releases_hidden_states_after_draft(self):
        out, batch_output, hidden = self._run_prefill(return_hidden_states=False)
        self.assertIs(out, batch_output)
        self.assertIsNone(batch_output.logits_output.hidden_states)

    def test_prefill_keeps_hidden_states_when_requested(self):
        out, batch_output, hidden = self._run_prefill(return_hidden_states=True)
        self.assertIs(batch_output.logits_output.hidden_states, hidden)

    def test_rank_without_draft_keeps_the_proxy_hidden_states(self):
        # PP prefill stages without the draft forward the target's tensors on.
        out, batch_output, hidden = self._run_prefill(
            return_hidden_states=False, has_draft=False
        )
        self.assertIs(batch_output.logits_output.hidden_states, hidden)

    def test_multi_layer_prefill_next_draft_input_has_no_hidden_states(self):
        # The request-level next_draft_input must never carry token-level
        # hidden states; decode already sets None and prefill must match.
        target_hidden = torch.zeros(16, HIDDEN, dtype=torch.float16, device=DEVICE)
        seen_modes = []

        def _forward(fb):
            seen_modes.append(fb.capture_hidden_mode)
            return SimpleNamespace(
                logits_output=SimpleNamespace(
                    next_token_logits=torch.zeros(1, 32, device=DEVICE),
                    hidden_states=None,
                )
            )

        runner = SimpleNamespace(
            req_to_token_pool=object(),
            token_to_kv_pool=object(),
            forward=_forward,
        )
        worker = _StubMultiLayerDraftWorker([runner], chain_mtp_hidden_states=False)
        batch = SimpleNamespace(forward_mode=SimpleNamespace(is_idle=lambda: False))
        with (
            patch(f"{ML_MODULE}.ForwardBatch") as forward_batch_cls,
            patch(f"{ML_MODULE}.rotate_input_ids"),
            patch(f"{ML_MODULE}.maybe_detect_oob"),
        ):
            forward_batch_cls.init_new.side_effect = _make_fake_forward_batch
            next_draft_input = worker._draft_extend_for_prefill(
                batch,
                target_hidden,
                torch.ones(1, dtype=torch.long, device=DEVICE),
            )
        self.assertEqual(seen_modes, [CaptureHiddenMode.LAST])
        self.assertIsNone(next_draft_input.hidden_states)
        self.assertEqual(next_draft_input.num_tokens_per_req, 1)

    def test_multi_layer_prefill_chain_mtp_capture_mode_and_release(self):
        # Multi-step chain MTP must chain per-step hidden states, drop capture
        # mode to NULL on the last step (#56992), return hidden_states=None on
        # next_draft_input, and let MultiLayerEagleWorkerV2 release consumed
        # target hidden states only when return_hidden_states is False.
        for return_hidden_states in (False, True):
            with self.subTest(return_hidden_states=return_hidden_states):
                target_hidden = torch.full(
                    (16, HIDDEN), 1.0, dtype=torch.float16, device=DEVICE
                )
                chained_outputs = [
                    torch.full((16, HIDDEN), 2.0, dtype=torch.float16, device=DEVICE),
                    torch.full((16, HIDDEN), 3.0, dtype=torch.float16, device=DEVICE),
                    None,
                ]
                seen_modes = []
                seen_inputs = []

                def _make_runner(step_idx):
                    def _forward(fb):
                        seen_modes.append(fb.capture_hidden_mode)
                        seen_inputs.append(fb.spec_info.hidden_states)
                        logits = torch.zeros(1, 32, device=DEVICE)
                        logits[0, step_idx + 1] = 10.0
                        return SimpleNamespace(
                            logits_output=SimpleNamespace(
                                next_token_logits=logits,
                                hidden_states=chained_outputs[step_idx],
                            )
                        )

                    return SimpleNamespace(
                        req_to_token_pool=object(),
                        token_to_kv_pool=object(),
                        forward=_forward,
                    )

                draft_worker = _StubMultiLayerDraftWorker(
                    [_make_runner(0), _make_runner(1), _make_runner(2)],
                    chain_mtp_hidden_states=True,
                )
                batch_output = SimpleNamespace(
                    logits_output=SimpleNamespace(hidden_states=target_hidden),
                    next_token_ids=torch.ones(1, dtype=torch.long, device=DEVICE),
                    iteration_ids=None,
                )
                worker = SimpleNamespace(
                    draft_worker=draft_worker,
                    target_worker=SimpleNamespace(
                        forward_batch_generation=lambda *a, **k: batch_output
                    ),
                    speculative_algorithm=SimpleNamespace(is_standalone=lambda: False),
                )
                batch = SimpleNamespace(
                    forward_mode=SimpleNamespace(
                        is_extend=lambda: True, is_idle=lambda: False
                    ),
                    is_extend_in_batch=True,
                    return_hidden_states=return_hidden_states,
                    seq_lens=torch.ones(1, dtype=torch.long, device=DEVICE),
                )
                with (
                    patch(f"{ML_MODULE}.draft_model_scope", _null_ctx),
                    patch(f"{ML_MODULE}.ForwardBatch") as forward_batch_cls,
                    patch(f"{ML_MODULE}.rotate_input_ids"),
                    patch(f"{ML_MODULE}.maybe_detect_oob"),
                ):
                    forward_batch_cls.init_new.side_effect = _make_fake_forward_batch
                    out = MultiLayerEagleWorkerV2.forward_batch_generation(
                        worker, batch
                    )

                self.assertIs(out, batch_output)
                self.assertEqual(
                    seen_modes,
                    [
                        CaptureHiddenMode.FULL,
                        CaptureHiddenMode.FULL,
                        CaptureHiddenMode.NULL,
                    ],
                )
                self.assertIs(seen_inputs[0], target_hidden)
                self.assertIs(seen_inputs[1], chained_outputs[0])
                self.assertIs(seen_inputs[2], chained_outputs[1])
                self.assertIsNone(out.next_draft_input.hidden_states)
                self.assertEqual(out.next_draft_input.topk_index.tolist(), [[1, 2, 3]])
                if return_hidden_states:
                    self.assertIs(out.logits_output.hidden_states, target_hidden)
                else:
                    self.assertIsNone(out.logits_output.hidden_states)

    def test_copy_pp_prefill_result_to_host_allows_none_hidden_states(self):
        # Under PP async D2H (#56624), MultiLayerEagle / STANDALONE prefill
        # results carry hidden_states=None; copy_pp_prefill_result_to_host must
        # copy topk_p / topk_index / optional dsa_topk_indices without failing.
        topk_p = torch.tensor([[0.6, 0.4], [0.7, 0.3]], device=DEVICE)
        topk_index = torch.tensor([[3, 4], [5, 6]], dtype=torch.int64, device=DEVICE)
        dsa_idx = torch.tensor(
            [[1, 2, -1, -1], [3, 4, 5, -1]], dtype=torch.int32, device=DEVICE
        )
        for hidden_states, dsa in (
            (None, dsa_idx),
            (None, None),
            (torch.ones((2, HIDDEN), dtype=torch.float16, device=DEVICE), None),
        ):
            with self.subTest(
                has_hidden=hidden_states is not None, has_dsa=dsa is not None
            ):
                draft_input = EagleDraftInput(
                    topk_p=topk_p,
                    topk_index=topk_index,
                    hidden_states=hidden_states,
                    dsa_topk_indices=dsa,
                )
                result = GenerationBatchResult(
                    next_token_ids=torch.tensor([11, 12], device=DEVICE),
                    next_draft_input=draft_input,
                )
                copy_pp_prefill_result_to_host(result)
                if torch.cuda.is_available():
                    torch.cuda.synchronize()
                host = result.prefill_draft_host
                self.assertIsInstance(host, PrefillDraftHostRows)
                self.assertEqual(result.next_token_ids.device.type, "cpu")
                self.assertEqual(host.topk_p.device.type, "cpu")
                self.assertEqual(host.topk_index.device.type, "cpu")
                self.assertTrue(torch.allclose(host.topk_p, topk_p.cpu()))
                self.assertTrue(torch.equal(host.topk_index, topk_index.cpu()))
                if hidden_states is None:
                    self.assertIsNone(host.hidden_states)
                else:
                    self.assertEqual(host.hidden_states.device.type, "cpu")
                    self.assertTrue(
                        torch.equal(host.hidden_states, hidden_states.cpu())
                    )
                if dsa is None:
                    self.assertIsNone(host.dsa_topk_indices)
                else:
                    self.assertEqual(host.dsa_topk_indices.device.type, "cpu")
                    self.assertTrue(torch.equal(host.dsa_topk_indices, dsa.cpu()))

    def test_disagg_prefill_process_result_handles_none_hidden_states(self):
        # Both PP async-D2H (prefill_draft_host populated) and sync fallback
        # paths in process_batch_result_disagg_prefill must propagate topk /
        # DSA metadata and clear stale output_hidden_states when hidden_states
        # is None.
        for use_pp_async_host in (True, False):
            with self.subTest(use_pp_async_host=use_pp_async_host):
                bufs = MetadataBuffers(
                    size=2,
                    hidden_size=HIDDEN,
                    hidden_states_dtype=torch.float16,
                    max_sampling_mask_tokens=16,
                    output_dsa_topk_indices_dim=4,
                )
                bufs.output_hidden_states.fill_(7.0)

                topk_p = torch.tensor([[0.4, 0.3, 0.2]], device=DEVICE)
                topk_index = torch.tensor(
                    [[10, 20, 30]], dtype=torch.int64, device=DEVICE
                )
                dsa = torch.tensor([[5, 6, -1, -1]], dtype=torch.int32, device=DEVICE)
                draft_input = EagleDraftInput(
                    topk_p=topk_p,
                    topk_index=topk_index,
                    hidden_states=None,
                    dsa_topk_indices=dsa,
                )
                result = GenerationBatchResult(
                    next_token_ids=torch.tensor([42], device=DEVICE),
                    next_draft_input=draft_input,
                )
                if use_pp_async_host:
                    copy_pp_prefill_result_to_host(result)
                    if torch.cuda.is_available():
                        torch.cuda.synchronize()

                req = _make_disagg_req("req-0", slot=0)
                batch = SimpleNamespace(
                    reqs=[req],
                    chunked_req=None,
                    spec_info=draft_input,
                    is_prefill_only=False,
                    prefill_stats=None,
                    dp_cooperation_info=None,
                )
                scheduler = _StubPrefillScheduler(send_kv=bufs.set_buf)
                with get_context().override_server_args(
                    pp_size=2 if use_pp_async_host else 1
                ):
                    scheduler.process_batch_result_disagg_prefill(batch, result)

                self.assertIsNone(req.hidden_states_tensor)
                self.assertTrue(
                    torch.allclose(req.output_topk_p.cpu(), topk_p[0].cpu())
                )
                self.assertTrue(
                    torch.equal(req.output_topk_index.cpu(), topk_index[0].cpu())
                )
                self.assertTrue(torch.equal(req.output_dsa_topk_indices, dsa[0].cpu()))
                self.assertTrue(
                    torch.allclose(bufs.output_topk_p[0, :3], topk_p[0].cpu())
                )
                self.assertTrue(
                    torch.equal(bufs.output_topk_index[0, :3], topk_index[0].cpu())
                )
                self.assertTrue(torch.all(bufs.output_hidden_states[0] == 0))
                self.assertTrue(
                    torch.equal(bufs.output_dsa_topk_indices[0], dsa[0].cpu())
                )

    def test_metadata_buffers_set_buf_writes_topk_without_hidden_states(self):
        # MultiLayerEagleDraftWorker._draft_extend_for_prefill clears
        # hidden_states; MetadataBuffers.set_buf must still publish topk / DSA
        # metadata and zero out any stale hidden_states from prior slot use.
        bufs = MetadataBuffers(
            size=2,
            hidden_size=HIDDEN,
            hidden_states_dtype=torch.float16,
            max_sampling_mask_tokens=16,
            output_dsa_topk_indices_dim=4,
        )

        req_a = _make_disagg_req(
            "req-a",
            0,
            output_ids=[11],
            topk_p=torch.tensor([0.9], device=DEVICE),
            topk_idx=torch.tensor([7], dtype=torch.int64, device=DEVICE),
            hidden_states=torch.ones((HIDDEN,), dtype=torch.float16),
            dsa_idx=torch.tensor([1, 2, 3, 4], dtype=torch.int32),
        )
        bufs.set_buf(req_a)

        topk_p_b = torch.tensor([0.4, 0.3, 0.2], device=DEVICE)
        topk_idx_b = torch.tensor([10, 20, 30], dtype=torch.int64, device=DEVICE)
        dsa_b = torch.tensor([5, 6, -1, -1], dtype=torch.int32)
        req_b = _make_disagg_req(
            "req-b",
            0,
            output_ids=[11],
            topk_p=topk_p_b,
            topk_idx=topk_idx_b,
            hidden_states=None,
            dsa_idx=dsa_b,
        )
        bufs.set_buf(req_b)

        self.assertTrue(torch.allclose(bufs.output_topk_p[0, :3], topk_p_b.cpu()))
        self.assertTrue(torch.equal(bufs.output_topk_index[0, :3], topk_idx_b.cpu()))
        self.assertTrue(torch.all(bufs.output_hidden_states[0] == 0))
        self.assertTrue(torch.equal(bufs.output_dsa_topk_indices[0], dsa_b))

        req_c = _make_disagg_req(
            "req-c",
            0,
            output_ids=[11],
            topk_p=torch.tensor([0.5], device=DEVICE),
            topk_idx=torch.tensor([9], dtype=torch.int64, device=DEVICE),
            hidden_states=None,
            dsa_idx=None,
        )
        bufs.set_buf(req_c)
        self.assertTrue(torch.all(bufs.output_dsa_topk_indices[0] == -1))


if __name__ == "__main__":
    unittest.main()
