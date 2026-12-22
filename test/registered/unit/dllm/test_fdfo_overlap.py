"""Exercise device steps one launch ahead of host result consumption."""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.arg_groups.dllm_hook import handle_dllm_inference
from sglang.srt.arg_groups.model_override_base import resolved_view
from sglang.srt.arg_groups.overrides import _dllm_overlap_disable
from sglang.srt.dllm.admission import DllmAdmission, block_quota
from sglang.srt.dllm.algorithm.base import DeviceStepAlgorithm
from sglang.srt.dllm.algorithm.gemma4_renoise import Gemma4Renoise
from sglang.srt.dllm.algorithm.joint_threshold import JointThreshold
from sglang.srt.dllm.algorithm.low_confidence import LowConfidence
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.dllm.mixin.req import DllmReqPhase
from sglang.srt.dllm.mixin.scheduler import DllmManager, SchedulerDllmMixin
from sglang.srt.dllm.overlap import (
    DllmBlock,
    admit_continuing_batch,
    needs_batch_result,
    resolve_dllm_inputs,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.scheduler_components.metrics_reporter import (
    SchedulerMetricsReporter,
)
from sglang.srt.managers.scheduler_components.prefill_admission import (
    AddReqResult,
    PrefillAdder,
)
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.mem_cache.base_prefix_cache import EvictParams, InsertParams
from sglang.srt.mem_cache.prefill_budget import PrefillBudget
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.multimodal.modality import Modality, MultimodalInputFormat
from sglang.srt.observability.metrics_collector import SchedulerMetricsCollectorContext
from sglang.srt.runtime_context import get_context, get_parallel, override_platform
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


class TestFdfoOverlap(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(
            get_context().override_server_args(
                disable_overlap_schedule=False, pp_size=1
            )
        )
        self.config = DllmConfig(
            algorithm="LowConfidence",
            algorithm_config={},
            block_size=4,
            mask_id=15,
            max_running_requests=8,
            first_done_first_out_mode=True,
        )
        self.scheduler = SchedulerDllmMixin()
        self.scheduler.dllm_config = self.config
        self.scheduler.model_config = SimpleNamespace(context_len=64)
        self.scheduler.metrics_reporter = Mock(num_generated_tokens=0)
        self.scheduler.batch_result_processor = Mock()
        self.scheduler.token_to_kv_pool_allocator = Mock()
        self.scheduler.output_streamer = Mock()
        self.scheduler.request_retirer = Mock()
        self.scheduler.stash_chunked_request = Mock()
        self.manager = DllmManager(self.config, self.scheduler._abort_dllm_req)
        self.scheduler.dllm_manager = self.manager
        self.worker = SimpleNamespace(
            dllm_algorithm=LowConfidence(self.config), model_runner=Mock()
        )

    def req(self, prompt, *, output=(), limit=32, incoming=False):
        req = Req(
            rid=str(len(self.manager.waiting_queue)),
            origin_input_text="",
            origin_input_ids=array("q", prompt),
            sampling_params=SamplingParams(max_new_tokens=limit, temperature=0),
            vocab_size=16,
            dllm_config=self.config,
        )
        req.sampling_params.normalize(None)
        req.output_ids.extend(output)
        if not incoming:
            req.init_next_round_input()
        self.manager.add_waiting_reqs([req])
        return req

    def launch(self, reqs, prediction=7, *, one_token=False):
        for req in reqs:
            req.extend_end = req.prefix_len + 4
        batch = ScheduleBatch(
            reqs=reqs,
            device="cpu",
            dllm_config=self.config,
            model_config=SimpleNamespace(is_encoder_decoder=False, vocab_size=16),
        )
        indices = torch.arange(len(reqs))
        with patch(
            "sglang.srt.managers.schedule_batch.alloc_for_extend",
            return_value=(torch.arange(len(reqs) * 4), indices, indices),
        ):
            batch.prepare_for_extend()
        self.assertEqual(batch.forward_mode, ForwardMode.DLLM_EXTEND)
        self.assertEqual(
            batch.prefill_input_ids_cpu is None,
            all(r.dllm_block is not None for r in reqs),
        )
        batch.add_inflight_step()
        resolve_dllm_inputs(batch)
        mask = None
        if any(r.dllm_has_literal_mask for r in reqs):
            mask = torch.tensor(
                [[i + r.prefix_len < r.seqlen for i in range(4)] for r in reqs]
            )
        forward = SimpleNamespace(
            batch_size=len(reqs),
            input_ids=batch.input_ids,
            dllm_prompt_mask=mask,
            forward_mode=batch.forward_mode,
            dllm_input_preparation_state=None,
            rids=[req.rid for req in reqs],
        )
        logits = torch.zeros(len(reqs) * 4, 16)
        logits[:, prediction] = 1 if one_token else 20
        self.worker.model_runner.forward.return_value = SimpleNamespace(
            logits_output=LogitsProcessorOutput(
                next_token_logits=None, full_logits=logits
            ),
            can_run_graph=True,
        )
        with patch.object(
            torch.Tensor, "tolist", side_effect=AssertionError("early D2H")
        ):
            result = TpModelWorker._forward_batch_generation_dllm(
                self.worker, forward, batch
            )
        self.assertFalse(result.has_sampled_token_ids)
        result.copy_done = Mock()
        result.copy_to_cpu(return_logprob=False, return_hidden_states=False)
        result.copy_done.record.assert_called_once()
        snapshot = batch.copy()
        self.assertTrue(snapshot.is_dllm())
        return snapshot, result

    def consume(self, step):
        batch, result = step
        self.scheduler.process_batch_result_dllm(batch, result)
        result.copy_done.synchronize.assert_called_once()
        batch.drop_inflight_step()

    def handoff(self, req):
        self.scheduler.finish_dllm_forward(req)
        req.prefix_len = req.extend_end
        req.init_next_round_input()

    def test_stop_event_precedes_id_copy_only_for_early_readback(self):
        for early in (False, True):
            with self.subTest(early=early):
                order = []
                done = torch.tensor([False])
                ids = torch.tensor([[2, 5]])
                result = GenerationBatchResult(
                    next_token_ids=ids,
                    dllm_block_done=done,
                    dllm_output_ready=Mock() if early else None,
                    copy_done=Mock(),
                )
                result.copy_done.record.side_effect = lambda: order.append("complete")

                def copy(tensor):
                    order.append("stop" if tensor is done else "ids")
                    return tensor

                with (
                    patch("sglang.srt.managers.utils._async_d2h", side_effect=copy),
                    patch("torch.cuda.Event") as event,
                ):
                    event.return_value.record.side_effect = lambda: order.append(
                        "ready"
                    )
                    result.copy_to_cpu(False, False)
                self.assertIs(
                    result.dllm_decision_ready, event.return_value if early else None
                )
                self.assertEqual(
                    order,
                    ["stop", "ready", "ids", "complete"]
                    if early
                    else ["stop", "ids", "complete"],
                )

    def test_canvas_admission_reads_only_stop_bits(self):
        blocks = (DllmBlock(), DllmBlock())
        status = torch.tensor([False, True])
        result = SimpleNamespace(
            dllm_blocks=blocks, dllm_decision_ready=None, dllm_block_done=status
        )
        self.assertFalse(admit_continuing_batch(result))
        result.dllm_decision_ready = Mock()
        self.assertFalse(admit_continuing_batch(result))
        self.assertTrue(all(b.may_finish for b in blocks))
        # The copy becomes visible only at the stop event. No token IDs
        # or final copy event should be needed in this path.
        result.dllm_decision_ready.synchronize.side_effect = status.zero_
        self.assertTrue(admit_continuing_batch(result))
        self.assertTrue(all(not b.may_finish for b in blocks))
        self.assertEqual(result.dllm_decision_ready.synchronize.call_count, 2)

    def test_canvas_handoff_and_late_stop_copy(self):
        self.config.algorithm = "Gemma4Renoise"
        self.config.requires_separate_context_encoding = True
        self.config.algorithm_config = {"max_denoising_steps": 2}
        self.worker.dllm_algorithm = Gemma4Renoise(self.config)
        runner = self.worker.model_runner
        runner.model_config.hf_config.text_config.vocab_size = 16
        runner.model.get_input_embeddings.return_value = SimpleNamespace(
            weight=torch.ones(16, 3), embed_scale=1.0
        )
        req = self.req([3, 5], limit=4)
        req.extend_end = 2
        batch = ScheduleBatch(reqs=[req], device="cpu", dllm_config=self.config)
        batch.forward_mode = ForwardMode.EXTEND
        batch.prefill_input_ids_cpu = torch.tensor([3, 5])
        resolve_dllm_inputs(batch)
        forward = SimpleNamespace(
            input_ids=batch.input_ids, forward_mode=batch.forward_mode
        )
        context = TpModelWorker._forward_batch_generation_dllm(
            self.worker, forward, batch
        )
        self.assertEqual(context.next_token_ids.numel(), 0)
        self.assertEqual(self.manager.staged_reqs(batch), [req])
        self.assertFalse(needs_batch_result(batch))
        self.handoff(req)

        first = self.launch([req], 6)
        self.assertFalse(needs_batch_result(first[0]))
        self.assertEqual(self.manager.get_decode_requests(), [req])
        second = self.launch([req], 7)
        self.assertTrue(needs_batch_result(second[0]))
        self.assertFalse(self.manager.get_decode_requests())
        self.consume(first)
        self.assertFalse(req.output_ids)
        self.assertTrue(needs_batch_result(second[0]))
        self.consume(second)
        self.assertEqual(list(req.output_ids), [7] * 4)
        self.assertIsNone(req.dllm_block.canvas)
        self.scheduler.request_retirer.release.assert_called_once_with(
            req, checkpoint=False
        )

    def test_resolution_keeps_dllm_on_the_block_scheduler(self):
        args = ServerArgs(
            model_path="dummy",
            device="cuda",
            dllm_algorithm="LowConfidence",
            page_size=4,
            pp_size=2,
            cuda_graph_config=CudaGraphConfig(),
            disaggregation_mode="prefill",
            enable_mixed_chunk=True,
        )
        with (
            override_platform(is_cuda=True),
            patch.object(DllmConfig, "from_server_args", return_value=self.config),
        ):
            handle_dllm_inference(args)
        config = resolved_view(args)
        self.assertEqual(config.pp_size, 1)
        self.assertEqual(config.disaggregation_mode, "null")
        self.assertFalse(config.enable_mixed_chunk)

    def test_overlap_gate(self):
        args = dict(
            dllm_algorithm="LowConfidence",
            dllm_fdfo=True,
            disable_overlap_schedule=False,
            attn_dp_size=1,
            speculative_algorithm=None,
            device="cuda",
        )

        def resolve(**changes):
            view = resolved_view(ServerArgs(model_path="dummy", **(args | changes)))
            return _dllm_overlap_disable(view)

        with override_platform(is_cuda=True):
            self.assertEqual(resolve(), {})
            self.assertEqual(resolve(dllm_algorithm="JointThreshold"), {})
            for tp in (1, 4, 8):
                self.assertEqual(
                    resolve(dllm_algorithm="Gemma4Renoise", tp_size=tp), {}
                )
            self.assertEqual(resolve(disable_overlap_schedule=True), {})
            for changed in (
                dict(dllm_algorithm="JointThresholdInDel"),
                dict(dllm_algorithm="NemotronFastDiffuser"),
                dict(dllm_fdfo=False),
                dict(device="cpu"),
                dict(attn_dp_size=2, tp_size=2),
                dict(speculative_algorithm="EAGLE"),
            ):
                with self.subTest(changed=changed):
                    self.assertEqual(
                        resolve(**changed), {"disable_overlap_schedule": True}
                    )
        with override_platform(is_cuda=False):
            self.assertTrue(resolve()["disable_overlap_schedule"])

    def use_joint(self, **options):
        self.config.algorithm = "JointThreshold"
        self.config.algorithm_config = options
        self.worker.dllm_algorithm = JointThreshold(self.config)

    def test_device_step_without_lookahead_proof(self):
        class TwoSteps(DeviceStepAlgorithm):
            def init_device_state(self, forward_batch):
                return {
                    "steps": forward_batch.input_ids.new_zeros(forward_batch.batch_size)
                }

            def step_device(self, forward_batch, full_logits, state):
                ids = forward_batch.input_ids
                ids.masked_fill_(ids == self.mask_id, 7)
                state["steps"].add_(1)
                return state["steps"] == 2

        # A new algorithm can omit can_lookahead. The default must still let
        # unrelated requests run while waiting for this row's result.
        self.worker.dllm_algorithm = TwoSteps(self.config)
        req = self.req([1])
        first = self.launch([req])
        other = self.req([2])
        self.assertEqual(self.manager.get_decode_requests(), [other])
        self.consume(first)
        mixed = self.launch([other, req])
        self.assertFalse(self.manager.get_decode_requests())
        self.consume(mixed)
        self.assertEqual(list(req.output_ids), [7, 7, 7])
        self.assertFalse(other.output_ids)
        self.consume(self.launch([other]))
        self.assertEqual(list(other.output_ids), [7, 7, 7])

    def test_fdfo_commits_only_after_forward_on_final_tokens(self):
        algo = self.worker.dllm_algorithm
        batch = SimpleNamespace(
            batch_size=1, input_ids=torch.tensor([2, 15, 15, 15]), dllm_prompt_mask=None
        )
        runner = self.worker.model_runner
        logits = torch.zeros(4, 16)
        logits[:, 1] = 20
        runner.forward.return_value = SimpleNamespace(
            logits_output=SimpleNamespace(full_logits=logits),
            can_run_graph=False,
        )

        _, rows, accepted, states, _ = algo.run(runner, batch)
        self.assertEqual(rows, [[2, 1, 1, 1]])
        self.assertEqual(accepted, [0])
        _, rows, accepted, _, _ = algo.run(runner, batch, states)
        self.assertEqual(rows, [[2, 1, 1, 1]])
        self.assertEqual(accepted, [4])
        self.assertEqual(runner.forward.call_count, 2)

    def test_step_falls_back_to_highest_confidence_position(self):
        algo = LowConfidence(
            DllmConfig(
                algorithm="LowConfidence",
                algorithm_config={"threshold": 0.5},
                block_size=4,
                mask_id=0,
                max_running_requests=2,
                first_done_first_out_mode=True,
            )
        )
        input_ids = torch.tensor([[0, 0, 3, 4], [1, 2, 3, 4]], dtype=torch.int64)
        logits = torch.zeros((2, 4, 6))
        # Both masked positions stay under the 0.5 threshold. Position 1 is higher.
        logits[0, 0, 1] = 0.2
        logits[0, 1, 2] = 0.4
        batch = SimpleNamespace(
            batch_size=2, input_ids=input_ids.clone().reshape(-1), dllm_prompt_mask=None
        )

        done = algo.step_device(batch, logits.reshape(-1, 6), {})

        self.assertEqual(done.dtype, torch.bool)
        self.assertEqual(done.tolist(), [False, True])
        self.assertEqual(
            batch.input_ids.view(2, 4).tolist(), [[0, 2, 3, 4], [1, 2, 3, 4]]
        )

    def test_joint_device_step_also_runs_without_overlap(self):
        # With an edit budget of one, changing logits on the third forward
        # must leave the second forward's tokens intact in both host loops.
        for fdfo in (True, False):
            with self.subTest(fdfo=fdfo):
                self.config.first_done_first_out_mode = fdfo
                self.use_joint(vectorized_decoding=True, max_post_edit_steps=1)
                algorithm = self.worker.dllm_algorithm
                forward = SimpleNamespace(
                    batch_size=1,
                    input_ids=torch.tensor([1, 15, 15, 15]),
                    dllm_prompt_mask=None,
                )
                outputs = []
                for prediction in (7, 8, 9):
                    logits = torch.zeros(4, 16)
                    logits[:, prediction] = 20
                    outputs.append(
                        SimpleNamespace(
                            logits_output=LogitsProcessorOutput(
                                next_token_logits=None, full_logits=logits
                            ),
                            can_run_graph=False,
                        )
                    )
                runner = Mock()
                runner.forward.side_effect = outputs
                if fdfo:
                    states = None
                    for expected in (0, 0, 4):
                        _, rows, accepted, states, _ = algorithm.run(
                            runner, forward, states
                        )
                        self.assertEqual(accepted, [expected])
                    self.assertEqual(rows, [[1, 8, 8, 8]])
                    self.assertEqual(states, [None])
                else:
                    _, rows, _, _, _ = algorithm.run(runner, forward)
                    self.assertEqual(rows[0].tolist(), [8, 8, 8])
                self.assertEqual(runner.forward.call_count, 3)

    def test_joint_waits_for_post_edit_convergence(self):
        self.use_joint()
        req = self.req([1])
        first = self.launch([req])
        self.assertEqual(self.manager.get_decode_requests(), [req])
        edit = self.launch([req], 8)
        self.assertEqual(first[1].next_token_ids.tolist(), [[1, 7, 7, 7]])
        self.assertEqual(first[1].dllm_block_done.tolist(), [False])
        self.consume(first)
        # No masks remain, but the second forward can still edit tokens.
        self.assertFalse(self.manager.get_decode_requests())
        self.assertEqual(edit[1].next_token_ids.tolist(), [[1, 8, 8, 8]])
        self.consume(edit)
        self.assertFalse(req.output_ids)
        self.assertEqual(self.manager.get_decode_requests(), [req])
        final = self.launch([req], 8)
        self.assertFalse(self.manager.get_decode_requests())
        self.consume(final)
        self.assertEqual(list(req.output_ids), [8, 8, 8])
        self.assertFalse(self.manager.get_decode_requests())
        self.assertEqual(self.manager.staged_reqs(None), [req])
        self.scheduler.output_streamer.stream_output.assert_called_once()

    def test_joint_budget_and_prompt_mask_follow_reordered_rows(self):
        self.use_joint(max_post_edit_steps=1)
        old = self.req([1])
        first = self.launch([old])
        edit = self.launch([old], 8)
        self.consume(first)
        self.consume(edit)
        fresh = self.req([15, 3])
        mixed = self.launch([fresh, old], 9)
        self.assertEqual(mixed[1].dllm_block_done.tolist(), [False, True])
        self.assertEqual(old.dllm_block.state["post_edit_steps"].item(), 2)
        self.assertEqual(fresh.dllm_block.state["post_edit_steps"].item(), 0)
        self.assertEqual(self.manager.get_decode_requests(), [fresh])
        next_edit = self.launch([fresh], 10)
        # The next launch must not mutate the result waiting to be copied.
        self.assertEqual(
            mixed[1].next_token_ids.tolist(), [[15, 3, 9, 9], [1, 8, 8, 8]]
        )
        self.consume(mixed)
        self.assertEqual(list(old.output_ids), [8, 8, 8])
        self.assertFalse(fresh.output_ids)
        self.consume(next_edit)
        self.consume(self.launch([fresh], 11))
        self.assertEqual(list(fresh.output_ids), [10, 10])
        self.assertEqual(list(fresh.full_untruncated_fill_ids[:4]), [15, 3, 10, 10])

    def test_joint_edit_can_reintroduce_masks(self):
        self.use_joint()
        req = self.req([15, 1])
        fill = self.launch([req])
        edit = self.launch([req], 15)
        self.consume(fill)
        self.assertTrue(req.dllm_block.may_finish)
        self.consume(edit)
        self.assertFalse(req.dllm_block.may_finish)
        refill = self.launch([req], 8)
        self.assertEqual(self.manager.get_decode_requests(), [req])
        final = self.launch([req], 8)
        self.consume(refill)
        self.consume(final)
        self.assertEqual(list(req.output_ids), [8, 8])

    def test_reorder_and_refresh_with_a_slow_neighbor(self):
        fast = self.req([15, 3, 1])
        slow = self.req([2])
        step1 = self.launch([fast, slow], one_token=True)
        step2 = self.launch([slow, fast], 8, one_token=True)
        self.assertEqual(
            step1[1].next_token_ids.tolist(), [[15, 3, 1, 7], [2, 7, 15, 15]]
        )
        self.assertEqual(
            step2[1].next_token_ids.tolist(), [[2, 7, 8, 15], [15, 3, 1, 7]]
        )
        self.consume(step1)
        self.assertEqual(self.manager.get_decode_requests(), [slow])
        self.assertFalse(fast.output_ids)
        self.assertFalse(self.manager.staged_reqs(step2[0]))
        step3 = self.launch([slow], 9)
        self.consume(step2)
        self.assertEqual(list(fast.output_ids), [7])
        self.assertEqual(self.manager.staged_reqs(step3[0]), [fast])
        self.handoff(fast)
        self.assertFalse(self.manager.staged_reqs(step3[0]))
        self.assertEqual(fast.dllm_block_offset, 4)
        step4 = self.launch([fast, slow], 10)
        self.assertEqual(step4[1].next_token_ids.tolist(), [[10] * 4, [2, 7, 8, 9]])
        self.consume(step3)
        self.assertEqual(self.manager.get_decode_requests(), [fast])
        self.consume(step4)
        self.assertEqual(list(slow.output_ids), [7, 8, 9])
        self.assertEqual(self.manager.staged_reqs(None), [slow])
        self.assertEqual(self.scheduler.metrics_reporter.num_generated_tokens, 4)
        self.assertEqual(self.scheduler.output_streamer.stream_output.call_count, 2)

    def test_prompt_handoff_and_replayed_output(self):
        req = self.req([1, 15], output=[3, 4, 15, 6])
        prompt = self.launch([req])
        self.assertEqual(self.manager.staged_reqs(prompt[0]), [req])
        self.handoff(req)
        generate = self.launch([req])
        self.consume(prompt)
        self.assertEqual(list(req.output_ids), [3, 4, 15, 6])
        # A prefill can delay this row. Even with no launch ahead, it still
        # needs its refresh exactly once before the block can be committed.
        self.consume(generate)
        self.assertEqual(self.manager.get_decode_requests(), [req])
        refresh = self.launch([req], 9)
        self.assertEqual(self.manager.get_decode_requests(), [])
        self.consume(refresh)
        self.assertEqual(list(req.output_ids), [3, 4, 15, 6, 7, 7])
        self.assertEqual(self.manager.staged_reqs(None), [req])
        self.scheduler.output_streamer.stream_output.assert_called_once()

    def test_abort_retract_and_late_result(self):
        abort = self.req([1])
        retract = self.req([2])
        first = self.launch([abort, retract])
        self.scheduler._abort_dllm_req(abort)
        retract.reset_for_retract()
        retract.init_next_round_input()
        replacement = self.launch([retract], 9)
        self.consume(first)
        self.assertFalse(abort.output_ids)
        self.assertFalse(retract.dllm_block.may_finish)
        self.assertEqual(replacement[1].next_token_ids.tolist(), [[2, 9, 9, 9]])
        self.scheduler.output_streamer.stream_output.assert_not_called()
        self.scheduler.request_retirer.release.assert_not_called()
        self.consume(replacement)
        self.assertTrue(retract.dllm_block.may_finish)

    def _make_prefill_adder(
        self, *, available_size, rem_input_tokens=8, tree_cache=None
    ):
        if tree_cache is None:
            tree_cache = Mock(
                disable=False, buffer_pipeline=None, logical_page_size=1, page_size=1
            )
            tree_cache.evictable_size.return_value = 0
            tree_cache.full_evictable_size.return_value = 0
            tree_cache.supports_mamba.return_value = False
            tree_cache.supports_swa.return_value = False
            tree_cache.supports_prefix_sharing.return_value = False

        self.scheduler.tree_cache = tree_cache
        self.scheduler.enable_priority_preemption = False
        self.scheduler.get_num_allocatable_reqs = Mock(return_value=2)
        self.scheduler.truncation_align_size = None
        allocator = Mock(
            page_size=tree_cache.page_size,
            state=None,
            state_slots=None,
            forward_steps=None,
            pools_share_memory=False,
            has_window_pool=False,
            swa_req_ring=False,
        )
        tree_cache.token_to_kv_pool_allocator = allocator
        allocator.available_size.return_value = available_size
        allocator.request_slot_reserve.return_value = 0
        allocator.create_prefill_budget.side_effect = lambda tc, **kwargs: (
            PrefillBudget(allocator, tc, **kwargs)
        )

        return PrefillAdder(
            page_size=tree_cache.page_size,
            tree_cache=tree_cache,
            token_to_kv_pool_allocator=allocator,
            running_batch=ScheduleBatch(reqs=[]),
            new_token_ratio=0.7,
            rem_input_tokens=rem_input_tokens,
            rem_chunk_tokens=None,
            num_mixed_decode_tokens=0,
            block_tokens=block_quota(self.config, input_tokens=rem_input_tokens),
        )

    def test_context_batch_respects_image_patch_budget(self):
        self.config.algorithm = "Gemma4Renoise"
        self.config.requires_separate_context_encoding = True
        self.enterContext(
            get_context().override_server_args(max_prefill_mm_patch_tokens=1000)
        )
        reqs = [self.req([i] * 8, incoming=True) for i in (1, 2)]
        for req in reqs:
            image = MultimodalDataItem(
                modality=Modality.IMAGE,
                format=MultimodalInputFormat.PROCESSOR_OUTPUT,
                offsets=[(0, 3)],
                model_specific_data={"image_grid_thw": [[1, 24, 24]]},
            )
            req.multimodal_inputs = MultimodalInputs(mm_items=[image])

        def run(mode, expected, remaining):
            adder = self._make_prefill_adder(
                available_size=512,
                rem_input_tokens=64,
                tree_cache=RadixCache.create_simulated(),
            )
            actual = self.scheduler._process_dllm_batches(adder, ScheduleBatch(reqs=[]))
            self.assertEqual(actual, mode)
            self.assertEqual(adder.can_run_list, expected)
            self.assertEqual(adder.remaining_mm_patches, remaining)

        # Both incoming and staged image chunks must defer the second 576 patches.
        run(ForwardMode.EXTEND, reqs[:1], 424)
        for req in reqs:
            req.init_next_round_input()
        run(ForwardMode.EXTEND, reqs[:1], 424)
        reqs[0].prefix_len = 4
        reqs[0].init_next_round_input()
        run(ForwardMode.EXTEND, reqs, 424)
        for req in reqs:
            req.prefix_len = 8
            req.init_next_round_input()
        run(ForwardMode.DLLM_EXTEND, reqs, None)

    def test_context_can_split_but_its_next_canvas_cannot(self):
        self.config.requires_separate_context_encoding = True
        req = self.req([1] * 5)
        for prefix, budget, end in ((0, 3, 3), (3, 3, 5), (5, 3, None), (5, 4, 9)):
            with self.subTest(prefix=prefix, budget=budget):
                req.prefix_len = prefix
                req.init_next_round_input()
                adder = self._make_prefill_adder(
                    available_size=64, rem_input_tokens=budget
                )
                mode = self.scheduler._process_dllm_batches(
                    adder, ScheduleBatch(reqs=[])
                )
                if end is None:
                    self.assertFalse(adder.can_run_list)
                else:
                    self.assertEqual(adder.can_run_list, [req])
                    self.assertEqual(req.extend_end, end)
                    self.assertEqual(
                        mode,
                        ForwardMode.EXTEND if prefix < 5 else ForwardMode.DLLM_EXTEND,
                    )

    def test_rejected_prefix_is_matched_again_after_eviction(self):
        """The second request must not reuse a block evicted between passes."""
        first = self.req([1] * 8, incoming=True)
        retry = self.req([2] * 8, incoming=True)
        cache = RadixCache.create_simulated()
        cache.insert(InsertParams(key=RadixKey(array("q", [2] * 4))))

        def run(reqs):
            adder = self._make_prefill_adder(
                available_size=512, rem_input_tokens=128, tree_cache=cache
            )
            adder.prefill_max_requests = 1
            self.scheduler._process_batch_by_phase(
                DllmAdmission(self.config, adder),
                reqs,
                DllmReqPhase.STAGING_PREFILL,
                DllmReqPhase.INCOMING_PREFILL,
                ScheduleBatch(reqs=[]),
            )
            return adder.can_run_list

        self.assertEqual(run([first, retry]), [first])
        self.assertEqual(retry.prefix_len, 4)
        self.assertIsNone(retry.lock)
        self.assertEqual(cache.evict(EvictParams(num_tokens=4)).num_tokens_evicted, 4)
        self.assertEqual(run([retry]), [retry])
        self.assertEqual(retry.prefix_len, 0)
        self.assertEqual(retry.dllm_block_offset, 0)
        self.assertIsNotNone(retry.lock)

    def test_first_block_fits_at_the_output_limit(self):
        """Synthetic masks stand for output tokens already in the budget."""
        req = self.req([2] * 8, limit=32, incoming=True)
        adder = self._make_prefill_adder(
            available_size=48,
            rem_input_tokens=128,
            tree_cache=RadixCache.create_simulated(page_size=4),
        )
        self.scheduler._process_dllm_batches(adder, ScheduleBatch(reqs=[]))
        self.assertEqual(adder.can_run_list, [req])
        self.assertEqual(req.extend_end, 4)
        self.assertIsNotNone(req.lock)

    def test_short_output_needs_a_full_final_block(self):
        self.config.block_size = 32
        req = self.req([2] * 32, limit=1, incoming=True)
        adder = self._make_prefill_adder(
            available_size=48,
            rem_input_tokens=128,
            tree_cache=RadixCache.create_simulated(page_size=4),
        )
        self.scheduler._process_dllm_batches(adder, ScheduleBatch(reqs=[]))
        self.assertEqual(adder.can_run_list, [])
        self.assertIsNone(req.lock)
        self.assertFalse(req.dllm_initialized)

        # With sufficient capacity the same request can advance on its own.
        adder.memory_budget.allocator.available_size.return_value = 72
        self.scheduler._process_dllm_batches(adder, ScheduleBatch(reqs=[]))
        self.assertEqual(adder.can_run_list, [req])
        self.assertEqual(req.extend_end, 32)
        req.kv.req_pool_idx = 0
        req.prefix_len = req.extend_end
        req.init_next_round_input()
        self.assertEqual(
            DllmAdmission(self.config, adder).add_staged(req), AddReqResult.CONTINUE
        )
        self.assertEqual(req.extend_end, 64)

    def test_output_charge_respects_the_block_origin(self):
        self.config.block_size = 32
        for prompt, limit, separate, physical_end in (
            (32, 1, False, 64),
            (32, 31, False, 64),
            (32, 32, False, 64),
            (32, 33, False, 96),
            (31, 1, False, 32),
            (31, 2, False, 64),
            (31, 1, True, 63),
        ):
            with self.subTest(prompt=prompt, limit=limit, separate=separate):
                self.config.requires_separate_context_encoding = separate
                req = self.req([2] * prompt, limit=limit, incoming=True)
                cache = RadixCache.create_simulated(page_size=4)
                # The physical output and one guard page must leave a spare token.
                charge = physical_end + cache.page_size
                adder = self._make_prefill_adder(
                    available_size=charge, rem_input_tokens=128, tree_cache=cache
                )
                req.init_next_round_input(cache)
                admission = DllmAdmission(self.config, adder)
                blocked = admission.add_incoming(req, truncation_align_size=None)
                self.assertFalse(blocked.admitted)
                self.assertEqual(blocked.scan_verdict, AddReqResult.NO_TOKEN)

                adder.memory_budget.allocator.available_size.return_value = charge + 1
                self.assertTrue(
                    admission.add_incoming(req, truncation_align_size=None).admitted
                )

    def test_blocked_incoming_prefill_allows_the_next_decode_block(self):
        """A blocked prefill needs the KV that a previous decode can release."""
        decoding = self.req([1], output=[2, 3, 4])
        decoding.kv.req_pool_idx = 1
        decoding.prefix_len = 4
        decoding.init_next_round_input()
        waiting = self.req([2] * 8, limit=32, incoming=True)
        adder = self._make_prefill_adder(
            available_size=16,
            rem_input_tokens=128,
            tree_cache=RadixCache.create_simulated(page_size=4),
        )
        self.scheduler._process_dllm_batches(adder, ScheduleBatch(reqs=[]))
        self.assertEqual(adder.can_run_list, [decoding])
        self.assertIsNone(waiting.lock)
        self.assertEqual(waiting.dllm_phase, DllmReqPhase.INCOMING_PREFILL)

    def test_full_pool_retracts_one_holder_only_after_inflight_steps_finish(self):
        """Two decode rows can fill the pool before either gets its next block."""
        first, second = self.req([1]), self.req([2])
        for row, req in enumerate((first, second)):
            req.kv.req_pool_idx = row
        self.scheduler.enable_priority_preemption = False
        self.scheduler._ack_waiting_health_checks = Mock()
        self.scheduler.schedule_planner = Mock()
        self.scheduler.waiting_queue = Mock()
        self.scheduler._fetch_waiting_reqs = Mock()
        self.scheduler._create_dllm_prefill_adder = Mock(
            return_value=self._make_prefill_adder(
                available_size=0, tree_cache=RadixCache.create_simulated()
            )
        )
        running = ScheduleBatch(reqs=[])
        first.inflight_steps = 1
        self.assertIsNone(self.scheduler.get_new_batch_dllm(running, staged=[]))
        self.scheduler.request_retirer.retract.assert_not_called()
        self.scheduler.metrics_reporter.record_retractions.assert_not_called()
        first.inflight_steps = 0
        self.assertIsNone(self.scheduler.get_new_batch_dllm(running, staged=[]))
        self.scheduler.request_retirer.retract.assert_called_once()
        self.assertIs(self.scheduler.request_retirer.retract.call_args.args[0], second)

        self.scheduler.metrics_reporter.record_retractions.assert_called_once_with(
            [second]
        )

        # Model the release and check the next pass actually advances the survivor.
        second.kv.req_pool_idx = None
        second.reset_for_retract()
        adder = self._make_prefill_adder(
            available_size=4, tree_cache=RadixCache.create_simulated()
        )
        self.scheduler._process_dllm_batches(adder, running)
        self.assertEqual(adder.can_run_list, [first])
        self.assertEqual(first.extend_end, 4)

    def test_stalled_retraction_without_backup_counts_an_abort(self):
        """An unrecoverable row counts only toward the 503 abort metric."""
        first, second = self.req([1]), self.req([2])
        first.kv.req_pool_idx, second.kv.req_pool_idx = 0, 1
        self.scheduler.tree_cache = RadixCache.create_simulated()
        self.scheduler.request_retirer.retract.return_value = False
        collector = Mock()
        context = SchedulerMetricsCollectorContext(
            enable_metrics=True,
            is_stats_logging_rank=True,
            current_scheduler_metrics_enabled=True,
            collector=collector,
        )
        self.enterContext(
            get_parallel().override(attn_dp_rank=0, attn_tp_rank=0, attn_cp_rank=0)
        )
        reporter = SchedulerMetricsReporter(
            scheduler=self.scheduler,
            metrics_collector_context=context,
            metrics_collector=collector,
        )
        self.scheduler.metrics_reporter = reporter

        self.scheduler._retract_stalled_dllm_request()

        self.assertEqual(second.to_finish.status_code, 503)
        self.assertEqual(reporter.num_retracted_reqs, 0)
        collector.increment_retraction_aborts.assert_called_once_with(1)
        collector.increment_retracted_reqs.assert_not_called()

    def test_last_holder_waits_for_transfers_but_not_parked_rows(self):
        holder = self.req([1])
        holder.kv.req_pool_idx = 0
        cache = RadixCache.create_simulated()
        adder = self._make_prefill_adder(available_size=0, tree_cache=cache)
        self.scheduler._abort_unavailable = Mock()
        cache.transfers_in_flight = Mock(return_value=True)
        self.scheduler._process_dllm_batches(adder, ScheduleBatch(reqs=[]))
        self.scheduler._abort_unavailable.assert_not_called()
        cache.transfers_in_flight.return_value = False
        self.scheduler._process_dllm_batches(adder, ScheduleBatch(reqs=[]))
        self.scheduler._abort_unavailable.assert_called_once()
        self.assertIs(self.scheduler._abort_unavailable.call_args.args[0], holder)

    def test_context_respects_a_tighter_memory_cut(self):
        self.config.requires_separate_context_encoding = True
        req = self.req([2] * 12, incoming=True)
        adder = self._make_prefill_adder(
            available_size=128,
            rem_input_tokens=16,
            tree_cache=RadixCache.create_simulated(),
        )
        adder.memory_budget.check_prefill = Mock(return_value=(True, 4))
        self.scheduler._process_dllm_batches(adder, ScheduleBatch(reqs=[]))
        self.assertEqual(adder.can_run_list, [req])
        self.assertEqual(req.extend_end, 4)

    def _assert_parked_session_stall(self, *, tokens, rows, reason):
        req = self.req([1] * 8, incoming=True)
        cache = RadixCache.create_simulated()
        cache.session_records = Mock(
            return_value={"idle": SimpleNamespace(holds_kv=True)}
        )
        adder = self._make_prefill_adder(available_size=tokens, tree_cache=cache)
        self.scheduler.get_num_allocatable_reqs.return_value = rows
        abort = self.scheduler._abort_unavailable = Mock()
        self.scheduler._process_dllm_batches(adder, ScheduleBatch(reqs=[]))
        abort.assert_called_once()
        self.assertIs(abort.call_args.args[0], req)
        self.assertIn(reason, abort.call_args.kwargs["message"])

    def test_blocked_incoming_does_not_wait_forever_for_parked_rows(self):
        self._assert_parked_session_stall(tokens=4, rows=2, reason="KV memory")

    def test_parked_sessions_can_exhaust_rows_even_with_free_kv(self):
        self._assert_parked_session_stall(tokens=128, rows=0, reason="request row")

    def test_stalled_session_turns_cannot_be_parked_to_recover_space(self):
        """Prefer a releasable row. Parking a session would keep its KV live."""
        first, second = self.req([1]), self.req([2])
        for row, req in enumerate((first, second)):
            req.kv.req_pool_idx = row
        self.scheduler.tree_cache = Mock()
        self.scheduler._abort_unavailable = Mock()
        owned = self.scheduler.tree_cache.is_session_owned
        owned.side_effect = lambda req: req is second
        self.scheduler._retract_stalled_dllm_request()
        retract = self.scheduler.request_retirer.retract
        self.assertIs(retract.call_args.args[0], first)
        owned.side_effect = lambda req: True
        self.scheduler._retract_stalled_dllm_request()
        retract.assert_called_once()
        self.scheduler._abort_unavailable.assert_called_once()

    def test_retraction_allows_new_requests_beside_a_long_decode(self):
        holder = self.req([1], limit=4096)
        holder.kv.req_pool_idx = 1
        retry = self.req([2] * 8, limit=1)
        retry.reset_for_retract()
        incoming = self.req([3] * 8, limit=5, incoming=True)
        adder = self._make_prefill_adder(
            available_size=100000,
            rem_input_tokens=128,
            tree_cache=RadixCache.create_simulated(page_size=4),
        )
        self.scheduler._process_dllm_batches(adder, ScheduleBatch(reqs=[]))
        self.assertEqual(adder.can_run_list, [retry, incoming])
        self.assertEqual(holder.dllm_phase, DllmReqPhase.STAGING_DECODE)

    def test_retry_leaves_the_next_block_for_the_holder(self):
        holder = self.req([1], limit=4096)
        holder.kv.req_pool_idx = 1
        retry = self.req([2] * 8, limit=1)
        retry.reset_for_retract()
        # 13 tokens for the retry fit alone but not beside the next four.
        adder = self._make_prefill_adder(
            available_size=16,
            rem_input_tokens=128,
            tree_cache=RadixCache.create_simulated(),
        )
        self.scheduler._process_dllm_batches(adder, ScheduleBatch(reqs=[]))
        self.assertEqual(adder.can_run_list, [holder])
        self.assertIsNone(retry.lock)
        self.assertEqual(holder.extend_end, 4)

    def test_retracted_context_waits_for_the_other_decode_to_finish(self):
        """Replaying the context immediately would starve the next decode block."""
        self.config.requires_separate_context_encoding = True
        decoding = self.req([1] * 8)
        decoding.kv.req_pool_idx = 1
        decoding.prefix_len = 8
        decoding.init_next_round_input()
        retry = self.req([2] * 8, limit=1)
        retry.reset_for_retract()
        adder = self._make_prefill_adder(
            available_size=12,
            rem_input_tokens=128,
            tree_cache=RadixCache.create_simulated(),
        )
        self.scheduler._process_dllm_batches(adder, ScheduleBatch(reqs=[]))
        self.assertEqual(adder.can_run_list, [decoding])
        self.assertEqual(decoding.extend_end, 12)
        self.assertIsNone(retry.lock)

    def test_revisit_can_run_when_a_new_block_would_be_truncated(self):
        fresh = self.req([1], limit=4096)
        retained = self.req([2], limit=4096)
        self.launch([retained], one_token=True)
        retained.kv.req_pool_idx = 1

        adder = self._make_prefill_adder(available_size=3, rem_input_tokens=8)
        result = DllmAdmission(self.config, adder).add_staged_reqs([fresh, retained])
        self.assertEqual(result, AddReqResult.NO_TOKEN)
        self.assertEqual(adder.can_run_list, [retained])
        self.assertEqual(retained.extend_len, 4)
        self.assertEqual(adder.memory_budget.total_offset, 0)
        self.assertEqual(adder.memory_budget.current_offset, 0)

        adder.memory_budget.allocator.available_size.return_value = 4
        self.assertEqual(
            DllmAdmission(self.config, adder).add_staged(fresh), AddReqResult.CONTINUE
        )
        self.assertEqual(fresh.extend_len, 4)

    def test_blocked_staging_keeps_scanning_but_skips_incoming(self):
        with get_context().override_server_args(disable_overlap_schedule=True):
            self.req([1])  # Staged, needs fresh KV.
            retained = self.req([2])
            retained.dllm_incomplete_ids = array("q", [2, 7, 15, 15])
            retained.kv.req_pool_idx = 1
            incoming = self.req([3])
            incoming.reset_dllm_progress()
            self.scheduler.process_dllm_incoming_reqs = Mock()

            adder = self._make_prefill_adder(available_size=1)
            self.scheduler._process_dllm_batches(adder, ScheduleBatch(reqs=[]))
            self.assertEqual(adder.can_run_list, [retained])
            self.scheduler.process_dllm_incoming_reqs.assert_not_called()

    def test_short_compute_quota_does_not_trigger_kv_recovery(self):
        self.config.requires_separate_context_encoding = True
        req = self.req([1] * 4)
        req.prefix_len = 4
        req.kv.req_pool_idx = 0
        req.init_next_round_input()
        for compute, blocked_on_kv in ((3, False), (4, True)):
            with self.subTest(compute=compute):
                adder = self._make_prefill_adder(
                    available_size=3, rem_input_tokens=compute
                )
                admission = DllmAdmission(self.config, adder)
                self.assertEqual(admission.add_staged(req), AddReqResult.NO_TOKEN)
                self.assertFalse(adder.can_run_list)
                self.assertEqual(admission.blocked_on_kv, blocked_on_kv)

    def test_retained_canvases_run_even_when_fresh_work_must_wait(self):
        self.config.requires_separate_context_encoding = True
        staged = [self.req([1] * 4), self.req([2] * 4)]
        for row, req in enumerate(staged):
            req.prefix_len = 4
            req.kv.req_pool_idx = row
            req.dllm_incomplete_ids = array("q", [2, 7, 15, 15])
            req.init_next_round_input()
        for free, compute, verdict in (
            (3, 12, AddReqResult.NO_TOKEN),  # no space for a fresh canvas
            (4, 11, AddReqResult.NO_TOKEN),  # short of a full block of compute
            (4, 12, AddReqResult.CONTINUE),
        ):
            with self.subTest(free=free, compute=compute):
                adder = self._make_prefill_adder(
                    available_size=free, rem_input_tokens=compute
                )
                result = DllmAdmission(self.config, adder).add_staged_reqs(staged)
                self.assertEqual(adder.can_run_list, staged)
                self.assertEqual(result, verdict)

    def test_fixed_width_staging_keeps_queue_order_when_all_fit(self):
        retained = self.req([1], limit=4096)
        self.launch([retained], one_token=True)
        retained.kv.req_pool_idx = 1
        fresh_a = self.req([2], limit=4096)
        fresh_b = self.req([3], limit=4096)

        adder = self._make_prefill_adder(available_size=32, rem_input_tokens=16)
        result = DllmAdmission(self.config, adder).add_staged_reqs(
            [fresh_a, retained, fresh_b]
        )
        self.assertEqual(result, AddReqResult.CONTINUE)
        self.assertEqual(adder.can_run_list, [fresh_a, retained, fresh_b])

    def test_empty_running_batch_clears_stale_batch_is_full(self):
        self.scheduler.enable_priority_preemption = False
        self.scheduler._ack_waiting_health_checks = Mock()
        self.scheduler.schedule_planner = Mock()
        self.scheduler.schedule_planner.calc_priority.return_value = []
        self.scheduler.waiting_queue = Mock(
            __bool__=lambda s: True, __len__=lambda s: 1
        )
        self.scheduler._create_dllm_prefill_adder = Mock(
            return_value=Mock(can_run_list=[])
        )
        self.scheduler._fetch_waiting_reqs = Mock()
        self.scheduler._process_dllm_batches = Mock()
        self.scheduler.get_num_allocatable_reqs = Mock(return_value=4)

        running_batch = ScheduleBatch(reqs=[], batch_is_full=True)
        self.scheduler.get_new_batch_dllm(running_batch, staged=[])
        self.assertFalse(running_batch.batch_is_full)
        self.scheduler._process_dllm_batches.assert_called_once()

    def test_release_after_final_refresh_only(self):
        req = self.req([2], limit=2)
        gen = self.launch([req])
        refresh = self.launch([req])
        self.consume(gen)
        self.scheduler.request_retirer.release.assert_not_called()
        self.consume(refresh)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_len, 2)
        self.assertFalse(refresh[1].dllm_blocks[0].consume(req, [2, 7, 7, 7], True))
        self.scheduler.request_retirer.release.assert_called_once_with(
            req, checkpoint=True
        )

    def test_blocked_prefill_does_not_prevent_refresh(self):
        req = self.req([1])
        self.consume(self.launch([req]))
        req.kv.req_pool_idx = 1
        self.assertTrue(req.dllm_block.may_finish)
        prefill = self.req([2] * 8)
        adder = self._make_prefill_adder(available_size=1)
        self.scheduler._process_dllm_batches(adder, ScheduleBatch(reqs=[]))
        self.assertEqual(adder.can_run_list, [req])

        adder = self._make_prefill_adder(available_size=5)
        self.scheduler._process_dllm_batches(adder, ScheduleBatch(reqs=[]))
        self.assertEqual(adder.can_run_list, [prefill])

        # A blocked prefill must not relaunch a potentially final step.
        refresh = self.launch([req])
        adder = self._make_prefill_adder(available_size=1)
        self.scheduler._process_dllm_batches(adder, ScheduleBatch(reqs=[]))
        self.assertFalse(adder.can_run_list)
        self.consume(refresh)

    def test_blocked_prefill_allows_retained_decode_without_overlap(self):
        with get_context().override_server_args(disable_overlap_schedule=True):
            req = self.req([1])
            req.dllm_incomplete_ids = array("q", [1, 7, 15, 15])
            req.kv.req_pool_idx = 1
            self.req([2] * 8)
            adder = self._make_prefill_adder(available_size=1)
            self.scheduler._process_dllm_batches(adder, ScheduleBatch(reqs=[]))
            self.assertEqual(adder.can_run_list, [req])

    def test_blocked_context_can_reuse_canvas_kv_but_still_needs_compute(self):
        self.config.requires_separate_context_encoding = True
        req = self.req([1, 2])
        req.prefix_len = req.dllm_block_offset
        req.dllm_block = DllmBlock()
        req.dllm_incomplete_ids = array("q", [0] * 4)
        req.kv.req_pool_idx = 1
        req.init_next_round_input()
        self.req([3] * 8)
        for budget in (3, 4):
            with self.subTest(budget=budget):
                adder = self._make_prefill_adder(
                    available_size=1, rem_input_tokens=budget
                )
                mode = self.scheduler._process_dllm_batches(
                    adder, ScheduleBatch(reqs=[])
                )
                if budget < self.config.block_size:
                    self.assertFalse(adder.can_run_list)
                else:
                    self.assertEqual(mode, ForwardMode.DLLM_EXTEND)
                    self.assertEqual(adder.can_run_list, [req])
                    self.assertEqual(adder.rem_block_tokens, 0)
                    self.assertEqual(adder.memory_budget.current_offset, 0)


if __name__ == "__main__":
    unittest.main()
