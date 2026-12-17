import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, call, patch

import torch

from sglang.srt.dllm.config import DllmConfig
from sglang.srt.dllm.mixin.req import DllmReqPhase, ReqDllmMixin
from sglang.srt.dllm.mixin.scheduler import SchedulerDllmMixin
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.prefill_admission import PrefillAdder
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.mem_cache.allocator.token import TokenToKVPoolAllocator
from sglang.srt.mem_cache.radix_cache import RadixCache
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class SchedulerHarness(SchedulerDllmMixin):
    get_num_allocatable_reqs = Scheduler.get_num_allocatable_reqs
    get_admission_cap = Scheduler.get_admission_cap
    get_max_running_requests = Scheduler.get_max_running_requests

    def __init__(self, size=8, *, static=False, radix=False):
        self.dllm_config = SimpleNamespace(
            max_running_requests=size,
            block_size=32,
            requires_separate_context_encoding=True,
        )
        self._sigma_options = {"radix_prefix_reuse": radix}
        self._sigma_static_batching = static
        self._sigma_idle_started_at = None
        self._sigma_pending_cohort = None
        self.waiting_queue = []
        self.active = []
        self.running = self.running_batch = SimpleNamespace(
            reqs=[], batch_is_full=False
        )
        self.max_running_requests = size
        self.req_to_token_pool = SimpleNamespace(available_size=Mock(return_value=size))
        self.beam_coordinator = Mock()
        self.beam_coordinator.pending_member_rows.return_value = 0
        self.beam_coordinator.pending_member_rows_of.return_value = 0
        self.enable_priority_preemption = False
        self.truncation_align_size = None
        self.dllm_manager = SimpleNamespace(
            waiting_queue=self.active,
            is_empty=lambda: not self.active,
            add_waiting_reqs=self.admit,
        )
        self.request_retirer = Mock()
        self.request_retirer.abort.side_effect = lambda req, **_: (
            self.waiting_queue.remove(req)
        )
        self.model_config = SimpleNamespace(context_len=4096)

    def admit(self, requests):
        self.active.extend(requests)
        for req in requests:
            self.waiting_queue.remove(req)

    def step(self):
        return self._fetch_waiting_reqs(self.running, [])


class TestStaticAdmission(CustomTestCase):
    def setUp(self):
        self.scheduler = SchedulerHarness(static=True)
        self.scheduler.dllm_config = DllmConfig(
            "SigmaDiffusion", {}, 32, -1, 8, requires_separate_context_encoding=True
        )
        self.allocator = TokenToKVPoolAllocator(
            1024, torch.bfloat16, "cpu", None, False
        )
        self.scheduler.tree_cache = RadixCache.create_simulated(
            mock_allocator=self.allocator
        )
        self.cohort = [
            Req(
                f"static-aa-8-{i}",
                "",
                array("q", [i + 1] * 8),
                SamplingParams(max_new_tokens=8),
                dllm_config=self.scheduler.dllm_config,
            )
            for i in range(8)
        ]
        self.scheduler.waiting_queue.extend(self.cohort)
        self.scheduler._ack_waiting_health_checks = Mock()
        self.scheduler._create_dllm_prefill_adder = Mock(
            side_effect=lambda *_, **__: self.adder()
        )
        self.scheduler._update_state_for_batch = Mock()
        self.scheduler._create_dllm_batch = Mock()

    def schedule(self, cap):
        with get_context().override_server_args(
            pp_max_micro_batch_size=8,
            max_running_requests_cap=cap,
        ):
            return self.scheduler.get_new_batch_dllm(self.scheduler.running, [])

    def select(self, cap):
        with get_context().override_server_args(
            pp_max_micro_batch_size=8, max_running_requests_cap=cap
        ):
            return self.scheduler.step()

    def adder(self, prefill_limit=None):
        return PrefillAdder(
            1,
            self.scheduler.tree_cache,
            self.allocator,
            self.scheduler.running,
            1.0,
            1024,
            None,
            prefill_max_requests=prefill_limit,
            dllm_config=self.scheduler.dllm_config,
        )

    def admit(self, cohort, *, prefill_limit=None):
        with get_context().override_server_args(
            pp_max_micro_batch_size=8,
            max_running_requests_cap=8,
        ):
            adder = self.adder(prefill_limit)
            verdict = self.scheduler._admit_initial_static_cohort(
                adder, cohort, self.scheduler.running
            )
        return verdict, adder

    def test_scheduler_launches_full_cohort_only_after_restore(self):
        self.scheduler.dllm_manager.get_prefill_requests = lambda: []
        self.scheduler.dllm_manager.get_decode_requests = lambda: []
        self.scheduler.running.batch_is_full = True
        self.assertIsNone(self.schedule(4))
        self.scheduler._create_dllm_batch.assert_not_called()
        self.assertIs(self.schedule(8), self.scheduler._create_dllm_batch.return_value)
        self.assertEqual(
            self.scheduler._create_dllm_batch.call_args.args[0], self.cohort
        )

    def test_scheduler_never_launches_partial_adder_batch(self):
        self.scheduler._create_dllm_prefill_adder.side_effect = lambda *_, **__: (
            self.adder(prefill_limit=4)
        )
        self.assertIsNone(self.schedule(8))
        self.scheduler._create_dllm_batch.assert_not_called()
        self.scheduler.request_retirer.abort.assert_called()

    def test_full_cohort_live_cap_and_restore(self):
        self.assertIsNone(self.select(4))
        self.assertEqual(self.scheduler.waiting_queue, self.cohort)
        self.assertEqual(self.scheduler.active, [])
        cohort = self.select(8)
        admitted, adder = self.admit(cohort)
        self.assertTrue(admitted)
        self.assertEqual(adder.can_run_list, self.cohort)
        self.assertEqual(self.scheduler.active, self.cohort)
        self.assertIsNone(self.select(4))
        self.assertEqual(self.scheduler.active, self.cohort)
        self.scheduler.request_retirer.abort.assert_not_called()

    def test_full_cap_initial_and_request_slot_deferral(self):
        self.scheduler.req_to_token_pool.available_size.return_value = 7
        self.assertIsNone(self.select(8))
        self.scheduler.req_to_token_pool.available_size.return_value = 8
        self.assertEqual(self.select(8), self.cohort)

    def test_partial_real_adder_is_rejected_without_allocating(self):
        admitted, adder = self.admit(self.select(8), prefill_limit=4)
        self.assertFalse(admitted)
        self.assertEqual(len(adder.can_run_list), 4)
        self.assertTrue(all(req.lock is None for req in self.cohort))
        self.assertEqual(self.allocator.available_size(), 1024)
        self.assertEqual(self.scheduler.tree_cache.protected_size(), 0)
        self.assertEqual(self.scheduler.active, [])
        self.assertEqual(self.scheduler.waiting_queue, [])
        self.assertEqual(self.scheduler.request_retirer.abort.call_count, 8)
        for retired in self.scheduler.request_retirer.abort.call_args_list:
            self.assertEqual(
                retired.kwargs["finished_reason"]["message"],
                "Insufficient resources for full static cohort",
            )

    def test_cancel_and_timeout_while_deferred(self):
        with patch(
            "sglang.srt.dllm.mixin.scheduler.time.monotonic", side_effect=[0, 1, 6]
        ):
            self.assertIsNone(self.select(4))
            self.scheduler.request_retirer.abort(self.cohort[0])
            self.assertIsNone(self.select(8))
            self.assertIsNone(self.select(8))
        self.assertEqual(self.scheduler.request_retirer.abort.call_count, 8)
        self.assertEqual(self.scheduler.waiting_queue, [])
        self.assertEqual(self.scheduler.active, [])

    def test_complete_cohort_times_out_under_live_cap(self):
        with patch(
            "sglang.srt.dllm.mixin.scheduler.time.monotonic", side_effect=[0, 6]
        ):
            self.assertIsNone(self.select(4))
            self.assertIsNone(self.select(4))
        self.assertEqual(self.scheduler.request_retirer.abort.call_count, 8)

    def test_dynamic_admission_still_uses_live_cap(self):
        self.scheduler._sigma_static_batching = False
        with get_context().override_server_args(
            pp_max_micro_batch_size=8,
            max_running_requests_cap=4,
        ):
            self.scheduler.step()
            adder = self.adder()
            self.scheduler.process_dllm_incoming_reqs(
                adder, self.cohort, self.scheduler.running
            )
        self.assertEqual(adder.can_run_list, self.cohort[:4])


class TestSigmaScheduling(CustomTestCase):
    def test_static_holds_membership_until_drain(self):
        for size in (1, 2, 4, 8):
            with self.subTest(size=size):
                scheduler = SchedulerHarness(static=True)
                cohort = [
                    SimpleNamespace(rid=f"static-aa-{size}-{i}") for i in range(size)
                ]
                successor = SimpleNamespace(rid="static-bb-1-0")
                scheduler.waiting_queue.extend(reversed(cohort))
                scheduler.waiting_queue.append(successor)
                with get_context().override_server_args(pp_max_micro_batch_size=8):
                    scheduler.admit(scheduler.step())
                self.assertEqual(scheduler.active, cohort)
                while scheduler.active:
                    scheduler.step()
                    self.assertEqual(scheduler.waiting_queue, [successor])
                    scheduler.active.pop()
                with get_context().override_server_args(pp_max_micro_batch_size=8):
                    scheduler.admit(scheduler.step())
                self.assertEqual(scheduler.active, [successor])

    def test_dynamic_refills_only_free_slots(self):
        for size in (1, 2, 4, 8):
            with self.subTest(size=size):
                scheduler = SchedulerHarness(size)
                requests = [SimpleNamespace(rid=str(i)) for i in range(size + 2)]
                scheduler.waiting_queue.extend(requests)
                scheduler.step()
                self.assertEqual(scheduler.active, requests[:size])
                scheduler.active.pop(0)
                scheduler.step()
                self.assertEqual(scheduler.active, requests[1 : size + 1])

    def test_incomplete_cohort_times_out_without_admitting_partial_members(self):
        scheduler = SchedulerHarness(static=True)
        head = SimpleNamespace(rid="static-aa-2-1")
        successor = SimpleNamespace(rid="static-bb-1-0")
        scheduler.waiting_queue.extend((head, successor))
        with patch(
            "sglang.srt.dllm.mixin.scheduler.time.monotonic", side_effect=[0, 6, 7]
        ):
            scheduler.step()
            self.assertEqual(scheduler.active, [])
            scheduler.step()
            scheduler.request_retirer.abort.assert_called_once()
            with get_context().override_server_args(pp_max_micro_batch_size=8):
                scheduler.admit(scheduler.step())
        self.assertEqual(scheduler.active, [successor])

    def test_idle_coalesces_only_until_deadline_or_capacity(self):
        scheduler = SchedulerHarness()
        scheduler._sigma_options["idle_batch_coalesce_ms"] = 250
        scheduler.get_num_allocatable_reqs = Mock(return_value=8)
        scheduler.waiting_queue = [object()]
        with patch(
            "sglang.srt.dllm.mixin.scheduler.time.monotonic",
            side_effect=[0, 0.1, 0.251],
        ):
            self.assertTrue(
                scheduler._should_coalesce_idle_dllm_batch(scheduler.running, [])
            )
            self.assertTrue(
                scheduler._should_coalesce_idle_dllm_batch(scheduler.running, [])
            )
            self.assertFalse(
                scheduler._should_coalesce_idle_dllm_batch(scheduler.running, [])
            )
        scheduler.waiting_queue = [object()] * 8
        self.assertFalse(
            scheduler._should_coalesce_idle_dllm_batch(scheduler.running, [])
        )

    def test_trim_before_radix_publication(self):
        for page_size, radix in ((1, True), (16, True), (1, False)):
            with self.subTest(page_size=page_size, radix=radix):
                scheduler = SchedulerHarness(radix=radix)
                allocator = scheduler.token_to_kv_pool_allocator = Mock(
                    page_size=page_size
                )
                scheduler.req_to_token_pool = SimpleNamespace(
                    req_to_token=torch.arange(65).reshape(1, 65)
                )
                kv = ReqKvInfo(req_pool_idx=0, kv_allocated_len=65, kv_committed_len=65)
                req = SimpleNamespace(
                    finished=lambda: True,
                    dllm_block_offset=33,
                    extend_end=65,
                    kv=kv,
                    time_stats=Mock(),
                )
                releases = []
                scheduler._finish_dllm_request_if_needed(req, releases)
                scheduler.request_retirer.release.assert_not_called()
                if radix:
                    start = 33 if page_size == 1 else 48
                    freed = allocator.free_segment.call_args
                    self.assertEqual(freed.kwargs["start_pos"], start)
                    torch.testing.assert_close(freed.args[0], torch.arange(start, 65))
                    self.assertEqual(
                        (kv.kv_allocated_len, kv.kv_committed_len, req.extend_end),
                        (33, 33, 33),
                    )
                else:
                    allocator.free_segment.assert_not_called()
                for release in releases:
                    release()
                self.assertEqual(
                    scheduler.request_retirer.release.call_args,
                    call(req, checkpoint=radix),
                )

    def test_eos_stop_and_length_inside_a_full_canvas(self):
        from sglang.srt.sampling.sampling_params import SamplingParams

        config = DllmConfig("SigmaDiffusion", {}, 32, -1, 8)
        for eos, stop, ignore, cap, expected in (
            ({9}, None, False, 32, ("stop", 2)),
            (None, [9], False, 32, ("stop", 2)),
            ({9}, None, True, 5, ("length", 5)),
            ({9}, None, False, 1, ("length", 1)),
        ):
            with self.subTest(eos=eos, stop=stop, ignore=ignore, cap=cap):
                params = SamplingParams(
                    max_new_tokens=cap, stop_token_ids=stop, ignore_eos=ignore
                )
                params.normalize(None)
                req = Req(
                    "row",
                    "",
                    array("q", [1]),
                    params,
                    dllm_config=config,
                    eos_token_ids=eos,
                )
                req.output_ids.extend([8, 9] + [10] * 30)
                req.update_finish_state(new_accepted_len=32)
                self.assertEqual(
                    (
                        req.finished_reason.to_json()["type"],
                        len(req.output_ids_through_stop),
                    ),
                    expected,
                )

    def test_prefill_only_finishes_without_a_denoising_canvas(self):
        from sglang.srt.model_executor.forward_mode import ForwardMode

        scheduler = SchedulerHarness(radix=True)
        scheduler.dllm_config.algorithm = "SigmaDiffusion"
        scheduler.output_streamer = Mock()
        scheduler.metrics_reporter = Mock()
        complete = Mock(is_prefill_only=True, extend_end=33, dllm_block_offset=33)
        partial = Mock(is_prefill_only=True, extend_end=16, dllm_block_offset=33)
        batch = SimpleNamespace(
            reqs=[complete, partial],
            forward_mode=ForwardMode.EXTEND,
            return_logprob=False,
            prefill_stats=None,
            dp_cooperation_info=None,
        )
        result = SimpleNamespace(
            copy_done=None, dllm_algo_state=None, can_run_cuda_graph=False
        )
        with patch(
            "sglang.srt.dllm.mixin.scheduler.get_schedule",
            return_value=SimpleNamespace(launches_before_result=False),
        ):
            scheduler.process_batch_result_dllm(batch, result)
        self.assertEqual(complete.finish_outside_step.call_args.args[0].length, 0)
        partial.finish_outside_step.assert_not_called()
        scheduler.output_streamer.stream_output.assert_called_once_with(
            [complete], False
        )
        scheduler.request_retirer.release.assert_called_once_with(
            complete, checkpoint=True
        )

    def test_retraction_reencodes_prompt_and_preexisting_output(self):
        config = DllmConfig(
            "SigmaDiffusion", {}, 32, -1, 8, requires_separate_context_encoding=True
        )
        for length in (3, 37):
            req = Req("test", "", array("q", range(length)), Mock(), dllm_config=config)
            req.output_ids.extend([42, 43])
            req.reset_dllm_progress()
            self.assertIs(req.dllm_phase, DllmReqPhase.INCOMING_PREFILL)
            ReqDllmMixin._init_fill_ids_for_dllm(req)
            self.assertEqual(req.dllm_block_offset, length + 2)
            self.assertEqual(
                list(req.full_untruncated_fill_ids), [*range(length), 42, 43]
            )
            ReqDllmMixin._init_fill_ids_for_dllm(req)
            self.assertEqual(len(req.full_untruncated_fill_ids), length + 2 + 32)

    def test_seed_transport_follows_physical_rows(self):
        from sglang.srt.managers.schedule_batch import ScheduleBatch
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_mode import (
            CaptureHiddenMode,
            ForwardMode,
        )
        from sglang.srt.runtime_context import get_context
        from sglang.srt.sampling.sampling_params import SamplingParams
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        config = DllmConfig("SigmaDiffusion", {}, 32, -1, 8)
        runner = SimpleNamespace(
            device="cpu",
            is_draft_worker=False,
            model_config=SimpleNamespace(
                requires_mm_token_modalities=False, model_is_mrope=False
            ),
            runner_ids=MagicMock(),
            prefill_attention_backend_str="torch_native",
            ngram_embedding_manager=SimpleNamespace(enabled=False),
            lora_manager=None,
            attn_backend=MagicMock(),
            attn_tp_sequence_sharded=lambda _: False,
        )
        for rows in (
            (("a", 17, 3), ("b", 0, 40), ("c", None, 10)),
            (("b", 0, 40), ("a", 17, 3)),
        ):
            reqs = [
                Req(
                    rid,
                    "",
                    array("q", range(prefix)),
                    SamplingParams(sampling_seed=seed),
                )
                for rid, seed, prefix in rows
            ]
            count = len(reqs)
            prefix = [row[2] for row in rows]
            lengths = torch.tensor([n + 32 for n in prefix])
            batch = ScheduleBatch(
                reqs=reqs,
                device="cpu",
                dllm_config=config,
                model_config=SimpleNamespace(
                    is_encoder_decoder=False, is_matryoshka=False
                ),
                spec_algorithm=SpeculativeAlgorithm.NONE,
                forward_mode=ForwardMode.DLLM_EXTEND,
                input_ids=torch.zeros(32 * count, dtype=torch.long),
                req_pool_indices=torch.arange(count),
                req_pool_indices_cpu=torch.arange(count),
                seq_lens=lengths,
                seq_lens_cpu=lengths,
                seq_lens_sum=int(lengths.sum()),
                orig_seq_lens=lengths,
                out_cache_loc=torch.arange(32 * count),
                prefix_lens=prefix,
                extend_lens=[32] * count,
                extend_num_tokens=32 * count,
                extend_logprob_start_lens=[0] * count,
            )
            with get_context().override_server_args(device="cpu"):
                forward = ForwardBatch.init_new(
                    batch,
                    runner,
                    capture_hidden_mode=CaptureHiddenMode.NULL,
                    return_hidden_states_before_norm=False,
                )
            self.assertEqual(
                list(zip(forward.rids, forward.dllm_sampling_seeds)),
                [row[:2] for row in rows],
            )

    def test_native_seed_metadata_is_additive_and_sigma_only(self):
        obj = GenerateReqInput(
            input_ids=[1], rid="request", sampling_params={"sampling_seed": 0}
        )
        out = {"id": obj.rid}
        opts = SimpleNamespace(config_value=lambda _: "SigmaDiffusion")
        TokenizerManager._add_sigma_seed(opts, out, obj)
        self.assertEqual(out, {"id": "request", "seed": 0})
        opts.config_value = lambda _: "AnotherAlgorithm"
        out = {"id": obj.rid}
        TokenizerManager._add_sigma_seed(opts, out, obj)
        self.assertEqual(out, {"id": "request"})


if __name__ == "__main__":
    unittest.main()
