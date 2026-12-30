from __future__ import annotations

import unittest
from copy import copy
from functools import partial
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, Mock

import torch

from sglang.kernels.ops.kv_canary.consts import to_signed_int64
from sglang.srt.kv_canary.prefix import ExpectedPrefix, PrefixChecker, PrefixObservation
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=15, suite="extra-a-test-1-gpu-small-amd")


def pair(ids):
    return [len(ids), to_signed_int64(ExpectedPrefix().through(ids, [], len(ids)))]


class TestPrefix(CustomTestCase):
    def setUp(self):
        self.manager = NS(
            num_prefix_bands=2, config=NS(mode="raise"), prefix_generation=0
        )
        self.check = PrefixChecker(self.manager, (0, 0))
        self.req = NS(
            rid="a",
            origin_input_ids=[11, 22],
            output_ids=[33, 44],
            is_retracted=False,
            retraction_count=0,
            finished_reason=None,
            input_embeds=None,
            canary_prefix=None,
        )
        self.good = pair([11, 22, 33])

    def tearDown(self):
        self.assertEqual(self.check._pending_lanes, 0)

    def launch(self, *reqs, mode=ForwardMode.DECODE, spec=SpeculativeAlgorithm.NONE):
        reqs = reqs or (self.req,)
        batch = NS(
            launched_reqs=reqs,
            forward_mode=mode,
            spec_algorithm=spec,
            forward_iter=self.manager.prefix_generation + 1,
            seq_lens_cpu=torch.full((len(reqs),), 3),
        )
        batch.prefix_step = self.check.launch(batch)
        self.manager.prefix_generation += 1
        return batch

    def consume(self, row):
        batch = self.launch()
        pairs = torch.tensor([[self.good], [row]])
        result = NS(prefix_observation=PrefixObservation(batch.prefix_step, pairs))
        self.check.consume(batch, result)

    def test_drain_counts_a_dropped_result_once_per_band(self):
        self.consume(self.good)
        self.check.drain()
        self.launch()
        with self.assertRaisesRegex(RuntimeError, "missing 1 launched"):
            self.check.drain()
        self.check.drain()
        for counts in self.check.counters:
            self.assertEqual(counts["expected"], 2)
            self.assertEqual(counts["matched"], 1)
            self.assertEqual(counts["missing"], 1)

    def test_embedding_only_has_no_token_ground_truth(self):
        self.req.input_embeds = object()
        self.consume(self.good)
        for counts in self.check.counters:
            self.assertEqual(counts["unverifiable"], 1)
            self.assertEqual(counts["matched"], 0)

    def test_packed_prompt_matches_scalar_across_chunks(self):
        from array import array

        prompt = array("q", [0, (1 << 52) + 17, -1, -(1 << 63)] * 123)
        cursor = ExpectedPrefix()
        for n in (0, 7, 256, 492, 493, 89):
            actual = cursor.through(prompt, [77], n)
            self.assertEqual(actual, ExpectedPrefix().through(list(prompt), [77], n))
        prompt.append(123)  # no buffer may be retained by the native loop

    def test_missing_capture_is_not_retried(self):
        batch = self.launch()
        self.manager.prefix_result = Mock(return_value=None)
        result = NS(prefix_observation=None)
        for async_copy in (False, True):
            self.check.on_result_ready(batch, result, async_copy=async_copy)
        self.manager.prefix_result.assert_called_once_with(0, 1)
        with self.assertRaisesRegex(RuntimeError, "missing"):
            self.check.consume(batch, result)
        with self.assertRaisesRegex(RuntimeError, "duplicate"):
            self.check.consume(batch, result)

    def test_excluded_step_skips_capture(self):
        batch = self.launch(mode=ForwardMode.PREBUILT)
        self.assertIsNone(batch.prefix_step)
        self.manager.prefix_result = Mock()
        self.check.on_result_ready(batch, NS(), async_copy=False)
        self.manager.prefix_result.assert_not_called()

    def test_scheduler_captures_once_before_result_transfer(self):
        from sglang.srt.managers.schedule_batch import ScheduleBatch
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.managers.utils import GenerationBatchResult

        self.req.inflight_steps = 0
        scratch = torch.empty((2, 2, 2), dtype=torch.int64, device="cuda")
        self.manager.prefix_result = Mock(return_value=scratch[:, :1])
        stream = torch.cuda.current_stream()
        copy_stream = torch.cuda.Stream()
        scheduler = MagicMock(
            _prefix_checker=self.check,
            forward_ct=0,
            forward_sleep_time=None,
            scheduler_stage_metrics=None,
            token_to_kv_pool_allocator=None,
            is_generation=True,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            enable_unified_memory=False,
            enable_unified_cache_external_linker=False,
            enable_lora=False,
            uocr_runtime=None,
            _confidence_budget_prepare=None,
            schedule_stream=stream,
            forward_stream=stream,
            copy_stream=copy_stream,
            copy_stream_ctx=torch.cuda.stream(copy_stream),
            _fwd_to_copy_event=None,
            enable_async_d2h_copy=False,
            _d2h_pinned_ring=None,
        )
        scheduler._on_step_launch = partial(Scheduler._on_step_launch, scheduler)
        scheduler._copy_result_to_cpu = partial(
            Scheduler._copy_result_to_cpu, scheduler
        )
        scheduler._next_copy_done_event.side_effect = torch.cuda.Event
        scheduler.resolve_forward_inputs.return_value = False
        for overlap, pp in ((True, 1), (False, 1), (False, 2)):
            with (
                self.subTest(overlap=overlap, pp=pp),
                get_context().override_server_args(
                    kv_canary="raise", disable_overlap_schedule=not overlap, pp_size=pp
                ),
            ):
                pending = []
                self.manager.prefix_result.reset_mock()
                for end in (3, 4):
                    batch = ScheduleBatch(
                        reqs=[self.req],
                        forward_mode=ForwardMode.DECODE,
                        spec_algorithm=SpeculativeAlgorithm.NONE,
                        seq_lens_cpu=torch.tensor([end]),
                        seq_lens=torch.tensor([end], device="cuda"),
                    )
                    scratch[:, 0] = torch.tensor(
                        pair([11, 22, 33, 44][:end]), device="cuda"
                    )
                    scheduler.active_worker.forward_batch_generation.return_value = (
                        GenerationBatchResult(
                            next_token_ids=torch.tensor([44], device="cuda")
                            if pp == 1
                            else None
                        )
                    )
                    result = Scheduler.run_batch(scheduler, batch)
                    self.assertEqual(result.copy_done is not None, overlap)
                    self.assertEqual(
                        result.prefix_observation.pairs.is_cpu, overlap or pp > 1
                    )
                    pending.append((batch, result))
                scratch.zero_()
                self.assertEqual(self.manager.prefix_result.call_count, 2)
                for batch, result in pending:
                    (result.copy_done if overlap else stream).synchronize()
                    Scheduler._on_step_processed(scheduler, batch, result)
                self.check.drain()
        for counts in self.check.counters:
            self.assertEqual(counts["matched"], 6)

    def test_coherent_substitution_and_wrong_end(self):
        for bad, reason in (
            (pair([11, 99, 33]), "digest_mismatch"),
            ([2, self.good[1]], "length_mismatch"),
            (pair([11, 22]), "length_mismatch"),
        ):
            with self.assertRaisesRegex(RuntimeError, reason):
                self.consume(bad)
        self.assertEqual(self.check.counters[1]["mismatched"], 3)

    def test_zeroed_live_selector_is_padding_on_device_and_protocol_error_on_host(self):
        from sglang.kernels.ops.kv_canary.plan.offsets_kernel import (
            launch_plan_offsets_kernel,
        )
        from sglang.srt.kv_canary.single_forward_manager.data import ForwardWorkspace

        ws = ForwardWorkspace.allocate(
            num_bands=1,
            verify_capacity=8,
            write_req_capacity=2,
            write_entry_capacity=2,
            device=torch.device("cuda"),
        )
        write = ws.write_plans[0]
        ws.req_pool_indices.zero_()
        ws.prefix_lens.zero_()
        ws.extend_seq_lens.zero_()
        ws.prefix_lens[0] = 2
        ws.extend_seq_lens[0] = 1
        launch_plan_offsets_kernel(
            req_pool_indices=ws.req_pool_indices,
            prefix_lens=ws.prefix_lens,
            extend_seq_lens=ws.extend_seq_lens,
            table_shape=(3, 4),
            out_verify_offsets_scratch=ws.offsets[0],
            out_write_offsets=write.write_offsets,
            out_write_seed_slot_indices=write.write_seed_slot_indices,
            out_verify_num_valid=ws.verify_num_valid[0],
            out_verify_enable=ws.enable[0],
            out_write_num_valid_reqs=write.write_num_valid_reqs,
            swa_window_size=0,
            verify_capacity=8,
            observations=write.observations,
            num_tokens=1,
        )
        # Lane 1 is actual padding. Only lane 0 was promised to the scheduler.
        self.assertEqual(write.observations[:, 0].tolist(), [-1, -1])
        with self.assertRaisesRegex(RuntimeError, "protocol"):
            self.consume(write.observations[0].tolist())
        self.assertEqual(self.check.counters[1]["protocol"], 1)

    def test_missing_incomplete_padding(self):
        for tag, reason in [
            (-1, "protocol"),
            (-2, "missing"),
            (-4, "missing"),
            (-3, "incomplete"),
            (-7, "protocol"),
        ]:
            with self.assertRaisesRegex(RuntimeError, reason):
                self.consume([tag, -1])
        self.assertEqual(self.check.counters[1]["missing"], 2)

    def test_log_mode_counts_independent_bands_and_ignores_cancelled_work(self):
        from sglang.srt.managers.req_types import FINISH_ABORT

        self.manager.config.mode = "log"
        with self.assertLogs("sglang.srt.kv_canary.prefix", level="ERROR") as seen:
            self.consume([-3, 0])
        self.assertIn("incomplete", seen.output[0])
        self.assertEqual(self.check.counters[0]["matched"], 1)
        self.assertEqual(self.check.counters[1]["incomplete"], 1)
        batch = self.launch()
        self.req.finished_reason = FINISH_ABORT()
        self.check.consume(batch, None)
        for c in self.check.counters:
            self.assertEqual(c["cancelled"], 1)
            self.assertEqual(c["expected"], 2)

    def test_clean_log_assertion_rejects_prefix_errors_and_accepts_summary(self):
        from sglang.test.kv_canary.violation_log_utils import (
            assert_no_violation_in_log,
        )

        self.manager.config.mode = "log"
        with self.assertLogs("sglang.srt.kv_canary.prefix", level="INFO") as healthy:
            self.consume(self.good)
        assert_no_violation_in_log("\n".join(healthy.output))

        with self.assertLogs("sglang.srt.kv_canary.prefix", level="ERROR") as bad:
            self.consume([3, self.good[1] ^ 1])
        with self.assertRaises(AssertionError):
            assert_no_violation_in_log("\n".join(bad.output))

    def test_malformed_result_counts_each_launched_lane_once(self):
        self.manager.config.mode = "log"
        for issue in ("lane count", "shape", "wrong step"):
            with self.subTest(issue=issue):
                batch = self.launch(self.req, copy(self.req))
                obs = PrefixObservation(
                    batch.prefix_step, torch.tensor([[self.good] * 2] * 2)
                )
                if issue == "lane count":
                    batch.launched_reqs = (self.req,)
                elif issue == "shape":
                    obs.pairs = obs.pairs[:, :1]
                else:
                    obs.step = copy(obs.step)  # Same fields, different identity.
                with self.assertLogs(
                    "sglang.srt.kv_canary.prefix", level="ERROR"
                ) as logs:
                    self.check.consume(batch, NS(prefix_observation=obs))
                self.assertEqual(len(logs.output), 1)
                self.assertIn(issue, logs.output[0])
        for counts in self.check.counters:
            self.assertEqual(counts, {"expected": 6, "protocol": 6})

    def test_reordered_lanes_are_detected(self):
        req = copy(self.req)
        req.rid = "b"
        req.origin_input_ids = [22, 11]
        batch = self.launch(self.req, req)
        swapped = torch.tensor([[pair([22, 11, 33]), self.good]] * 2)
        result = NS(prefix_observation=PrefixObservation(batch.prefix_step, swapped))
        with self.assertRaisesRegex(RuntimeError, "digest_mismatch"):
            self.check.consume(batch, result)
        for counts in self.check.counters:
            self.assertEqual(counts["mismatched"], 2)

    def _resolve_verify(self, batch, accept_lens):
        from dataclasses import fields

        from sglang.srt.managers.scheduler_components.batch_result_processor import (
            SchedulerBatchResultProcessor,
        )
        from sglang.srt.managers.utils import GenerationBatchResult

        kwargs = dict.fromkeys(f.name for f in fields(SchedulerBatchResultProcessor))
        kwargs["still_in_batch"] = lambda req: not req.is_retracted
        processor = SchedulerBatchResultProcessor(**kwargs)
        batch.reqs = batch.launched_reqs
        # Under overlap the previous sample can arrive after this launch.
        for req in batch.reqs:
            if not req.is_retracted:
                req.output_ids.append(33)
        # The last sample (66) has no KV. Both bands saw the same verify inputs.
        ids = self.req.origin_input_ids + [33, 44, 55]
        row = [5] + [pair(ids[:n])[1] for n in range(2, 6)]
        result = GenerationBatchResult(
            next_token_ids=torch.tensor([44, 55, 66] * len(batch.reqs)),
            accept_lens=torch.tensor(accept_lens),
            speculative_num_draft_tokens=3,
            prefix_observation=PrefixObservation(
                batch.prefix_step, torch.tensor([[row] * len(batch.reqs)] * 2)
            ),
        )
        runs = processor.resolve_output_ids(result, batch)
        for req, run in zip(batch.reqs, runs, strict=True):
            if not req.is_retracted:
                req.output_ids.extend(run)
        # Early output and retirement must use the same pre-commit lengths.
        self.assertIs(processor.resolve_output_ids(result, batch), runs)
        return result

    def test_mixed_acceptance_and_terminal_cut(self):
        reqs = [copy(self.req) for _ in range(5)]
        for req in reqs:
            req.output_ids = []
            req.grammar = None
        batch = self.launch(*reqs, spec=SpeculativeAlgorithm.EAGLE)
        reqs[-1].is_retracted = True
        result = self._resolve_verify(batch, [1, 3, 3, 1, 1])
        self.assertEqual(batch.prefix_step.output_starts, (1, 1, 1, 1, -1))
        for req, cut in zip(reqs, (None, None, 3, 1, None), strict=True):
            req.finished_len = cut
        self.check.consume(batch, result)
        self.assertEqual([r.canary_prefix.length for r in reqs[:-1]], [3, 5, 4, 2])
        self.assertEqual(self.check.counters[0]["cancelled"], 1)

    def test_streaming_verify_checks_last_retained_input(self):
        from array import array
        from itertools import product
        from unittest.mock import patch

        from sglang.srt.managers.req import Req
        from sglang.srt.sampling.sampling_params import SamplingParams
        from sglang.srt.session import streaming_session as sessions

        cases = (
            ("length", 3, None, 5),
            ("stop", 8, 55, 5),
            ("grammar", 8, None, 4),
            ("bonus", 4, None, 5),
        )
        for (reason, limit, stop, end), corrupt in product(cases, (False, True)):
            with (
                self.subTest(reason=reason, corrupt=corrupt),
                get_context().override_server_args(page_size=1),
            ):
                params = SamplingParams(
                    max_new_tokens=limit, stop_token_ids=[stop] if stop else None
                )
                params.normalize(None)
                req = Req(
                    "a",
                    "",
                    array("q", self.req.origin_input_ids),
                    params,
                    vocab_size=128,
                )
                batch = self.launch(req, spec=SpeculativeAlgorithm.EAGLE)
                if reason == "grammar":
                    req.grammar = Mock()
                    req.grammar.is_terminated.side_effect = [False, True, True]
                result = self._resolve_verify(batch, [3])
                self.assertEqual(result.grammar_rejected_rows, [False])
                run = result.output_ids[0]
                req.kv.set_row_len(2 + len(run))
                req.update_finish_state(new_accepted_len=len(run))
                self.assertTrue(req.finished())
                req.session = NS(streaming=True, session_id="a", finish_req=Mock())
                sessions_cache = sessions.StreamingSession(
                    NS(page_size=1, req_to_token_pool=None)
                )
                sessions_cache.slots["a"] = sessions.SessionSlot(kv=req.kv)
                with (
                    patch.object(
                        sessions, "trims_inflight_sampled_tail", return_value=False
                    ),
                    patch.object(sessions_cache, "_storage", return_value=Mock()),
                ):
                    self.assertTrue(sessions_cache.try_cache_finished_req(req))
                self.assertEqual(sessions_cache.slots["a"].kv.kv_committed_len, end)
                if corrupt:
                    result.prefix_observation.pairs[1, 0, end - 1] ^= 1
                    with self.assertRaisesRegex(
                        RuntimeError, f"digest_mismatch.*expected_end={end}"
                    ):
                        self.check.consume(batch, result)
                else:
                    self.check.consume(batch, result)
                    self.assertEqual(req.canary_prefix.length, end)

    def test_cancel_and_rewind(self):
        batch = self.launch()
        self.req.retraction_count += 1
        self.check.consume(batch, None)
        self.assertEqual(self.check.counters[0]["cancelled"], 1)
        cursor = ExpectedPrefix()
        cursor.through([11, 22], [33, 44], 4)
        self.assertEqual(
            cursor.through([11, 22], [33], 3),
            ExpectedPrefix().through([11, 22, 33], [], 3),
        )
        self.assertIsNone(cursor.through([], [], 1))

    def test_write_ref_observation_transitions_match_cuda(self):
        """All three -> OBS_INCOMPLETE transitions zero obs[1]; an already-incomplete
        lane skips observation updates without skipping label writes."""
        from sglang.kernels.ops.kv_canary import consts
        from sglang.kernels.ops.kv_canary.verify import (
            CanaryLaunchTag,
            VerifyOrWriteContext,
        )
        from sglang.kernels.ops.kv_canary.write import WritePlan
        from sglang.kernels.ops.kv_canary.write_ref import (
            launch_canary_write_kernel_torch_reference,
        )
        from sglang.test.kernels.kv_canary._canary_helpers import (
            FakeViolationLog,
            make_canary_buf,
        )

        def run(obs_init, *, seed, slots, seal, write_assert=False):
            buf = make_canary_buf(num_slots=8, device="cpu")
            obs = torch.tensor([obs_init], dtype=torch.int64)
            plan = WritePlan(
                write_offsets=torch.tensor([0, len(slots)], dtype=torch.int64),
                write_seed_slot_indices=torch.tensor([seed], dtype=torch.int64),
                write_num_valid_reqs=torch.tensor([1], dtype=torch.int32),
                observations=obs,
                prefix_lens=torch.tensor([0], dtype=torch.int64),
            )
            log = FakeViolationLog.allocate(capacity=4, device="cpu")
            ctx = VerifyOrWriteContext(
                canary_buf=buf,
                kernel_kind=CanaryLaunchTag.TAIL_FULL
                if seal
                else CanaryLaunchTag.HEAD_FULL,
                violation_ring=log.ring,
                violation_write_index=log.write_index,
                slot_run_counter=log.slot_run_counter,
                kernel_run_counter=log.kernel_run_counter,
                enable_chain_position_assert=log.enable_chain_position_assert,
                real_kv_sources=(),
                real_kv_hash_mode=consts.RealKvHashMode.NONE,
            )
            tokens = torch.arange(10, 10 + len(slots), dtype=torch.int64)
            pos = torch.arange(len(slots), dtype=torch.int64)
            launch_canary_write_kernel_torch_reference(
                context=ctx,
                plan=plan,
                input_ids=tokens,
                positions=pos,
                out_cache_loc=torch.tensor(slots, dtype=torch.int64),
                enable_write_input_assert=write_assert,
                expected_input_tokens=tokens + 1 if write_assert else None,
                expected_input_positions=pos if write_assert else None,
                seal=seal,
            )
            return obs[0].tolist(), buf.view(torch.int64)

        # 1. Missing seed zeros obs[1].
        out, _ = run(
            [consts.OBS_PLANNED, 999], seed=consts.UNBOUND_ROW, slots=[1], seal=False
        )
        self.assertEqual(out, [consts.OBS_INCOMPLETE, 0])
        # 2. Changed seed on seal zeros obs[1].
        out, _ = run([consts.OBS_STAMPED, 999], seed=-1, slots=[1], seal=True)
        self.assertEqual(out, [consts.OBS_INCOMPLETE, 0])
        # 3. Skipped entry zeros obs[1].
        out, _ = run([consts.OBS_PLANNED, 999], seed=-1, slots=[1, -1], seal=False)
        self.assertEqual(out, [consts.OBS_INCOMPLETE, 0])
        # 4. Already OBS_INCOMPLETE keeps obs unchanged while still stamping label writes.
        out, fields = run([consts.OBS_INCOMPLETE, 77], seed=-1, slots=[2], seal=False)
        self.assertEqual(out, [consts.OBS_INCOMPLETE, 77])
        self.assertEqual(int(fields[2, consts.CANARY_FIELD_TOKEN].item()), 10)
        # 5. Violation during HEAD does not clobber obs state variable.
        out, _ = run(
            [consts.OBS_PLANNED, 0], seed=-1, slots=[3], seal=False, write_assert=True
        )
        self.assertEqual(out[0], consts.OBS_STAMPED)

    def test_draft_workspace_omits_prefix_observations(self):
        from sglang.srt.kv_canary.single_forward_manager.data import ForwardWorkspace

        draft = ForwardWorkspace.allocate(
            num_bands=2,
            verify_capacity=8,
            write_req_capacity=4,
            write_entry_capacity=4,
            observe_prefix=False,
            device=torch.device("cpu"),
        )
        self.assertIsNone(draft.observations)
        self.assertTrue(all(p.observations is None for p in draft.write_plans))
        target_bytes = ForwardWorkspace.allocation_bytes(
            num_bands=2,
            write_req_capacity=4,
            write_entry_capacity=4,
            history_capacity=0,
            enable_write_input_assert=False,
            enable_info=False,
            observe_prefix=True,
        )
        draft_bytes = ForwardWorkspace.allocation_bytes(
            num_bands=2,
            write_req_capacity=4,
            write_entry_capacity=4,
            history_capacity=0,
            enable_write_input_assert=False,
            enable_info=False,
            observe_prefix=False,
        )
        self.assertEqual(target_bytes - draft_bytes, 2 * 2 * 4 * 8)

    def test_prefix_result_gathers_candidate_hashes_across_all_label_layouts(self):
        """Speculative candidate hash gather works on flat, strided S=1, packed
        paged S=4, and gapped paged S=4 label views."""
        from sglang.kernels.ops.kv_canary.consts import CANARY_FIELD_PREV_HASH
        from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
        from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind

        # 8 logical slots across 4 distinct physical layouts.
        base_vals = [100 + i for i in range(8)]
        flat = torch.zeros((8, 32), dtype=torch.uint8)
        flat.view(torch.int64)[:, CANARY_FIELD_PREV_HASH] = torch.tensor(base_vals)

        strided_backing = torch.zeros((8, 64), dtype=torch.uint8)
        strided = strided_backing[:, :32]
        strided.view(torch.int64)[:, CANARY_FIELD_PREV_HASH] = torch.tensor(base_vals)

        packed = torch.zeros((2, 4, 32), dtype=torch.uint8)
        packed.view(torch.int64)[:, :, CANARY_FIELD_PREV_HASH] = torch.tensor(
            base_vals
        ).view(2, 4)

        gapped_backing = torch.zeros((2, 4 * 32 + 32), dtype=torch.uint8)
        gapped = gapped_backing[:, : 4 * 32].as_strided((2, 4, 32), (160, 32, 1))
        gapped.view(torch.int64)[:, :, CANARY_FIELD_PREV_HASH] = torch.tensor(
            base_vals
        ).view(2, 4)

        for name, labels in (
            ("flat", flat),
            ("strided_s1", strided),
            ("packed_paged", packed),
            ("gapped_paged", gapped),
        ):
            with self.subTest(layout=name):
                mgr = NS(
                    prefix_generation=5,
                    _candidate_width=2,
                    _bands=(
                        CanaryBand(
                            kind=PoolKind.FULL,
                            labels=labels,
                            real_kv_sources=(),
                            kv_token_id_vs_position_offset=0,
                        ),
                    ),
                    _workspace=NS(
                        observations=torch.tensor(
                            [[[4, 999], [6, 888]]], dtype=torch.int64
                        ),
                        write_rows=(torch.tensor([1, 5, 3, 7], dtype=torch.int64),),
                    ),
                )
                out = CanaryManager.prefix_result(mgr, before=4, lanes=2)
                self.assertEqual(
                    out.tolist(),
                    [[[4, 101, 105, 999], [6, 103, 107, 888]]],
                )


class TestBeamAdmission(CustomTestCase):
    def test_reject_before_allocating_a_group(self):
        from array import array

        from sglang.srt.beam_search.coordinator import BeamCoordinator
        from sglang.srt.managers.req import Req
        from sglang.srt.sampling.sampling_params import SamplingParams

        for mode in ("log", "raise", "none"):
            with (
                self.subTest(kv_canary=mode),
                get_context().override_server_args(kv_canary=mode, page_size=1),
            ):
                coord = BeamCoordinator(
                    model_config=Mock(
                        is_encoder_decoder=False,
                        vocab_size=128,
                        hf_config=NS(),
                        is_draft_model=False,
                    ),
                    spec_algorithm=SpeculativeAlgorithm.NONE,
                    dllm_enabled=False,
                    max_req_len=64,
                    req_to_token_pool=NS(size=16, device=torch.device("cpu")),
                    token_to_kv_pool_allocator=None,
                    tree_cache=NS(
                        supports_swa=lambda: False, supports_mamba=lambda: False
                    ),
                    future_map=None,
                )
                params = SamplingParams(beam_width=2, max_new_tokens=4)
                req = Req("beam", "", array("q", [1, 2, 3]), params)
                recv = NS(
                    session_params=None,
                    return_logprob=False,
                    return_hidden_states=False,
                    return_sampling_logprobs=False,
                    return_routed_experts=False,
                )
                error = coord.validate_and_init(req, recv)
                if mode == "none":
                    self.assertIsNone(error)
                    self.assertIsNotNone(req.beam_group)
                else:
                    self.assertIn("kv-canary", error)
                    self.assertIsNone(req.beam_group)
                    self.assertEqual(coord._num_live_groups, 0)


class TestMixedSpeculativeEndBinding(CustomTestCase):
    """P1-05: Mixed speculative batches defer lane-end binding until after
    resolve_forward_inputs / resolve_mixed_spec_tails updates decode tails."""

    def _make_future_map(self, *, published_len: int, bonus_token: int):
        from sglang.srt.managers.overlap_utils import FutureMap
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        pool = NS(req_to_token=torch.arange(8 * 32, dtype=torch.int32).view(8, 32))
        fm = FutureMap(torch.device("cpu"), SpeculativeAlgorithm.EAGLE, pool)
        fm.new_seq_lens_buf[3] = published_len
        fm.output_tokens_buf[3] = bonus_token
        return fm

    def _make_mixed_batch(
        self,
        *,
        prefill_tokens: list[int],
        decode_prompt: list[int],
        decode_outputs: list[int],
        stale_decode_len: int,
        seq_lens_cpu_mode: str = "full",
        iteration: int = 1,
    ):
        req_p = NS(
            rid="prefill",
            origin_input_ids=list(prefill_tokens),
            output_ids=[],
            is_retracted=False,
            retraction_count=0,
            finished_reason=None,
            input_embeds=None,
            canary_prefix=None,
        )
        req_d = NS(
            rid="decode",
            origin_input_ids=list(decode_prompt),
            output_ids=list(decode_outputs),
            is_retracted=False,
            retraction_count=0,
            finished_reason=None,
            input_embeds=None,
            canary_prefix=None,
        )
        p_len = len(prefill_tokens)
        if seq_lens_cpu_mode == "full":
            seq_lens_cpu = torch.tensor([p_len, stale_decode_len], dtype=torch.int64)
        elif seq_lens_cpu_mode == "partial":
            seq_lens_cpu = torch.tensor([stale_decode_len], dtype=torch.int64)
        elif seq_lens_cpu_mode == "none":
            seq_lens_cpu = None
        else:
            raise ValueError(seq_lens_cpu_mode)
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        batch = NS(
            device=torch.device("cpu"),
            launched_reqs=(req_p, req_d),
            forward_mode=NS(
                is_prebuilt=lambda: False,
                is_idle=lambda: False,
                is_decode=lambda: False,
            ),
            spec_algorithm=SpeculativeAlgorithm.EAGLE,
            spec_info=None,
            forward_iter=iteration,
            seq_lens=torch.tensor([p_len, stale_decode_len], dtype=torch.int64),
            seq_lens_cpu=seq_lens_cpu,
            seq_lens_sum=p_len + stale_decode_len,
            out_cache_loc=torch.zeros(p_len + 1, dtype=torch.int64),
            prefix_lens=[0, stale_decode_len - 1],
            extend_lens=[p_len, 1],
            prefill_input_ids_cpu=torch.tensor(prefill_tokens, dtype=torch.int64),
            mix_running_indices=torch.tensor([3], dtype=torch.int64),
            mix_running_indices_cpu=torch.tensor([3], dtype=torch.int64),
            input_ids=None,
            prefix_step=None,
        )
        return batch, req_p, req_d

    def test_overlap_mixed_spec_binds_resolved_ends_across_mirror_and_accept_modes(
        self,
    ):
        from unittest import mock

        from sglang.srt.managers import overlap_utils

        # Exercise (3, 10) -> (3, 12) multi-accept, (3, 10) -> (3, 10) 1-token accept,
        # multi-token prefill, full CPU mirror, missing mirror, and partial mirror.
        cases = [
            ("full_multi_accept", [10, 20, 30], 9, 11, "full", True, (3, 12)),
            ("full_single_accept", [10, 20, 30], 9, 9, "full", True, (3, 10)),
            ("missing_mirror", [10, 20, 30, 40, 50], 9, 11, "none", True, (5, 12)),
            ("partial_mirror", [10, 20, 30, 40], 9, 11, "partial", True, (4, 12)),
            ("non_overlap", [10, 20, 30], 9, 11, "full", False, (3, 10)),
        ]
        for (
            name,
            prefill_toks,
            stale_prefix,
            published_len,
            mirror_mode,
            overlap,
            expected_ends,
        ) in cases:
            with self.subTest(case=name):
                mgr = NS(
                    num_prefix_bands=2,
                    config=NS(mode="raise"),
                    prefix_generation=3,
                )
                checker = PrefixChecker(mgr, (0, 0))
                decode_prompt = list(range(100, 106))  # 6 prompt tokens
                decode_outputs = list(range(200, 207))  # up to 13 total tokens
                batch, req_p, req_d = self._make_mixed_batch(
                    prefill_tokens=prefill_toks,
                    decode_prompt=decode_prompt,
                    decode_outputs=decode_outputs,
                    stale_decode_len=stale_prefix + 1,
                    seq_lens_cpu_mode=mirror_mode,
                )
                # Launch reserves step once without freezing stale ends.
                batch.prefix_step = checker.launch(batch)
                self.assertTrue(batch.prefix_step.ends_pending)
                self.assertEqual(checker._pending_lanes, 2)

                fm = self._make_future_map(
                    published_len=published_len,
                    bonus_token=decode_outputs[published_len - len(decode_prompt)],
                )
                with mock.patch.object(
                    overlap_utils,
                    "get_schedule",
                    return_value=NS(launches_before_result=overlap),
                ):
                    overlap_utils.resolve_forward_inputs(batch, fm)
                # Resolver cleared mix_running_indices; checker kept split on step.
                self.assertIsNone(batch.mix_running_indices)
                checker.on_inputs_resolved(batch)
                # Calling a second time is a no-op and does not double-count pending.
                checker.on_inputs_resolved(batch)
                self.assertFalse(batch.prefix_step.ends_pending)
                self.assertEqual(batch.prefix_step.ends, expected_ends)
                self.assertEqual(checker._pending_lanes, 2)

                obs_p = pair(prefill_toks)
                obs_d = pair((decode_prompt + decode_outputs)[: expected_ends[1]])
                res = NS(
                    prefix_observation=PrefixObservation(
                        batch.prefix_step,
                        torch.tensor([[obs_p, obs_d], [obs_p, obs_d]]),
                    )
                )
                checker.consume(batch, res)
                checker.drain()
                for counts in checker.counters:
                    self.assertEqual(counts["matched"], 2)

    def test_wrong_end_retraction_and_invalid_metadata_diagnostics(self):
        from unittest import mock

        from sglang.srt.managers import overlap_utils

        mgr = NS(num_prefix_bands=2, config=NS(mode="raise"), prefix_generation=5)
        checker = PrefixChecker(mgr, (0, 0))

        # 1. Conflicting complete mirror vs prefix_lens + extend_lens raises.
        b_conflict, _, _ = self._make_mixed_batch(
            prefill_tokens=[1, 2, 3],
            decode_prompt=[10, 11, 12],
            decode_outputs=[20, 21],
            stale_decode_len=5,
            seq_lens_cpu_mode="full",
        )
        b_conflict.prefix_step = checker.launch(b_conflict)
        b_conflict.prefix_lens = [0, 6]  # disagrees with seq_lens_cpu [3, 5]
        with self.assertRaisesRegex(RuntimeError, "conflicting mixed prefix ends"):
            checker.on_inputs_resolved(b_conflict)

        # 2. Incomplete metadata (missing mirror AND truncated prefix_lens) raises.
        b_inc, _, _ = self._make_mixed_batch(
            prefill_tokens=[1, 2, 3],
            decode_prompt=[10, 11, 12],
            decode_outputs=[20, 21],
            stale_decode_len=5,
            seq_lens_cpu_mode="none",
        )
        b_inc.prefix_step = checker.launch(b_inc)
        b_inc.prefix_lens = [0]
        with self.assertRaisesRegex(RuntimeError, "incomplete mixed launch lengths"):
            checker.on_inputs_resolved(b_inc)

        # 3. Retracted lane cancels cleanly while wrong observed end flags mismatch.
        checker2 = PrefixChecker(mgr, (0, 0))
        b3, req_p, req_d = self._make_mixed_batch(
            prefill_tokens=[1, 2, 3],
            decode_prompt=[10, 11, 12],
            decode_outputs=[20, 21, 22],
            stale_decode_len=4,
            seq_lens_cpu_mode="full",
        )
        b3.prefix_step = checker2.launch(b3)
        fm = self._make_future_map(published_len=5, bonus_token=22)
        with mock.patch.object(
            overlap_utils,
            "get_schedule",
            return_value=NS(launches_before_result=True),
        ):
            overlap_utils.resolve_forward_inputs(b3, fm)
        checker2.on_inputs_resolved(b3)
        self.assertEqual(b3.prefix_step.ends, (3, 6))
        req_p.retraction_count += 1  # prefill lane retracted
        wrong_d = pair([10, 11, 12, 20])  # stale end 4 instead of resolved end 6
        res = NS(
            prefix_observation=PrefixObservation(
                b3.prefix_step,
                torch.tensor([[pair([1, 2, 3]), wrong_d], [pair([1, 2, 3]), wrong_d]]),
            )
        )
        with self.assertRaisesRegex(RuntimeError, "length_mismatch"):
            checker2.consume(b3, res)
        for counts in checker2.counters:
            self.assertEqual(counts["cancelled"], 1)
            self.assertEqual(counts["mismatched"], 1)


if __name__ == "__main__":
    unittest.main()
