from __future__ import annotations

import unittest
from types import SimpleNamespace as NS

import torch

from sglang.kernels.ops.kv_canary.consts import to_signed_int64
from sglang.srt.kv_canary.prefix import (
    ExpectedPrefix,
    PrefixChecker,
    PrefixObservation,
    PrefixStep,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=15, suite="extra-a-test-1-gpu-small-amd")


def pair(ids):
    return [len(ids), to_signed_int64(ExpectedPrefix().through(ids, [], len(ids)))]


class TestPrefix(CustomTestCase):
    def setUp(self):
        self.manager = NS(num_prefix_bands=2, config=NS(mode="raise"))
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
        self.step = PrefixStep(1, 4, (3,), (0,))
        self.batch = NS(prefix_step=self.step, launched_reqs=(self.req,))
        self.good = pair([11, 22, 33])

    def consume(self, row):
        result = NS(
            prefix_observation=PrefixObservation(
                self.step, torch.tensor([[self.good], [row]])
            )
        )
        self.check.consume(self.batch, result)

    def test_drain_counts_a_dropped_result_once_per_band(self):
        self.manager.prefix_generation = 4
        self.batch.forward_mode = NS(is_prebuilt=lambda: False, is_idle=lambda: False)
        self.batch.spec_algorithm = NS(is_none=lambda: True)
        self.batch.forward_iter = 1
        self.batch.seq_lens_cpu = torch.tensor([3])
        self.step = self.batch.prefix_step = self.check.launch(self.batch)
        self.consume(self.good)
        self.check.drain()
        self.batch.forward_iter = 2
        self.check.launch(self.batch)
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

    def test_snapshot_reuse_and_delayed_commit(self):
        scratch = torch.tensor([[self.good], [self.good]])
        self.manager.prefix_result = lambda *_: scratch
        payload = self.check.capture(self.step, async_copy=False)
        scratch.zero_()
        self.check.consume(self.batch, NS(prefix_observation=payload))
        self.assertEqual(self.req.canary_prefix.length, 3)
        with self.assertRaisesRegex(RuntimeError, "duplicate"):
            self.consume(self.good)

    def test_coherent_substitution_and_wrong_end(self):
        for bad in (pair([11, 99, 33]), [2, self.good[1]], pair([11, 22])):
            self.step.consumed = False
            with self.assertRaisesRegex(RuntimeError, "mismatched"):
                self.consume(bad)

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
            self.step.consumed = False
            with self.assertRaisesRegex(RuntimeError, reason):
                self.consume([tag, -1])
        self.step.consumed = False
        with self.assertRaisesRegex(RuntimeError, "missing"):
            self.check.consume(self.batch, NS(prefix_observation=None))
        self.assertEqual(self.check.counters[1]["missing"], 3)

    def test_log_mode_counts_independent_bands_and_ignores_cancelled_work(self):
        from sglang.srt.managers.req_types import FINISH_ABORT

        self.manager.config.mode = "log"
        with self.assertLogs("sglang.srt.kv_canary.prefix", level="ERROR") as seen:
            self.consume([-3, 0])
        self.assertIn("incomplete", seen.output[0])
        self.assertEqual(self.check.counters[0]["matched"], 1)
        self.assertEqual(self.check.counters[1]["incomplete"], 1)
        self.req.finished_reason = FINISH_ABORT()
        self.step.consumed = False
        self.check.consume(self.batch, NS(prefix_observation=None))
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

        self.step.consumed = False
        with self.assertLogs("sglang.srt.kv_canary.prefix", level="ERROR") as bad:
            self.consume([3, self.good[1] ^ 1])
        with self.assertRaises(AssertionError):
            assert_no_violation_in_log("\n".join(bad.output))

    def test_other_step_and_reordered_lanes_are_detected(self):
        other = PrefixStep(2, 5, (3,), (0,))
        with self.assertRaisesRegex(RuntimeError, "unexpected result"):
            self.check.consume(
                self.batch,
                NS(
                    prefix_observation=PrefixObservation(
                        other, torch.tensor([[self.good]] * 2)
                    )
                ),
            )
        req = NS(**vars(self.req))
        req.rid = "b"
        req.origin_input_ids = [22, 11]
        step = PrefixStep(2, 5, (3, 3), (0, 0))
        swapped = torch.tensor([[pair([22, 11, 33]), self.good]] * 2)
        with self.assertRaisesRegex(RuntimeError, "mismatched"):
            self.check.consume(
                NS(prefix_step=step, launched_reqs=(self.req, req)),
                NS(prefix_observation=PrefixObservation(step, swapped)),
            )
        for c in self.check.counters:
            self.assertEqual(c["mismatched"], 2)

    def test_mixed_acceptance_and_terminal_cut(self):
        # Width three. Each prior output is the root of this verify. The
        # rejected suffix and the new bonus must not be counted as inputs.
        reqs = []
        observations = []
        for i, (run, cut) in enumerate(
            [([44], None), ([44, 55, 66], None), ([44, 55, 66], 3), ([44], 1)]
        ):
            req = NS(**vars(self.req))
            req.output_ids = [33] + run
            req.finished_len = cut
            reqs.append(req)
            ids = [11, 22, 33, 44, 55]
            observations.append([5] + [pair(ids[:n])[1] for n in range(2, 6)])
        step = PrefixStep(
            1, 4, (-1,) * 4, (0,) * 4, speculative=True, output_starts=(1, 1, 1, 1)
        )
        payload = PrefixObservation(step, torch.tensor([observations, observations]))
        self.check.consume(
            NS(prefix_step=step, launched_reqs=reqs),
            NS(prefix_observation=payload, accept_lens_cpu=[1, 3, 3, 1]),
        )
        self.assertEqual([r.canary_prefix.length for r in reqs], [3, 5, 4, 2])

    def test_cancel_and_rewind(self):
        self.req.retraction_count = 1
        self.consume([-2, 0])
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


if __name__ == "__main__":
    unittest.main()
