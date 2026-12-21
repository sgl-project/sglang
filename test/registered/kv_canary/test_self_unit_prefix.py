from __future__ import annotations

import unittest
from types import SimpleNamespace as NS

import torch

from sglang.kernels.ops.kv_canary.consts import to_signed_int64
from sglang.kernels.ops.kvcache.physical_ids import AddressError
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
        verify, write = ws.verify_plans[0], ws.write_plans[0]
        plan = ws.plan_input
        plan.req_pool_indices.zero_()
        plan.prefix_lens.zero_()
        plan.extend_seq_lens.zero_()
        plan.prefix_lens[0] = 2
        plan.extend_seq_lens[0] = 1
        launch_plan_offsets_kernel(
            req_pool_indices=plan.req_pool_indices,
            prefix_lens=plan.prefix_lens,
            extend_seq_lens=plan.extend_seq_lens,
            table_shape=(3, 4),
            out_verify_offsets_scratch=verify.offsets,
            out_write_offsets=write.write_offsets,
            out_write_seed_slot_indices=write.write_seed_slot_indices,
            out_verify_num_valid=verify.verify_num_valid,
            out_verify_enable=verify.enable,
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

    def test_incomplete_address_is_not_a_hash(self):
        """A rejected lane may have no cached entries to report through HEAD."""
        with self.assertRaisesRegex(RuntimeError, "incomplete .*address_error=STORE"):
            self.consume([-3, int(AddressError.STORE)])
        self.assertEqual(self.check.counters[1]["incomplete"], 1)
        self.step.consumed = False
        with self.assertRaises(RuntimeError) as raised:
            self.consume([3, int(AddressError.STORE)])
        self.assertIn("mismatched", str(raised.exception))
        self.assertNotIn("address_error=", str(raised.exception))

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
            [([44], None), ([44, 55, 66], None), ([44, 55, 66], 3)]
        ):
            req = NS(**vars(self.req))
            req.output_ids = [33] + run
            req.finished_len = cut
            reqs.append(req)
            ids = [11, 22, 33, 44, 55]
            observations.append([5] + [pair(ids[:n])[1] for n in range(2, 6)])
        step = PrefixStep(
            1, 4, (-1,) * 3, (0,) * 3, speculative=True, output_starts=(1, 1, 1)
        )
        payload = PrefixObservation(step, torch.tensor([observations, observations]))
        self.check.consume(
            NS(prefix_step=step, launched_reqs=reqs),
            NS(prefix_observation=payload, accept_lens_cpu=[1, 3, 3]),
        )
        self.assertEqual([r.canary_prefix.length for r in reqs], [3, 5, 4])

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


if __name__ == "__main__":
    unittest.main()
