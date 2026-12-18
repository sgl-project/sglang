from __future__ import annotations

import unittest

import torch

from sglang.kernels.ops.kv_canary.verify import VerifyPlan
from sglang.kernels.ops.kv_canary.write import WritePlan
from sglang.srt.kv_canary.capacities import CanaryLaunchCapacities
from sglang.srt.kv_canary.expected_inputs import ExpectedInputs
from sglang.srt.kv_canary.plan_input import PlanInput
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestComputeLaunchCapacities(CustomTestCase):
    def _from_args(
        self,
        *,
        max_bs: int,
        max_seq_len: int,
        max_total_num_tokens: int | None = None,
        speculative_num_draft_tokens: int | None = 0,
    ) -> CanaryLaunchCapacities:
        """`from_args` reads the published configuration, so publish one.

        Handing it a stand-in object stopped meaning anything when the reads
        moved to the config bags: the parameter was ignored and the values
        under test came from whatever the process had published.
        """
        if max_total_num_tokens is None:
            max_total_num_tokens = max_bs * max_seq_len
        override = get_context().override_server_args(
            cuda_graph_config=CudaGraphConfig(
                decode=PhaseConfig(backend=Backend.FULL, max_bs=max_bs)
            ),
            speculative_num_draft_tokens=speculative_num_draft_tokens,
            chunked_prefill_size=None,
            max_prefill_tokens=128,
        )
        override.install()
        self.addCleanup(override.restore)
        return CanaryLaunchCapacities.from_args(
            req_to_token_pool_size=max_bs,
            max_seq_len_per_req=max_seq_len,
            pool_slot_count=max_total_num_tokens,
        )

    def test_workspace_matches_allocated_tensors(self) -> None:
        device = torch.device("cpu")
        for slots, requests, entries, groups in ((1, 1, 1, 1), (1024, 8, 128, 3)):
            with self.subTest(slots=slots, groups=groups):
                capacities = CanaryLaunchCapacities(
                    per_forward_verify_capacity=3 * slots,
                    per_forward_write_req_capacity=requests,
                    per_forward_write_entry_capacity=entries,
                )
                verify = VerifyPlan.for_forward(
                    capacity=3 * slots,
                    lanes=requests,
                    history=torch.empty(0, dtype=torch.int64),
                    history_offsets=torch.zeros(requests + 1, dtype=torch.int64),
                    token_shift=0,
                )
                write = WritePlan.allocate(write_req_capacity=requests, device=device)
                expected = ExpectedInputs.allocate(capacity=entries, device=device)
                plan = PlanInput.allocate(bs_capacity=requests, device=device)
                group_tensors = (
                    torch.empty((requests, 2), dtype=torch.int64),
                    verify.verify_slot_indices,
                    verify.offsets,
                    torch.empty(entries, dtype=torch.int64),
                    verify.verify_expected_positions,
                    verify.verify_prev_slot_indices,
                    verify.verify_num_valid,
                    verify.enable,
                    write.write_offsets,
                    write.write_seed_slot_indices,
                    write.write_num_valid_reqs,
                )
                shared_tensors = (
                    expected.tokens,
                    expected.positions,
                    plan.req_pool_indices,
                    plan.prefix_lens,
                    plan.extend_seq_lens,
                    plan.history_offsets,
                    torch.empty(requests, dtype=torch.int64),
                )
                actual_bytes = groups * sum(t.nbytes for t in group_tensors) + sum(
                    t.nbytes for t in shared_tensors
                )
                self.assertEqual(
                    capacities.per_forward_workspace_bytes(num_bands=groups),
                    actual_bytes,
                )


if __name__ == "__main__":
    unittest.main()
