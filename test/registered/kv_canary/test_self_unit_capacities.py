from __future__ import annotations

import dataclasses
import unittest

import torch

from sglang.kernels.ops.kv_canary.verify import VerifyPlan
from sglang.srt.kv_canary.capacities import (
    CanaryLaunchCapacities,
    pool_proportional_bytes,
)
from sglang.srt.kv_canary.pool_patcher.buffer_alloc import alloc_canary_buf
from sglang.srt.kv_canary.single_forward_manager.data import ForwardWorkspace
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

    def test_pool_proportional_bytes_match_what_install_allocates(self) -> None:
        """The pool is sized with room for what the canary allocates beside it
        per slot; a field added to the label rows or the verify plan without
        updating the count would leave the canary to run out of memory."""
        device = torch.device("cpu")
        for slots, window_slots, draft_slots in ((64, 0, 0), (64, 32, 64)):
            with self.subTest(window_slots=window_slots, draft_slots=draft_slots):
                capacities = self._from_args(
                    max_bs=4, max_seq_len=16, max_total_num_tokens=slots
                )
                num_bands = 1 + (window_slots > 0) + (draft_slots > 0)
                workspace = ForwardWorkspace.allocate(
                    num_bands=num_bands,
                    verify_capacity=capacities.per_forward_verify_capacity,
                    write_req_capacity=capacities.per_forward_write_req_capacity,
                    write_entry_capacity=capacities.per_forward_write_entry_capacity,
                    device=device,
                )
                labels = sum(
                    alloc_canary_buf(num_slots=n, device=device).nbytes
                    for n in (slots, window_slots, draft_slots)
                    if n
                )
                verify_plans = sum(
                    sum(t.nbytes for t in _tensors_of(plan))
                    for plan in workspace.verify_plans
                )
                self.assertEqual(
                    pool_proportional_bytes(
                        full_slots=slots,
                        window_slots=window_slots,
                        draft_slots=draft_slots,
                    ),
                    labels + verify_plans,
                )


def _tensors_of(plan: VerifyPlan) -> tuple[torch.Tensor, ...]:
    return tuple(getattr(plan, field.name) for field in dataclasses.fields(plan))


if __name__ == "__main__":
    unittest.main()
