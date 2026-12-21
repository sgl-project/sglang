from __future__ import annotations

import dataclasses
import unittest

import msgspec
import torch

from sglang.srt.kv_canary.capacities import CanaryLaunchCapacities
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

    def test_workspace_matches_allocated_tensors(self) -> None:
        device = torch.device("cpu")
        for slots, requests, entries, groups in ((1, 1, 1, 1), (1024, 8, 128, 3)):
            with self.subTest(slots=slots, groups=groups):
                capacities = CanaryLaunchCapacities(
                    per_forward_verify_capacity=3 * slots,
                    per_forward_write_req_capacity=requests,
                    per_forward_write_entry_capacity=entries,
                )
                for exact, oracle, info in (
                    (False, False, False),
                    (True, False, False),
                    (False, True, False),
                    (False, False, True),
                    (True, True, True),
                ):
                    options = dict(
                        num_bands=groups,
                        history_capacity=slots if exact else 0,
                        enable_write_input_assert=oracle,
                        enable_info=info,
                    )
                    work = ForwardWorkspace.allocate(
                        **options,
                        verify_capacity=3 * slots,
                        write_req_capacity=requests,
                        write_entry_capacity=entries,
                        device=device,
                    )
                    self.assertEqual(work.expected_inputs is not None, oracle)
                    self.assertEqual(work.last_written_rows is not None, info)
                    self.assertEqual(work.history.numel(), slots if exact else 0)
                    self.assertEqual(
                        capacities.per_forward_workspace_bytes(**options), _nbytes(work)
                    )


def _nbytes(value, seen=None) -> int:
    """The bytes of every tensor ``value`` holds, through structs and tuples."""
    if seen is None:
        seen = set()
    if isinstance(value, torch.Tensor):
        storage = value.untyped_storage()
        if storage.data_ptr() in seen:
            return 0
        seen.add(storage.data_ptr())
        return storage.nbytes()
    if isinstance(value, (list, tuple)):
        return sum(_nbytes(item, seen) for item in value)
    if dataclasses.is_dataclass(value):
        fields = [field.name for field in dataclasses.fields(value)]
    elif isinstance(value, msgspec.Struct):
        fields = value.__struct_fields__
    else:
        return 0
    return sum(_nbytes(getattr(value, name), seen) for name in fields)


if __name__ == "__main__":
    unittest.main()
