from __future__ import annotations

import dataclasses
import unittest

import msgspec
import torch

from sglang.kernels.ops.kv_canary.consts import RealKvHashMode
from sglang.kernels.ops.kv_canary.verify import CanaryLaunchTag
from sglang.srt.kv_canary.capacities import (
    CanaryLaunchCapacities,
    fixed_canary_bytes,
    pool_proportional_bytes,
)
from sglang.srt.kv_canary.config import CanaryConfig, CanaryMode
from sglang.srt.kv_canary.pool_patcher.buffer_alloc import alloc_canary_buf
from sglang.srt.kv_canary.single_forward_manager.data import (
    ForwardWorkspace,
)
from sglang.srt.kv_canary.state import CanaryDeviceState
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.runtime_context import get_context
from sglang.srt.utils.phase_checker import SimplePhaseChecker
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cpu_ci(est_time=8, stage="nightly", runner_config="cpu-intel-ut")


def make_base_config() -> CanaryConfig:
    """The kv-canary fixtures' base configuration, built here: the fixtures
    module picks an accelerator when it is imported, and this file runs on CPU
    runners, which have none."""
    return CanaryConfig(
        mode=CanaryMode.RAISE,
        ring_capacity=1024,
        sweep_interval=0,
        real_kv_hash_mode=RealKvHashMode.NONE,
        enable_write_input_assert=False,
        enable_verify_token_assert=True,
        stats_print_every_n_steps=100,
    )


class TestComputeLaunchCapacities(CustomTestCase):
    def _from_args(
        self,
        *,
        max_bs: int,
        max_seq_len: int,
        speculative_num_draft_tokens: int | None = 0,
        req_pool_size: int | None = None,
        mixed=False,
        prefill_buckets=None,
    ) -> CanaryLaunchCapacities:
        """`from_args` reads the published configuration, so publish one.

        Handing it a stand-in object stopped meaning anything when the reads
        moved to the config bags: the parameter was ignored and the values
        under test came from whatever the process had published.
        """
        override = get_context().override_server_args(
            cuda_graph_config=CudaGraphConfig(
                decode=PhaseConfig(backend=Backend.FULL, max_bs=max_bs),
                prefill=PhaseConfig(backend=Backend.FULL, bs=prefill_buckets),
            ),
            speculative_num_draft_tokens=speculative_num_draft_tokens,
            chunked_prefill_size=2048 if mixed else None,
            enable_mixed_chunk=mixed,
            max_prefill_tokens=128,
        )
        override.install()
        self.addCleanup(override.restore)
        return CanaryLaunchCapacities.from_args(
            req_to_token_pool_size=max_bs if req_pool_size is None else req_pool_size,
            max_seq_len_per_req=max_seq_len,
        )

    def test_shared_prefix_can_exceed_three_pools(self):
        capacities = self._from_args(max_bs=16, max_seq_len=128)
        self.assertEqual(capacities.per_forward_verify_capacity, 2048)
        with self.assertRaisesRegex(ValueError, "plan bounds"):
            self._from_args(max_bs=4097, max_seq_len=128)
        large = self._from_args(max_bs=2048, max_seq_len=1 << 20)
        self.assertEqual(large.per_forward_verify_capacity, 2**31 - 1)

    def test_graph_buckets_and_mixed_chunks(self):
        mixed = self._from_args(max_bs=64, max_seq_len=2048, mixed=True)
        self.assertGreaterEqual(mixed.per_forward_write_entry_capacity, 2048 + 64)
        padded = self._from_args(
            max_bs=64, max_seq_len=4096, prefill_buckets=[128, 8192]
        )
        self.assertGreaterEqual(padded.per_forward_write_entry_capacity, 8192)

    def test_eager_attention_dp_padding_aligns_lanes_and_tokens(self):
        for tp, lanes, tokens, padded_lanes, padded_tokens in (
            (4, 129, 128, 130, 256),
            (8, 16, 8193, 16, 8196),
        ):
            with (
                self.subTest(tp=tp),
                get_context().override_server_args(
                    tp_size=tp,
                    attn_dp_size=2,
                    cuda_graph_config=CudaGraphConfig(
                        decode=PhaseConfig(backend=Backend.FULL, max_bs=lanes),
                        prefill=PhaseConfig(backend=Backend.DISABLED),
                    ),
                    max_prefill_tokens=tokens,
                    chunked_prefill_size=None,
                    speculative_num_draft_tokens=0,
                ),
            ):
                cap = CanaryLaunchCapacities.from_args(
                    req_to_token_pool_size=lanes, max_seq_len_per_req=256
                )
                self.assertEqual(cap.per_forward_write_req_capacity, padded_lanes)
                self.assertEqual(cap.per_forward_write_entry_capacity, padded_tokens)
                workspace = ForwardWorkspace.allocate(
                    num_bands=1,
                    verify_capacity=cap.per_forward_verify_capacity,
                    write_req_capacity=padded_lanes,
                    write_entry_capacity=padded_tokens,
                    device=torch.device("cpu"),
                )
                self.assertEqual(
                    cap.per_forward_workspace_bytes(num_bands=1), _nbytes(workspace)
                )
                with self.assertRaisesRegex(ValueError, "plan bounds"):
                    CanaryLaunchCapacities.from_args(
                        req_to_token_pool_size=4097, max_seq_len_per_req=256
                    )

    def test_independent_draft_window_uses_full_capacity(self):
        args = dict(full_slots=256, window_slots=64, num_draft_pools=2, page_size=4)
        self.assertEqual(
            pool_proportional_bytes(**args, draft_has_window=True)
            - pool_proportional_bytes(**args, draft_has_window=False),
            2 * (256 + 4) * 32,
        )

    def test_forward_reservation_with_fixed_write_capacity(self):
        short, long = (
            self._from_args(max_bs=2048, max_seq_len=n) for n in (1024, 131072)
        )
        self.assertNotEqual(
            short.per_forward_verify_capacity, long.per_forward_verify_capacity
        )
        # A long indivisible write can grow the per-token scratch, but cached
        # reads must never reserve a request-by-context slot matrix.
        short = dataclasses.replace(
            short,
            per_forward_write_entry_capacity=long.per_forward_write_entry_capacity,
        )
        for bands in (1, 2):
            self.assertEqual(
                short.per_forward_workspace_bytes(num_bands=bands),
                long.per_forward_workspace_bytes(num_bands=bands),
            )

    def test_workspace_matches_allocated_tensors(self) -> None:
        device = torch.device("cpu")
        for slots, requests, entries, groups in ((1, 1, 1, 1), (1024, 8, 128, 3)):
            with self.subTest(slots=slots, groups=groups):
                capacities = CanaryLaunchCapacities(
                    per_forward_verify_capacity=slots,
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
                        verify_capacity=capacities.per_forward_verify_capacity,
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

    def test_the_reserved_bytes_match_what_install_allocates(self) -> None:
        """Count each actual storage once, including exact staging and padding."""
        device = torch.device("cpu")
        page_size, slots, req_rows, row_width = 4, 64, 6, 16
        for window_slots, num_draft_pools, token_check, sweep in (
            (0, 0, False, False),
            (0, 0, True, False),
            (32, 1, True, True),
            (0, 3, True, False),
        ):
            with self.subTest(
                window_slots=window_slots,
                num_draft_pools=num_draft_pools,
                token_check=token_check,
                sweep=sweep,
            ):
                config = dataclasses.replace(
                    make_base_config(),
                    enable_verify_token_assert=token_check,
                    sweep_interval=4 if sweep else 0,
                    enable_info=sweep,
                    enable_write_input_assert=bool(window_slots),
                )
                capacities = self._from_args(
                    max_bs=4,
                    max_seq_len=row_width,
                    req_pool_size=req_rows,
                )
                band_slots = [slots] + ([window_slots] if window_slots else [])
                allocated = 0
                for runner in range(1 + num_draft_pools):
                    workspace = ForwardWorkspace.allocate(
                        history_capacity=(req_rows + 1) * row_width
                        if token_check
                        else 0,
                        enable_info=config.enable_info and runner == 0,
                        observe_prefix=runner == 0,
                        enable_write_input_assert=config.enable_write_input_assert
                        and runner == 0,
                        num_bands=len(band_slots),
                        verify_capacity=capacities.per_forward_verify_capacity,
                        write_req_capacity=capacities.per_forward_write_req_capacity,
                        write_entry_capacity=capacities.per_forward_write_entry_capacity,
                        device=device,
                    )
                    state = CanaryDeviceState.allocate(
                        config=config,
                        device=device,
                        num_tags=len(CanaryLaunchTag),
                    )
                    labels = [
                        alloc_canary_buf(num_slots=n + page_size, device=device)
                        for n in band_slots
                    ]
                    # The one single-forward manager of a runner without draft steps.
                    # Each inner forward retains only its enable bit.
                    output = torch.empty(1, dtype=torch.int32, device=device)
                    checker = SimplePhaseChecker(initial_phase=0, device=device)
                    allocated += _nbytes((workspace, state, labels, output))
                    allocated += _nbytes(list(vars(checker).values()))
                reserved = pool_proportional_bytes(
                    full_slots=slots,
                    window_slots=window_slots,
                    num_draft_pools=num_draft_pools,
                    page_size=page_size,
                ) + fixed_canary_bytes(
                    config=config,
                    num_target_bands=len(band_slots),
                    num_draft_pools=num_draft_pools,
                    req_pool_size=req_rows,
                    req_to_token_rows=req_rows + 1,
                    req_to_token_row_width=row_width,
                    forward_managers_per_runner=1,
                    swa_divergence_report=False,
                )
                self.assertEqual(reserved, allocated)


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
