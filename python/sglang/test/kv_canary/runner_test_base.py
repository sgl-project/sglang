from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.kv_canary.consts import RealKvHashMode
from sglang.kernels.ops.kv_canary.verify import CanaryLaunchTag
from sglang.srt.kv_canary import endpoint as endpoint_module
from sglang.srt.kv_canary.capacities import CanaryLaunchCapacities
from sglang.srt.kv_canary.config import CanaryConfig, CanaryMode
from sglang.srt.kv_canary.perturb.config import PerturbConfig
from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
from sglang.srt.kv_canary.single_forward_manager import manager as manager_module
from sglang.srt.kv_canary.storage.api import CanaryBand
from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
    DecodeCudaGraphRunner,
)
from sglang.test.kv_canary.fixtures import (
    DEFAULT_DEVICE,
    make_band,
    make_req_to_token_pool,
)
from sglang.test.test_utils import CustomTestCase


def make_config(
    *,
    mode: CanaryMode = CanaryMode.RAISE,
    ring_capacity: int = 1024,
    sweep_interval: int = 0,
    real_kv_hash_mode: RealKvHashMode = RealKvHashMode.NONE,
    enable_write_input_assert: bool = False,
    enable_verify_token_assert: bool = True,
    enable_info: bool = False,
    stats_print_every_n_steps: int = 100,
) -> CanaryConfig:
    return CanaryConfig(
        mode=mode,
        ring_capacity=ring_capacity,
        sweep_interval=sweep_interval,
        real_kv_hash_mode=real_kv_hash_mode,
        enable_write_input_assert=enable_write_input_assert,
        enable_verify_token_assert=enable_verify_token_assert,
        enable_info=enable_info,
        stats_print_every_n_steps=stats_print_every_n_steps,
    )


class RecordingEndpoint:
    def __init__(self, *, kernel_kind: CanaryLaunchTag) -> None:
        self.kernel_kind = kernel_kind
        self.calls: list[dict[str, object]] = []

    def launch_per_forward(self, **kwargs: object) -> None:
        self.calls.append(kwargs)


def make_perturb_config() -> PerturbConfig:
    """Build a PerturbConfig with every probability pinned to 0 so the
    perturb hooks do nothing during unit tests."""
    return PerturbConfig(
        req_to_token_prob=0.0,
        real_kv_used_prob=0.0,
        real_kv_unused_cache_prob=0.0,
        real_kv_post_forward_prob=0.0,
        target_group_kind=None,
        warmup_steps=0,
    )


def make_manager(
    *,
    device: torch.device,
    config: CanaryConfig | None = None,
    perturb_config: PerturbConfig | None = None,
    group: CanaryBand | None = None,
    req_pool: SimpleNamespace | None = None,
    per_forward_verify_capacity: int = 16,
    speculative_num_steps: int = 1,
    is_eagle_draft_decode: bool = False,
) -> CanaryManager:
    if config is None:
        config = make_config()
    if perturb_config is None:
        perturb_config = make_perturb_config()
    if group is None:
        group = make_band(device=device)
    if req_pool is None:
        req_pool = make_req_to_token_pool(device=device, max_reqs=4, max_seq_len=8)

    class FixtureAttention:
        def physical_rows(self, batch, *, sub_pool="full"):
            from sglang.kernels.ops.kvcache.physical_ids import PhysicalRows

            # Stand in for attention's per-forward token table.
            ids = req_pool.req_to_token.index_select(0, batch.req_pool_indices.long())
            stores = None
            if sub_pool == "swa" and group.swa_index_lut is not None:
                stores = group.swa_index_lut[batch.out_cache_loc]
            return PhysicalRows.table(ids, 1, stores)

    return CanaryManager(
        backend_provider=FixtureAttention,
        config=config,
        perturb_config=perturb_config,
        bands=(group,),
        device=device,
        req_to_token_pool=req_pool,
        launch_capacities=CanaryLaunchCapacities(
            per_forward_verify_capacity=per_forward_verify_capacity,
            per_forward_write_req_capacity=2,
            per_forward_write_entry_capacity=8,
        ),
        speculative_num_steps=speculative_num_steps,
        is_eagle_draft_decode=is_eagle_draft_decode,
    )


def slot_counts(manager: CanaryManager) -> tuple[int, int]:
    """Synchronize and read cumulative verification and write counts for tests."""
    state = manager._device_state
    return (
        state.verify_slot_counters.sum().item(),
        state.write_slot_counters.sum().item(),
    )


class CanaryManagerTestCase(CustomTestCase):
    def setUp(self) -> None:
        self.device = DEFAULT_DEVICE
        # Stub plan/verify/write kernels so CPU runs don't need CUDA JIT.
        self._patchers = [
            patch.object(
                manager_module,
                "invoke_plan",
                lambda **kwargs: kwargs["verify_plan"],
            ),
            patch.object(
                endpoint_module, "launch_canary_verify_kernel", lambda **kwargs: None
            ),
            patch.object(
                endpoint_module, "launch_canary_write_kernel", lambda **kwargs: None
            ),
        ]
        for patcher in self._patchers:
            patcher.start()
            self.addCleanup(patcher.stop)


class DecodeGraphReadFence:
    """Run the production metadata and event sequence on a test stream."""

    _prepare_capture_forward = DecodeCudaGraphRunner._prepare_capture_forward
    _run_in_graph_metadata_prep = DecodeCudaGraphRunner._run_in_graph_metadata_prep
    _record_in_graph_metadata_prep_done = (
        DecodeCudaGraphRunner._record_in_graph_metadata_prep_done
    )
    _resolve_shared_read_ends = DecodeCudaGraphRunner._resolve_shared_read_ends
    _publish_read_done = DecodeCudaGraphRunner._publish_read_done

    def __init__(self, model_runner, *, capture_one=None):
        self.model_runner = model_runner
        self.backend = SimpleNamespace(
            supports_shared_read_events=True, capture_one=capture_one
        )
        self.device_module = torch.cuda
        self.in_graph_metadata_prep_done = None
