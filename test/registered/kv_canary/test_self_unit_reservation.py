"""Check the KV canary reservation against allocated device storage."""

from __future__ import annotations

import unittest

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.kv_canary.capacities import (
    CanaryLaunchCapacities,
    pool_proportional_bytes,
)
from sglang.srt.kv_canary.config import CanaryConfig
from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
from sglang.srt.kv_canary.storage.api import PoolKind
from sglang.srt.mem_cache.allocation_sizing import get_req_to_token_row_width
from sglang.srt.mem_cache.kv_cache_configurator import (
    KVCacheConfigurator,
    MemoryPoolConfig,
)
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kv_canary.fixtures import make_band, make_req_to_token_pool
from sglang.test.kv_canary.runner_test_base import make_perturb_config
from sglang.test.pool_configurator_fixtures import make_sizing_configurator
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="extra-a", runner_config="1-gpu-small")


def _device_bytes(root) -> int:
    """The bytes of every distinct device storage ``root`` reaches through the
    fields of sglang objects. The request table the canary reads is a stand-in
    here, never entered."""
    seen, storages = set(), {}
    stack = [root]
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, torch.Tensor):
            if obj.device.type != "cpu":
                storage = obj.untyped_storage()
                storages[storage.data_ptr()] = storage.nbytes()
        elif isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple, set, frozenset)):
            stack.extend(obj)
        elif type(obj).__module__.startswith("sglang."):
            if isinstance(obj, msgspec.Struct):
                stack.extend(getattr(obj, name) for name in obj.__struct_fields__)
            if hasattr(obj, "__dict__"):
                stack.extend(vars(obj).values())
            for name in getattr(type(obj), "__slots__", ()):
                if hasattr(obj, name):
                    stack.append(getattr(obj, name))
    return sum(storages.values())


class TestCanaryReservation(CustomTestCase):
    def test_managers_and_outstanding_results_fit_the_startup_reservation(self):
        device = torch.device("cuda")
        slots, requests, context_len = 256, 6, 256
        # Overlap holds two results. Two pipeline stages plus two async slots
        # hold four, including the candidate hashes from speculative decoding.
        for full, window, drafts, extra_rows, depth in (
            (slots, 0, 0, 0, 2),
            (slots, 64, 1, 0, 4),
            (slots, 64, 1, 3, 4),
            (0, slots, 1, 0, 4),  # Window-only target and full-attention draft.
        ):
            steps, width = (3, 4) if drafts else (1, 0)
            with (
                self.subTest(full=full, drafts=drafts, extra_rows=extra_rows),
                get_context().override_server_args(
                    kv_canary="log",
                    page_size=1,
                    max_running_requests=requests,
                    enable_unified_memory=False,
                    disable_overlap_schedule=False,
                    cuda_graph_config=CudaGraphConfig(
                        decode=PhaseConfig(backend=Backend.FULL, max_bs=8)
                    ),
                    max_prefill_tokens=128,
                    speculative_num_steps=steps,
                    speculative_num_draft_tokens=width,
                    disaggregation_mode="decode" if extra_rows else "null",
                    disaggregation_decode_extra_slots=extra_rows,
                ),
                get_parallel().override(
                    pp_size=2 if drafts else 1, pp_async_batch_depth=2 if drafts else 0
                ),
                envs.SGLANG_KV_CANARY_ENABLE_INFO.override(False),
                envs.SGLANG_KV_CANARY_ENABLE_VERIFY_TOKEN_ASSERT.override(True),
                envs.SGLANG_KV_CANARY_SWA_DIVERGENCE_STATS_INTERVAL.override(
                    100 if window else 0
                ),
            ):
                pool = MemoryPoolConfig(
                    max_total_num_tokens=slots,
                    full_max_total_num_tokens=full if window else None,
                    swa_max_total_num_tokens=window or None,
                )
                configurator = make_sizing_configurator(
                    KVCacheConfigurator, context_len=context_len, num_draft_pools=drafts
                )
                reserved = configurator._canary_fixed_bytes(
                    pool, num_draft_pools=drafts, draft_has_window=False
                ) + pool_proportional_bytes(
                    full_slots=full,
                    window_slots=window,
                    page_size=1,
                    num_draft_pools=drafts,
                    draft_has_window=False,
                )
                row_width = get_req_to_token_row_width(context_len)
                req_pool = make_req_to_token_pool(
                    device=device,
                    max_reqs=requests + extra_rows + 1,
                    max_seq_len=row_width,
                )
                req_pool.size = requests
                managers = [
                    self._make_manager(
                        req_pool,
                        slots if i else full,
                        0 if i else window,
                        steps,
                        is_draft=i > 0,
                    )
                    for i in range(1 + drafts)
                ]
                target = managers[0]
                self.assertEqual(len(target._single_forward_managers), 1)
                # Measure a full batch without running a model forward.
                target._candidate_width = width
                target._workspace.observations.zero_()
                for rows in target._workspace.write_rows:
                    rows.zero_()
                result = target.prefix_result(target.prefix_generation - 1, requests)
                # The candidate gather needs clamped indices and up to two
                # bands of hashes while replacing the previous gather.
                scratch = 3 * requests * width * torch.int64.itemsize
                self.assertEqual(
                    reserved, _device_bytes(managers) + depth * result.nbytes + scratch
                )

    def _make_manager(self, req_pool, slots, window, steps, *, is_draft):
        device = req_pool.req_to_token.device
        bands = [make_band(device=device, num_slots=slots + 1)] if slots else []
        if window:
            bands.append(
                make_band(device=device, kind=PoolKind.SWA, num_slots=window + 1)
            )
        return CanaryManager(
            config=CanaryConfig.from_env(),
            perturb_config=make_perturb_config(),
            bands=tuple(bands),
            device=device,
            req_to_token_pool=req_pool,
            launch_capacities=CanaryLaunchCapacities.from_args(
                req_to_token_pool_size=req_pool.size,
                max_seq_len_per_req=req_pool.row_width,
            ),
            swa_window_size=16 if window else 0,
            speculative_num_steps=steps,
            is_eagle_draft_decode=is_draft,
        )


if __name__ == "__main__":
    unittest.main()
