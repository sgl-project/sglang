"""The KV pool is sized beside a reservation for the canary; a constructed
canary manager holds no device byte the reservation leaves out."""

from __future__ import annotations

import unittest

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.kv_canary.capacities import (
    CanaryLaunchCapacities,
    fixed_canary_bytes,
    pool_proportional_bytes,
)
from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
from sglang.srt.kv_canary.storage.api import PoolKind
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kv_canary.fixtures import make_band, make_req_to_token_pool
from sglang.test.kv_canary.runner_test_base import make_config, make_perturb_config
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


class TestReservationCoversAConstructedManager(CustomTestCase):
    """A canary manager allocates its bands' labels, its forward workspace,
    its device state, one single-forward manager per draft step (each with a
    phase checker and an output buffer) and, with the window divergence
    statistics on, a reporter. The pool's reservation for it, priced from the
    same sizes, must hold exactly those bytes."""

    SLOTS, WINDOW_SLOTS, PAGE, REQS, WIDTH = 256, 64, 1, 6, 32

    def setUp(self):
        override = get_context().override_server_args(
            cuda_graph_config=CudaGraphConfig(
                decode=PhaseConfig(backend=Backend.FULL, max_bs=4)
            ),
            speculative_num_draft_tokens=0,
            chunked_prefill_size=None,
            max_prefill_tokens=128,
        )
        override.install()
        self.addCleanup(override.restore)

    def test_a_constructed_manager_holds_what_the_reservation_prices(self):
        device = torch.device("cuda")
        config = make_config(enable_verify_token_assert=True)
        for window, steps, report in (
            (False, 1, False),
            (True, 1, True),
            (False, 3, False),
            (True, 4, True),
        ):
            with self.subTest(window=window, steps=steps, report=report):
                bands = [make_band(device=device, num_slots=self.SLOTS + self.PAGE)]
                if window:
                    bands.append(
                        make_band(
                            device=device,
                            kind=PoolKind.SWA,
                            num_slots=self.WINDOW_SLOTS + self.PAGE,
                        )
                    )
                req_pool = make_req_to_token_pool(
                    device=device, max_reqs=self.REQS + 1, max_seq_len=self.WIDTH
                )
                # The production table has one extra row for padding.
                req_pool.size = self.REQS
                with envs.SGLANG_KV_CANARY_SWA_DIVERGENCE_STATS_INTERVAL.override(
                    100 if report else 0
                ):
                    manager = CanaryManager(
                        config=config,
                        perturb_config=make_perturb_config(),
                        bands=tuple(bands),
                        device=device,
                        req_to_token_pool=req_pool,
                        launch_capacities=CanaryLaunchCapacities.from_args(
                            req_to_token_pool_size=self.REQS,
                            max_seq_len_per_req=self.WIDTH,
                            pool_slot_count=self.SLOTS,
                        ),
                        swa_window_size=16 if window else 0,
                        speculative_num_steps=steps,
                    )
                held = _device_bytes(manager)
                reserved = pool_proportional_bytes(
                    full_slots=self.SLOTS,
                    window_slots=self.WINDOW_SLOTS if window else 0,
                    num_draft_pools=0,
                    page_size=self.PAGE,
                ) + fixed_canary_bytes(
                    config=config,
                    num_target_bands=len(bands),
                    num_draft_pools=0,
                    req_pool_size=self.REQS,
                    window_size=16 if window else 0,
                    req_to_token_rows=self.REQS + 1,
                    req_to_token_row_width=self.WIDTH,
                    forward_managers_per_runner=max(1, steps - 1),
                    swa_divergence_report=report,
                )
                self.assertEqual(held, reserved)


if __name__ == "__main__":
    unittest.main()
