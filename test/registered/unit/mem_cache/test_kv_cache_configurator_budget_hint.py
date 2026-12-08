# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""The --mem-fraction-static that the KV budget error suggests has to start.

The budget also subtracts the multimodal reservation and the DFLASH draft KV
ring, which do not shrink as the fraction grows. A hint that left them out
suggested a fraction that failed the same check: Qwen3-ASR-1.7B started
second on an 80 GB A100 was told 0.079, and 0.08 still failed.

    python -m pytest test/registered/unit/mem_cache/test_kv_cache_configurator_budget_hint.py -v
"""

import re
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.mem_cache import kv_cache_configurator as kcc
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")

SUGGESTION = re.compile(r"Raise --mem-fraction-static above (\d+\.\d+)")


def profile(
    mem_fraction_static,
    *,
    available,
    pre,
    mm_reservation,
    draft_ring,
    mamba_reservation=0.0,
    slack_floor_mb=0.0,
):
    configurator = kcc.KVCacheConfigurator.__new__(kcc.KVCacheConfigurator)
    configurator.device = "cpu"
    configurator.gpu_id = 0
    configurator.mambaish_config = object() if mamba_reservation > 0 else None
    configurator.post_capture_kv_active = slack_floor_mb > 0
    configurator.model_config = SimpleNamespace(is_multimodal=True)
    schedule = SimpleNamespace(
        mem_fraction_static=mem_fraction_static,
        prefill_max_requests=None,
        max_mamba_cache_size=None,
    )
    with (
        patch.object(kcc, "get_available_gpu_memory", return_value=available),
        patch.object(
            kcc,
            "get_parallel",
            return_value=SimpleNamespace(
                launch_world_size=1, world_group=SimpleNamespace(cpu_group=None)
            ),
        ),
        patch.object(kcc, "get_schedule", return_value=schedule),
        patch.object(
            kcc, "get_disagg", return_value=SimpleNamespace(disaggregation_mode="null")
        ),
        patch.object(kcc, "get_exec", return_value=MagicMock()),
        patch.object(
            kcc,
            "get_memory",
            return_value=SimpleNamespace(enable_unified_memory=False),
        ),
        patch.object(
            kcc, "get_mm", return_value=SimpleNamespace(mm_feature_transport=None)
        ),
        patch.object(kcc, "mm_runtime_reservation_gb", return_value=mm_reservation),
        patch.object(kcc, "get_device_memory_capacity", return_value=275040),
        patch.object(
            kcc, "pre_capture_activation_reserve_mb", return_value=slack_floor_mb
        ),
        patch.object(
            kcc.KVCacheConfigurator,
            "_handle_max_mamba_cache",
            new=lambda self, rest: rest - mamba_reservation,
        ),
        patch.object(
            kcc.KVCacheConfigurator,
            "_dflash_draft_kv_ring_bytes",
            new=lambda self: int(draft_ring * (1 << 30)),
        ),
    ):
        return configurator._profile_available_bytes(pre)


class TestBudgetHint(CustomTestCase):
    def assert_hint_is_the_minimum(self, mem_fraction_static, **budget):
        with self.assertRaises(ValueError) as raised:
            profile(mem_fraction_static, **budget)
        suggested = float(SUGGESTION.search(str(raised.exception)).group(1))
        self.assertGreater(profile(suggested, **budget), 0)
        with self.assertRaises(ValueError):
            profile(round(suggested - 0.001, 3), **budget)

    def test_multimodal_reservation(self):
        # Qwen3-ASR-1.7B after Qwen3-4B on an 80 GB A100: 45.80 GB free after
        # loading, 0.10 GB multimodal reservation, and about 49.73 GB free
        # before loading, which is what the 0.0790 it was told implies.
        self.assert_hint_is_the_minimum(
            0.08, available=45.80, pre=49.73, mm_reservation=0.10, draft_ring=0.0
        )

    def test_draft_kv_ring(self):
        self.assert_hint_is_the_minimum(
            0.10, available=40.0, pre=45.0, mm_reservation=0.0, draft_ring=0.5
        )

    def test_mamba_state_cache_reservation(self):
        # Explicit --max-mamba-cache-size (e.g. Kimi-K3 + ReplaySSM on B300)
        # subtracts a fixed Mamba + ring charge before checking rest_memory <= 0.
        # Leaving it out of reserved_gb previously suggested 0.738 when 0.88 failed.
        self.assert_hint_is_the_minimum(
            0.88,
            available=70.55,
            pre=268.60,
            mm_reservation=0.0,
            draft_ring=0.0,
            mamba_reservation=45.50,
        )

    def test_unachievable_mamba_reservation_does_not_suggest_invalid_fraction(self):
        # When Mamba reservation + pre-capture activation floor already exceed
        # available GPU memory, no --mem-fraction-static <= 1.0 can satisfy it.
        with self.assertRaises(ValueError) as raised:
            profile(
                0.88,
                available=70.55,
                pre=268.60,
                mm_reservation=0.0,
                draft_ring=0.0,
                mamba_reservation=45.50,
                slack_floor_mb=32.0 * 1024,
            )
        msg = str(raised.exception)
        self.assertIsNone(SUGGESTION.search(msg))
        self.assertIn("--max-mamba-cache-size", msg)

    def test_feasible_budget_above_0_999_does_not_report_impossible(self):
        # minimum_mem_fraction_static = 1 - 0.05 / 100 = 0.9995 rounds up to
        # 1.000 at 3 decimals, yet raising --mem-fraction-static above 0.9995
        # still yields a positive KV budget.
        with self.assertRaises(ValueError) as raised:
            _profile_rest_memory(
                0.99,
                available=0.05,
                pre=100.0,
                mm_reservation=0.0,
                draft_ring=0.0,
                mamba_reservation=0.0,
                slack_floor_mb=0.0,
            )
        msg = str(raised.exception)
        self.assertIn("Raise --mem-fraction-static above 0.9995", msg)
        self.assertNotIn("cannot fit this budget", msg)


if __name__ == "__main__":
    unittest.main()
