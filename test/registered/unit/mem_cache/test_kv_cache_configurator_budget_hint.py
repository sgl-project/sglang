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
"""The settings that KV sizing messages suggest have to help.

The --mem-fraction-static that the KV budget error suggests has to start.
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

from sglang.srt.configs.mamba_utils import mamba2_state_dtype
from sglang.srt.environ import envs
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
    dfly_buffer=0.0,
    indexpool_ring=0.0,
):
    configurator = kcc.KVCacheConfigurator.__new__(kcc.KVCacheConfigurator)
    configurator.device = "cpu"
    configurator.gpu_id = 0
    configurator.mambaish_config = None
    configurator.post_capture_kv_active = False
    configurator.model_config = SimpleNamespace(is_multimodal=True)
    schedule = SimpleNamespace(
        mem_fraction_static=mem_fraction_static, prefill_max_requests=None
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
            kcc, "get_mm", return_value=SimpleNamespace(mm_feature_transport=None)
        ),
        patch.object(kcc, "mm_runtime_reservation_gb", return_value=mm_reservation),
        patch.object(
            kcc.KVCacheConfigurator,
            "_dflash_draft_kv_ring_bytes",
            new=lambda self: int(draft_ring * (1 << 30)),
        ),
        patch.object(
            kcc.KVCacheConfigurator,
            "_hyv4_dfly_buffer_bytes",
            new=lambda self: int(dfly_buffer * (1 << 30)),
        ),
        patch.object(
            kcc.KVCacheConfigurator,
            "_hy4_flash_indexpool_ring_bytes",
            new=lambda self: int(indexpool_ring * (1 << 30)),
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

    def test_hyv4_dfly_buffer(self):
        self.assert_hint_is_the_minimum(
            0.10,
            available=40.0,
            pre=45.0,
            mm_reservation=0.0,
            draft_ring=0.0,
            dfly_buffer=0.5,
        )

    def test_hy4_flash_indexpool_ring(self):
        self.assert_hint_is_the_minimum(
            0.10,
            available=40.0,
            pre=45.0,
            mm_reservation=0.0,
            draft_ring=0.0,
            indexpool_ring=0.5,
        )


class TestMambaCapHint(CustomTestCase):
    def cap_warning(
        self,
        env_dtype=None,
        model_dtype=None,
        temporal_shape=(2, 4, 8),
        layers=(0, 1),
        params_none=False,
        cpu=False,
        explicit_cache_size=False,
    ):
        configurator = kcc.KVCacheConfigurator.__new__(kcc.KVCacheConfigurator)
        configurator.model_config = SimpleNamespace(context_len=16384)
        configurator.attn_dp_size = 1
        configurator.server_args = SimpleNamespace(
            _raw_input={"max_mamba_cache_size": 8 if explicit_cache_size else None}
        )
        with (
            envs.SGLANG_MAMBA_SSM_DTYPE.override(env_dtype),
            patch.object(
                kcc,
                "get_memory",
                return_value=SimpleNamespace(enable_unified_memory=False),
            ),
            patch.object(
                kcc,
                "get_schedule",
                return_value=SimpleNamespace(
                    max_running_requests=12, max_mamba_cache_size=8
                ),
            ),
            patch.object(
                kcc.KVCacheConfigurator, "_calculate_mamba_ratio", return_value=4
            ),
            patch.object(kcc.current_platform, "is_cpu", return_value=cpu),
            self.assertLogs(kcc.logger, level="WARNING") as logs,
        ):
            # Resolve the dtype the way model configs do: env var, then the
            # model's mamba_ssm_dtype, then float32.
            params = SimpleNamespace(
                dtype=mamba2_state_dtype(SimpleNamespace(mamba_ssm_dtype=model_dtype)),
                shape=SimpleNamespace(conv=[(4, 3)], temporal=temporal_shape),
                layers=list(layers),
            )
            configurator.mambaish_config = SimpleNamespace(
                mamba2_cache_params=None if params_none else params
            )
            self.assertEqual(configurator.resolve_max_num_reqs(40000), 2)
        self.assertEqual(len(logs.records), 1)
        message = logs.records[0].getMessage()
        self.assertIn("--max-mamba-cache-size", message)
        return message

    def assert_hint(self, suggested, **kwargs):
        message = self.cap_warning(**kwargs)
        self.assertIn("--mamba-full-memory-ratio", message)
        self.assertEqual("--mamba-ssm-dtype bfloat16" in message, suggested, message)

    def test_bfloat16_is_suggested_only_for_a_float32_state(self):
        """The mamba cap warning told users who already run a bfloat16 state to
        halve it with --mamba-ssm-dtype bfloat16."""
        for env_dtype, suggested in (
            (None, True),
            ("float32", True),
            ("bfloat16", False),
            ("float16", False),
        ):
            with self.subTest(env_dtype=env_dtype):
                self.assert_hint(suggested, env_dtype=env_dtype)

    def test_the_resolved_dtype_counts_not_the_flag(self):
        """A model config that already asks for bfloat16 sets no flag."""
        self.assert_hint(False, model_dtype="bfloat16")
        self.assert_hint(True, model_dtype="bfloat16", env_dtype="float32")

    def test_no_bfloat16_hint_when_it_cannot_help(self):
        """Conv-only models such as LFM2 have an empty SSM state, a getter may
        return None or no layers, and CPU GDN kernels need a float32 state."""
        for case, kwargs in (
            ("conv only", dict(temporal_shape=(1, 4, 0))),
            ("no layers", dict(layers=())),
            ("no cache params", dict(params_none=True)),
            ("cpu", dict(cpu=True)),
        ):
            with self.subTest(case=case):
                self.assert_hint(False, env_dtype="float32", **kwargs)

    def test_explicit_cache_size_suggests_only_raising_it(self):
        """With --max-mamba-cache-size set, neither the memory ratio nor a
        smaller state adds slots."""
        message = self.cap_warning(env_dtype="float32", explicit_cache_size=True)
        self.assertIn("To raise it: increase --max-mamba-cache-size.", message)
        self.assertNotIn("--mamba-full-memory-ratio", message)
        self.assertNotIn("--mamba-ssm-dtype", message)


if __name__ == "__main__":
    unittest.main()
