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

import contextlib
import re
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.environ import envs
from sglang.srt.managers import mm_schedule
from sglang.srt.mem_cache import kv_cache_builder as kcb
from sglang.srt.mem_cache import kv_cache_configurator as kcc
from sglang.srt.mem_cache.multimodal_cache import MultiModalStaticCache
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
    disagg=None,
    architectures=None,
    mm_feature_transport=None,
):
    configurator = kcc.KVCacheConfigurator.__new__(kcc.KVCacheConfigurator)
    configurator.device = "cpu"
    configurator.gpu_id = 0
    configurator.mambaish_config = None
    configurator.model_config = SimpleNamespace(
        is_multimodal=True, hf_config=SimpleNamespace(architectures=architectures)
    )
    schedule = SimpleNamespace(
        mem_fraction_static=mem_fraction_static, prefill_max_requests=None
    )
    disagg = disagg or SimpleNamespace(
        disaggregation_mode="null", language_only=False, enable_pd_role_switch=False
    )
    mm_patch = (
        patch.object(kcc, "mm_runtime_reservation_gb", return_value=mm_reservation)
        if mm_reservation is not None
        else contextlib.nullcontext()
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
        patch.object(kcc, "get_disagg", return_value=disagg),
        patch.object(kcc, "get_exec", return_value=MagicMock()),
        patch.object(
            kcc,
            "get_mm",
            return_value=SimpleNamespace(mm_feature_transport=mm_feature_transport),
        ),
        mm_patch,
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


class TestMultimodalEmbeddingCacheReservation(CustomTestCase):
    LOCAL_ARCH = ["Qwen2VLForConditionalGeneration"]
    ENCODERLESS_ARCH = ["KimiK3ForConditionalGeneration"]

    def test_reservation_and_builder_skip_decode_and_encoderless_language_only(self):
        prev_cache = mm_schedule.embedding_cache
        self.addCleanup(setattr, mm_schedule, "embedding_cache", prev_cache)
        cases = (
            ("null", True, "null", False, False, self.LOCAL_ARCH, "cpu", 256, 256),
            (
                "prefill",
                True,
                "prefill",
                False,
                False,
                self.LOCAL_ARCH,
                "cpu",
                256,
                256,
            ),
            ("decode", True, "decode", False, False, self.LOCAL_ARCH, "cpu", 0, 0),
            (
                "decode_ipc",
                True,
                "decode",
                False,
                False,
                self.LOCAL_ARCH,
                "cuda_ipc",
                0,
                1024,
            ),
            (
                "decode_vmm",
                True,
                "decode",
                False,
                False,
                self.LOCAL_ARCH,
                "cuda_vmm",
                0,
                1024,
            ),
            (
                "decode_switch",
                True,
                "decode",
                False,
                True,
                self.LOCAL_ARCH,
                "cpu",
                256,
                256,
            ),
            (
                "lang_local_vit",
                True,
                "prefill",
                True,
                False,
                self.LOCAL_ARCH,
                "cpu",
                256,
                256,
            ),
            (
                "lang_encoderless",
                True,
                "prefill",
                True,
                False,
                self.ENCODERLESS_ARCH,
                "cpu",
                0,
                0,
            ),
            (
                "text_only",
                False,
                "null",
                False,
                False,
                self.LOCAL_ARCH,
                "cuda_ipc",
                0,
                0,
            ),
        )
        with (
            envs.SGLANG_VLM_CACHE_SIZE_MB.override(256),
            envs.SGLANG_VLM_HOST_CACHE_SIZE_MB.override(1),
            envs.SGLANG_MM_FEATURE_CACHE_MB.override(1024),
        ):
            for (
                label,
                is_mm,
                mode,
                lang,
                switch,
                archs,
                transport,
                emb_mb,
                total_mb,
            ) in cases:
                disagg = SimpleNamespace(
                    disaggregation_mode=mode,
                    language_only=lang,
                    enable_pd_role_switch=switch,
                )
                kwargs = dict(
                    is_multimodal=is_mm,
                    disaggregation_mode=mode,
                    language_only=lang,
                    enable_pd_role_switch=switch,
                    model_architectures=archs,
                )
                model_cfg = SimpleNamespace(
                    is_multimodal=is_mm, hf_config=SimpleNamespace(architectures=archs)
                )
                with (
                    self.subTest(case=label),
                    patch.object(kcb, "get_disagg", return_value=disagg),
                ):
                    self.assertEqual(kcc.mm_embedding_cache_size_mb(**kwargs), emb_mb)
                    self.assertAlmostEqual(
                        kcc.mm_runtime_reservation_gb(
                            mm_feature_transport=transport, **kwargs
                        ),
                        total_mb / 1024,
                    )
                    kcb._init_mm_embedding_cache(model_cfg)
                    self.assertIsInstance(
                        mm_schedule.embedding_cache, MultiModalStaticCache
                    )
                    self.assertEqual(
                        mm_schedule.embedding_cache.max_size, emb_mb << 20
                    )
                    if emb_mb > 0:
                        self.assertIsNotNone(mm_schedule.embedding_cache.host_tier)
                        self.assertEqual(
                            mm_schedule.embedding_cache.host_tier.buf.numel(), 1 << 20
                        )
                    else:
                        self.assertIsNone(mm_schedule.embedding_cache.host_tier)

    def test_profile_available_bytes_forwards_disagg_and_architectures(self):
        cases = (
            ("prefill", "prefill", False, False, self.LOCAL_ARCH, 17.5),
            ("decode", "decode", False, False, self.LOCAL_ARCH, 18.0),
            ("decode_switch", "decode", False, True, self.LOCAL_ARCH, 17.5),
            ("lang_local_vit", "prefill", True, False, self.LOCAL_ARCH, 17.5),
            ("lang_encoderless", "prefill", True, False, self.ENCODERLESS_ARCH, 18.0),
        )
        with envs.SGLANG_VLM_CACHE_SIZE_MB.override(512):
            for label, mode, lang, switch, archs, expected_gb in cases:
                disagg = SimpleNamespace(
                    disaggregation_mode=mode,
                    language_only=lang,
                    enable_pd_role_switch=switch,
                )
                with self.subTest(case=label):
                    got = profile(
                        0.9,
                        available=20.0,
                        pre=20.0,
                        mm_reservation=None,
                        draft_ring=0.0,
                        disagg=disagg,
                        architectures=archs,
                        mm_feature_transport="cpu",
                    )
                    self.assertEqual(got, int(expected_gb * (1 << 30)))


if __name__ == "__main__":
    unittest.main()
