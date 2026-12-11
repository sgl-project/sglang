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

"""Preserve RadixAttention KV/Mamba prefix sharing for lm_head-only LoRA adapters."""

import unittest
from array import array
from types import SimpleNamespace

from sglang.srt.lora.lora_config import LoRAConfig
from sglang.srt.lora.lora_manager import LoRAManager
from sglang.srt.managers.req import Req
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _make_config(
    target_modules,
    *,
    modules_to_save=None,
    target_parameters=None,
    trainable_token_indices=None,
    added_tokens_config=None,
    base_vocab_size=151936,
) -> LoRAConfig:
    cfg = {
        "r": 16,
        "lora_alpha": 32,
        "target_modules": target_modules,
    }
    if modules_to_save is not None:
        cfg["modules_to_save"] = modules_to_save
    if target_parameters is not None:
        cfg["target_parameters"] = target_parameters
    if trainable_token_indices is not None:
        cfg["trainable_token_indices"] = trainable_token_indices
    return LoRAConfig.from_dict(
        cfg,
        added_tokens_config=added_tokens_config,
        base_vocab_size=base_vocab_size,
    )


class TestLMHeadOnlyRadixSharing(CustomTestCase):
    def test_lora_config_is_lm_head_only_positive(self):
        for targets in (
            ["lm_head"],
            ["model.lm_head"],
            ["output"],
            ["unembed_tokens"],
            ["lm_head", "output"],
        ):
            with self.subTest(targets=targets):
                self.assertTrue(_make_config(targets).is_lm_head_only())

    def test_lora_config_is_lm_head_only_fail_closed_negative(self):
        negative_cases = [
            ("empty_list", _make_config([])),
            ("all_linear_str", _make_config("all-linear")),
            ("all_str", _make_config("all")),
            ("attn_and_lm_head", _make_config(["lm_head", "q_proj"])),
            ("embed_and_lm_head", _make_config(["lm_head", "embed_tokens"])),
            (
                "modules_to_save",
                _make_config(["lm_head"], modules_to_save=["embed_tokens"]),
            ),
            (
                "target_parameters",
                _make_config(["lm_head"], target_parameters=["mlp.experts.down_proj"]),
            ),
            (
                "trainable_token_indices",
                _make_config(["lm_head"], trainable_token_indices=[10, 11]),
            ),
            (
                "added_tokens",
                _make_config(
                    ["lm_head"],
                    added_tokens_config={"<extra_tok>": 152000},
                    base_vocab_size=151936,
                ),
            ),
        ]
        for name, cfg in negative_cases:
            with self.subTest(case=name):
                self.assertFalse(cfg.is_lm_head_only())

    def test_lora_manager_is_lm_head_only_lora_fail_closed(self):
        fake_mgr = SimpleNamespace(
            configs={
                "head-ptbr": _make_config(["lm_head"]),
                "full-code": _make_config(["q_proj", "v_proj", "lm_head"]),
            }
        )
        self.assertTrue(LoRAManager.is_lm_head_only_lora(fake_mgr, "head-ptbr"))
        self.assertFalse(LoRAManager.is_lm_head_only_lora(fake_mgr, "full-code"))
        self.assertFalse(LoRAManager.is_lm_head_only_lora(fake_mgr, "unloaded-id"))
        self.assertFalse(LoRAManager.is_lm_head_only_lora(fake_mgr, None))

    def test_req_extra_key_shared_for_lm_head_only_and_isolated_for_full_lora(self):
        sp = SamplingParams(max_new_tokens=8)
        ids = array("q", [1, 2, 3, 4])

        req_base = Req("r0", "hi", ids, sp, extra_key="tenant-a")
        req_head_a = Req(
            "r1",
            "hi",
            ids,
            sp,
            lora_id="head-ptbr",
            lora_shares_kv_cache=True,
            extra_key="tenant-a",
        )
        req_head_b = Req(
            "r2",
            "hi",
            ids,
            sp,
            lora_id="head-style",
            lora_shares_kv_cache=True,
            extra_key="tenant-a",
        )
        req_full = Req(
            "r3",
            "hi",
            ids,
            sp,
            lora_id="full-code",
            lora_shares_kv_cache=False,
            extra_key="tenant-a",
        )

        # Base and all lm_head-only adapters share the exact same Radix extra_key
        # while retaining their distinct lora_id for output logit projection.
        self.assertEqual(req_base.extra_key, req_head_a.extra_key)
        self.assertEqual(req_base.extra_key, req_head_b.extra_key)
        self.assertEqual(req_head_a.lora_id, "head-ptbr")
        self.assertEqual(req_head_b.lora_id, "head-style")
        self.assertTrue(req_head_a.lora_shares_kv_cache)

        # Full-layer LoRA remains isolated in its own Radix namespace.
        self.assertNotEqual(req_base.extra_key, req_full.extra_key)
        self.assertFalse(req_full.lora_shares_kv_cache)

        # Caller isolation is preserved when extra_key differs.
        req_other_tenant = Req(
            "r4",
            "hi",
            ids,
            sp,
            lora_id="head-ptbr",
            lora_shares_kv_cache=True,
            extra_key="tenant-b",
        )
        self.assertNotEqual(req_head_a.extra_key, req_other_tenant.extra_key)

    def test_scheduler_wires_lm_head_sharing_and_kv_events(self):
        from sglang.srt.mem_cache.events import KvEventLoraNames

        sp = SamplingParams(max_new_tokens=8)
        ids = array("q", [10, 20, 30])
        lora_mgr = SimpleNamespace(
            configs={
                "head-ptbr": _make_config(["lm_head"]),
                "full-code": _make_config(["q_proj", "v_proj"]),
            }
        )
        lora_mgr.is_lm_head_only_lora = (
            lambda lid: LoRAManager.is_lm_head_only_lora(lora_mgr, lid)
        )
        # Preload both adapters into the real KvEventLoraNames table so we catch
        # any fallback to _adapter_names[lora_id] on shared-cache requests.
        kv_names = KvEventLoraNames()
        kv_names.register(lora_id="head-ptbr", lora_name="ptbr-adapter")
        kv_names.register(lora_id="full-code", lora_name="code-adapter")
        fake_sched = SimpleNamespace(
            tp_worker=SimpleNamespace(model_runner=SimpleNamespace(lora_manager=lora_mgr)),
            kv_events_publisher=SimpleNamespace(
                enable_kv_cache_events=True, storage_publishes_kv_events=False
            ),
            tree_cache=SimpleNamespace(supports_prefix_sharing=lambda: True),
            kv_event_lora_names=kv_names,
        )
        fake_sched._lora_shares_kv_cache = (
            lambda lid: Scheduler._lora_shares_kv_cache(fake_sched, lid)
        )

        req_base = Scheduler._create_generation_req(
            fake_sched, SimpleNamespace(), "r0", "hi", ids, sp, extra_key="tenant-a"
        )
        req_head = Scheduler._create_generation_req(
            fake_sched,
            SimpleNamespace(),
            "r1",
            "hi",
            ids,
            sp,
            lora_id="head-ptbr",
            extra_key="tenant-a",
        )
        req_full = Scheduler._create_generation_req(
            fake_sched,
            SimpleNamespace(),
            "r2",
            "hi",
            ids,
            sp,
            lora_id="full-code",
            extra_key="tenant-a",
        )

        self.assertEqual(req_base.extra_key, req_head.extra_key)
        self.assertNotEqual(req_base.extra_key, req_full.extra_key)
        self.assertTrue(req_head.lora_shares_kv_cache)
        self.assertFalse(req_full.lora_shares_kv_cache)

        # Shared-cache head-only LoRA must NOT pollute the base extra_key namespace
        # even when _adapter_names has a preloaded name for its lora_id.
        Scheduler._record_kv_event_lora_name(fake_sched, req_head, "ptbr-adapter")
        kv_names.register(req_head, None)
        self.assertIsNone(kv_names.get(req_base.extra_key))
        self.assertIsNone(kv_names.resolve(req_base.extra_key))

        # Full LoRA still registers its distinct namespace normally.
        Scheduler._record_kv_event_lora_name(fake_sched, req_full, "code-adapter")
        self.assertEqual(kv_names.get(req_full.extra_key), "code-adapter")

        # Minimal fixtures without lora_shares_kv_cache (e.g. test_storage_inventory)
        # must remain compatible without raising AttributeError.
        minimal_req = SimpleNamespace(
            kv_hints=None, lora_id="full-code", extra_key="tenant-min|full-code"
        )
        Scheduler._record_kv_event_lora_name(fake_sched, minimal_req, "code-adapter")
        self.assertEqual(kv_names.get("tenant-min|full-code"), "code-adapter")


if __name__ == "__main__":
    unittest.main()
