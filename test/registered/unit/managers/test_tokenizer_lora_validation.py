"""Unit tests for batched ``None`` base-model sentinels in TokenizerManager LoRA validation."""

import asyncio
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_manager(*, enable_lora: bool) -> TokenizerManager:
    mgr = TokenizerManager.__new__(TokenizerManager)
    mgr.enable_lora = enable_lora
    mgr.lora_ref_cache = {}
    mgr.lora_registry = SimpleNamespace(
        get_unregistered_loras=AsyncMock(return_value=[]),
        acquire=AsyncMock(return_value=[None, "lora-id-a"]),
    )
    return mgr


class TestTokenizerLoRABatchValidation(CustomTestCase):
    def test_all_none_batch_is_allowed_when_lora_disabled(self):
        """A batched request targeting only the base model ([None, None]) must
        not fail with \"LoRA adapter 'None' was requested\" when LoRA is off."""
        mgr = _make_manager(enable_lora=False)
        obj = SimpleNamespace(lora_path=[None, None], lora_id=None)

        asyncio.run(mgr._validate_and_resolve_lora(obj))

        self.assertIsNone(obj.lora_id)

    def test_mixed_batch_reports_first_real_adapter_when_lora_disabled(self):
        mgr = _make_manager(enable_lora=False)
        obj = SimpleNamespace(lora_path=[None, "adapter_a"], lora_id=None)

        with self.assertRaisesRegex(ValueError, "LoRA adapter 'adapter_a'"):
            asyncio.run(mgr._validate_and_resolve_lora(obj))

    def test_none_sentinel_not_counted_against_max_host_loras(self):
        """Mixed base + LoRA batches ([None, 'adapter_a']) only request 1 LoRA
        adapter and must not exceed --max-host-loras=1 or query None in registry."""
        mgr = _make_manager(enable_lora=True)
        obj = SimpleNamespace(lora_path=[None, "adapter_a"], lora_id=None)

        with get_context().override_server_args(enable_lora=True, max_host_loras=1):
            asyncio.run(mgr._validate_and_resolve_lora(obj))

        mgr.lora_registry.get_unregistered_loras.assert_awaited_once_with({"adapter_a"})
        mgr.lora_registry.acquire.assert_awaited_once_with([None, "adapter_a"])
        self.assertEqual(obj.lora_id, [None, "lora-id-a"])

    def test_all_none_batch_skips_registry_when_lora_enabled(self):
        mgr = _make_manager(enable_lora=True)
        obj = SimpleNamespace(lora_path=[None, None], lora_id=None)

        with get_context().override_server_args(enable_lora=True, max_host_loras=1):
            asyncio.run(mgr._validate_and_resolve_lora(obj))

        mgr.lora_registry.get_unregistered_loras.assert_not_awaited()
        mgr.lora_registry.acquire.assert_not_awaited()
        self.assertIsNone(obj.lora_id)


if __name__ == "__main__":
    unittest.main()
