"""CPU regressions for calibration identity on decode-only storage writers."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.disaggregation import decode_kvcache_offload_manager as offload
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.managers.cache_controller import storage_model_name
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.cache_representation import representation_fingerprint
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.mem_cache.pool_host.base import HostKVCache
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.model_runner_components.load_model_utils import (
    _kv_cache_scales_to_tensors,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _model(scale):
    model = torch.nn.Module()
    attn = RadixAttention.__new__(RadixAttention)
    torch.nn.Module.__init__(attn)
    attn.layer_id = 0
    attn.k_scale = scale
    attn.v_scale = scale
    attn.k_scale_float = None
    attn.v_scale_float = None
    model.add_module("attn", attn)
    _kv_cache_scales_to_tensors(model, device="cpu")
    return model


class TestDecodeOffloadStorageIdentity(CustomTestCase):
    def _collect(
        self,
        scale=1.0,
        *,
        hicache=False,
        offload_enabled=True,
        mode="decode",
        dtype="fp8_e4m3",
    ):
        runner = object.__new__(ModelRunner)
        runner.model = _model(scale)
        with get_context().override_server_args(
            enable_hierarchical_cache=hicache,
            disaggregation_mode=mode,
            disaggregation_decode_enable_offload_kvcache=offload_enabled,
            kv_cache_dtype=dtype,
        ):
            runner._init_kv_cache_scale_fingerprint()
        return runner.kv_cache_scale_fingerprint

    def test_offload_only_collects_effective_calibration(self):
        a = self._collect(1.0)
        b = self._collect(2.0)
        self.assertIsNotNone(a)
        self.assertNotEqual(a, b)
        self.assertEqual(a, self._collect(1.0, hicache=True, offload_enabled=False))

    def test_inactive_and_unquantized_paths_preserve_legacy_identity(self):
        for kwargs in (
            {"offload_enabled": False},
            {"mode": "prefill"},
            {"mode": "null"},
            {"dtype": "bfloat16"},
        ):
            with self.subTest(**kwargs):
                self.assertIsNone(self._collect(**kwargs))

    def test_scheduler_passes_target_runner_identity(self):
        target = self._collect(1.0)
        scheduler = object.__new__(Scheduler)
        scheduler.tp_worker = SimpleNamespace(
            model_runner=SimpleNamespace(kv_cache_scale_fingerprint=target)
        )
        # Speculative execution may select a different model_worker (draft).
        scheduler.model_worker = SimpleNamespace(
            model_runner=SimpleNamespace(kv_cache_scale_fingerprint="draft-identity")
        )
        for name in (
            "req_to_token_pool",
            "token_to_kv_pool_allocator",
            "dp_tp_cpu_group",
            "tree_cache",
            "request_retirer",
        ):
            setattr(scheduler, name, MagicMock())
        with (
            get_context().override_server_args(
                disaggregation_mode="decode",
                disaggregation_decode_enable_offload_kvcache=True,
            ),
            patch("sglang.srt.managers.scheduler.DecodeKVCacheOffloadManager") as ctor,
        ):
            scheduler.maybe_init_decode_offload_manager()
        self.assertEqual(
            ctor.call_args.kwargs.get("kv_cache_scale_fingerprint"), target
        )
        self.assertIs(scheduler.decode_offload_manager, ctor.return_value)

    def _manager_fingerprint(self, fingerprint, *, unified):
        pool = MagicMock() if unified else object.__new__(MHATokenToKVPool)
        pool.layer_router = MagicMock()
        allocator = MagicMock(hands_out_virtual_ids=unified)
        allocator.get_kvcache.return_value = pool
        host = MagicMock()
        controller = MagicMock()
        with (
            get_context().override_server_args(
                page_size=64,
                hicache_storage_backend="file",
            ),
            patch.object(offload.torch.distributed, "get_world_size", return_value=1),
            patch.object(offload, "build_kv_host_pool", return_value=host),
            patch.object(offload, "HiCacheController", return_value=controller) as ctor,
            patch.object(
                offload,
                "build_unified_host_stack",
                return_value=SimpleNamespace(
                    host_pool_group=host,
                    cache_controller=controller,
                ),
            ) as stack,
        ):
            # Omitting the new optional argument must preserve old callers.
            kwargs = (
                {}
                if fingerprint is None
                else {
                    "kv_cache_scale_fingerprint": fingerprint,
                }
            )
            manager = offload.DecodeKVCacheOffloadManager(
                MagicMock(), allocator, MagicMock(), MagicMock(), MagicMock(), **kwargs
            )
        self.assertIs(manager.cache_controller, controller)
        if unified:
            ctor.assert_not_called()
            return stack.call_args.kwargs["params"].kv_cache_scale_fingerprint
        stack.assert_not_called()
        return ctor.call_args.kwargs.get("kv_cache_scale_fingerprint")

    def test_both_manager_branches_forward_calibration(self):
        a, b = self._collect(1.0), self._collect(2.0)
        for unified in (False, True):
            with self.subTest(unified=unified):
                for fingerprint in (a, b, None):
                    self.assertEqual(
                        self._manager_fingerprint(fingerprint, unified=unified),
                        fingerprint,
                    )

    def test_offload_and_prefill_namespaces_agree_and_isolate_scales(self):
        def namespace(calibration):
            return storage_model_name(
                "same-model",
                HostKVCache,
                torch.float8_e4m3fn,
                cache_representation_fingerprint=representation_fingerprint(
                    calibration, []
                ),
            )

        normal = self._collect(hicache=True, offload_enabled=False)
        for unified in (False, True):
            with self.subTest(unified=unified):
                offloaded = self._manager_fingerprint(self._collect(), unified=unified)
                changed = self._manager_fingerprint(self._collect(2.0), unified=unified)
                self.assertEqual(namespace(normal), namespace(offloaded))
                self.assertNotEqual(namespace(normal), namespace(changed))
                self.assertNotEqual(namespace(normal), namespace(None))


if __name__ == "__main__":
    unittest.main()
