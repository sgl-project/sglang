# SPDX-License-Identifier: Apache-2.0
"""Serving control, request completion and model namespaces."""

import unittest
from array import array
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import kv_control_test_utils as transfer_fixtures
import msgspec
import pytest
import test_kv_control_cache as cache_fixtures
from sglang.srt.managers.io_struct import UpdateWeightFromDiskReqInput
from sglang.srt.managers.kv_control.contracts import (
    ControlError,
    Limits,
    Status,
    validated,
)
from sglang.srt.managers.kv_control.key_namespace import encode_cache_salt
from sglang.srt.managers.kv_control.service import (
    KVControlService,
    ServiceConfig,
    dispatch,
    runtime_config,
)
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.scheduler_components.weight_updater import (
    SchedulerWeightUpdaterManager,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from test_kv_control_protection import query_claim, run_pin

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


@contextmanager
def service_owner(case, *, namespace_keys=False):
    cache, _ = case.make(session=False)
    cache.reset()
    service = KVControlService(
        cache,
        ServiceConfig(namespace="ns", engine_id="engine"),
        clock=case.clock,
        namespace_keys=namespace_keys,
    )
    yield (cache, service)
    assert not service.has_pending


class TestKVControlService(cache_fixtures.KVCacheTestCase):
    def test_owner_watermark_orders_real_ready_remove_and_scoped_reconciliation(self):
        with transfer_fixtures.hicache(self, storage=True) as owner:
            _, cache, service, dma = owner
            self.assertFalse(cache.tree_core.kv_events.enabled)
            before = service.cache_watermark()
            node = transfer_fixtures.seed(cache)
            self.assertGreater(service.cache_watermark().version, before.version)
            transfer_fixtures.persist_prefix(cache, service, dma, node)
            self.assertEqual(cache.evict_host(4), 4)
            result = transfer_fixtures.transfer(service)
            complete = transfer_fixtures.wait(service, result)
            node = transfer_fixtures.prefix_path(cache, service)[-1][0]
            self.assertEqual(complete.status, Status.COMPLETED)
            ready = complete.cache_watermark
            self.assertEqual(ready, service.cache_watermark())
            self.assertEqual(cache.evict_host(100), 4)
            self.assertIsNone(
                node.component_data[cache_fixtures.ComponentType.FULL].host_value
            )
            self.assertGreater(service.cache_watermark().version, ready.version)
            scoped = dispatch(
                service,
                {
                    "kind": "residency",
                    "context": msgspec.to_builtins(service.control.context("A")),
                    "target": msgspec.json.decode(
                        msgspec.json.encode(cache_fixtures.target())
                    ),
                    "location": {"tier": "host"},
                },
            )["data"]
            self.assertFalse(scoped["items"])
            self.assertTrue(scoped["missing"])
            self.assertEqual(scoped["coverage_semantics"], "requested_scope_only")
            self.assertGreater(scoped["cache_watermark"]["version"], ready.version)
            # The historical result is unchanged even when its replica is gone.
            self.assertEqual(service.control.registry.get(result.ref), complete)
            self.assertEqual(cache.take_events(), [])
            cache.sanity_check()

    def test_cache_reset_advances_generation_and_fences_old_control_context(self):
        with service_owner(self) as (cache, service):
            before = service.cache_watermark()
            context = service.control.context("router")
            cache.reset()
            service.reset_after_cache_flush()
            current = service.capabilities()["cache_watermark"]
            self.assertGreater(current.generation, before.generation)
            self.assertEqual(current.source_epoch, before.source_epoch)
            reply = dispatch(service, {"kind": "capacity", "context": context})
            self.assertEqual(reply["error"]["code"], "stale_epoch")

    def test_hicache_runtime_profile_accepts_both_scheduler_modes(self):
        for disabled, tp_size in ((False, 1), (True, 1), (False, 2), (True, 4)):
            with self.subTest(disable_overlap_schedule=disabled, tp_size=tp_size):
                with get_context().override_server_args(
                    kv_control_config={"namespace": "ns"},
                    enable_hierarchical_cache=True,
                    disable_overlap_schedule=disabled,
                    tp_size=tp_size,
                ):
                    self.assertEqual(runtime_config().namespace, "ns")

    def test_runtime_profile_rejects_unsupported_config(self):
        for fields in [
            {"pp_size": 2},
            {"disable_radix_cache": True},
            {"enable_lmcache": True},
        ]:
            with self.subTest(fields=fields):
                with get_context().override_server_args(
                    kv_control_config={"namespace": "ns"},
                    enable_hierarchical_cache=True,
                    disable_overlap_schedule=False,
                    **fields,
                ):
                    with pytest.raises(ValueError):
                        runtime_config()

    def test_request_and_independent_residency_use_the_same_cache_salt(self):
        from sglang.srt.managers.scheduler import Scheduler

        with service_owner(self, namespace_keys=True) as (cache, service):
            salt = "tenant-a"
            scheduler = Scheduler.__new__(Scheduler)
            scheduler.kv_control_service = service
            req = Req(
                rid="r",
                origin_input_text=None,
                origin_input_ids=array("q", [1, 2, 3, 4]),
                sampling_params=SamplingParams(max_new_tokens=1),
                vocab_size=128,
                cache_salt=salt,
            )
            scheduler._maybe_namespace_kv_control(req)
            assert req.cache_salt == encode_cache_salt("ns", salt)
            cache_fixtures.insert(cache, req.origin_input_ids, salt=req.cache_salt)

            def residency(logical_salt):
                return dispatch(
                    service,
                    dict(
                        kind="residency",
                        context=service.control.context("test"),
                        target=cache_fixtures.target(cache_salt=logical_salt),
                    ),
                )["data"]

            hit = residency(salt)
            assert hit["items"] and not hit["missing"]
            miss = residency(req.cache_salt)
            assert not miss["items"] and miss["missing"]


    def test_limits_validate_direct_and_nested_inputs(self):
        self.assertEqual(
            validated(ServiceConfig(namespace="ns"), ServiceConfig).limits, Limits()
        )
        for field in ("max_actions", "retention_seconds"):
            for value in (0, -1, True, float("nan"), float("inf")):
                with self.subTest(field=field, value=value):
                    values = {field: value}
                    with pytest.raises(ValueError):
                        Limits(**values)
                    with pytest.raises(ControlError):
                        validated({"namespace": "ns", "limits": values}, ServiceConfig)


class TestKVControlWeights(cache_fixtures.KVCacheTestCase):
    def test_runtime_profile_rejects_memory_saver(self):
        with get_context().override_server_args(
            kv_control_config={"namespace": "ns"},
            enable_memory_saver=True,
        ):
            with pytest.raises(
                ValueError, match="does not support --enable-memory-saver"
            ):
                runtime_config()

    def test_weight_version_retires_operations_and_claims(self):
        with transfer_fixtures.hicache(self, namespace_keys=True) as owner:
            _, cache, service, dma = owner
            node = transfer_fixtures.seed(cache)
            transfer_fixtures.backup_prefix(cache, dma, node, evict=True)
            pin = run_pin(service, ttl=10, priority=3)
            self.assertEqual(pin["public_result"]["claim"]["state"], "active")

            tokens = (5, 6, 7, 8)
            demote_node = transfer_fixtures.seed(cache, tokens)
            transfer_fixtures.backup_prefix(cache, dma, demote_node, evict=True)
            operation = transfer_fixtures.public_transfer(
                service, "demote", "host", "storage", "prior-demote", tokens=tokens
            )
            self.assertFalse(operation.status.terminal, operation)
            old_registry = service.control.registry
            old_salt = service.cache_salt(None)

            service.on_weight_version_change("v2")

            capabilities = service.capabilities()
            self.assertEqual(capabilities["weight_updates"], "reset_on_version_change")
            self.assertEqual(capabilities["cache_salt_namespace"], "ns:wv=v2")
            self.assertEqual(service.cache_salt(None), encode_cache_salt("ns:wv=v2", None))
            self.assertNotEqual(service.cache_salt(None), old_salt)
            self.assertNotEqual(capabilities["engine_epoch"], old_registry.engine_epoch)
            self.assertEqual(old_registry.get(operation.ref).status, Status.CANCELLED)
            self.assertFalse(service.has_pending)
            self.assertEqual(query_claim(service)["error"]["code"], "missing")
            self.assertEqual(node.component_data[transfer_fixtures.FULL].host_lock_ref, 0)
            self.assertEqual(
                dispatch(service, {"kind": "cancel", "ref": operation.ref})["error"][
                    "code"
                ],
                "stale_epoch",
            )
            self.assertFalse(cache.ongoing_backup)
            self.assertFalse(cache._native_storage_write_results)
            cache.sanity_check()

    def test_disk_update_uses_normal_runner_when_control_disabled(self):
        worker = Mock()
        runner = Mock()
        runner.weight_updater.update_weights_from_disk.return_value = (True, "ok")
        worker.weight_update_runners.return_value = [("target", runner)]
        scheduler = Mock(kv_control_service=None)
        flush = Mock(return_value=True)
        with get_parallel().override(tp_group=SimpleNamespace(cpu_group=None)):
            manager = SchedulerWeightUpdaterManager(
                tp_worker=worker,
                draft_worker=None,
                memory_saver_adapter=None,
                flush_cache=flush,
                is_fully_idle=lambda: True,
                scheduler=scheduler,
            )
        result = manager.update_weights_from_disk(
            UpdateWeightFromDiskReqInput(model_path="local", weight_version="v2")
        )
        self.assertTrue(result.success)
        runner.weight_updater.update_weights_from_disk.assert_called_once_with(
            "local", None, recapture_cuda_graph=False
        )
        scheduler.record_weight_version_change.assert_called_once_with(new_version="v2")
        flush.assert_called_once()


if __name__ == "__main__":
    unittest.main()
