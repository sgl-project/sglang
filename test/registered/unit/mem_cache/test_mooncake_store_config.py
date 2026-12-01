"""Unit tests for MooncakeStoreConfig local_hostname and protocol resolution.

Regression for sgl-project/sglang#23457: runtime attach must resolve
per-node local_hostname from process environment instead of a shared default.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.mem_cache.storage.mooncake_store import mooncake_store
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_hbm_segment import (
    reserved_hbm_segment_bytes,
    startup_hbm_segment_size,
)
from sglang.srt.mem_cache.storage.mooncake_store.mooncake_store import (
    MooncakeHbmLender,
    MooncakeStoreConfig,
    load_mooncake_store_config,
)
from sglang.srt.runtime_context import (
    get_context,
    get_parallel,
    publish,
    reset_context,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.common import temp_set_env
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestMooncakeStoreConfigLocalHostname(CustomTestCase):
    _BASE_EXTRA_CONFIG = {"master_server_address": "127.0.0.1:50051"}

    def _load_from_extra_config(self, extra_config=None):
        config = {**self._BASE_EXTRA_CONFIG, **(extra_config or {})}
        return MooncakeStoreConfig.load_from_extra_config(config)

    def test_load_from_extra_config_uses_mooncake_env_when_omitted(self):
        with temp_set_env(MOONCAKE_LOCAL_HOSTNAME="10.0.0.2"):
            cfg = self._load_from_extra_config()
        self.assertEqual(cfg.local_hostname, "10.0.0.2")

    def test_load_from_extra_config_prefers_env_over_broadcast_override(self):
        with temp_set_env(MOONCAKE_LOCAL_HOSTNAME="10.0.0.4"):
            cfg = self._load_from_extra_config({"local_hostname": "10.0.0.1"})
        self.assertEqual(cfg.local_hostname, "10.0.0.4")


class TestMooncakeStoreConfigProtocol(CustomTestCase):
    _BASE_CONFIG = {"master_server_address": "127.0.0.1:50051"}

    def _load_from_extra_config(self, extra_config=None):
        config = {**self._BASE_CONFIG, **(extra_config or {})}
        return MooncakeStoreConfig.load_from_extra_config(config)

    def test_load_from_extra_config_uses_protocol_env_when_omitted(self):
        with temp_set_env(MOONCAKE_PROTOCOL="efa"):
            cfg = self._load_from_extra_config()
        self.assertEqual(cfg.protocol, "efa")

    def test_load_from_extra_config_prefers_explicit_protocol_over_env(self):
        with temp_set_env(MOONCAKE_PROTOCOL="efa"):
            cfg = self._load_from_extra_config({"protocol": "rdma"})
        self.assertEqual(cfg.protocol, "rdma")


class TestMooncakeStoreConfigLocalBufferSize(CustomTestCase):
    _BASE_CONFIG = {"master_server_address": "127.0.0.1:50051"}

    def test_local_buffer_size_comes_from_extra_config(self):
        load = MooncakeStoreConfig.load_from_extra_config
        self.assertEqual(load(self._BASE_CONFIG).local_buffer_size, 16 * 1024**2)
        cfg = load({**self._BASE_CONFIG, "local_buffer_size": "4294967296"})
        self.assertEqual(cfg.local_buffer_size, 4 * 1024**3)
        with self.assertRaisesRegex(ValueError, "non-negative"):
            load({**self._BASE_CONFIG, "local_buffer_size": -1})


class TestMooncakeStoreConfigHbmSegment(CustomTestCase):
    def test_extra_config_size_applies_when_endpoint_comes_from_env(self):
        with temp_set_env(MOONCAKE_MASTER="127.0.0.1:50051"):
            self.assertEqual(load_mooncake_store_config(None).hbm_segment_size, 0)
            for value, expected in (
                ("auto", "auto"),
                ("1.5gb", 3 << 29),
                (8 << 20, 8 << 20),
            ):
                cfg = load_mooncake_store_config({"hbm_segment_size": value})
                self.assertEqual(cfg.hbm_segment_size, expected)


class TestHbmLending(CustomTestCase):
    _LINKER_CONFIG = {
        "master_server_address": "127.0.0.1:50051",
        "protocol": "nvlink",
        "load_mode": "prefetch",
        "hbm_segment_size": "40gb",
    }

    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def _args(self, **fields):
        override = get_context().override_server_args(**fields)
        override.install()
        self.addCleanup(override.restore)

    def test_explicit_size_is_reserved_and_auto_is_not(self):
        self.assertEqual(startup_hbm_segment_size(), 0)
        self.assertEqual(reserved_hbm_segment_bytes(), 0)
        for size, startup, reserved in (
            ("40gb", 40 << 30, 40 << 30),
            ((4 << 20) + 1, (4 << 20) + 1, 4 << 20),
            ("auto", "auto", 0),
            (0, 0, 0),
        ):
            with self.subTest(size=size):
                self._args(
                    unified_cache_external_linker_config={"hbm_segment_size": size}
                )
                self.assertEqual(startup_hbm_segment_size(), startup)
                self.assertEqual(reserved_hbm_segment_bytes(), reserved)
        self._args(unified_cache_external_linker_backend="mori")
        self.assertEqual(reserved_hbm_segment_bytes(), 0)

    def test_kv_budget_leaves_room_except_on_the_draft_worker(self):
        self._args(unified_cache_external_linker_config=self._LINKER_CONFIG)
        budget = KVCacheConfigurator._hbm_segment_bytes
        self.assertEqual(budget(SimpleNamespace(is_draft_worker=False)), 40 << 30)
        self.assertEqual(budget(SimpleNamespace(is_draft_worker=True)), 0)

    def test_lender_runs_a_client_with_no_segment_or_buffer_of_its_own(self):
        store = MagicMock()
        store.setup.return_value = 0
        segment = MagicMock()
        config = {
            **self._LINKER_CONFIG,
            "device_name": '{"0": "mlx5_0", "1": "mlx5_1"}',
        }
        with (
            patch.object(
                MooncakeHbmLender, "_import_mooncake_store", return_value=lambda: store
            ),
            patch.object(
                mooncake_store, "MooncakeHbmSegment", return_value=segment
            ) as segment_cls,
            patch.object(mooncake_store.torch.cuda, "current_device", return_value=3),
            patch.object(
                mooncake_store, "resolve_hbm_segment_bytes", return_value=40 << 30
            ),
        ):
            lender = MooncakeHbmLender(config, tp_rank=1)
        hostname, metadata, global_segment, local_buffer, protocol, device, master = (
            store.setup.call_args.args
        )
        self.assertEqual((global_segment, local_buffer), (0, 0))
        self.assertEqual(
            (protocol, device, master), ("nvlink", "mlx5_1", "127.0.0.1:50051")
        )
        segment_cls.assert_called_once_with(
            store=store, size=40 << 30, protocol="nvlink", device=3
        )
        store.put.assert_not_called()
        lender.close()
        segment.close.assert_called_once_with()
        lender.close()
        segment.close.assert_called_once_with()

    def test_lender_setup_failure_is_reported(self):
        store = MagicMock()
        store.setup.return_value = -1
        with patch.object(
            MooncakeHbmLender, "_import_mooncake_store", return_value=lambda: store
        ):
            with self.assertRaisesRegex(RuntimeError, "HBM lender"):
                MooncakeHbmLender(self._LINKER_CONFIG)

    def test_scheduler_lends_only_without_a_store_client(self):
        def init(*, linker_enabled=False, **fields):
            scheduler = SimpleNamespace(
                enable_unified_cache_external_linker=linker_enabled
            )
            with (
                get_context().override_server_args(**fields),
                get_parallel().override(tp_rank=0),
                patch.object(mooncake_store, "MooncakeHbmLender") as lender_cls,
                patch("sglang.srt.managers.scheduler.atexit.register") as register,
            ):
                Scheduler.maybe_init_hbm_lender(scheduler)
            return scheduler, lender_cls, register

        config = {"unified_cache_external_linker_config": self._LINKER_CONFIG}
        scheduler, lender_cls, _ = init()
        self.assertIsNone(scheduler.hbm_lender)
        lender_cls.assert_not_called()
        _, lender_cls, _ = init(**config, linker_enabled=True)
        lender_cls.assert_not_called()
        _, lender_cls, _ = init(**config, hicache_storage_backend="mooncake")
        lender_cls.assert_not_called()

        scheduler, lender_cls, register = init(**config)
        backend_config = {
            k: v for k, v in self._LINKER_CONFIG.items() if k != "load_mode"
        }
        lender_cls.assert_called_once_with(backend_config, tp_rank=0)
        self.assertIs(scheduler.hbm_lender, lender_cls.return_value)
        register.assert_called_once_with(lender_cls.return_value.close)


if __name__ == "__main__":
    unittest.main()
