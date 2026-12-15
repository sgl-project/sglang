from __future__ import annotations

import sys
import tempfile
import types
import unittest
from importlib.metadata import PackageNotFoundError
from pathlib import Path
from unittest.mock import MagicMock, patch

from sglang.srt.plugins.kpaffinity.adapters import sglang_generic
from sglang.srt.plugins.kpaffinity.adapters.sglang_generic import (
    SglangRuntimeProvider,
    resolve_sglang_numa_node,
)
from sglang.srt.plugins.kpaffinity.config import CpuPolicy, PluginConfig, PluginMode
from sglang.srt.plugins.kpaffinity.core.errors import (
    AffinityIntegrationError,
    DeviceMappingError,
    NativeContractError,
    PluginConfigError,
)
from sglang.srt.plugins.kpaffinity.core.models import DeviceContext, NativeStatus
from sglang.srt.plugins.kpaffinity.providers.ascend_sysfs import AscendSysfsProvider
from sglang.srt.plugins.kpaffinity.sglang_plugin import (
    _around_numa_query,
    _check_generic_binding_prerequisites,
    _classify_native_node,
    _generic_node,
    _sglang_version,
    _unsupported_generic_call_site,
    _validate_hook_signature,
    register,
)


class SglangRuntimeProviderTest(unittest.TestCase):
    def _ascend_sysfs(self) -> tuple[tempfile.TemporaryDirectory[str], Path]:
        tempdir: tempfile.TemporaryDirectory[str] = tempfile.TemporaryDirectory()
        root = Path(tempdir.name)
        endpoint = root / "devices/pci0000:00/0000:00:01.0/0000:45:00.0"
        endpoint.mkdir(parents=True)
        (endpoint / "class").write_text("0x120000\n", encoding="ascii")
        (endpoint / "numa_node").write_text("1\n", encoding="ascii")
        bridge = endpoint.parent
        (bridge / "class").write_text("0x060400\n", encoding="ascii")
        (bridge / "numa_node").write_text("1\n", encoding="ascii")
        device_links = root / "bus/pci/devices"
        device_links.mkdir(parents=True)
        link = device_links / "0000:45:00.0"
        link.symlink_to(endpoint)
        (link / "devdrv_sysfs_bdf_to_devid").write_text(
            "45:00.0 ---> 0\n", encoding="ascii"
        )
        node = root / "devices/system/node/node1"
        node.mkdir(parents=True)
        (node / "cpulist").write_text("8-11\n", encoding="ascii")
        cpu = root / "devices/system/cpu"
        cpu.mkdir(parents=True)
        (cpu / "online").write_text("0-11\n", encoding="ascii")
        return tempdir, root

    def test_auto_provider_maps_visible_devices(self) -> None:
        tempdir, root = self._ascend_sysfs()
        try:
            provider = SglangRuntimeProvider(
                sysfs_root=root,
                environ={"ASCEND_RT_VISIBLE_DEVICES": "0"},
            )

            mappings = provider.map_all(
                (DeviceContext(framework="sglang", logical_device_id=0),)
            )

            self.assertEqual(mappings[0].pci_bdf, "0000:45:00.0")
            self.assertEqual(mappings[0].source, "sglang-runtime-pci")
        finally:
            tempdir.cleanup()

    def test_explicit_ascend_provider_maps_visible_devices(self) -> None:
        tempdir, root = self._ascend_sysfs()
        try:
            provider = AscendSysfsProvider(
                sysfs_root=root,
                environ={"ASCEND_RT_VISIBLE_DEVICES": "0"},
            )

            mappings = provider.map_all(
                (DeviceContext(framework="sglang", logical_device_id=0),)
            )

            self.assertEqual(mappings[0].pci_bdf, "0000:45:00.0")
            self.assertEqual(mappings[0].source, "ascend-sysfs-pci")
        finally:
            tempdir.cleanup()

    def test_auto_provider_resolves_sglang_numa_node(self) -> None:
        tempdir, root = self._ascend_sysfs()
        try:
            with (
                patch.dict(
                    "os.environ",
                    {"ASCEND_RT_VISIBLE_DEVICES": "0"},
                    clear=False,
                ),
                patch(
                    "sglang.srt.plugins.kpaffinity.topology.analyzer.os.sched_getaffinity",
                    return_value=set(range(8, 12)),
                    create=True,
                ),
            ):
                for provider in ("auto", "sglang-runtime-pci", "ascend-sysfs-pci"):
                    with self.subTest(provider=provider):
                        node = resolve_sglang_numa_node(
                            0,
                            sysfs_root=root,
                            provider=provider,
                        )

                    self.assertEqual(node, 1)
        finally:
            tempdir.cleanup()

    def test_visibility_builds_complete_batch(self) -> None:
        result = types.SimpleNamespace(
            committable=True,
            visibility_fingerprint="same",
            ordered_results=tuple(
                types.SimpleNamespace(affinity=types.SimpleNamespace(numa_node=node))
                for node in (1, 1, 3, 3)
            ),
        )
        with (
            patch.dict(
                "os.environ", {"ASCEND_RT_VISIBLE_DEVICES": "3,1,7,2"}, clear=False
            ),
            patch(
                "sglang.srt.plugins.kpaffinity.policy.GenericAffinityProvider.resolve_all",
                return_value=result,
            ) as resolve,
        ):
            node = resolve_sglang_numa_node(3)

        self.assertEqual(node, 3)
        contexts = resolve.call_args_list[0].args[0]
        self.assertEqual(
            [context.logical_device_id for context in contexts], [0, 1, 2, 3]
        )

    def test_node_resolution_analyzes_all_visible_devices_before_selecting_one(
        self,
    ) -> None:
        result = types.SimpleNamespace(
            committable=True,
            visibility_fingerprint="same",
            ordered_results=tuple(
                types.SimpleNamespace(affinity=types.SimpleNamespace(numa_node=node))
                for node in (1, 1, 3)
            ),
        )
        with (
            patch.dict(
                "os.environ", {"ASCEND_RT_VISIBLE_DEVICES": "0,1,2"}, clear=False
            ),
            patch(
                "sglang.srt.plugins.kpaffinity.policy.GenericAffinityProvider.resolve_all",
                return_value=result,
            ) as resolve,
        ):
            node = resolve_sglang_numa_node(2)

        self.assertEqual(node, 3)
        self.assertEqual(resolve.call_count, 2)
        contexts = resolve.call_args_list[0].args[0]
        self.assertEqual([context.logical_device_id for context in contexts], [0, 1, 2])

    def test_gpu_id_outside_visible_range_is_rejected(self) -> None:
        with (
            patch.dict("os.environ", {"ASCEND_RT_VISIBLE_DEVICES": "0"}, clear=False),
            self.assertRaisesRegex(DeviceMappingError, "outside visible range"),
        ):
            resolve_sglang_numa_node(2)

    def test_missing_visibility_is_a_discovery_error(self) -> None:
        with (
            patch.dict("os.environ", {}, clear=True),
            self.assertRaisesRegex(DeviceMappingError, "must be explicitly set"),
        ):
            resolve_sglang_numa_node(0)

    def test_version_lookup_without_metadata_returns_unknown(self) -> None:
        with patch(
            "sglang.srt.plugins.kpaffinity.sglang_plugin.version",
            side_effect=PackageNotFoundError("sglang"),
        ):
            self.assertEqual(_sglang_version(), "unknown")

    def test_non_callable_hook_target_is_rejected(self) -> None:
        with self.assertRaises(AffinityIntegrationError) as captured:
            _validate_hook_signature(None)

        self.assertEqual(captured.exception.code, "HOOK_SIGNATURE_MISMATCH")

    def test_generic_prerequisites_require_multiple_numa_nodes(self) -> None:
        nodes = [MagicMock(), MagicMock()]
        nodes[0].is_dir.return_value = True
        nodes[1].is_dir.return_value = False
        with (
            patch(
                "sglang.srt.plugins.kpaffinity.sglang_plugin.Path.glob",
                return_value=nodes,
            ),
            self.assertRaises(DeviceMappingError) as captured,
        ):
            _check_generic_binding_prerequisites()

        self.assertEqual(captured.exception.code, "NUMA_NOT_AVAILABLE")

    def test_generic_prerequisites_require_numactl_for_v2(self) -> None:
        nodes = [MagicMock(), MagicMock(), MagicMock()]
        for node in nodes:
            node.is_dir.return_value = True
        with (
            patch(
                "sglang.srt.plugins.kpaffinity.sglang_plugin.Path.glob",
                return_value=nodes,
            ),
            patch(
                "sglang.srt.plugins.kpaffinity.sglang_plugin.shutil.which",
                return_value=None,
            ),
            patch.dict("os.environ", {"SGLANG_NUMA_BIND_V2": "1"}),
            self.assertRaises(DeviceMappingError) as captured,
        ):
            _check_generic_binding_prerequisites()

        self.assertEqual(captured.exception.code, "BIND_EXECUTOR_MISSING")

    def test_generic_prerequisites_require_sglang_numa_utility(self) -> None:
        nodes = [MagicMock(), MagicMock()]
        for node in nodes:
            node.is_dir.return_value = True
        with (
            patch(
                "sglang.srt.plugins.kpaffinity.sglang_plugin.Path.glob",
                return_value=nodes,
            ),
            patch(
                "sglang.srt.plugins.kpaffinity.sglang_plugin.shutil.which",
                return_value="/usr/bin/numactl",
            ),
            patch.dict("sys.modules", {"sglang.srt.utils": None}),
            self.assertRaises(DeviceMappingError) as captured,
        ):
            _check_generic_binding_prerequisites()

        self.assertEqual(captured.exception.code, "BIND_EXECUTOR_MISSING")

    def test_generic_prerequisites_require_mempolicy(self) -> None:
        nodes = [MagicMock(), MagicMock()]
        for node in nodes:
            node.is_dir.return_value = True
        utils = types.ModuleType("sglang.srt.utils")
        utils.numa_utils = types.SimpleNamespace()
        with (
            patch(
                "sglang.srt.plugins.kpaffinity.sglang_plugin.Path.glob",
                return_value=nodes,
            ),
            patch(
                "sglang.srt.plugins.kpaffinity.sglang_plugin.shutil.which",
                return_value="/usr/bin/numactl",
            ),
            patch.dict(
                sys.modules,
                {
                    "sglang": types.ModuleType("sglang"),
                    "sglang.srt": types.ModuleType("sglang.srt"),
                    "sglang.srt.utils": utils,
                },
            ),
            self.assertRaises(DeviceMappingError) as captured,
        ):
            _check_generic_binding_prerequisites()

        self.assertEqual(captured.exception.code, "MEMPOLICY_UNAVAILABLE")


class SglangGenericBranchTest(unittest.TestCase):
    def _run(self, batches, *, gpu_id: int = 0) -> int:
        resolver = MagicMock()
        resolver.resolve_all.side_effect = batches
        with (
            patch.dict("os.environ", {"ASCEND_RT_VISIBLE_DEVICES": "0"}),
            patch.object(sglang_generic, "SglangRuntimeProvider"),
            patch.object(
                sglang_generic,
                "GenericAffinityProvider",
                return_value=resolver,
            ),
        ):
            return resolve_sglang_numa_node(gpu_id)

    @staticmethod
    def _batch(
        *, committable: bool = True, fingerprint: str = "fp", node: int | None = 6
    ):
        return types.SimpleNamespace(
            committable=committable,
            visibility_fingerprint=fingerprint,
            failure_summary=("topology missing",),
            ordered_results=(
                types.SimpleNamespace(affinity=types.SimpleNamespace(numa_node=node)),
            ),
        )

    def test_non_committable_batch_is_rejected(self) -> None:
        with self.assertRaises(DeviceMappingError) as captured:
            self._run([self._batch(committable=False)] * 2)

        self.assertEqual(captured.exception.code, "BATCH_NOT_COMMITTABLE")

    def test_changed_snapshot_is_rejected(self) -> None:
        with self.assertRaises(DeviceMappingError) as captured:
            self._run([self._batch(fingerprint="a"), self._batch(fingerprint="b")])

        self.assertEqual(captured.exception.code, "SNAPSHOT_CHANGED")

    def test_unproven_node_is_rejected(self) -> None:
        batch = self._batch(node=None)
        with self.assertRaises(DeviceMappingError) as captured:
            self._run([batch, batch])

        self.assertEqual(captured.exception.code, "NUMA_UNKNOWN")

    def _plugin_modules(self, *, signature) -> dict[str, types.ModuleType]:
        hook_registry = MagicMock()
        plugins = types.ModuleType("sglang.srt.plugins")
        plugins.HookRegistry = hook_registry
        hook_registry_module = types.ModuleType("sglang.srt.plugins.hook_registry")
        hook_registry_module.HookType = types.SimpleNamespace(AROUND="around")
        utils = types.ModuleType("sglang.srt.utils")
        utils.numa_utils = types.SimpleNamespace(get_numa_node_if_available=signature)
        return {
            "sglang": types.ModuleType("sglang"),
            "sglang.srt": types.ModuleType("sglang.srt"),
            "sglang.srt.plugins": plugins,
            "sglang.srt.plugins.hook_registry": hook_registry_module,
            "sglang.srt.utils": utils,
        }

    def test_repeated_register_is_idempotent(self) -> None:
        modules = self._plugin_modules(signature=lambda server_args, gpu_id: None)
        try:
            with (
                patch.dict(sys.modules, modules),
                patch(
                    "sglang.srt.plugins.kpaffinity.sglang_plugin.load_plugin_mode",
                    return_value=PluginMode.AUTO,
                ),
                patch(
                    "sglang.srt.plugins.kpaffinity.sglang_plugin.load_plugin_config",
                    return_value=PluginConfig(),
                ),
            ):
                register()
                register()
        finally:
            if hasattr(register, "__kpaffinity_sglang_hook__"):
                delattr(register, "__kpaffinity_sglang_hook__")

        modules["sglang.srt.plugins"].HookRegistry.register.assert_called_once()

    def test_strict_mode_fails_on_incompatible_signature(self) -> None:
        modules = self._plugin_modules(signature=lambda server_args: None)
        try:
            with (
                patch.dict(sys.modules, modules),
                patch(
                    "sglang.srt.plugins.kpaffinity.sglang_plugin.load_plugin_mode",
                    return_value=PluginMode.STRICT,
                ),
                patch(
                    "sglang.srt.plugins.kpaffinity.sglang_plugin.load_plugin_config",
                    return_value=PluginConfig(),
                ),
                self.assertRaises(AffinityIntegrationError) as captured,
            ):
                register()
        finally:
            if hasattr(register, "__kpaffinity_sglang_hook__"):
                delattr(register, "__kpaffinity_sglang_hook__")

        self.assertEqual(captured.exception.code, "HOOK_SIGNATURE_MISMATCH")

    def test_registered_hook_preserves_explicit_node(self) -> None:
        modules = self._plugin_modules(signature=lambda server_args, gpu_id: None)
        try:
            with (
                patch.dict(sys.modules, modules),
                patch(
                    "sglang.srt.plugins.kpaffinity.sglang_plugin.load_plugin_mode",
                    return_value=PluginMode.AUTO,
                ),
                patch(
                    "sglang.srt.plugins.kpaffinity.sglang_plugin.load_plugin_config",
                    return_value=PluginConfig(),
                ),
            ):
                register()
        finally:
            if hasattr(register, "__kpaffinity_sglang_hook__"):
                delattr(register, "__kpaffinity_sglang_hook__")

        hook = modules["sglang.srt.plugins"].HookRegistry.register.call_args.args[1]
        server_args = types.SimpleNamespace(numa_node=5)
        result = hook(lambda args, gpu_id: 7, server_args, 0)

        self.assertEqual(result, 7)


class SglangRegistrationModeTest(unittest.TestCase):
    def test_off_mode_returns_without_framework_import(self) -> None:
        with (
            patch(
                "sglang.srt.plugins.kpaffinity.sglang_plugin.load_plugin_mode",
                return_value=PluginMode.OFF,
            ),
            patch.dict(sys.modules, {"sglang": types.ModuleType("sglang")}),
        ):
            register()

    def test_disabled_auto_bind_preserves_native_result(self) -> None:
        server_args = types.SimpleNamespace(numa_node=None)
        with patch.dict("os.environ", {"SGLANG_AUTO_NUMA_BIND": "0"}):
            result = _around_numa_query(
                lambda args, gpu_id: 9,
                server_args,
                gpu_id=0,
                mode=PluginMode.AUTO,
                provider="auto",
            )

        self.assertEqual(result, 9)


class SglangHookDecisionTest(unittest.TestCase):
    def test_v1_binding_does_not_require_numactl_command(self) -> None:
        node = MagicMock()
        node.is_dir.return_value = True
        fake_utils = types.ModuleType("sglang.srt.utils")
        fake_utils.numa_utils = types.SimpleNamespace(_can_set_mempolicy=lambda: True)
        with (
            patch.dict(
                sys.modules,
                {
                    "sglang": types.ModuleType("sglang"),
                    "sglang.srt": types.ModuleType("sglang.srt"),
                    "sglang.srt.utils": fake_utils,
                },
            ),
            patch.dict("os.environ", {"SGLANG_NUMA_BIND_V2": "0"}, clear=False),
            patch(
                "sglang.srt.plugins.kpaffinity.sglang_plugin.Path.glob",
                return_value=[node, node],
            ),
            patch("sglang.srt.plugins.kpaffinity.sglang_plugin.shutil.which") as which,
        ):
            _check_generic_binding_prerequisites()

        which.assert_not_called()

    def test_hook_signature_requires_server_args_and_gpu_id(self) -> None:
        _validate_hook_signature(lambda server_args, gpu_id: None)

        with self.assertRaisesRegex(RuntimeError, "missing parameters: gpu_id"):
            _validate_hook_signature(lambda server_args: None)

    def test_unvalidated_call_sites_are_identified(self) -> None:
        self.assertIn(
            "data-parallel",
            _unsupported_generic_call_site(
                types.SimpleNamespace(dp_size=2, use_ray=False)
            )
            or "",
        )
        self.assertIn(
            "Ray",
            _unsupported_generic_call_site(
                types.SimpleNamespace(dp_size=1, use_ray=True)
            )
            or "",
        )
        with patch.dict("os.environ", {"SGLANG_SET_CPU_AFFINITY": "1"}, clear=False):
            self.assertIn(
                "overwrite",
                _unsupported_generic_call_site(
                    types.SimpleNamespace(dp_size=1, use_ray=False)
                )
                or "",
            )

    def test_generic_node_forwards_ascend_provider(self) -> None:
        with (
            patch(
                "sglang.srt.plugins.kpaffinity.sglang_plugin._check_generic_binding_prerequisites"
            ),
            patch(
                "sglang.srt.plugins.kpaffinity.adapters.sglang_generic.resolve_sglang_numa_node",
                return_value=6,
            ) as resolve,
        ):
            self.assertEqual(_generic_node(0, "ascend-sysfs-pci"), 6)

        self.assertEqual(resolve.call_args.kwargs["provider"], "ascend-sysfs-pci")

    def test_native_node_classification_has_explicit_states(self) -> None:
        self.assertEqual(
            _classify_native_node(2).status,
            NativeStatus.VALID,
        )
        self.assertEqual(
            _classify_native_node(None).status,
            NativeStatus.PRESERVE_NATIVE,
        )
        self.assertEqual(
            _classify_native_node("node-1").status,
            NativeStatus.INVALID,
        )

    def test_explicit_node_is_preserved(self) -> None:
        server_args = types.SimpleNamespace(numa_node=[7])
        with (
            patch(
                "sglang.srt.plugins.kpaffinity.sglang_plugin._generic_node"
            ) as generic,
            self.assertLogs(
                "sglang.srt.plugins.kpaffinity.sglang_plugin", level="WARNING"
            ) as captured,
        ):
            result = _around_numa_query(
                lambda _args, _gpu: 7,
                server_args,
                0,
                mode=PluginMode.AUTO,
                provider="auto",
            )

        self.assertEqual(result, 7)
        generic.assert_not_called()
        self.assertTrue(
            any(
                "source=explicit generic_attempted=false" in message
                for message in captured.output
            )
        )

    def test_native_node_wins_over_generic_fallback(self) -> None:
        server_args = types.SimpleNamespace(numa_node=None)
        with (
            patch(
                "sglang.srt.plugins.kpaffinity.sglang_plugin._generic_node",
                return_value=4,
            ) as generic,
            self.assertLogs(
                "sglang.srt.plugins.kpaffinity.sglang_plugin", level="WARNING"
            ) as captured,
        ):
            result = _around_numa_query(
                lambda _args, _gpu: 2,
                server_args,
                0,
                mode=PluginMode.AUTO,
                provider="auto",
            )

        self.assertEqual(result, 2)
        generic.assert_not_called()
        self.assertTrue(
            any(
                "source=native generic_attempted=false" in message
                for message in captured.output
            )
        )

    def test_generic_node_is_used_when_native_query_is_empty(self) -> None:
        server_args = types.SimpleNamespace(numa_node=None, dp_size=1, use_ray=False)
        with patch(
            "sglang.srt.plugins.kpaffinity.sglang_plugin._generic_node", return_value=4
        ) as generic:
            result = _around_numa_query(
                lambda _args, _gpu: None,
                server_args,
                0,
                mode=PluginMode.AUTO,
                provider="auto",
            )

        self.assertEqual(result, 4)
        generic.assert_called_once_with(0, "auto")

    def test_unvalidated_call_site_does_not_run_generic_fallback(self) -> None:
        server_args = types.SimpleNamespace(numa_node=None, dp_size=2, use_ray=False)
        with patch(
            "sglang.srt.plugins.kpaffinity.sglang_plugin._generic_node"
        ) as generic:
            self.assertIsNone(
                _around_numa_query(
                    lambda _args, _gpu: None,
                    server_args,
                    0,
                    mode=PluginMode.AUTO,
                    provider="auto",
                )
            )
            with self.assertRaisesRegex(DeviceMappingError, "data-parallel"):
                _around_numa_query(
                    lambda _args, _gpu: None,
                    server_args,
                    0,
                    mode=PluginMode.STRICT,
                    provider="auto",
                )

        generic.assert_not_called()

    def test_expected_discovery_failure_skips_and_strict_failure_raises(self) -> None:
        server_args = types.SimpleNamespace(numa_node=None)
        error = DeviceMappingError(
            "identity unavailable", code="RUNTIME_IDENTITY_UNAVAILABLE"
        )
        with (
            patch(
                "sglang.srt.plugins.kpaffinity.sglang_plugin._generic_node",
                side_effect=error,
            ),
            self.assertLogs(
                "sglang.srt.plugins.kpaffinity.sglang_plugin", level="WARNING"
            ) as captured,
        ):
            result = _around_numa_query(
                lambda _args, _gpu: None,
                server_args,
                0,
                mode=PluginMode.AUTO,
                provider="auto",
            )

        self.assertIsNone(result)
        self.assertIn(
            "decision=fallback source=generic generic_attempted=true "
            "fallback=framework_native",
            "\n".join(captured.output),
        )
        with (
            patch(
                "sglang.srt.plugins.kpaffinity.sglang_plugin._generic_node",
                side_effect=error,
            ),
            self.assertRaises(DeviceMappingError),
        ):
            _around_numa_query(
                lambda _args, _gpu: None,
                server_args,
                0,
                mode=PluginMode.STRICT,
                provider="auto",
            )

    def test_unsupported_call_site_skip_is_audited(self) -> None:
        server_args = types.SimpleNamespace(numa_node=None, dp_size=2, use_ray=False)
        with (
            patch(
                "sglang.srt.plugins.kpaffinity.sglang_plugin._generic_node"
            ) as generic,
            self.assertLogs(
                "sglang.srt.plugins.kpaffinity.sglang_plugin", level="WARNING"
            ) as captured,
        ):
            result = _around_numa_query(
                lambda _args, _gpu: None,
                server_args,
                0,
                mode=PluginMode.AUTO,
                provider="auto",
            )

        self.assertIsNone(result)
        generic.assert_not_called()
        self.assertIn(
            "decision=skip source=generic generic_attempted=false "
            "fallback=framework_native",
            "\n".join(captured.output),
        )

    def test_unexpected_generic_error_propagates_in_auto_mode(self) -> None:
        server_args = types.SimpleNamespace(numa_node=None)
        with (
            patch(
                "sglang.srt.plugins.kpaffinity.sglang_plugin._generic_node",
                side_effect=RuntimeError("unexpected framework failure"),
            ),
            self.assertRaisesRegex(RuntimeError, "unexpected framework failure"),
        ):
            _around_numa_query(
                lambda _args, _gpu: None,
                server_args,
                0,
                mode=PluginMode.AUTO,
                provider="auto",
            )

    def test_invalid_native_node_is_a_contract_error(self) -> None:
        server_args = types.SimpleNamespace(numa_node=None)
        with self.assertRaises(NativeContractError):
            _around_numa_query(
                lambda _args, _gpu: "node-1",
                server_args,
                0,
                mode=PluginMode.AUTO,
                provider="auto",
            )

    def test_exact_cpu_policy_is_rejected_before_framework_import(self) -> None:
        with (
            patch(
                "sglang.srt.plugins.kpaffinity.sglang_plugin.load_plugin_config",
                return_value=PluginConfig(cpu_policy=CpuPolicy.EXACT),
            ),
            self.assertRaisesRegex(PluginConfigError, "exact CPU policy"),
        ):
            register()

    def test_unregistered_provider_is_rejected_for_sglang(self) -> None:
        with (
            patch(
                "sglang.srt.plugins.kpaffinity.sglang_plugin.load_plugin_mode",
                return_value=PluginMode.AUTO,
            ),
            patch(
                "sglang.srt.plugins.kpaffinity.sglang_plugin.load_plugin_config",
                return_value=PluginConfig(provider="unregistered-provider"),
            ),
            self.assertRaisesRegex(PluginConfigError, "not registered for SGLang"),
        ):
            register()

    def test_valid_signature_registers_hook(self) -> None:
        hook_registry = MagicMock()
        plugins = types.ModuleType("sglang.srt.plugins")
        plugins.HookRegistry = hook_registry
        hook_registry_module = types.ModuleType("sglang.srt.plugins.hook_registry")
        hook_registry_module.HookType = types.SimpleNamespace(AROUND="around")
        utils = types.ModuleType("sglang.srt.utils")
        utils.numa_utils = types.SimpleNamespace(
            get_numa_node_if_available=lambda server_args, gpu_id: None
        )
        try:
            with (
                patch.dict(
                    sys.modules,
                    {
                        "sglang": types.ModuleType("sglang"),
                        "sglang.srt": types.ModuleType("sglang.srt"),
                        "sglang.srt.plugins": plugins,
                        "sglang.srt.plugins.hook_registry": hook_registry_module,
                        "sglang.srt.utils": utils,
                    },
                ),
                patch(
                    "sglang.srt.plugins.kpaffinity.sglang_plugin.load_plugin_mode",
                    return_value=PluginMode.AUTO,
                ),
                patch(
                    "sglang.srt.plugins.kpaffinity.sglang_plugin.load_plugin_config",
                    return_value=PluginConfig(),
                ),
            ):
                register()

            hook_registry.register.assert_called_once()
            self.assertEqual(
                hook_registry.register.call_args.args[0],
                "sglang.srt.utils.numa_utils.get_numa_node_if_available",
            )
        finally:
            if hasattr(register, "__kpaffinity_sglang_hook__"):
                delattr(register, "__kpaffinity_sglang_hook__")

    def test_incompatible_signature_is_not_registered_in_auto_mode(self) -> None:
        hook_registry = MagicMock()
        plugins = types.ModuleType("sglang.srt.plugins")
        plugins.HookRegistry = hook_registry
        hook_registry_module = types.ModuleType("sglang.srt.plugins.hook_registry")
        hook_registry_module.HookType = types.SimpleNamespace(AROUND="around")
        utils = types.ModuleType("sglang.srt.utils")
        utils.numa_utils = types.SimpleNamespace(
            get_numa_node_if_available=lambda server_args: None
        )
        with (
            patch.dict(
                sys.modules,
                {
                    "sglang": types.ModuleType("sglang"),
                    "sglang.srt": types.ModuleType("sglang.srt"),
                    "sglang.srt.plugins": plugins,
                    "sglang.srt.plugins.hook_registry": hook_registry_module,
                    "sglang.srt.utils": utils,
                },
            ),
            patch(
                "sglang.srt.plugins.kpaffinity.sglang_plugin.load_plugin_mode",
                return_value=PluginMode.AUTO,
            ),
            patch(
                "sglang.srt.plugins.kpaffinity.sglang_plugin.load_plugin_config",
                return_value=PluginConfig(),
            ),
            self.assertLogs(
                "sglang.srt.plugins.kpaffinity.sglang_plugin", level="WARNING"
            ) as captured,
        ):
            register()

        hook_registry.register.assert_not_called()
        self.assertIn("Hook not registered", "\n".join(captured.output))


if __name__ == "__main__":
    unittest.main()
