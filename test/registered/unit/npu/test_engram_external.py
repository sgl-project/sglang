import contextlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

from sglang.srt.arg_groups.engram_config import EngramConfig
from sglang.srt.hardware_backend.npu import offload_backend
from sglang.srt.hardware_backend.npu.modules import engram_ssd
from sglang.test.test_utils import CustomTestCase


class ExternalConfigTest(CustomTestCase):
    def test_external_spec(self):
        spec = "mf://engram/ssd?manifest=m.json&connections=c.json&revision=v"
        config = EngramConfig.from_dict(
            {"placement": "external", "external": {"table": spec}}
        )
        self.assertEqual(config.placement, "external")
        self.assertEqual(config.external.table, spec)

    def test_legacy_ssd_converts_to_spec(self):
        config = EngramConfig.from_dict(
            {
                "placement": "ssd",
                "ssd": {
                    "manifest": "manifest.json",
                    "connection": "connection.json",
                    "model_revision": "revision",
                },
            }
        )
        self.assertEqual(config.placement, "external")
        self.assertEqual(
            config.external.table,
            "mf://engram/ssd?manifest=manifest.json&connections=connection.json&revision=revision",
        )

    def test_reject_incompatible_routes(self):
        options = {
            "placement": "external",
            "external": {"table": "mf://engram/ssd?manifest=m&connections=c&revision=v"},
        }
        for changes in (
            {"placement": "cpu"},
            {"pool": {}},
            {"replication": "per_node"},
            {"lookup": "all_reduce"},
            {"group_size": 2},
            {"host_uva": True},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                EngramConfig.from_dict(dict(options, **changes))

    def test_required_and_unknown_fields(self):
        for bad in (
            {},
            {"table": ""},
            {"table": "spec", "capacity": 1},
            {"manifest": "m", "connection": "c"},
            {"manifest": "m", "connection": "c", "model_revision": "v", "write": True},
        ):
            with self.subTest(config=bad), self.assertRaises(ValueError):
                EngramConfig.from_dict({"placement": "ssd", "ssd": bad})
        with self.assertRaises(ValueError):
            EngramConfig.from_dict({"placement": "external"})
        with self.assertRaises(ValueError):
            EngramConfig.from_dict({"placement": "cpu", "external": {"table": "spec"}})

    def test_default_route_unchanged(self):
        self.assertEqual(EngramConfig.from_dict({}).placement, "gpu")
        self.assertIsNone(EngramConfig.from_dict({"placement": "cpu"}).external)


class ExternalBackendTest(CustomTestCase):
    def backend(self, scales_loaded, dim=64):
        self.addCleanup(offload_backend.set_active_backend, None)
        table = Mock(
            total_rows=3,
            row_start=0,
            width=dim,
            dtype="int8",
            scales_loaded=scales_loaded,
            lookup=Mock(return_value=torch.empty((2, 2, dim), dtype=torch.bfloat16)),
        )
        session = SimpleNamespace(
            device=torch.device("cpu"), table=Mock(return_value=table)
        )
        offload = SimpleNamespace(
            open_session=Mock(return_value=session),
            has_session=Mock(return_value=True),
        )
        config = EngramConfig.from_dict(
            {
                "placement": "external",
                "external": {"table": "mf://engram/ssd?manifest=m&connections=c&revision=v"},
            }
        )
        parallel = SimpleNamespace(tp_size=1, tp_rank=0, dp_size=1, pp_size=1, nnodes=1)
        layout = SimpleNamespace(layer_ids=(5,), num_embeddings=(3,))
        with (
            patch.object(engram_ssd, "_offload", return_value=offload),
            patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
            patch(
                "sglang.srt.runtime_context.get_exec",
                return_value=SimpleNamespace(
                    offload=SimpleNamespace(engram_config=config)
                ),
            ),
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=True,
            ),
        ):
            backend = engram_ssd.NpuEngramExternalBackend(layout, dim, 5, {})
        session.table.assert_called_with(5, rows=3, width=dim, dtype="int8")
        return backend, table, offload

    def test_non_multiple_dim_uses_tail_scale_group(self):
        backend, _, _ = self.backend(scales_loaded=True, dim=33)
        embed = torch.nn.Module()
        backend.install_params(embed)
        self.assertEqual(tuple(embed.scale.shape), (3, 2))
        backend._load_weight_rows(embed.weight, torch.zeros((3, 33), dtype=torch.int8))
        backend._load_scale_rows(
            embed.scale, torch.full((3, 2), 127, dtype=torch.uint8)
        )
        backend.finish_load("embedding")
        ids = torch.tensor([[2, 0], [1, 0]], dtype=torch.int64)
        self.assertEqual(tuple(backend.gather(ids).shape), (2, 2, 33))

    def test_parameter_loaders_and_lookup(self):
        backend, table, _ = self.backend(scales_loaded=False)
        embed = torch.nn.Module()
        backend.install_params(embed)
        self.assertTrue(embed.weight.is_meta)
        codes = torch.zeros((3, 64), dtype=torch.int8)
        scales = torch.full((3, 2), 127, dtype=torch.uint8)
        embed.weight.weight_loader(embed.weight, codes)
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            backend.finish_load("embedding")
        embed.scale.weight_loader(embed.scale, scales)
        table.bind_scales.assert_called_once()
        backend.finish_load("embedding")
        with self.assertRaisesRegex(RuntimeError, "online"):
            embed.weight.weight_loader(embed.weight, codes)
        ids = torch.tensor([[2, 0], [1, 0]], dtype=torch.int64)
        out = backend.gather(ids)
        table.lookup.assert_called_once_with(ids)
        self.assertEqual(out.shape, (2, 2, 64))

    def test_manifest_scales_skip_bind(self):
        backend, table, _ = self.backend(scales_loaded=True)
        embed = torch.nn.Module()
        backend.install_params(embed)
        backend._load_weight_rows(embed.weight, torch.zeros((3, 64), dtype=torch.int8))
        backend._load_scale_rows(
            embed.scale, torch.full((3, 2), 127, dtype=torch.uint8)
        )
        table.bind_scales.assert_not_called()
        backend.finish_load("embedding")

    def test_session_helpers_forward(self):
        session = Mock()
        session.check_async.return_value = Mock()
        offload = SimpleNamespace(
            has_session=Mock(return_value=True),
            error_scope=Mock(),
            check_errors=Mock(),
            close_session=Mock(),
        )
        with patch.object(engram_ssd, "_offload", return_value=offload):
            self.assertTrue(engram_ssd.has_ssd_session())
            engram_ssd.check_ssd_errors()
            engram_ssd.close_ssd_session()
        offload.check_errors.assert_called_once()
        offload.close_session.assert_called_once()

    def test_helpers_noop_without_memfabric(self):
        failures = (
            ModuleNotFoundError("No module named 'memfabric_hybrid'"),
            ImportError("cannot import name 'ssd_offload' from 'memfabric_hybrid'"),
        )
        for failure in failures:
            with self.subTest(failure=type(failure).__name__):
                with patch.object(engram_ssd, "_offload", side_effect=failure):
                    self.assertFalse(engram_ssd.has_ssd_session())
                    engram_ssd.check_ssd_errors()
                    with engram_ssd.ssd_error_scope() as checks:
                        self.assertEqual(checks, [])
                    engram_ssd.close_ssd_session()

    def test_error_scope_helpers_forward_checks(self):
        checks = [Mock(), Mock()]
        offload = SimpleNamespace(
            has_session=Mock(return_value=True),
            error_scope=Mock(return_value=contextlib.nullcontext(checks)),
            check_errors=Mock(),
        )
        with patch.object(engram_ssd, "_offload", return_value=offload):
            self.assertTrue(engram_ssd.has_ssd_session())
            with engram_ssd.ssd_error_scope() as collected:
                self.assertIs(collected, checks)
            engram_ssd.check_ssd_errors()
        offload.error_scope.assert_called_once()
        offload.check_errors.assert_called_once()

    def test_backend_registers_generic_offload_hooks(self):
        backend, _, _ = self.backend(scales_loaded=True)
        self.assertIs(offload_backend.get_active_backend(), backend)
        check = Mock()
        offload = SimpleNamespace(
            error_scope=Mock(return_value=contextlib.nullcontext([check])),
            check_errors=Mock(),
        )
        with patch.object(engram_ssd, "_offload", return_value=offload):
            with offload_backend.error_scope() as checks:
                self.assertEqual(checks, [check])
            offload_backend.check_errors()
        offload.error_scope.assert_called_once()
        offload.check_errors.assert_called_once()


if __name__ == "__main__":
    unittest.main()
