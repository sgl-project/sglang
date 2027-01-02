"""CPU unit tests for ``precopy.install`` hyper-connection residual guard."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.moe.paged_experts import precopy
from sglang.srt.layers.moe.paged_experts.executor import DeviceExecutor
from sglang.srt.layers.moe.paged_experts.method import PagedExpertsMoEMethod
from sglang.srt.layers.moe.paged_experts.residency import DeviceResidency
from sglang.srt.layers.moe.paged_experts.store import HostExpertStore, rows_like
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

E, K, H, TOP_K = 16, 8, 32, 4


class _CpuHostStore(HostExpertStore):
    """HostExpertStore on CPU that keeps ``HostExpertStore.gather`` intact."""

    def _alloc(self, shape, dtype):
        return torch.empty(shape, dtype=dtype)


class _DummyStream:
    def synchronize(self):
        pass


def _make_moe_layer(scoring="softmax", num_experts=E, num_resident=K, **layer_attrs):
    """Build a single paged MoE decoder layer stub on CPU."""
    gpu = torch.zeros(num_resident, H, dtype=torch.bfloat16)
    holder = SimpleNamespace(w=gpu)
    store = _CpuHostStore(rows_like(holder, ["w"]), num_experts)
    method = PagedExpertsMoEMethod(
        base_method=None,
        expert_format=None,
        num_experts=num_experts,
        num_resident=num_resident,
    )
    method.device_executor = DeviceExecutor(
        base_method=None,
        store=store,
        residency=DeviceResidency(
            num_experts=num_experts, num_slots=num_resident, device="cpu"
        ),
        contract=None,
        routed_scaling_factor=1.0,
    )
    topk_config = SimpleNamespace(
        top_k=TOP_K,
        scoring_func=scoring,
        use_grouped_topk=False,
        custom_routing_function=None,
        correction_bias=None,
    )
    mlp = SimpleNamespace(
        experts=SimpleNamespace(quant_method=method),
        gate=SimpleNamespace(weight=torch.zeros(num_experts, H, dtype=torch.bfloat16)),
        topk=SimpleNamespace(topk_config=topk_config),
    )
    return SimpleNamespace(mlp=mlp, **layer_attrs), method


class TestPrecopyInstall(CustomTestCase):
    def setUp(self):
        del precopy.precopies[:]

    def tearDown(self):
        del precopy.precopies[:]

    @contextlib.contextmanager
    def _cpu_stream_patches(self):
        with (
            patch.object(precopy, "is_cuda_alike", return_value=True),
            patch.object(precopy, "create_device_stream", return_value=_DummyStream()),
            patch.object(
                precopy,
                "device_stream_context",
                side_effect=lambda _s: contextlib.nullcontext(),
            ),
            patch.object(precopy, "copy_blocks", return_value=4),
            patch.object(precopy, "get_device_core_count", return_value=8),
        ):
            yield

    def test_install_links_single_stream_layers(self):
        """Consecutive single-stream softmax paged MoE layers (no ``hc_count`` or
        ``hc_count=1``) are linked and recapture preserves existing links."""
        for layer_attrs in ({}, {"hc_count": 1}, {"hc_count": None}):
            with self.subTest(layer_attrs=layer_attrs):
                del precopy.precopies[:]
                built = [_make_moe_layer(**layer_attrs) for _ in range(3)]
                layers = [layer for layer, _ in built]
                methods = [method for _, method in built]
                model = SimpleNamespace(model=SimpleNamespace(layers=layers))
                with (
                    self._cpu_stream_patches(),
                    self.assertLogs(precopy.logger, "INFO") as logs,
                ):
                    n = precopy.install(model)
                    n_again = precopy.install(model)
                self.assertEqual(n, 2)
                self.assertEqual(n_again, 2)
                self.assertEqual(
                    [m.device_executor.precopy_next is not None for m in methods],
                    [True, True, False],
                )
                self.assertTrue(
                    any("into 2 of 3 MoE layers" in r for r in logs.output), logs.output
                )

    def test_install_skips_hyper_connection_layers(self):
        """Target layers with ``hc_count > 1`` skip zero-order pre-copy and log the reason."""
        for hc_counts, expected_links, expected_skipped in (
            ([4, 4, 4], [False, False, False], 2),
            ([1, 4, 1], [False, True, False], 1),
        ):
            with self.subTest(hc_counts=hc_counts):
                del precopy.precopies[:]
                built = [_make_moe_layer(hc_count=hc) for hc in hc_counts]
                layers = [layer for layer, _ in built]
                methods = [method for _, method in built]
                model = SimpleNamespace(model=SimpleNamespace(layers=layers))
                with (
                    self._cpu_stream_patches(),
                    self.assertLogs(precopy.logger, "INFO") as logs,
                ):
                    n = precopy.install(model)
                self.assertEqual(n, sum(expected_links))
                self.assertEqual(
                    [m.device_executor.precopy_next is not None for m in methods],
                    expected_links,
                )
                self.assertTrue(
                    any(
                        f"no pre-copy into {expected_skipped} layer(s) with a hyper-connection residual"
                        in r
                        for r in logs.output
                    ),
                    logs.output,
                )

    def test_routing_skip_reason_takes_precedence_over_hc_guard(self):
        """Models already skipped by ``_routing_ok`` (e.g. sigmoid routing) keep their
        existing skip reason even when ``hc_count > 1``."""
        built = [_make_moe_layer(scoring="sigmoid", hc_count=4) for _ in range(3)]
        layers = [layer for layer, _ in built]
        model = SimpleNamespace(model=SimpleNamespace(layers=layers))
        with (
            self._cpu_stream_patches(),
            self.assertLogs(precopy.logger, "INFO") as logs,
        ):
            n = precopy.install(model)
        self.assertEqual(n, 0)
        self.assertTrue(any("scoring 'sigmoid'" in r for r in logs.output), logs.output)
        self.assertFalse(any("hyper-connection" in r for r in logs.output), logs.output)

    def test_install_skips_high_residency_hyper_connection_links_only(self):
        """HC-aware pre-copy skips targets whose resident slots exceed the HC residency
        cutoff, while plain single-stream softmax links keep zero-order pre-copy."""
        from sglang.srt.layers.hyperconnection import (
            GatedResidual,
            HyperConnectionConfig,
        )

        def _hc():
            cfg = HyperConnectionConfig(
                hc_count=4,
                hidden_size=H,
                params_dtype=torch.bfloat16,
                hc_lowrank=8,
                hc_per_branch_norm=True,
            )
            return GatedResidual(cfg)

        for num_resident, hc, expected_links in (
            (8, True, 2),
            (9, True, 0),
            (24, False, 2),
        ):
            with self.subTest(num_resident=num_resident, hc=hc):
                del precopy.precopies[:]
                built = []
                for _ in range(3):
                    attrs = {"hc_count": 4, "mlp_hyper_connection": _hc()} if hc else {}
                    layer, method = _make_moe_layer(
                        num_experts=32, num_resident=num_resident, **attrs
                    )
                    built.append((layer, method))
                layers = [l for l, _ in built]
                model = SimpleNamespace(model=SimpleNamespace(layers=layers))
                with (
                    self._cpu_stream_patches(),
                    self.assertLogs(precopy.logger, "INFO") as logs,
                ):
                    n = precopy.install(model)
                self.assertEqual(n, expected_links)
                if hc and expected_links == 0:
                    self.assertTrue(
                        any(
                            "most experts already resident on a hyper-connection read"
                            in r
                            for r in logs.output
                        ),
                        logs.output,
                    )

    def test_launch_skips_hyper_connection_link_when_streams_missing(self):
        """An HC link whose ``streams`` handoff did not run must not fall back to
        planning from ``hidden_states[:1]``."""
        from sglang.srt.layers.hyperconnection import (
            GatedResidual,
            HyperConnectionConfig,
        )

        _, method = _make_moe_layer()
        cfg = HyperConnectionConfig(
            hc_count=4,
            hidden_size=H,
            params_dtype=torch.bfloat16,
            hc_lowrank=8,
            hc_per_branch_norm=True,
        )
        pre = precopy.Precopy(
            method=method,
            weight=torch.zeros(E, H, dtype=torch.bfloat16),
            top_k=TOP_K,
            stream=_DummyStream(),
            blocks=4,
            target_mix=GatedResidual(cfg),
            max_rows=1,
        )
        with patch(
            "sglang.kernels.ops.moe.paged_experts.paged_experts_precopy_plan",
            side_effect=AssertionError("must not plan without streams handoff"),
        ):
            pre.launch(torch.randn(1, H, dtype=torch.bfloat16))
        self.assertEqual(pre.keep, [])


if __name__ == "__main__":
    unittest.main()
