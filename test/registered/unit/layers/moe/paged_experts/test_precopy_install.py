"""CPU unit tests for ``precopy.install`` layer discovery and multi-stream residual guards."""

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


def _make_moe_layer(scoring="softmax", **layer_attrs):
    """Build a single paged MoE decoder layer stub on CPU."""
    gpu = torch.zeros(K, H, dtype=torch.bfloat16)
    holder = SimpleNamespace(w=gpu)
    store = _CpuHostStore(rows_like(holder, ["w"]), E)
    method = object.__new__(PagedExpertsMoEMethod)
    method.num_resident = K
    method.device_executor = DeviceExecutor(
        base_method=None,
        store=store,
        residency=DeviceResidency(num_experts=E, num_slots=K, device="cpu"),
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
        gate=SimpleNamespace(weight=torch.zeros(E, H, dtype=torch.bfloat16)),
        topk=SimpleNamespace(topk_config=topk_config),
    )
    return SimpleNamespace(mlp=mlp, **layer_attrs), method


def _wrap_model(path, layers):
    """Build a nested model stub exposing ``layers`` at attribute ``path``."""
    cur = layers
    for attr in reversed(path):
        cur = SimpleNamespace(**{attr: cur})
    return cur


class TestPrecopyInstall(CustomTestCase):
    def setUp(self):
        del precopy.precopies[:]

    def tearDown(self):
        del precopy.precopies[:]

    @contextlib.contextmanager
    def _cpu_stream_patches(self):
        with (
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

    def test_find_decoder_layers_discovers_text_and_nested_vlms(self):
        """``_find_decoder_layers`` locates decoder layers across text-only CausalLMs,
        nested VLM wrappers, omni thinkers, and bare backbones."""
        layers = [torch.nn.Linear(4, 4), torch.nn.Linear(4, 4)]
        module_list = torch.nn.ModuleList(layers)
        paths = (
            ("model", "layers"),
            ("model", "model", "layers"),
            ("language_model", "model", "layers"),
            ("model", "language_model", "layers"),
            ("language_model", "layers"),
            ("thinker", "model", "layers"),
            ("layers",),
        )
        for path in paths:
            for container in (layers, module_list):
                with self.subTest(path=path, container=type(container).__name__):
                    model = _wrap_model(path, container)
                    self.assertEqual(precopy._find_decoder_layers(model), layers)

        # An empty outer container falls through to the populated nested path.
        fallback = SimpleNamespace(
            model=SimpleNamespace(layers=[]),
            language_model=SimpleNamespace(model=SimpleNamespace(layers=layers)),
        )
        self.assertEqual(precopy._find_decoder_layers(fallback), layers)
        self.assertEqual(precopy._find_decoder_layers(SimpleNamespace()), [])

    def test_install_links_nested_vlm_single_stream_layers(self):
        """Consecutive single-stream softmax paged MoE layers are linked regardless of
        whether the model exposes ``model.layers`` or a nested VLM hierarchy."""
        for path in (
            ("model", "layers"),
            ("model", "model", "layers"),
            ("language_model", "model", "layers"),
            ("model", "language_model", "layers"),
            ("language_model", "layers"),
        ):
            with self.subTest(path=path):
                del precopy.precopies[:]
                built = [_make_moe_layer() for _ in range(3)]
                layers = [layer for layer, _ in built]
                methods = [method for _, method in built]
                model = _wrap_model(path, layers)
                with (
                    self._cpu_stream_patches(),
                    self.assertLogs(precopy.logger, "INFO") as logs,
                ):
                    n = precopy.install(model)
                    # Calling install again (recapture) keeps the existing links.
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

    def test_install_skips_multi_stream_hyper_connection_layers(self):
        """Layers with multi-stream hyper-connection / mHC residuals skip zero-order
        pre-copy cleanly and log the reason; single-stream controls still link."""
        hc_cases = (
            {"mlp_hyper_connection": object()},
            {"attn_hyper_connection": object()},
            {"_ffn_mix": lambda x: x},
            {"ffn_hc": object()},
            {"attn_hc": object()},
            {"hc_ffn_fn": torch.zeros(1)},
            {"hc_mlp_layer": object()},
            {"hc_attn_layer": object()},
            {"hyper_connection_mixer": object()},
            {"hc_count": 4},
            {"hc_mult": 4},
        )
        for attrs in hc_cases:
            with self.subTest(attrs=tuple(attrs)):
                del precopy.precopies[:]
                built = [_make_moe_layer(**attrs) for _ in range(3)]
                layers = [layer for layer, _ in built]
                methods = [method for _, method in built]
                # Nested VLM path matching Qwen4 / BailingMM wrappers.
                model = _wrap_model(("model", "model", "layers"), layers)
                with (
                    self._cpu_stream_patches(),
                    self.assertLogs(precopy.logger, "INFO") as logs,
                ):
                    n = precopy.install(model)
                self.assertEqual(n, 0)
                self.assertEqual(
                    [m.device_executor.precopy_next is not None for m in methods],
                    [False, False, False],
                )
                self.assertTrue(
                    any(
                        "no pre-copy into 2 layer(s) with multi-stream hyper-connection residual"
                        in r
                        for r in logs.output
                    ),
                    logs.output,
                )

        # Single-stream control: hc_count=1 / hc_mult=1 / None attributes are NOT skipped.
        del precopy.precopies[:]
        built = [
            _make_moe_layer(hc_count=1, hc_mult=1, mlp_hyper_connection=None)
            for _ in range(3)
        ]
        layers = [layer for layer, _ in built]
        methods = [method for _, method in built]
        model = _wrap_model(("model", "model", "layers"), layers)
        with (
            self._cpu_stream_patches(),
            self.assertLogs(precopy.logger, "INFO") as logs,
        ):
            n = precopy.install(model)
        self.assertEqual(n, 2)
        self.assertEqual(
            [m.device_executor.precopy_next is not None for m in methods],
            [True, True, False],
        )
        self.assertFalse(any("no pre-copy into" in r for r in logs.output), logs.output)

    def test_install_skips_pairs_touching_a_multi_stream_layer(self):
        """In a mixed stack, only pairs adjacent to a multi-stream layer are skipped."""
        built = [
            _make_moe_layer(),
            _make_moe_layer(),
            _make_moe_layer(mlp_hyper_connection=object()),
            _make_moe_layer(),
        ]
        layers = [layer for layer, _ in built]
        methods = [method for _, method in built]
        model = _wrap_model(("model", "layers"), layers)
        with (
            self._cpu_stream_patches(),
            self.assertLogs(precopy.logger, "INFO") as logs,
        ):
            n = precopy.install(model)
        self.assertEqual(n, 1)
        self.assertEqual(
            [m.device_executor.precopy_next is not None for m in methods],
            [True, False, False, False],
        )
        self.assertTrue(
            any(
                "no pre-copy into 2 layer(s) with multi-stream hyper-connection residual"
                in r
                for r in logs.output
            ),
            logs.output,
        )

    def test_routing_skip_reason_takes_precedence_over_multi_stream_guard(self):
        """Models already skipped by ``_routing_ok`` (e.g. sigmoid routing) keep their
        existing skip reason even when they also use multi-stream residuals."""
        built = [_make_moe_layer(scoring="sigmoid", ffn_hc=object()) for _ in range(3)]
        layers = [layer for layer, _ in built]
        model = _wrap_model(("model", "layers"), layers)
        with (
            self._cpu_stream_patches(),
            self.assertLogs(precopy.logger, "INFO") as logs,
        ):
            n = precopy.install(model)
        self.assertEqual(n, 0)
        self.assertTrue(any("scoring 'sigmoid'" in r for r in logs.output), logs.output)


if __name__ == "__main__":
    unittest.main()
