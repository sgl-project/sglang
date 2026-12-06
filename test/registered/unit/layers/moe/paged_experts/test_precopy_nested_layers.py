"""precopy.install discovers nested VLM decoder stacks and isolates links per stack."""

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

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _CpuHostStore(HostExpertStore):
    """HostExpertStore on CPU that keeps ``HostExpertStore.gather`` intact."""

    def _alloc(self, shape, dtype):
        return torch.empty(shape, dtype=dtype)


class _FakeStream:
    def synchronize(self) -> None:
        pass


def _make_moe_layer(
    num_experts: int = 8,
    num_resident: int = 6,
    top_k: int = 2,
    hidden: int = 16,
    scoring: str = "softmax",
    dtype: torch.dtype = torch.bfloat16,
    hc_count: int | None = None,
):
    gpu = torch.zeros((num_resident, hidden), dtype=dtype)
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
    experts = torch.nn.Module()
    experts.quant_method = method
    topk = torch.nn.Module()
    topk.topk_config = SimpleNamespace(
        top_k=top_k,
        scoring_func=scoring,
        use_grouped_topk=False,
        custom_routing_function=None,
        correction_bias=None,
    )
    moe = torch.nn.Module()
    moe.experts = experts
    moe.gate = torch.nn.Linear(hidden, num_experts, bias=False, dtype=dtype)
    moe.topk = topk
    layer = torch.nn.Module()
    layer.mlp = moe
    if hc_count is not None:
        layer.hc_count = hc_count
    return layer, method


def _make_dense_layer():
    layer = torch.nn.Module()
    layer.mlp = torch.nn.Linear(4, 4)
    return layer


def _wrap_nn_module(path: tuple[str, ...], layers) -> torch.nn.Module:
    cur: torch.nn.Module = torch.nn.ModuleList(layers)
    for attr in reversed(path):
        parent = torch.nn.Module()
        setattr(parent, attr, cur)
        cur = parent
    return cur


class _ProxyWrapper:
    """Mimics ``MiniCPMV``: non-``nn.Module`` wrapper delegating attrs via ``__getattr__``."""

    def __init__(self, inner: torch.nn.Module) -> None:
        self.inner = inner

    def __getattr__(self, name: str):
        return getattr(self.inner, name)


class TestPrecopyNestedLayers(CustomTestCase):
    def setUp(self) -> None:
        super().setUp()
        del precopy.precopies[:]

    def tearDown(self) -> None:
        del precopy.precopies[:]
        super().tearDown()

    @staticmethod
    @contextlib.contextmanager
    def _cpu_stream_patches():
        created = []

        def _create_stream(_device):
            s = _FakeStream()
            created.append(s)
            return s

        with (
            patch.object(precopy, "is_cuda_alike", return_value=True),
            patch.object(precopy, "create_device_stream", side_effect=_create_stream),
            patch.object(
                precopy,
                "device_stream_context",
                side_effect=lambda _s: contextlib.nullcontext(),
            ),
            patch.object(precopy, "get_device_core_count", return_value=64),
        ):
            yield created

    def test_install_discovers_nn_module_nested_vlm_paths(self):
        paths = (
            ("model", "layers"),
            ("llm", "layers"),
            ("thinker", "model", "layers"),
            ("language_model", "model", "layers"),
            ("model", "model", "layers"),
            ("model", "language_model", "layers"),
            ("language_model", "layers"),
            ("thinker", "language_model", "model", "layers"),
            # Arbitrary future wrapper path works automatically via model.modules().
            ("custom_wrapper", "backbone", "blocks"),
        )
        for path in paths:
            with self.subTest(path=path):
                del precopy.precopies[:]
                built = [_make_moe_layer() for _ in range(3)]
                layers = [_make_dense_layer()] + [layer for layer, _ in built]
                methods = [method for _, method in built]
                model = _wrap_nn_module(path, layers)

                with (
                    self._cpu_stream_patches() as created_streams,
                    self.assertLogs(precopy.logger, "INFO") as logs,
                ):
                    n = precopy.install(model)

                self.assertEqual(n, 2)
                self.assertEqual(len(precopy.precopies), 2)
                self.assertEqual(len(created_streams), 1)
                self.assertEqual(
                    [m.device_executor.precopy_next is not None for m in methods],
                    [True, True, False],
                )
                self.assertIs(
                    methods[0].device_executor.precopy_next.method, methods[1]
                )
                self.assertIs(
                    methods[1].device_executor.precopy_next.method, methods[2]
                )
                self.assertTrue(
                    any(
                        "pre-copy of predicted experts into 2 of 3 MoE layers" in r
                        for r in logs.output
                    ),
                    logs.output,
                )

    def test_install_discovers_proxy_wrapper_delegating_modules(self):
        built = [_make_moe_layer() for _ in range(3)]
        inner = _wrap_nn_module(("llm", "layers"), [layer for layer, _ in built])
        proxy = _ProxyWrapper(inner)
        methods = [method for _, method in built]

        with self._cpu_stream_patches():
            n = precopy.install(proxy)

        self.assertEqual(n, 2)
        self.assertEqual(
            [m.device_executor.precopy_next is not None for m in methods],
            [True, True, False],
        )

    def test_install_skips_preceding_non_moe_and_empty_module_lists(self):
        # Mimics MiniCPM-V 4.7 where vision encoder / merger ModuleLists appear
        # before or alongside llm.layers, and intra-layer ModuleLists sit inside
        # each decoder layer, without triggering an early return or mislinking.
        built = [_make_moe_layer() for _ in range(3)]
        for layer, _ in built:
            layer.aux_mlps = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
        methods = [method for _, method in built]

        model = torch.nn.Module()
        model.vpm = torch.nn.Module()
        model.vpm.layers = torch.nn.ModuleList(
            [_make_dense_layer(), _make_dense_layer()]
        )
        model.vit_merger = torch.nn.Module()
        model.vit_merger.mlp = torch.nn.ModuleList([torch.nn.Linear(4, 4)])
        model.empty_stack = torch.nn.ModuleList()
        model.llm = torch.nn.Module()
        model.llm.layers = torch.nn.ModuleList([layer for layer, _ in built])

        with self._cpu_stream_patches():
            n = precopy.install(model)

        self.assertEqual(n, 2)
        self.assertEqual(
            [m.device_executor.precopy_next is not None for m in methods],
            [True, True, False],
        )
        self.assertIs(methods[0].device_executor.precopy_next.method, methods[1])
        self.assertIs(methods[1].device_executor.precopy_next.method, methods[2])

    def test_install_deduplicates_aliased_submodules(self):
        def _make_aliased_submodule(layers):
            shared_backbone = torch.nn.Module()
            shared_backbone.layers = torch.nn.ModuleList(layers)
            model = torch.nn.Module()
            model.language_model = torch.nn.Module()
            model.language_model.model = shared_backbone
            model.model = shared_backbone
            return model

        def _make_distinct_module_list_alias(layers):
            shared_backbone = torch.nn.Module()
            shared_backbone.layers = torch.nn.ModuleList(layers)
            model = torch.nn.Module()
            model.language_model = torch.nn.Module()
            model.language_model.model = shared_backbone
            model.alias_layers = torch.nn.ModuleList(list(shared_backbone.layers))
            self.assertIsNot(shared_backbone.layers, model.alias_layers)
            return model

        def _make_intra_list_reused_layers(layers):
            model = torch.nn.Module()
            model.layers = torch.nn.ModuleList(
                [layers[0], layers[1], layers[2], layers[0]]
            )
            return model

        cases = (
            ("aliased_submodule", _make_aliased_submodule),
            ("distinct_module_list_sharing_layers", _make_distinct_module_list_alias),
            ("intra_list_reused_layers", _make_intra_list_reused_layers),
        )
        for name, build_model in cases:
            with self.subTest(case=name):
                del precopy.precopies[:]
                built = [_make_moe_layer() for _ in range(3)]
                layers = [layer for layer, _ in built]
                methods = [method for _, method in built]
                model = build_model(layers)

                with (
                    self._cpu_stream_patches() as created_streams,
                    self.assertLogs(precopy.logger, "INFO") as logs,
                ):
                    n = precopy.install(model)

                self.assertEqual(n, 2)
                self.assertEqual(len(precopy.precopies), 2)
                self.assertEqual(len(created_streams), 1)
                self.assertEqual(
                    [m.device_executor.precopy_next is not None for m in methods],
                    [True, True, False],
                )
                self.assertIs(
                    methods[0].device_executor.precopy_next.method, methods[1]
                )
                self.assertIs(
                    methods[1].device_executor.precopy_next.method, methods[2]
                )
                self.assertTrue(
                    any(
                        "pre-copy of predicted experts into 2 of 3 MoE layers" in r
                        for r in logs.output
                    ),
                    logs.output,
                )

    def test_install_isolates_multiple_moe_stacks(self):
        # Distinct ModuleLists (e.g. thinker vs talker) must be linked internally
        # and NEVER cross-linked across stack boundaries.
        thinker_built = [_make_moe_layer() for _ in range(3)]
        talker_built = [_make_moe_layer() for _ in range(3)]
        thinker_methods = [m for _, m in thinker_built]
        talker_methods = [m for _, m in talker_built]

        model = torch.nn.Module()
        model.thinker = _wrap_nn_module(
            ("model", "layers"), [layer for layer, _ in thinker_built]
        )
        model.talker = _wrap_nn_module(
            ("model", "layers"), [layer for layer, _ in talker_built]
        )

        with (
            self._cpu_stream_patches() as created_streams,
            self.assertLogs(precopy.logger, "INFO") as logs,
        ):
            n = precopy.install(model)

        self.assertEqual(n, 4)
        self.assertEqual(len(precopy.precopies), 4)
        self.assertEqual(len(created_streams), 1)
        self.assertEqual(
            [m.device_executor.precopy_next is not None for m in thinker_methods],
            [True, True, False],
        )
        self.assertEqual(
            [m.device_executor.precopy_next is not None for m in talker_methods],
            [True, True, False],
        )
        # Last thinker layer MUST NOT link into first talker layer.
        self.assertIsNone(thinker_methods[-1].device_executor.precopy_next)
        self.assertIs(
            thinker_methods[0].device_executor.precopy_next.method, thinker_methods[1]
        )
        self.assertIs(
            talker_methods[0].device_executor.precopy_next.method, talker_methods[1]
        )
        self.assertTrue(
            any(
                "pre-copy of predicted experts into 4 of 6 MoE layers" in r
                for r in logs.output
            ),
            logs.output,
        )

    def test_install_fallback_non_nn_module_stubs(self):
        for container in (list, tuple, torch.nn.ModuleList):
            with self.subTest(container=container.__name__):
                del precopy.precopies[:]
                built = [_make_moe_layer() for _ in range(3)]
                methods = [method for _, method in built]
                stub = SimpleNamespace(
                    model=SimpleNamespace(
                        layers=container([layer for layer, _ in built])
                    )
                )

                with self._cpu_stream_patches():
                    n = precopy.install(stub)

                self.assertEqual(n, 2)
                self.assertEqual(
                    [m.device_executor.precopy_next is not None for m in methods],
                    [True, True, False],
                )
                self.assertIs(
                    methods[0].device_executor.precopy_next.method, methods[1]
                )
                self.assertIs(
                    methods[1].device_executor.precopy_next.method, methods[2]
                )

    def test_install_missing_empty_or_single_layer_returns_zero(self):
        cases = (
            ("missing_stub", SimpleNamespace()),
            ("empty_nn_module", _wrap_nn_module(("llm", "layers"), [])),
            (
                "single_moe",
                _wrap_nn_module(("thinker", "model", "layers"), [_make_moe_layer()[0]]),
            ),
            (
                "two_isolated_singletons",
                self._make_two_singleton_stacks(),
            ),
        )
        for name, model in cases:
            with self.subTest(case=name):
                precopy.precopies.append(SimpleNamespace())
                with self._cpu_stream_patches() as created_streams:
                    n = precopy.install(model)
                self.assertEqual(n, 0)
                self.assertEqual(len(precopy.precopies), 0)
                self.assertEqual(len(created_streams), 0)

    @staticmethod
    def _make_two_singleton_stacks() -> torch.nn.Module:
        model = torch.nn.Module()
        model.a = _wrap_nn_module(("layers",), [_make_moe_layer()[0]])
        model.b = _wrap_nn_module(("layers",), [_make_moe_layer()[0]])
        return model

    def test_install_recapture_is_idempotent(self):
        for path in (
            ("model", "layers"),
            ("llm", "layers"),
            ("language_model", "model", "layers"),
            ("thinker", "model", "layers"),
        ):
            with self.subTest(path=path):
                del precopy.precopies[:]
                built = [_make_moe_layer() for _ in range(3)]
                methods = [method for _, method in built]
                model = _wrap_nn_module(path, [layer for layer, _ in built])

                with self._cpu_stream_patches() as created_streams:
                    first = precopy.install(model)
                    first_links = [m.device_executor.precopy_next for m in methods]
                    second = precopy.install(model)
                    second_links = [m.device_executor.precopy_next for m in methods]

                self.assertEqual(first, 2)
                self.assertEqual(second, 2)
                self.assertEqual(len(created_streams), 1)
                for a, b in zip(first_links, second_links):
                    self.assertIs(a, b)

    def test_install_nested_stack_respects_hyper_connection_guard(self):
        built = [_make_moe_layer(hc_count=hc) for hc in (1, 4, 1)]
        layers = [layer for layer, _ in built]
        methods = [method for _, method in built]
        model = _wrap_nn_module(("language_model", "model", "layers"), layers)

        with (
            self._cpu_stream_patches() as created_streams,
            self.assertLogs(precopy.logger, "INFO") as logs,
        ):
            n = precopy.install(model)

        self.assertEqual(n, 1)
        self.assertEqual(len(created_streams), 1)
        self.assertEqual(
            [m.device_executor.precopy_next is not None for m in methods],
            [False, True, False],
        )
        self.assertIs(methods[1].device_executor.precopy_next.method, methods[2])
        self.assertTrue(
            any(
                "no pre-copy into 1 layer(s) with a hyper-connection residual" in r
                for r in logs.output
            ),
            logs.output,
        )

    def test_install_nested_hc_stacks_wire_gated_residual_per_stack(self):
        from sglang.srt.layers.hyperconnection import (
            GatedResidual,
            HyperConnectionConfig,
        )

        self.enterContext(torch._dynamo.config.patch(disable=True))
        hc_cfg = HyperConnectionConfig(
            hc_count=4,
            hidden_size=16,
            params_dtype=torch.bfloat16,
            hc_lowrank=8,
            hc_per_branch_norm=True,
        )

        def _make_hc_stack(count: int):
            built = [_make_moe_layer(hc_count=4) for _ in range(count)]
            reads = []
            for layer, _ in built:
                read = GatedResidual(hc_cfg)
                layer.mlp_hyper_connection = read
                reads.append(read)
            return [layer for layer, _ in built], [m for _, m in built], reads

        thinker_layers, thinker_methods, thinker_reads = _make_hc_stack(2)
        talker_layers, talker_methods, talker_reads = _make_hc_stack(2)
        model = torch.nn.Module()
        model.thinker = _wrap_nn_module(("model", "layers"), thinker_layers)
        model.talker = _wrap_nn_module(("model", "layers"), talker_layers)

        with (
            self._cpu_stream_patches() as created_streams,
            self.assertLogs(precopy.logger, "INFO") as logs,
        ):
            n = precopy.install(model)

        self.assertEqual(n, 2)
        self.assertEqual(len(created_streams), 1)
        thinker_link = thinker_methods[0].device_executor.precopy_next
        talker_link = talker_methods[0].device_executor.precopy_next
        self.assertIsNotNone(thinker_link)
        self.assertIsNotNone(talker_link)
        self.assertIs(thinker_link.target_mix, thinker_reads[1])
        self.assertEqual(thinker_link.max_rows, 1)
        self.assertIs(thinker_reads[0].precopy, thinker_link)
        self.assertIsNone(thinker_methods[1].device_executor.precopy_next)
        self.assertIsNone(thinker_reads[1].precopy)
        self.assertIs(talker_link.target_mix, talker_reads[1])
        self.assertEqual(talker_link.max_rows, 1)
        self.assertIs(talker_reads[0].precopy, talker_link)
        self.assertIsNone(talker_methods[1].device_executor.precopy_next)
        self.assertIsNone(talker_reads[1].precopy)
        self.assertTrue(
            any(
                "pre-copy of predicted experts into 2 of 4 MoE layers "
                "(2 from the next layer's hyper-connection read, single-row batches only)"
                in r
                for r in logs.output
            ),
            logs.output,
        )


if __name__ == "__main__":
    unittest.main()
