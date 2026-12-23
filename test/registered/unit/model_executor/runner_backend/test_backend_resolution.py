"""CPU-only tests for decode and prefill graph backend resolution."""

import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.runner_backend import utils as backend_utils
from sglang.srt.model_executor.runner_backend.base_breakable_graph_backend import (
    BaseBreakableGraphBackend,
)
from sglang.srt.model_executor.runner_backend.breakable_cuda_graph_backend import (
    BreakableCudaGraphBackend,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=8, stage="nightly", runner_config="cpu-intel-ut")


def _make_graph_runner(*, device="custom"):
    return SimpleNamespace(model_runner=SimpleNamespace(device=device))


def _make_exec_config(
    *,
    backend=Backend.FULL,
    prefill_backend=Backend.BREAKABLE,
    enable_memory_saver=False,
    debug_cuda_graph=False,
):
    return SimpleNamespace(
        graph=SimpleNamespace(
            cuda_graph_config=SimpleNamespace(
                decode=SimpleNamespace(backend=backend),
                prefill=SimpleNamespace(backend=prefill_backend),
            ),
            debug_cuda_graph=debug_cuda_graph,
        ),
        features=SimpleNamespace(
            enable_memory_saver=enable_memory_saver,
        ),
    )


def _make_platform(
    *, is_out_of_tree, full_backend_cls=None, breakable_backend_cls=None
):
    return SimpleNamespace(
        is_out_of_tree=mock.Mock(return_value=is_out_of_tree),
        get_full_graph_backend_cls=mock.Mock(return_value=full_backend_cls),
        get_breakable_graph_backend_cls=mock.Mock(return_value=breakable_backend_cls),
    )


class TestGraphBackendTypes(CustomTestCase):
    def test_cuda_breakable_backend_implements_neutral_contract(self):
        self.assertTrue(
            issubclass(BreakableCudaGraphBackend, BaseBreakableGraphBackend)
        )


class TestResolveDecodeBackend(CustomTestCase):
    def test_mlu_loads_full_graph_backend(self):
        runner = _make_graph_runner(device="mlu")
        runner.device_module = SimpleNamespace()
        with (
            mock.patch.object(
                backend_utils, "get_exec", return_value=_make_exec_config()
            ),
            mock.patch("sglang.srt.runtime_context.get_parallel"),
        ):
            backend = backend_utils.resolve_decode_backend(runner)

        from sglang.srt.hardware_backend.mlu.graph_runner.full_graph_backend import (
            FullMLUGraphBackend,
        )

        self.assertIsInstance(backend, FullMLUGraphBackend)

    def test_retired_backend_is_not_replaced_with_full(self):
        runner = _make_graph_runner(device="cuda")
        exec_config = _make_exec_config(backend=Backend.TC_PIECEWISE)
        with (
            mock.patch.object(backend_utils, "get_exec", return_value=exec_config),
            mock.patch.object(backend_utils, "FullCudaGraphBackend") as full_backend,
        ):
            with self.assertRaisesRegex(ValueError, "Unsupported decode graph backend"):
                backend_utils.resolve_decode_backend(runner)
            full_backend.assert_not_called()

    def test_breakable_factory_rejects_non_breakable_class(self):
        runner = _make_graph_runner()
        exec_config = _make_exec_config(backend=Backend.BREAKABLE)
        platform = _make_platform(
            is_out_of_tree=True,
            breakable_backend_cls=object,
        )

        with (
            mock.patch.object(backend_utils, "get_exec", return_value=exec_config),
            mock.patch.object(backend_utils, "current_platform", platform),
        ):
            with self.assertRaisesRegex(TypeError, "BaseBreakableGraphBackend"):
                backend_utils.resolve_decode_backend(runner)


class TestResolvePrefillBackendNPU(CustomTestCase):
    def test_npu_non_breakable_prefill_rejected(self):
        # The NPU branch must reject 'full' instead of silently falling back
        # to the CUDA FullCudaGraphBackend, whose capture would crash on NPU.
        runner = _make_graph_runner(device="npu")
        exec_config = _make_exec_config(prefill_backend=Backend.FULL)
        with (
            mock.patch.object(backend_utils, "get_exec", return_value=exec_config),
            mock.patch.object(backend_utils, "FullCudaGraphBackend") as full_backend,
        ):
            with self.assertRaisesRegex(
                ValueError, "NPU prefill graph only supports 'breakable'"
            ):
                backend_utils.resolve_prefill_backend(runner)
            full_backend.assert_not_called()


class TestResolveBackendXPU(CustomTestCase):
    def test_xpu_prefill_routes_and_decode_requires_full(self):
        from sglang.srt.hardware_backend.xpu.graph_runner.breakable_xpu_graph_backend import (
            BreakableXPUGraphBackend,
        )
        from sglang.srt.hardware_backend.xpu.graph_runner.xpu_full_graph_backend import (
            FullXPUGraphBackend,
        )
        from sglang.srt.model_executor.runner_utils.pool import (
            get_global_graph_memory_pool,
            set_global_graph_memory_pool,
        )
        from sglang.srt.runtime_context import get_parallel

        saved_pool = get_global_graph_memory_pool()
        self.addCleanup(lambda: set_global_graph_memory_pool(saved_pool))

        runner = SimpleNamespace(
            device_module=SimpleNamespace(graph_pool_handle=lambda: (0, 1)),
            model_runner=SimpleNamespace(
                device="xpu",
                token_to_kv_pool=None,
                attn_backend=SimpleNamespace(
                    use_captured_forward_metadata_for_breakable_cuda_graph=False
                ),
            ),
        )

        with get_parallel().override(tp_group=SimpleNamespace(barrier=mock.Mock())):
            # 1. Prefill BREAKABLE -> BreakableXPUGraphBackend
            with mock.patch.object(
                backend_utils,
                "get_exec",
                return_value=_make_exec_config(prefill_backend=Backend.BREAKABLE),
            ):
                prefill_bcg = backend_utils.resolve_prefill_backend(runner)
                self.assertIsInstance(prefill_bcg, BreakableXPUGraphBackend)
                self.assertIsInstance(prefill_bcg, BreakableCudaGraphBackend)
                prefill_bcg.cleanup()

            # 2. Prefill FULL -> FullXPUGraphBackend (with reuse_output_buffer=True)
            with mock.patch.object(
                backend_utils,
                "get_exec",
                return_value=_make_exec_config(prefill_backend=Backend.FULL),
            ):
                prefill_full = backend_utils.resolve_prefill_backend(runner)
                self.assertIsInstance(prefill_full, FullXPUGraphBackend)
                self.assertTrue(prefill_full._reuse_output_buffer)
                prefill_full.cleanup()

            # 3. Prefill unsupported backend rejected without touching FullCudaGraphBackend
            with (
                mock.patch.object(
                    backend_utils,
                    "get_exec",
                    return_value=_make_exec_config(
                        prefill_backend=Backend.TC_PIECEWISE
                    ),
                ),
                mock.patch.object(backend_utils, "FullCudaGraphBackend") as cuda_full,
            ):
                with self.assertRaisesRegex(
                    ValueError, "XPU prefill graph only supports 'breakable' and 'full'"
                ):
                    backend_utils.resolve_prefill_backend(runner)
                cuda_full.assert_not_called()

            # 4. Decode BREAKABLE is rejected without constructing either backend.
            with (
                mock.patch.object(
                    backend_utils,
                    "get_exec",
                    return_value=_make_exec_config(backend=Backend.BREAKABLE),
                ),
                mock.patch.object(backend_utils, "FullCudaGraphBackend") as cuda_full,
                mock.patch(
                    "sglang.srt.hardware_backend.xpu.graph_runner."
                    "breakable_xpu_graph_backend.BreakableXPUGraphBackend"
                ) as xpu_breakable,
            ):
                with self.assertRaisesRegex(
                    ValueError, "XPU decode graph only supports 'full'"
                ):
                    backend_utils.resolve_decode_backend(runner)
                cuda_full.assert_not_called()
                xpu_breakable.assert_not_called()

            # 5. Decode FULL -> FullXPUGraphBackend
            with mock.patch.object(
                backend_utils,
                "get_exec",
                return_value=_make_exec_config(backend=Backend.FULL),
            ):
                decode_full = backend_utils.resolve_decode_backend(runner)
                self.assertIsInstance(decode_full, FullXPUGraphBackend)
                decode_full.cleanup()

            # 5b. Explicit construction with a disabled config preserves the
            # public resolver contract and uses the full backend.
            with mock.patch.object(
                backend_utils,
                "get_exec",
                return_value=_make_exec_config(backend=Backend.DISABLED),
            ):
                decode_disabled = backend_utils.resolve_decode_backend(runner)
                self.assertIsInstance(decode_disabled, FullXPUGraphBackend)
                decode_disabled.cleanup()

            # 6. Decode unsupported backend rejected without touching FullCudaGraphBackend
            with (
                mock.patch.object(
                    backend_utils,
                    "get_exec",
                    return_value=_make_exec_config(backend=Backend.TC_PIECEWISE),
                ),
                mock.patch.object(backend_utils, "FullCudaGraphBackend") as cuda_full,
            ):
                with self.assertRaisesRegex(
                    ValueError,
                    "XPU decode graph only supports 'full'",
                ):
                    backend_utils.resolve_decode_backend(runner)
                cuda_full.assert_not_called()


if __name__ == "__main__":
    unittest.main()
