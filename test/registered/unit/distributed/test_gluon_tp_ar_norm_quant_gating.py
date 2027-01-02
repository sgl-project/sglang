"""CPU tests for how the runtime reaches the Gluon TP all-reduce + RMSNorm +
FP8 quant kernel: who may load it, which group sets it up, and how its capture
registrations follow the graphs they belong to.

The kernel module itself is not needed. Where a test wants one, it installs a
stand-in, so these run the same with or without the kernel in the tree.
"""

import ast
import builtins
import contextlib
import inspect
import os
import pathlib
import sys
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist

import sglang
import sglang.srt.distributed.device_communicators as communicators
from sglang.srt.distributed import parallel_state
from sglang.srt.layers import layernorm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

BACKEND = "gluon_tp_ar_norm_quant"
BACKEND_MODULE = f"{communicators.__name__}.{BACKEND}"
CPU = torch.device("cpu")


class _ImportSpy:
    """Counts attempts to import the kernel module, then lets them proceed."""

    def __init__(self):
        self.attempts = 0
        self._real = builtins.__import__

    def __call__(self, name, globals=None, locals=None, fromlist=(), level=0):
        if name == BACKEND_MODULE or (
            name == communicators.__name__ and BACKEND in (fromlist or ())
        ):
            self.attempts += 1
        return self._real(name, globals, locals, fromlist, level)

    def __enter__(self):
        self._patch = mock.patch.object(builtins, "__import__", self)
        self._patch.start()
        return self

    def __exit__(self, *exc):
        self._patch.stop()


def _fake_backend(state="state"):
    """A stand-in for the kernel module with the surface the runtime uses."""
    backend = types.ModuleType(BACKEND_MODULE)
    backend.TP_SIZE = 4
    backend.SUPPORTED_M = (1, 2, 4, 8, 16)
    backend.is_supported = mock.Mock(return_value=True)
    backend.fused_tp_ar_add_gemma_rmsnorm_group_fp8_quant = mock.Mock(
        return_value=("fp8", "scale", "residual", "bf16")
    )
    backend.GluonTpArNormQuantState = SimpleNamespace(
        create=mock.Mock(return_value=state)
    )
    return backend


@contextlib.contextmanager
def _backend(module):
    """Make the kernel module importable as ``module``, or absent if None."""
    missing = object()
    previous = getattr(communicators, BACKEND, missing)
    with mock.patch.dict(sys.modules, {BACKEND_MODULE: module}):
        if module is None:
            if previous is not missing:
                delattr(communicators, BACKEND)
        else:
            setattr(communicators, BACKEND, module)
        try:
            yield module
        finally:
            if previous is missing:
                if hasattr(communicators, BACKEND):
                    delattr(communicators, BACKEND)
            else:
                setattr(communicators, BACKEND, previous)


@contextlib.contextmanager
def _platform(
    *,
    use_aiter=True,
    gfx95=True,
    fusion=True,
    fusion_disabled_by_env=False,
    same_node=(True, True, True, True),
):
    """The machine and configuration the setup sees."""
    env = {"SGLANG_DISABLE_FUSED_AR_QUANT": "1" if fusion_disabled_by_env else "0"}
    with contextlib.ExitStack() as stack:
        for attr, value in (
            ("_use_aiter", use_aiter),
            ("is_gfx95_supported", lambda: gfx95),
            (
                "get_exec",
                lambda: SimpleNamespace(
                    comm=SimpleNamespace(enable_aiter_allreduce_fusion=fusion)
                ),
            ),
            ("in_the_same_node_as", lambda pg, source_rank=0: list(same_node)),
        ):
            stack.enter_context(mock.patch.object(parallel_state, attr, value))
        stack.enter_context(mock.patch.dict(os.environ, env))
        yield


class TestStateCreation(CustomTestCase):
    """_create_gluon_tp_ar_state(): which group may set the kernel up, and what
    every other group and device must not do."""

    def _create(self, backend, *, world_size=4, use_custom_allreduce=True, **platform):
        with _platform(**platform), _backend(backend), _ImportSpy() as spy:
            state = parallel_state._create_gluon_tp_ar_state(
                world_size=world_size,
                use_custom_allreduce=use_custom_allreduce,
                cpu_group="cpu-group",
                device_group="device-group",
                device=CPU,
            )
        return state, spy.attempts

    def test_an_eligible_tp4_group_gets_a_state(self):
        backend = _fake_backend(state="the-state")
        state, _ = self._create(backend)
        self.assertEqual(state, "the-state")
        backend.GluonTpArNormQuantState.create.assert_called_once_with(
            "device-group", CPU, max_rows=16
        )

    def test_without_aiter_or_off_gfx950_the_kernel_module_is_never_imported(self):
        for use_aiter, gfx95 in ((False, False), (False, True), (True, False)):
            with self.subTest(use_aiter=use_aiter, gfx95=gfx95):
                backend = _fake_backend()
                state, attempts = self._create(
                    backend, use_aiter=use_aiter, gfx95=gfx95
                )
                self.assertIsNone(state)
                self.assertEqual(attempts, 0)
                backend.GluonTpArNormQuantState.create.assert_not_called()

    def test_groups_that_cannot_use_the_kernel_set_nothing_up(self):
        cases = {
            "fused AR+quant disabled by env": dict(fusion_disabled_by_env=True),
            "aiter all-reduce fusion off": dict(fusion=False),
            "ranks on different hosts": dict(same_node=(True, True, False, False)),
            "group without custom all-reduce": dict(use_custom_allreduce=False),
            "TP2": dict(world_size=2),
            "TP8": dict(world_size=8),
        }
        for name, case in cases.items():
            with self.subTest(name):
                backend = _fake_backend()
                state, _ = self._create(backend, **case)
                self.assertIsNone(state)
                backend.GluonTpArNormQuantState.create.assert_not_called()

    def test_with_the_fused_path_off_the_kernel_module_is_never_imported(self):
        for case in (
            dict(fusion_disabled_by_env=True),
            dict(fusion=False),
            dict(use_custom_allreduce=False),
        ):
            with self.subTest(**case):
                _, attempts = self._create(_fake_backend(), **case)
                self.assertEqual(attempts, 0)

    def test_a_tree_without_the_kernel_falls_through(self):
        state, attempts = self._create(None)
        self.assertIsNone(state)
        self.assertEqual(attempts, 1)


@contextlib.contextmanager
def _coordinator(group_name="tp"):
    """A real GroupCoordinator over a single-rank gloo world: no GPU, no extra
    process, and built through its constructor."""
    dist.init_process_group(
        backend="gloo", store=dist.HashStore(), rank=0, world_size=1
    )
    try:
        yield parallel_state.GroupCoordinator(
            group_ranks=[[0]],
            local_rank=0,
            torch_distributed_backend="gloo",
            use_pynccl=False,
            use_mscclpp=False,
            use_custom_allreduce=False,
            use_torch_symm_mem_all_reduce=False,
            use_hpu_communicator=False,
            use_xpu_communicator=False,
            use_message_queue_broadcaster=False,
            group_name=group_name,
        )
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


class TestGroupCoordinator(CustomTestCase):
    """The group asks once, shares the verdict it gets, and gives the state up
    with its graphs and with itself."""

    @contextlib.contextmanager
    def _asking(self, group, *, is_tp_group=True, creates="the-state"):
        tp_group = group if is_tp_group else object()
        create = mock.Mock(return_value=creates)
        with (
            mock.patch.object(
                parallel_state,
                "get_parallel",
                lambda: SimpleNamespace(tp_group=tp_group),
            ),
            mock.patch.object(parallel_state, "_create_gluon_tp_ar_state", create),
        ):
            yield create

    def test_the_dispatch_group_sets_up_once(self):
        with _coordinator() as group, self._asking(group) as create:
            self.assertEqual(group.gluon_tp_ar_state(CPU), "the-state")
            self.assertEqual(group.gluon_tp_ar_state(CPU), "the-state")
            create.assert_called_once_with(
                world_size=1,
                use_custom_allreduce=False,
                cpu_group=group.cpu_group,
                device_group=group.device_group,
                device=CPU,
            )

    def test_a_group_that_declines_is_not_asked_again(self):
        with _coordinator() as group, self._asking(group, creates=None) as create:
            self.assertIsNone(group.gluon_tp_ar_state(CPU))
            self.assertIsNone(group.gluon_tp_ar_state(CPU))
            create.assert_called_once()
            self.assertIs(group._gluon_tp_ar_state, False)

    def test_only_the_group_dispatch_uses_sets_up(self):
        """A TP1/PP4 server: the pipeline group has four ranks, but dispatch
        reduces over the TP group."""
        with _coordinator("pp") as group:
            with self._asking(group, is_tp_group=False) as create:
                self.assertIsNone(group.gluon_tp_ar_state(CPU))
                create.assert_not_called()
            # Which group is the TP group can change, so that was not a
            # verdict: once it is the dispatch group, it is asked.
            self.assertIsNone(group._gluon_tp_ar_state)
            with self._asking(group) as create:
                self.assertEqual(group.gluon_tp_ar_state(CPU), "the-state")
                create.assert_called_once()

    def test_release_reaches_the_state_of_a_live_group(self):
        owner = object()
        with _coordinator() as group:
            for sentinel in (None, False):  # never asked, or declined
                group._gluon_tp_ar_state = sentinel
                parallel_state.release_graph_captures(owner)
            group._gluon_tp_ar_state = state = mock.Mock()
            parallel_state.release_graph_captures(owner)
            state.release_captures.assert_called_once_with(owner)
            group._gluon_tp_ar_state = None

    def test_destroy_closes_the_state(self):
        for sentinel in (None, False):
            with self.subTest(state=sentinel), _coordinator() as group:
                group._gluon_tp_ar_state = sentinel
                group.destroy()

        with _coordinator() as group:
            group._gluon_tp_ar_state = state = mock.Mock()
            group.destroy()
            state.close.assert_called_once_with()
            self.assertIsNone(group._gluon_tp_ar_state)


class TestCaptureBracket(CustomTestCase):
    """_gluon_tp_ar_capture(): what graph_capture() wraps a capture in."""

    def test_a_capture_is_begun_for_its_owner_and_finished(self):
        state, owner = mock.Mock(), object()
        with parallel_state._gluon_tp_ar_capture(state, owner):
            state.begin_capture.assert_called_once_with(owner=owner)
            state.finish_capture.assert_not_called()
        state.finish_capture.assert_called_once_with()
        state.abort_capture.assert_not_called()

    def test_a_failed_capture_is_aborted_not_finished(self):
        state = mock.Mock()
        with self.assertRaises(ValueError):
            with parallel_state._gluon_tp_ar_capture(state, None):
                raise ValueError("capture failed")
        state.abort_capture.assert_called_once_with()
        state.finish_capture.assert_not_called()

    def test_a_group_without_a_state_captures_as_before(self):
        with parallel_state._gluon_tp_ar_capture(None, object()):
            pass

    def test_graph_capture_brackets_with_the_groups_state_and_owner(self):
        source = inspect.getsource(parallel_state.GroupCoordinator.graph_capture)
        self.assertIn(
            "with _gluon_tp_ar_capture(self.gluon_tp_ar_state(), owner):\n"
            "                    yield graph_capture_context",
            source,
        )


class TestRunnerHooks(CustomTestCase):
    """The decode runner captures as the owner it is later released as."""

    def test_releasing_a_decode_runner_frees_its_graphs_then_its_captures(self):
        from sglang.srt.model_executor.model_runner_components import (
            cuda_graph_setup,
        )

        calls = mock.Mock()
        runner = SimpleNamespace(backend=SimpleNamespace(cleanup=calls.cleanup))
        with (
            mock.patch.object(cuda_graph_setup, "current_platform", mock.Mock()),
            mock.patch.object(
                cuda_graph_setup, "release_graph_captures", calls.release
            ),
        ):
            cuda_graph_setup.release_decode_cuda_graph(
                decode_runner=runner, eager_runner=object()
            )
            self.assertEqual(
                calls.mock_calls, [mock.call.cleanup(), mock.call.release(runner)]
            )

            # The eager runner owns no graphs, and there may be no runner.
            calls.reset_mock()
            cuda_graph_setup.release_decode_cuda_graph(
                decode_runner=runner, eager_runner=runner
            )
            cuda_graph_setup.release_decode_cuda_graph(
                decode_runner=None, eager_runner=runner
            )
            self.assertEqual(calls.mock_calls, [])

    def test_the_decode_runner_captures_as_its_own_owner(self):
        from sglang.srt.model_executor.runner import decode_cuda_graph_runner

        source = inspect.getsource(decode_cuda_graph_runner)
        self.assertRegex(
            source,
            r"graph_capture\(\s*stream=get_or_create_global_graph_capture_stream\(\),"
            r"\s*(?:#[^\n]*\s*)*owner=self,",
            "the decode runner must capture with owner=self, or "
            "release_decode_cuda_graph() has nothing to release",
        )


class TestLayerNormEntry(CustomTestCase):
    """_try_gluon_tp_ar_norm_quant(): the eager entry point."""

    def _call(self, backend, *, use_aiter=True, gfx95=True, state="state", **kwargs):
        tp_group = SimpleNamespace(gluon_tp_ar_state=mock.Mock(return_value=state))
        x = torch.zeros(1, 4)
        with (
            mock.patch.object(layernorm, "_use_aiter", use_aiter),
            mock.patch.object(layernorm, "is_gfx95_supported", lambda: gfx95),
            mock.patch.object(
                layernorm, "get_parallel", lambda: SimpleNamespace(tp_group=tp_group)
            ),
            _backend(backend),
            _ImportSpy() as spy,
        ):
            result = layernorm._try_gluon_tp_ar_norm_quant(
                x, "residual", "weight", 1e-6, 4, 128, kwargs.get("keep_bf16", False)
            )
        return result, spy.attempts, tp_group, x

    def test_without_aiter_or_off_gfx950_the_kernel_module_is_never_imported(self):
        for use_aiter, gfx95 in ((False, False), (False, True), (True, False)):
            with self.subTest(use_aiter=use_aiter, gfx95=gfx95):
                backend = _fake_backend()
                result, attempts, tp_group, _ = self._call(
                    backend, use_aiter=use_aiter, gfx95=gfx95
                )
                self.assertIsNone(result)
                self.assertEqual(attempts, 0)
                backend.is_supported.assert_not_called()
                tp_group.gluon_tp_ar_state.assert_not_called()

    def test_on_gfx950_with_aiter_the_kernel_serves_the_call(self):
        backend = _fake_backend()
        result, attempts, tp_group, x = self._call(backend)
        self.assertEqual(result, (("fp8", "scale"), "residual"))
        self.assertEqual(attempts, 1)
        backend.is_supported.assert_called_once_with(
            x, "residual", "weight", 1e-6, 4, 128
        )
        tp_group.gluon_tp_ar_state.assert_called_once_with(x.device)
        backend.fused_tp_ar_add_gemma_rmsnorm_group_fp8_quant.assert_called_once_with(
            "state", x, "residual", "weight"
        )

    def test_keep_bf16_adds_the_normed_output(self):
        result, _, _, _ = self._call(_fake_backend(), keep_bf16=True)
        self.assertEqual(result, (("bf16", "fp8", "scale"), "residual"))

    def test_an_unsupported_call_does_not_set_the_group_up(self):
        backend = _fake_backend()
        backend.is_supported.return_value = False
        result, _, tp_group, _ = self._call(backend)
        self.assertIsNone(result)
        tp_group.gluon_tp_ar_state.assert_not_called()

    def test_a_group_without_a_state_falls_through(self):
        backend = _fake_backend()
        result, _, _, _ = self._call(backend, state=None)
        self.assertIsNone(result)
        backend.fused_tp_ar_add_gemma_rmsnorm_group_fp8_quant.assert_not_called()

    def test_a_tree_without_the_kernel_falls_through(self):
        result, attempts, tp_group, _ = self._call(None)
        self.assertIsNone(result)
        self.assertEqual(attempts, 1)
        tp_group.gluon_tp_ar_state.assert_not_called()


class TestEveryBackendImportIsGated(CustomTestCase):
    """No function may load the kernel module before checking it can run.

    The kernel is gfx950 + aiter only. Importing it to ask is already too
    much: on CUDA and other AMD parts it loads a module and queries the device
    for an answer that is always no, and in a tree without the kernel the
    import itself fails.

    The behaviour tests above cover the importers known today. This one finds
    importers by scanning the package, so a new one cannot be added ungated. It
    walks the AST of the *importing function*, because a module-level
    ``_use_aiter = ...`` would otherwise satisfy a naive text-order check while
    the function still imports unguarded, and it requires **both** conditions:
    aiter on gfx942 must not load the module either.
    """

    GATES = frozenset({"_use_aiter", "is_gfx95_supported"})

    def _sources(self):
        """Every file under sglang/ that names the kernel module, discovered.

        Deliberately not a hardcoded list: a future import site in a module
        nobody thought to add here is exactly the case this guards.
        """
        root = pathlib.Path(sglang.__file__).parent
        own = pathlib.Path(next(iter(communicators.__path__)))
        for path in sorted(root.rglob("*.py")):
            if path.parent == own and path.name.startswith(BACKEND):
                continue  # the kernel module itself
            text = path.read_text(encoding="utf-8", errors="ignore")
            if BACKEND in text:
                yield path, text

    @staticmethod
    def _importing_functions(text):
        """(function node, line of the import) for each importer."""
        out = []
        for fn in ast.walk(ast.parse(text)):
            if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(fn):
                if isinstance(node, ast.ImportFrom) and any(
                    a.name == BACKEND for a in node.names
                ):
                    out.append((fn, node.lineno))
        return out

    @classmethod
    def _gate_lines(cls, fn):
        """Lines of the ``if`` statements in ``fn`` that test both conditions.

        A local assigned from an expression that names a condition stands for
        it, so ``eligible = _use_aiter and is_gfx95_supported()`` followed by
        ``if eligible`` counts.
        """
        stands_for = {}
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign):
                named = cls._conditions(node.value, stands_for)
                for target in node.targets:
                    if named and isinstance(target, ast.Name):
                        stands_for[target.id] = named
        return [
            node.lineno
            for node in ast.walk(fn)
            if isinstance(node, ast.If)
            and cls._conditions(node.test, stands_for) >= cls.GATES
        ]

    @classmethod
    def _conditions(cls, expression, stands_for):
        named = set()
        for node in ast.walk(expression):
            if isinstance(node, ast.Name):
                if node.id in cls.GATES:
                    named.add(node.id)
                named |= stands_for.get(node.id, set())
        return named

    def test_both_conditions_precede_every_import_of_the_kernel_module(self):
        seen = []
        for path, text in self._sources():
            for fn, import_line in self._importing_functions(text):
                seen.append(f"{path.stem}.{fn.name}")
                self.assertTrue(
                    [line for line in self._gate_lines(fn) if line < import_line],
                    f"{path}:{import_line} in {fn.name}() imports {BACKEND} "
                    f"without first checking both {' and '.join(sorted(self.GATES))}: "
                    "other devices would load the kernel module to be told no",
                )

        # Both known importers must be found, or the discovery above silently
        # stopped covering them and every assertion became vacuous.
        self.assertEqual(
            {
                "layernorm._try_gluon_tp_ar_norm_quant",
                "parallel_state._create_gluon_tp_ar_state",
            },
            set(seen),
            f"importer discovery found {seen}",
        )

    def test_the_rule_rejects_a_single_condition(self):
        """The rule itself: one condition is not enough, both are."""

        def gated(source):
            fn = ast.parse(source).body[0]
            return bool(self._gate_lines(fn))

        self.assertFalse(gated("def f():\n    if not _use_aiter:\n        return\n"))
        self.assertFalse(
            gated("def f():\n    if not is_gfx95_supported():\n        return\n")
        )
        self.assertTrue(
            gated(
                "def f():\n"
                "    if not (_use_aiter and is_gfx95_supported()):\n"
                "        return\n"
            )
        )
        self.assertTrue(
            gated(
                "def f():\n"
                "    eligible = _use_aiter and is_gfx95_supported()\n"
                "    if not eligible:\n"
                "        return\n"
            )
        )


if __name__ == "__main__":
    unittest.main()
