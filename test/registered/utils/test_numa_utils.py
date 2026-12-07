import multiprocessing
import multiprocessing.spawn
import os
import shutil
import stat
import subprocess
import sys
import threading
import unittest
import unittest.mock
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import MagicMock, call, patch

from sglang.srt.utils.numa_utils import (
    _create_numactl_executable,
    _node_cpus,
    _numactl_cpu_mem_args,
    _pin_process_threads,
    _probe_numactl_args,
    allocate_on_node,
    configure_subprocess,
    gpu_numa_node_for_host_memory,
    numa_bind_to_node,
    spawn_on_gpu_numa_node,
)
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cuda_ci(est_time=7, stage="base-c", runner_config="4-gpu-gb300")
register_cuda_ci(est_time=5, stage="base-c", runner_config="4-gpu-b200")


# Pin _is_xpu=False so these cases still reach the mocked pynvml on a real XPU
# host, where _query_numa_node_for_gpu short-circuits into the XPU sysfs branch.


def _get_gpu_info():
    try:
        import pynvml

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        name = pynvml.nvmlDeviceGetName(handle)
        if isinstance(name, bytes):
            name = name.decode()
        count = pynvml.nvmlDeviceGetCount()
        pynvml.nvmlShutdown()
        return name, count
    except Exception:
        return "", 0


_gpu_name, _gpu_count = _get_gpu_info()


class TestNumaBindIntersection(unittest.TestCase):
    """Tests for constraint-aware NUMA binding (node CPUs intersected with the
    process's allowed CPUs)."""

    @patch("os.sched_getaffinity", return_value=set(range(72)))
    @patch("sglang.srt.utils.numa_utils._node_cpus", return_value=set(range(72)))
    def test_numactl_args_unconstrained_uses_cpunodebind(self, _cpus, _aff):
        self.assertEqual(_numactl_cpu_mem_args(0, 0), "--cpunodebind=0 --membind=0")

    @patch("os.sched_getaffinity", return_value={0} | set(range(21, 144)))
    @patch("sglang.srt.utils.numa_utils._node_cpus", return_value=set(range(72)))
    def test_numactl_args_constrained_uses_physcpubind(self, _cpus, _aff):
        expected_cpus = ",".join(str(c) for c in [0] + list(range(21, 72)))
        self.assertEqual(
            _numactl_cpu_mem_args(0, 0),
            f"--physcpubind={expected_cpus} --membind=0",
        )

    @patch.dict(os.environ, {"SGLANG_CRASH_ON_NUMA_BIND_FAILURE": "0"})
    @patch("os.sched_getaffinity", return_value=set(range(72, 144)))
    @patch("sglang.srt.utils.numa_utils._node_cpus", return_value=set(range(72)))
    def test_numactl_args_empty_intersection_returns_none(self, _cpus, _aff):
        self.assertIsNone(_numactl_cpu_mem_args(0, 0))

    @patch.dict(os.environ, {"SGLANG_CRASH_ON_NUMA_BIND_FAILURE": "1"})
    @patch("os.sched_getaffinity", return_value=set(range(72, 144)))
    @patch("sglang.srt.utils.numa_utils._node_cpus", return_value=set(range(72)))
    def test_numactl_args_empty_intersection_crashes_when_enabled(self, _cpus, _aff):
        with self.assertRaises(RuntimeError):
            _numactl_cpu_mem_args(0, 0)

    @patch("threading.get_native_id", return_value=11)
    @patch("sglang.srt.utils.numa_utils._process_thread_ids", return_value=[11, 12])
    @patch("os.sched_setaffinity")
    @patch("os.sched_getaffinity", return_value={0} | set(range(21, 144)))
    @patch("sglang.srt.utils.numa_utils._node_cpus", return_value=set(range(72)))
    @patch("sglang.srt.utils.numa_utils.get_libnuma")
    def test_numa_bind_to_node_constrained_sets_intersection(
        self, mock_libnuma, _cpus, _aff, mock_setaff, _tids, _native
    ):
        lib = MagicMock()
        lib.numa_available.return_value = 0
        lib.get_mempolicy.return_value = 0
        mock_libnuma.return_value = lib

        numa_bind_to_node(0)

        cpus = {0} | set(range(21, 72))
        # The calling thread and every thread that already exists.
        self.assertEqual(mock_setaff.call_args_list, [call(0, cpus), call(12, cpus)])
        lib.numa_set_preferred.assert_called_once()
        lib.numa_run_on_node.assert_not_called()

    @unittest.skipUnless(sys.platform == "linux", "per-thread affinity is Linux-only")
    def test_pin_process_threads_reaches_threads_started_earlier(self):
        allowed = os.sched_getaffinity(0)
        target = {min(allowed)}
        started, release = threading.Event(), threading.Event()

        def wait():
            started.set()
            release.wait()

        worker = threading.Thread(target=wait)
        worker.start()
        started.wait()
        try:
            _pin_process_threads(target)
            self.assertEqual(os.sched_getaffinity(worker.native_id), target)
        finally:
            release.set()
            worker.join()
            _pin_process_threads(allowed)

    @patch.dict(os.environ, {"SGLANG_CRASH_ON_NUMA_BIND_FAILURE": "0"})
    @patch("os.sched_setaffinity")
    @patch("os.sched_getaffinity", return_value=set(range(72, 144)))
    @patch("sglang.srt.utils.numa_utils._node_cpus", return_value=set(range(72)))
    @patch("sglang.srt.utils.numa_utils.get_libnuma")
    def test_numa_bind_to_node_empty_intersection_skips(
        self, mock_libnuma, _cpus, _aff, mock_setaff
    ):
        lib = MagicMock()
        lib.numa_available.return_value = 0
        mock_libnuma.return_value = lib

        numa_bind_to_node(0)

        mock_setaff.assert_not_called()
        lib.numa_set_preferred.assert_not_called()


def _run_result(returncode, stderr=b""):
    """Build a fake subprocess.CompletedProcess-like object with a returncode
    and captured stderr (bytes, as subprocess.run(..., stderr=PIPE) returns)."""
    result = MagicMock()
    result.returncode = returncode
    result.stderr = stderr
    return result


class TestProbeNumactlArgs(unittest.TestCase):
    """Tests for _probe_numactl_args: dry-run numactl and relax the memory policy
    (--membind -> --preferred -> CPU-only) when the kernel rejects the binding.

    subprocess.run is mocked and orchestrated by returncode; no real numactl or
    GPU is required. Returns ``(args, last_stderr)``."""

    @patch("sglang.srt.utils.numa_utils.subprocess.run")
    def test_membind_probe_succeeds_returns_original(self, mock_run):
        # The requested binding works on the first probe.
        mock_run.side_effect = [_run_result(0)]
        args = "--cpunodebind=0 --membind=0"
        self.assertEqual(_probe_numactl_args(args), (args, ""))
        self.assertEqual(mock_run.call_count, 1)

    @patch("sglang.srt.utils.numa_utils.subprocess.run")
    def test_membind_fails_preferred_succeeds(self, mock_run):
        # --membind rejected, --preferred accepted.
        mock_run.side_effect = [_run_result(1), _run_result(0)]
        with self.assertLogs("sglang.srt.utils.numa_utils", level="WARNING") as cm:
            result = _probe_numactl_args("--cpunodebind=0 --membind=0")
        self.assertEqual(result, ("--cpunodebind=0 --preferred=0", ""))
        self.assertTrue(any("preferred" in msg for msg in cm.output))
        # Second probe must have used the --preferred form.
        second_call_argv = mock_run.call_args_list[1].args[0]
        self.assertIn("--preferred=0", second_call_argv)
        self.assertNotIn("--membind=0", second_call_argv)

    @patch("sglang.srt.utils.numa_utils.subprocess.run")
    def test_membind_and_preferred_fail_cpu_only_succeeds(self, mock_run):
        # --membind and --preferred rejected, CPU-only accepted.
        mock_run.side_effect = [_run_result(1), _run_result(1), _run_result(0)]
        with self.assertLogs("sglang.srt.utils.numa_utils", level="WARNING") as cm:
            result = _probe_numactl_args("--physcpubind=0,21,22 --membind=0")
        self.assertEqual(result, ("--physcpubind=0,21,22", ""))
        self.assertTrue(any("CPU-only" in msg for msg in cm.output))
        third_call_argv = mock_run.call_args_list[2].args[0]
        self.assertNotIn("--membind=0", third_call_argv)
        self.assertNotIn("--preferred=0", third_call_argv)

    @patch("sglang.srt.utils.numa_utils.subprocess.run")
    def test_all_probes_fail_returns_none_with_last_stderr(self, mock_run):
        # Every binding, down to CPU-only, is rejected; the returned stderr is the
        # CPU-only (last / strongest-attempted) rejection reason.
        mock_run.side_effect = [
            _run_result(1, stderr=b"numactl: setting membind: Invalid argument"),
            _run_result(1, stderr=b"numactl: setting preferred: Invalid argument"),
            _run_result(1, stderr=b"numactl: cpunodebind: Operation not permitted"),
        ]
        args, err = _probe_numactl_args("--cpunodebind=0 --membind=0")
        self.assertIsNone(args)
        self.assertIn("cpunodebind", err)
        self.assertEqual(mock_run.call_count, 3)

    @patch("sglang.srt.utils.numa_utils.subprocess.run")
    def test_cpu_only_input_failure_returns_none(self, mock_run):
        # No --membind in the input: the requested args are already CPU-only, so
        # step 1 is the only probe and on failure we skip --preferred / strip.
        mock_run.side_effect = [
            _run_result(1, stderr=b"numactl: cpunodebind: Operation not permitted")
        ]
        args, err = _probe_numactl_args("--cpunodebind=0")
        self.assertIsNone(args)
        self.assertIn("cpunodebind", err)
        self.assertEqual(mock_run.call_count, 1)

    @patch("sglang.srt.utils.numa_utils.subprocess.run")
    def test_numactl_missing_returns_none(self, mock_run):
        # numactl not installed / raises: probe must not propagate, returns None.
        mock_run.side_effect = FileNotFoundError("numactl")
        args, _err = _probe_numactl_args("--cpunodebind=0 --membind=0")
        self.assertIsNone(args)

    @patch("sglang.srt.utils.numa_utils.subprocess.run")
    def test_rejection_stderr_surfaces_in_fallback_warning(self, mock_run):
        # numactl prints the precise rejection reason to stderr (e.g.
        # "setting membind: Invalid argument"); the fallback warning must
        # surface it so operators can tell seccomp vs cpuset apart.
        mock_run.side_effect = [
            _run_result(1, stderr=b"numactl: setting membind: Invalid argument"),
            _run_result(0),
        ]
        with self.assertLogs("sglang.srt.utils.numa_utils", level="WARNING") as cm:
            result = _probe_numactl_args("--cpunodebind=0 --membind=0")
        self.assertEqual(result, ("--cpunodebind=0 --preferred=0", ""))
        self.assertTrue(
            any("Invalid argument" in msg for msg in cm.output),
            f"expected numactl stderr in warning, got {cm.output}",
        )


class TestConfigureSubprocessProbeFailure(unittest.TestCase):
    """Tests the wiring in configure_subprocess when _probe_numactl_args gives up
    (returns None): the worker must start unbound (warn-and-yield) by default, or
    raise before yielding when SGLANG_CRASH_ON_NUMA_BIND_FAILURE=1.

    get_numa_node_if_available / _numactl_cpu_mem_args / _probe_numactl_args are
    mocked to drive the probe-failure branch directly; _create_numactl_executable
    and _mp_set_executable are mocked to assert the failure path never installs a
    numactl executable. No real numactl or GPU is required."""

    def _common_patches(self):
        return [
            patch(
                "sglang.srt.utils.numa_utils.get_numa_node_if_available",
                return_value=0,
            ),
            patch(
                "sglang.srt.utils.numa_utils._numactl_cpu_mem_args",
                return_value="--cpunodebind=0 --membind=0",
            ),
            patch(
                "sglang.srt.utils.numa_utils._probe_numactl_args",
                return_value=(
                    None,
                    "numactl: setting membind: Invalid argument",
                ),
            ),
            patch("sglang.srt.utils.numa_utils._create_numactl_executable"),
            patch("sglang.srt.utils.numa_utils._mp_set_executable"),
        ]

    @patch.dict(
        os.environ,
        {"SGLANG_NUMA_BIND_V2": "1", "SGLANG_CRASH_ON_NUMA_BIND_FAILURE": "0"},
    )
    def test_probe_none_warns_and_yields_unbound(self):
        with ExitStack() as stack:
            mocks = [stack.enter_context(p) for p in self._common_patches()]
            _mock_get, _mock_args, _mock_probe, mock_create, mock_mp = mocks
            server_args = MagicMock()
            with self.assertLogs("sglang.srt.utils.numa_utils", level="WARNING") as cm:
                with configure_subprocess(server_args, 0):
                    pass  # worker would start unbound here
            # The probe-failure path reuses #26983's failure helper (warn) and
            # must NOT install a numactl executable. The captured numactl stderr
            # is threaded into the warning so operators can see the rejection cause.
            self.assertTrue(
                any("could not apply NUMA binding" in msg for msg in cm.output),
                f"expected probe-failure warning, got {cm.output}",
            )
            self.assertTrue(
                any("Invalid argument" in msg for msg in cm.output),
                f"expected numactl stderr in warning, got {cm.output}",
            )
            mock_create.assert_not_called()
            mock_mp.assert_not_called()

    @patch.dict(
        os.environ,
        {"SGLANG_NUMA_BIND_V2": "1", "SGLANG_CRASH_ON_NUMA_BIND_FAILURE": "1"},
    )
    def test_probe_none_raises_before_yield_when_crash_enabled(self):
        with ExitStack() as stack:
            mocks = [stack.enter_context(p) for p in self._common_patches()]
            _mock_get, _mock_args, _mock_probe, mock_create, mock_mp = mocks
            server_args = MagicMock()
            with self.assertRaises(RuntimeError) as cm:
                with configure_subprocess(server_args, 0):
                    self.fail(
                        "contextmanager must not yield when crash-on-failure is set"
                    )
            # The RuntimeError carries the captured stderr so crash logs show the
            # rejection cause, not just the failure category.
            self.assertIn("could not apply NUMA binding", str(cm.exception))
            self.assertIn("Invalid argument", str(cm.exception))
            mock_create.assert_not_called()
            mock_mp.assert_not_called()


def _report_affinity(queue):
    queue.put(sorted(os.sched_getaffinity(0)))


class TestSpawnOnGpuNumaNode(unittest.TestCase):
    def _bind(self, stack, node=0, mempolicy=True):
        stack.enter_context(
            patch(
                "sglang.srt.utils.numa_utils.get_numa_node_if_available",
                return_value=node,
            )
        )
        stack.enter_context(
            patch(
                "sglang.srt.utils.numa_utils._can_set_mempolicy",
                return_value=mempolicy,
            )
        )

    def _fake_numactl(self, stack):
        stack.enter_context(
            patch(
                "sglang.srt.utils.numa_utils._numactl_cpu_mem_args",
                return_value="--cpunodebind=0 --membind=0",
            )
        )
        stack.enter_context(
            patch(
                "sglang.srt.utils.numa_utils._probe_numactl_args",
                side_effect=lambda args: (args, ""),
            )
        )

    def _wrapper_inside(self, **bind):
        with ExitStack() as stack:
            self._bind(stack, **bind)
            self._fake_numactl(stack)
            with spawn_on_gpu_numa_node(None, 0):
                executable = os.fsdecode(multiprocessing.spawn.get_executable())
                return Path(executable).read_text()

    def test_children_exec_under_numactl_preferring_local_memory(self):
        before = multiprocessing.spawn.get_executable()
        script = self._wrapper_inside()
        self.assertIn("exec numactl --cpunodebind=0 --preferred=0 ", script)
        self.assertEqual(multiprocessing.spawn.get_executable(), before)

    def test_memory_preference_dropped_without_mempolicy_permission(self):
        script = self._wrapper_inside(mempolicy=False)
        self.assertIn("exec numactl --cpunodebind=0 ", script)
        self.assertNotIn("--preferred", script)

    def test_no_node_keeps_the_executable(self):
        before = multiprocessing.spawn.get_executable()
        with ExitStack() as stack:
            self._bind(stack, node=None)
            with spawn_on_gpu_numa_node(None, 0):
                self.assertEqual(multiprocessing.spawn.get_executable(), before)

    def test_executable_restored_when_start_fails(self):
        before = multiprocessing.spawn.get_executable()
        with ExitStack() as stack:
            self._bind(stack)
            self._fake_numactl(stack)
            with self.assertRaises(RuntimeError):
                with spawn_on_gpu_numa_node(None, 0):
                    raise RuntimeError("start failed")
        self.assertEqual(multiprocessing.spawn.get_executable(), before)

    @unittest.skipUnless(
        sys.platform.startswith("linux") and shutil.which("numactl"),
        "needs numactl on Linux",
    )
    def test_spawned_child_runs_on_the_node(self):
        node_cpus = _node_cpus(0)
        expected = sorted(node_cpus & os.sched_getaffinity(0))
        if not expected:
            self.skipTest("NUMA node 0 has no usable CPUs here")
        context = multiprocessing.get_context("spawn")
        queue = context.Queue()
        with ExitStack() as stack:
            self._bind(stack)
            with spawn_on_gpu_numa_node(None, 0):
                child = context.Process(target=_report_affinity, args=(queue,))
                child.start()
        affinity = queue.get(timeout=120)
        child.join(timeout=60)
        self.assertEqual(affinity, expected)


class TestNumactlWrapperScript(unittest.TestCase):
    def test_wrapper_is_writable_only_by_its_owner(self):
        """The wrapper becomes the worker's interpreter, so no other user may
        be able to rewrite it between its creation and the spawn."""
        path, _ = _create_numactl_executable(numactl_args="--cpunodebind=0")
        self.addCleanup(Path(path).unlink, missing_ok=True)

        mode = stat.S_IMODE(os.stat(path).st_mode)
        self.assertEqual(mode & 0o077, 0, oct(mode))
        self.assertTrue(os.access(path, os.X_OK))

    def test_wrapper_does_not_outlive_the_launcher(self):
        """Every worker launch writes one wrapper; none may be left behind
        once the launching process has exited."""
        launcher = (
            "from sglang.srt.utils.numa_utils import _create_numactl_executable\n"
            "print(_create_numactl_executable(numactl_args='--cpunodebind=0')[0])"
        )
        result = subprocess.run(
            [sys.executable, "-c", launcher],
            capture_output=True,
            text=True,
            timeout=300,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        path = Path(result.stdout.strip().splitlines()[-1])
        self.addCleanup(path.unlink, missing_ok=True)

        self.assertFalse(path.exists())


class _FakeLibnuma:
    """libnuma stand-in recording set_mempolicy calls; `refuse` lists modes that fail.

    `current_nodes` is the thread's policy mask; `allowed_nodes` its cpuset.mems.
    """

    def __init__(
        self, refuse=(), current_mode=0, current_nodes=(), allowed_nodes=(0, 1, 2, 3)
    ):
        self.refuse = set(refuse)
        self.current_mode = current_mode
        self.current_nodes = current_nodes
        self.allowed_nodes = allowed_nodes
        self.calls = []

    def numa_available(self):
        return 0

    def get_mempolicy(self, mode_ref, mask, maxnode, addr, flags):
        mems_allowed = getattr(flags, "value", flags) == 4
        for n in self.allowed_nodes if mems_allowed else self.current_nodes:
            mask[n // 64] |= 1 << (n % 64)
        if not mems_allowed:
            mode_ref._obj.value = self.current_mode
        return 0

    def set_mempolicy(self, mode, mask, maxnode):
        mode = getattr(mode, "value", mode)
        if mode in self.refuse:
            return -1
        nodes = (
            []
            if not mask
            else [i for i in range(128) if mask[i // 64] & (1 << (i % 64))]
        )
        self.calls.append((mode, nodes))
        return 0


class TestAllocateOnNode(unittest.TestCase):
    """The scoped memory policy that places a host pool on its GPU's node."""

    def setUp(self):
        patcher = patch("sglang.srt.utils.numa_utils._mempolicy_refused_nodes", set())
        patcher.start()
        self.addCleanup(patcher.stop)

    def _run(self, lib):
        with patch("sglang.srt.utils.numa_utils.get_libnuma", return_value=lib):
            with allocate_on_node(3) as mode:
                inside = list(lib.calls)
        return mode, inside

    def test_prefers_node_then_restores_previous_policy(self):
        lib = _FakeLibnuma()
        mode, inside = self._run(lib)
        self.assertEqual(mode, "preferred")
        self.assertEqual(inside, [(1, [3])])
        self.assertEqual(lib.calls[-1], (0, []))

    @patch.dict(os.environ, {"SGLANG_CRASH_ON_NUMA_BIND_FAILURE": "0"})
    def test_policy_refused_yields_unbound_and_restores_nothing(self):
        lib = _FakeLibnuma(refuse={1})
        mode, _ = self._run(lib)
        self.assertIsNone(mode)
        self.assertEqual(lib.calls, [])

    @patch.dict(os.environ, {"SGLANG_CRASH_ON_NUMA_BIND_FAILURE": "1"})
    def test_policy_refused_raises_when_crash_enabled(self):
        lib = _FakeLibnuma(refuse={1})
        for attempt in range(2):
            with self.subTest(attempt=attempt), self.assertRaises(RuntimeError):
                self._run(lib)

    def test_refusal_warned_before_crash_mode_still_raises(self):
        lib = _FakeLibnuma(refuse={1})
        with patch.dict(os.environ, {"SGLANG_CRASH_ON_NUMA_BIND_FAILURE": "0"}):
            mode, _ = self._run(lib)
            self.assertIsNone(mode)
        with (
            patch.dict(os.environ, {"SGLANG_CRASH_ON_NUMA_BIND_FAILURE": "1"}),
            self.assertRaises(RuntimeError),
        ):
            self._run(lib)

    @patch.dict(os.environ, {"SGLANG_CRASH_ON_NUMA_BIND_FAILURE": "0"})
    def test_refused_policy_is_reported_once_per_node(self):
        lib = _FakeLibnuma(refuse={1})
        with self.assertLogs("sglang.srt.utils.numa_utils", level="WARNING") as logs:
            self._run(lib)
            self._run(lib)
        self.assertEqual(len(logs.records), 1)

    @patch.dict(os.environ, {"SGLANG_CRASH_ON_NUMA_BIND_FAILURE": "0"})
    def test_libnuma_missing_yields_unbound(self):
        with patch("sglang.srt.utils.numa_utils.get_libnuma", return_value=None):
            with allocate_on_node(3) as mode:
                pass
        self.assertIsNone(mode)

    def test_policy_restored_when_the_allocation_raises(self):
        lib = _FakeLibnuma()
        with patch("sglang.srt.utils.numa_utils.get_libnuma", return_value=lib):
            with self.assertRaises(MemoryError):
                with allocate_on_node(3):
                    raise MemoryError
        self.assertEqual(lib.calls, [(1, [3]), (0, [])])

    def test_existing_bind_is_kept(self):
        # numactl --membind: the scope must not change the process's binding.
        for current_mode in (2, 2 | (1 << 15)):
            for nodes in ((0,), (0, 1)):
                lib = _FakeLibnuma(current_mode=current_mode, current_nodes=nodes)
                mode, _ = self._run(lib)
                self.assertEqual(mode, "existing bind")
                self.assertEqual(lib.calls, [])

    def test_bind_over_every_allowed_node_is_replaced_then_restored(self):
        # A bind on all of cpuset.mems constrains nothing; kept, it would fill
        # the CPUs' node first, which may be another server's GPU node.
        for allowed in ((0, 1, 2, 3), (2, 3)):
            lib = _FakeLibnuma(
                current_mode=2, current_nodes=(0, 1, 2, 3), allowed_nodes=allowed
            )
            mode, inside = self._run(lib)
            self.assertEqual(mode, "preferred")
            self.assertEqual(inside, [(1, [3])])
            self.assertEqual(lib.calls[-1], (2, [0, 1, 2, 3]))

    def test_covering_bind_is_kept_when_replacing_it_cannot_help(self):
        cases = {
            # Relative mask bits are positions in cpuset.mems, not nodes.
            "relative": dict(
                current_mode=2 | (1 << 14), current_nodes=(0, 3), allowed_nodes=(0, 3)
            ),
            # One allowed node: the bind already places the pool on it.
            "single node": dict(current_mode=2, current_nodes=(3,), allowed_nodes=(3,)),
            # The target is outside cpuset.mems: a preference for it cannot be set.
            "target not allowed": dict(
                current_mode=2, current_nodes=(0, 1), allowed_nodes=(0, 1)
            ),
        }
        for name, kwargs in cases.items():
            with self.subTest(name):
                lib = _FakeLibnuma(**kwargs)
                mode, _ = self._run(lib)
                self.assertEqual(mode, "existing bind")
                self.assertEqual(lib.calls, [])

    def test_node_outside_cpuset_is_reported(self):
        # GPU on node 3, cpuset.mems=0,1: the pool cannot reach its node, with
        # or without a bind; the policy is left alone and the failure reported.
        for current_mode, nodes, expected in (
            (2, (0, 1), "existing bind"),
            (0, (), None),
        ):
            with self.subTest(current_mode=current_mode):
                lib = _FakeLibnuma(
                    current_mode=current_mode, current_nodes=nodes, allowed_nodes=(0, 1)
                )
                with (
                    patch.dict(os.environ, {"SGLANG_CRASH_ON_NUMA_BIND_FAILURE": "0"}),
                    patch(
                        "sglang.srt.utils.numa_utils._mempolicy_refused_nodes", set()
                    ),
                    self.assertLogs(
                        "sglang.srt.utils.numa_utils", level="WARNING"
                    ) as logs,
                ):
                    mode, _ = self._run(lib)
                self.assertEqual(mode, expected)
                self.assertEqual(lib.calls, [])
                self.assertIn(
                    "outside this process's cpuset.mems [0, 1]", logs.output[0]
                )
                with (
                    patch.dict(os.environ, {"SGLANG_CRASH_ON_NUMA_BIND_FAILURE": "1"}),
                    self.assertRaises(RuntimeError),
                ):
                    self._run(lib)

    @patch.dict(os.environ, {"SGLANG_CRASH_ON_NUMA_BIND_FAILURE": "1"})
    def test_kept_bind_needs_no_policy_write(self):
        # seccomp refusing set_mempolicy must not fail a worker whose bind
        # already places the pool on its node.
        lib = _FakeLibnuma(
            refuse={0, 1, 2}, current_mode=2, current_nodes=(3,), allowed_nodes=(3,)
        )
        mode, _ = self._run(lib)
        self.assertEqual(mode, "existing bind")

    def test_existing_preferred_is_replaced_then_restored(self):
        lib = _FakeLibnuma(current_mode=1)
        mode, inside = self._run(lib)
        self.assertEqual(mode, "preferred")
        self.assertEqual(inside, [(1, [3])])
        self.assertEqual(lib.calls[-1][0], 1)


class TestGpuNumaNodeForHostMemory(unittest.TestCase):
    def _args(self, numa_node=None):
        return MagicMock(numa_node=numa_node)

    def test_explicit_numa_node_wins(self):
        self.assertEqual(gpu_numa_node_for_host_memory(self._args([0, 0, 1, 1]), 2), 1)

    @patch.dict(os.environ, {"SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS": "1"})
    def test_explicit_list_is_ambiguous_with_one_visible_device(self):
        # Every worker sees gpu_id 0, so entry 0 would be wrong for rank 1.
        self.assertIsNone(gpu_numa_node_for_host_memory(self._args([0, 1]), 0))

    @patch.dict(os.environ, {"SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS": "1"})
    def test_single_explicit_entry_is_used_with_one_visible_device(self):
        self.assertEqual(gpu_numa_node_for_host_memory(self._args([2]), 0), 2)

    @patch("sglang.srt.utils.numa_utils._is_cuda", True)
    @patch("os.path.isdir", return_value=True)
    def test_single_reported_node_is_used(self, _isdir):
        with patch(
            "sglang.srt.utils.numa_utils._query_numa_node_for_gpu", return_value=[3]
        ):
            self.assertEqual(gpu_numa_node_for_host_memory(self._args(), 0), 3)

    @patch("sglang.srt.utils.numa_utils._is_cuda", True)
    @patch("os.path.isdir", return_value=True)
    def test_ambiguous_node_is_not_guessed(self, _isdir):
        with patch(
            "sglang.srt.utils.numa_utils._query_numa_node_for_gpu", return_value=[0, 1]
        ):
            self.assertIsNone(gpu_numa_node_for_host_memory(self._args(), 0))

    @patch.dict(os.environ, {"SGLANG_AUTO_NUMA_BIND": "0"})
    @patch("sglang.srt.utils.numa_utils._is_cuda", True)
    @patch("os.path.isdir", return_value=True)
    def test_auto_bind_disabled_returns_none(self, _isdir):
        with patch(
            "sglang.srt.utils.numa_utils._query_numa_node_for_gpu", return_value=[3]
        ):
            self.assertIsNone(gpu_numa_node_for_host_memory(self._args(), 0))


if __name__ == "__main__":
    unittest.main()
