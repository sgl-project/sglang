import contextlib
import os
import socket
import subprocess
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from snapshot_fixtures import ROOT_PID, SNAPSHOT_ID, SnapshotArtifacts

import sglang.srt.engine_snapshot.runtime as runtime_module
from sglang.srt.engine_snapshot import control
from sglang.srt.engine_snapshot.errors import (
    SnapshotRuntimeFailure,
    SnapshotSecurityError,
    SnapshotUsageError,
)
from sglang.srt.engine_snapshot.manifest import SnapshotFile
from sglang.srt.engine_snapshot.runtime import EngineInventory, SnapshotRuntime
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# The restore transaction itself (CRIU with cuda_plugin, pidfd pinning, the
# release handshake) needs a real engine and is covered by the GPU end-to-end
# run of `sglang snapshot create|restore`; these tests cover the parts that
# decide what the runtime is allowed to touch, and how it reports failures.


def inventory(**overrides):
    """A captured engine tree, the way `create` records it in the manifest."""
    fields = dict(
        root_pid=ROOT_PID,
        pids=[ROOT_PID],
        cuda_pids=[ROOT_PID],
        gpu_uuid="GPU-1",
        shared_paths=set(),
    )
    fields.update(overrides)
    return EngineInventory(**fields)


class TestSnapshotRuntime(SnapshotArtifacts, CustomTestCase):
    DIRECTORIES = ("control", "files", "runtime", "shm", "dev_shm", "work")

    def setUp(self):
        super().setUp()
        self.runtime = SnapshotRuntime()
        shm = patch.object(SnapshotRuntime, "SHM_DIR", self.artifact_path / "shm")
        shm.start()
        self.addCleanup(shm.stop)

    def patched(self, **overrides):
        """Stand in for the host probes so inventory runs without an engine."""
        fields = dict(
            tree_pids=[1],
            cuda_holders=([1], "GPU-1"),
            io_uring_pids=[],
            unexpected_tcp_sockets=[],
            referenced_paths=set(),
        )
        fields.update(overrides)
        stack = contextlib.ExitStack()
        for name in fields:
            stack.enter_context(
                patch.object(self.runtime, name, return_value=fields[name])
            )
        return stack

    # ------------------------------------------------------------------ #
    # preflight and capture-side checks
    # ------------------------------------------------------------------ #
    def test_preflight_reports_missing_tools_version_plugin_and_pidfd(self):
        with patch.object(runtime_module.shutil, "which", return_value=None):
            with self.assertRaises(SnapshotRuntimeFailure) as error:
                self.runtime.preflight("create", self.artifact_path)
        for tool in ("criu", "nvidia-smi"):
            self.assertIn(tool, str(error.exception))

        # Version parsing edge cases and non-zero exit rejection.
        self.assertEqual(runtime_module._parse_criu_version("Version: 4.3"), (4, 3))
        self.assertEqual(runtime_module._parse_criu_version("Version: 4.10"), (4, 10))
        self.assertEqual(
            runtime_module._parse_criu_version("Version: 4.2.9"), (4, 2, 9)
        )
        self.assertIsNone(runtime_module._parse_criu_version("not a version"))
        failed_proc = subprocess.CompletedProcess(
            ["criu", "--version"], 127, "", "error while loading shared libraries"
        )
        with patch.object(runtime_module.subprocess, "run", return_value=failed_proc):
            with self.assertRaisesRegex(SnapshotRuntimeFailure, "failed with 127"):
                self.runtime._tool_version(["criu", "--version"])

        plugin_dir = self.artifact_path / "criu-plugins"
        plugin_dir.mkdir()
        (plugin_dir / "cuda_plugin.so").write_bytes(b"plugin")

        # Older CRIU releases (< 4.3) and missing cuda_plugin.so fail at preflight.
        with (
            patch.object(runtime_module.shutil, "which", return_value="/bin/true"),
            patch.object(self.runtime, "_tool_version", return_value="Version: 4.2"),
            patch.dict(
                os.environ,
                {"SGLANG_CRIU_PLUGIN_DIR": str(self.artifact_path / "missing")},
            ),
        ):
            with self.assertRaises(SnapshotRuntimeFailure) as error:
                self.runtime.preflight("create", self.artifact_path)
        self.assertIn("CRIU 4.3 or newer", str(error.exception))
        self.assertIn("cuda_plugin.so", str(error.exception))

        # Unreadable cuda_plugin.so fails at preflight instead of crashing later.
        unreadable_runtime = SnapshotRuntime()
        with (
            patch.object(runtime_module.shutil, "which", return_value="/bin/true"),
            patch.object(
                unreadable_runtime, "_tool_version", return_value="Version: 4.3.1"
            ),
            patch.object(runtime_module.os, "access", return_value=False),
            patch.dict(os.environ, {"SGLANG_CRIU_PLUGIN_DIR": str(plugin_dir)}),
        ):
            with self.assertRaisesRegex(SnapshotRuntimeFailure, "not readable"):
                unreadable_runtime.preflight("create", self.artifact_path)

        # Auto-discovery finds cuda_plugin.so in <prefix>/lib/criu relative to criu
        # and does not fall back to system directories for custom prefixes.
        prefix = self.artifact_path / "criu-prefix"
        fake_criu = prefix / "sbin" / "criu"
        fake_criu.parent.mkdir(parents=True)
        fake_criu.write_text("")
        custom_search = runtime_module._plugin_search_dirs(str(fake_criu))
        self.assertNotIn(Path("/usr/local/lib/criu"), custom_search)
        self.assertNotIn(Path("/usr/lib/criu"), custom_search)

        missing_auto = SnapshotRuntime()
        with (
            patch.object(runtime_module.shutil, "which", return_value=str(fake_criu)),
            patch.object(missing_auto, "_tool_version", return_value="Version: 4.3.1"),
            patch.dict(os.environ, {"SGLANG_CRIU_PLUGIN_DIR": "", "CRIU_LIBS_DIR": ""}),
        ):
            with self.assertRaisesRegex(SnapshotRuntimeFailure, "cuda_plugin.so"):
                missing_auto.preflight("create", self.artifact_path)

        auto_plugin_dir = prefix / "lib" / "criu"
        auto_plugin_dir.mkdir(parents=True)
        (auto_plugin_dir / "cuda_plugin.so").write_bytes(b"plugin")
        auto_runtime = SnapshotRuntime()
        with (
            patch.object(runtime_module.shutil, "which", return_value=str(fake_criu)),
            patch.object(auto_runtime, "_tool_version", return_value="Version: 4.3.1"),
            patch.dict(os.environ, {"SGLANG_CRIU_PLUGIN_DIR": "", "CRIU_LIBS_DIR": ""}),
        ):
            auto_runtime.preflight("create", self.artifact_path)
            self.assertEqual(
                auto_runtime.criu_plugin_dir, Path(os.path.abspath(auto_plugin_dir))
            )

        # Pre-r580 driver without cuda-checkpoint fails preflight; r580+ passes.
        def which_no_ckpt(name):
            return None if name == "cuda-checkpoint" else "/bin/true"

        for driver, should_fail in (("570.124.06", True), ("580.105.08", False)):
            with self.subTest(driver=driver):
                drv_runtime = SnapshotRuntime()
                with (
                    patch.object(
                        runtime_module.shutil, "which", side_effect=which_no_ckpt
                    ),
                    patch.object(
                        drv_runtime, "_tool_version", return_value="Version: 4.3.1"
                    ),
                    patch.object(
                        drv_runtime, "_host_driver_version", return_value=driver
                    ),
                    patch.dict(os.environ, {"SGLANG_CRIU_PLUGIN_DIR": str(plugin_dir)}),
                ):
                    if should_fail:
                        with self.assertRaisesRegex(
                            SnapshotRuntimeFailure, "cuda-checkpoint"
                        ):
                            drv_runtime.preflight("create", self.artifact_path)
                    else:
                        drv_runtime.preflight("create", self.artifact_path)

        # CRIU_LIBS_DIR fallback works and SGLANG_CRIU_PLUGIN_DIR takes precedence.
        criu_libs_runtime = SnapshotRuntime()
        with (
            patch.object(runtime_module.shutil, "which", return_value="/bin/true"),
            patch.object(
                criu_libs_runtime, "_tool_version", return_value="Version: 4.3.1"
            ),
            patch.dict(
                os.environ,
                {"SGLANG_CRIU_PLUGIN_DIR": "", "CRIU_LIBS_DIR": str(plugin_dir)},
            ),
        ):
            criu_libs_runtime.preflight("create", self.artifact_path)
            self.assertEqual(
                criu_libs_runtime.criu_plugin_dir, Path(os.path.abspath(plugin_dir))
            )

        with (
            patch.object(runtime_module.shutil, "which", return_value="/bin/true"),
            patch.object(self.runtime, "_tool_version", return_value="Version: 4.3.1"),
            patch.dict(os.environ, {"SGLANG_CRIU_PLUGIN_DIR": str(plugin_dir)}),
            patch.object(runtime_module.os, "pidfd_open", None, create=True),
        ):
            with self.assertRaisesRegex(SnapshotRuntimeFailure, "pidfd"):
                self.runtime.preflight("restore", self.artifact_path)
            self.runtime.preflight("create", self.artifact_path)

    def test_criu_dump_and_restore_isolate_cuda_plugin_and_timeouts(self):
        plugin_dir = self.artifact_path / "criu-plugins"
        plugin_dir.mkdir()
        (plugin_dir / "cuda_plugin.so").write_bytes(b"plugin")
        # Sibling plugins must NOT be exposed to CRIU via --libdir.
        (plugin_dir / "amdgpu_plugin.so").write_bytes(b"unrelated")
        observed = []

        def fake_run(cmd, *args, **kwargs):
            libdir = Path(cmd[cmd.index("--libdir") + 1])
            entries = sorted(p.name for p in libdir.iterdir())
            observed.append((cmd, libdir, entries))

        def which_no_ckpt(name):
            return None if name == "cuda-checkpoint" else "/usr/sbin/criu"

        with (
            patch.object(runtime_module.shutil, "which", side_effect=which_no_ckpt),
            patch.dict(os.environ, {"SGLANG_CRIU_PLUGIN_DIR": str(plugin_dir)}),
            patch.object(self.runtime, "_run", side_effect=fake_run),
        ):
            self.runtime.dump_process_tree(
                ROOT_PID, self.artifact_path, SNAPSHOT_ID, 120.5
            )
            self.runtime.restore_process_tree(
                self.artifact_path,
                SNAPSHOT_ID,
                self.artifact_path / "work",
                self.artifact_path / "work" / "root.pid",
                [("pipe:[1]", 1), ("pipe:[2]", 2)],
                90,
            )

        (
            (dump_cmd, dump_libdir, dump_entries),
            (
                restore_cmd,
                restore_libdir,
                restore_entries,
            ),
        ) = observed
        self.assertEqual(dump_entries, ["cuda_plugin.so"])
        self.assertEqual(restore_entries, ["cuda_plugin.so"])
        self.assertFalse(dump_libdir.exists())
        self.assertFalse(restore_libdir.exists())

        self.assertEqual(dump_cmd[:2], ["/usr/sbin/criu", "dump"])
        self.assertEqual(dump_cmd[dump_cmd.index("--timeout") + 1], "115")
        self.assertIn("--plugin-option=cuda_plugin.timeout=115", dump_cmd)
        self.assertIn("--plugin-option=cuda_plugin.backend=driver-api", dump_cmd)

        self.assertEqual(restore_cmd[:2], ["/usr/sbin/criu", "restore"])
        self.assertIn("--plugin-option=cuda_plugin.timeout=85", restore_cmd)
        self.assertIn("--plugin-option=cuda_plugin.backend=driver-api", restore_cmd)

        # _run() wraps TimeoutExpired into SnapshotRuntimeFailure.
        with self.assertRaisesRegex(SnapshotRuntimeFailure, "timed out after"):
            self.runtime._run(
                [sys.executable, "-c", "import time; time.sleep(10)"],
                self.artifact_path / "work" / "timeout.log",
                0.05,
            )

    def test_cuda_holders_require_exactly_one_gpu(self):
        rows = "99999991, GPU-1\n99999992, GPU-1\n1234, GPU-2\n"

        # The engine root process holds an nvidia mapping without holding GPU memory,
        # so the mapping probe has to be part of the holder set.
        def mapped(pid):
            if pid == 99999993:
                return {"/dev/nvidia4"}
            if pid == 99999994:
                return {
                    "/venv/lib/python3.12/site-packages/nvidia/cu13/lib/libcudart.so.13"
                }
            return set()

        with (
            patch.object(self.runtime, "_capture", return_value=rows),
            patch.object(self.runtime, "_mapped_paths", side_effect=mapped),
        ):
            holders, gpu_uuid = self.runtime.cuda_holders(
                [99999991, 99999992, 99999993, 99999994]
            )
        self.assertEqual(holders, [99999991, 99999992, 99999993])
        self.assertEqual(gpu_uuid, "GPU-1")

        for rows, expected in (
            ("99999991, GPU-1\n99999992, GPU-2\n", "2 GPUs"),
            ("1234, GPU-1\n", "holds GPU memory"),
        ):
            with self.subTest(rows=rows):
                with (
                    patch.object(self.runtime, "_capture", return_value=rows),
                    patch.object(self.runtime, "_mapped_paths", return_value=set()),
                ):
                    with self.assertRaisesRegex(SnapshotRuntimeFailure, expected):
                        self.runtime.cuda_holders([99999991, 99999992])

    def test_inventory_collects_pids_and_referenced_dev_shm(self):
        shared = self.artifact_path / "shm/load-state"
        unrelated = self.artifact_path / "shm/other-engine"
        shared.write_bytes(b"state")
        unrelated.write_bytes(b"other")
        with self.patched(
            referenced_paths={
                str(shared),
                str(unrelated),
                str(self.artifact_path / "runtime/x"),
            }
        ):
            captured = self.runtime.inventory(
                self.artifact_path, 1, "/model", "GPU-1", 29500
            )
        self.assertEqual(captured.shared_paths, {shared, unrelated})
        self.assertEqual((captured.pids, captured.cuda_pids), ([1], [1]))

    def test_inventory_rejects_unsafe_engines(self):
        cases = (
            (
                "io_uring",
                {"io_uring_pids": [1]},
                SnapshotUsageError,
                "io_uring",
            ),
            (
                "device mismatch",
                {"cuda_holders": ([1], "GPU-2")},
                SnapshotRuntimeFailure,
                "holds GPU-2",
            ),
            (
                "unexpected tcp socket",
                {"unexpected_tcp_sockets": ["pid=1 0.0.0.0:9090 (NONE)"]},
                SnapshotUsageError,
                "unexpected bound TCP sockets",
            ),
            (
                "escaped cache",
                {"referenced_paths": {os.path.expanduser("~/.triton/cache/x")}},
                SnapshotUsageError,
                "caches outside",
            ),
        )
        for name, overrides, error, expected in cases:
            with self.subTest(case=name), self.patched(**overrides):
                with self.assertRaisesRegex(error, expected):
                    self.runtime.inventory(
                        self.artifact_path, 1, "/model", "GPU-1", 29500
                    )

    def test_unexpected_tcp_sockets_filters_allowed_and_rejects_leaks(self):
        # Real pre-bound non-listening socket on root_pid (like reserve_metrics_socket).
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as reserved:
            reserved.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            reserved.bind(("127.0.0.1", 0))
            port = reserved.getsockname()[1]
            leaks = self.runtime.unexpected_tcp_sockets(
                os.getpid(), [os.getpid()], [os.getpid()], 29500
            )
        self.assertTrue(any(f"127.0.0.1:{port}" in item for item in leaks), leaks)

        def conn(lip, lport, status, rip=None, rport=None):
            laddr = SimpleNamespace(ip=lip, port=lport)
            raddr = SimpleNamespace(ip=rip, port=rport) if rip is not None else ()
            return SimpleNamespace(laddr=laddr, raddr=raddr, status=status)

        by_pid = {
            100: [],
            101: [
                conn("::", 29500, runtime_module.psutil.CONN_LISTEN),
                conn("127.0.0.1", 41234, runtime_module.psutil.CONN_LISTEN),
                conn(
                    "::ffff:127.0.0.1",
                    29500,
                    runtime_module.psutil.CONN_ESTABLISHED,
                    "::ffff:127.0.0.1",
                    52000,
                ),
                conn(
                    "::ffff:127.0.0.1",
                    52000,
                    runtime_module.psutil.CONN_ESTABLISHED,
                    "::ffff:127.0.0.1",
                    29500,
                ),
            ],
            102: [],
        }

        def fake_proc(pid):
            return SimpleNamespace(net_connections=lambda kind="tcp": by_pid[pid])

        with (
            patch.object(runtime_module.psutil, "Process", side_effect=fake_proc),
            patch.object(self.runtime, "_pidfd_tcp_sockets", return_value=[]),
        ):
            self.assertEqual(
                self.runtime.unexpected_tcp_sockets(100, [100, 101, 102], [101], 29500),
                [],
            )

        bad_cases = (
            (
                "root reserved",
                100,
                conn("127.0.0.1", 9090, runtime_module.psutil.CONN_NONE),
            ),
            (
                "root listen",
                100,
                conn("0.0.0.0", 30000, runtime_module.psutil.CONN_LISTEN),
            ),
            (
                "worker wildcard non-dist",
                101,
                conn("0.0.0.0", 9090, runtime_module.psutil.CONN_LISTEN),
            ),
            (
                "worker reserved",
                101,
                conn("127.0.0.1", 9090, runtime_module.psutil.CONN_NONE),
            ),
            (
                "worker external ip",
                101,
                conn("192.0.2.2", 41234, runtime_module.psutil.CONN_LISTEN),
            ),
            (
                "worker external peer",
                101,
                conn(
                    "127.0.0.1",
                    50000,
                    runtime_module.psutil.CONN_ESTABLISHED,
                    "192.0.2.9",
                    443,
                ),
            ),
            (
                "detokenizer listen",
                102,
                conn("127.0.0.1", 41234, runtime_module.psutil.CONN_LISTEN),
            ),
        )
        for name, pid, bad_conn in bad_cases:
            with self.subTest(case=name):
                mutated = {k: list(v) for k, v in by_pid.items()}
                mutated[pid].append(bad_conn)
                with (
                    patch.object(
                        runtime_module.psutil,
                        "Process",
                        side_effect=lambda p, m=mutated: SimpleNamespace(
                            net_connections=lambda kind="tcp": m[p]
                        ),
                    ),
                    patch.object(self.runtime, "_pidfd_tcp_sockets", return_value=[]),
                ):
                    leaks = self.runtime.unexpected_tcp_sockets(
                        100, [100, 101, 102], [101], 29500
                    )
                self.assertEqual(len(leaks), 1, leaks)

    def test_verify_dead_and_pidfile_validation(self):
        with patch.object(self.runtime, "alive", return_value=True):
            with self.assertRaisesRegex(SnapshotRuntimeFailure, "survived the dump"):
                self.runtime.verify_dead(inventory())
        with patch.object(self.runtime, "alive", return_value=False):
            self.runtime.verify_dead(inventory())

        pidfile = self.artifact_path / "root-process.pid"
        for payload in ("", "0", "abc", "99999999999\n", "12junk"):
            with self.subTest(payload=payload):
                pidfile.write_text(payload)
                with self.assertRaisesRegex(SnapshotRuntimeFailure, "invalid"):
                    self.runtime._read_restored_pid(pidfile)
        pidfile.write_text("1234\n")
        self.assertEqual(self.runtime._read_restored_pid(pidfile), 1234)
        pidfile.unlink()
        with self.assertRaisesRegex(SnapshotRuntimeFailure, "missing"):
            self.runtime._read_restored_pid(pidfile)

    # ------------------------------------------------------------------ #
    # artifact files, /dev/shm and process ownership
    # ------------------------------------------------------------------ #
    def test_runtime_files_round_trip_and_integrity(self):
        cache = self.artifact_path / "runtime/cache"
        cache.mkdir(parents=True)
        empty = self.artifact_path / "runtime/tmp/socket-parent"
        empty.mkdir(parents=True)
        (cache / "kernel.bin").write_bytes(b"compiled kernel")
        records = self.runtime.save_files(self.artifact_path)

        (cache / "kernel.bin").write_bytes(b"modified")
        empty.rmdir()
        self.runtime.restore_files(self.artifact_path, records)
        self.assertEqual((cache / "kernel.bin").read_bytes(), b"compiled kernel")
        self.assertTrue(empty.is_dir())

        (self.artifact_path / "files/cache/kernel.bin").write_bytes(b"tampered")
        with self.assertRaisesRegex(SnapshotRuntimeFailure, "Corrupt"):
            self.runtime.restore_files(self.artifact_path, records)
        (self.artifact_path / "files/cache/kernel.bin").unlink()
        with self.assertRaisesRegex(SnapshotRuntimeFailure, "missing"):
            self.runtime.restore_files(self.artifact_path, records)

        (self.artifact_path / "runtime/link").symlink_to("/tmp")
        with self.assertRaises(SnapshotSecurityError):
            self.runtime.save_files(self.artifact_path)

    def test_dev_shm_round_trip_and_conflicts(self):
        path = self.artifact_path / "shm/link_remap.608"
        path.write_bytes(b"semaphore bytes")
        records = self.runtime.save_dev_shm(self.artifact_path, {path})
        path.unlink()
        self.runtime.restore_dev_shm(self.artifact_path, records)
        self.assertEqual(path.read_bytes(), b"semaphore bytes")

        # A leftover from a failed attempt is accepted when it is identical.
        (self.artifact_path / "shm/load-state").write_bytes(b"snapshot")
        self.assertEqual(
            self.runtime.restore_dev_shm(
                self.artifact_path, [self.record("load-state")]
            ),
            {},
        )
        # An unreferenced owner-only leftover (such as sglang_loads_*.shm after
        # an earlier restored engine exited) is replaced with the snapshot bytes.
        stale = self.artifact_path / "shm/sglang_loads_prev.shm"
        stale.write_bytes(b"stale timestamp from prior run")
        stale.chmod(0o600)
        replaced = self.runtime.restore_dev_shm(
            self.artifact_path, [self.record("sglang_loads_prev.shm")]
        )
        self.assertEqual(stale.read_bytes(), b"snapshot")
        self.assertIn(stale, replaced)

        # A file held open by a live process is never replaced.
        conflict = self.artifact_path / "shm/conflict"
        conflict.write_bytes(b"another engine")
        conflict.chmod(0o600)
        with conflict.open("rb"):
            with self.assertRaisesRegex(SnapshotSecurityError, "already exists"):
                self.runtime.restore_dev_shm(
                    self.artifact_path, [self.record("conflict"), self.record("fresh")]
                )
        self.assertEqual(conflict.read_bytes(), b"another engine")
        self.assertFalse((self.artifact_path / "shm/fresh").exists())

        # A group/world-accessible file is also refused.
        shared_mode = self.artifact_path / "shm/world_readable"
        shared_mode.write_bytes(b"other bytes")
        shared_mode.chmod(0o644)
        with self.assertRaisesRegex(SnapshotSecurityError, "already exists"):
            self.runtime.restore_dev_shm(
                self.artifact_path, [self.record("world_readable")]
            )

        for name in ("../etc/passwd", "link_remap.../file", "/etc/passwd"):
            with self.subTest(name=name), self.assertRaises(SnapshotSecurityError):
                self.runtime.restore_dev_shm(
                    self.artifact_path, [SnapshotFile(name, "x")]
                )

        target = self.artifact_path / "shm/replaced"
        target.write_bytes(b"owned")
        metadata = target.stat()
        target.rename(self.artifact_path / "owned-old")
        target.write_bytes(b"replacement")
        self.runtime.rollback_dev_shm({target: (metadata.st_dev, metadata.st_ino)})
        self.assertEqual(target.read_bytes(), b"replacement")

    def test_pin_restored_tree_verifies_identity(self):
        startup = ("python", "-m", "sglang.srt.engine_snapshot.startup")
        base = dict(
            artifact=str(self.artifact_path),
            root_pid=100,
            pids=[100, 101],
            state=(1, 100, 100, 5),
            command=startup,
            session=[100, 101],
            pidfds=[11, 12],
            owns=True,
        )

        def pin_once(**patched):
            with (
                patch.object(
                    self.runtime, "_process_state", return_value=patched["state"]
                ),
                patch.object(
                    self.runtime, "_process_command", return_value=patched["command"]
                ),
                patch.object(
                    self.runtime, "_session_pids", return_value=patched["session"]
                ),
                patch.object(self.runtime, "_pidfd_exited", return_value=False),
                patch.object(self.runtime, "_owns", return_value=patched["owns"]),
                patch.object(
                    runtime_module.os, "pidfd_open", side_effect=patched["pidfds"]
                ),
                patch.object(runtime_module.os, "close"),
            ):
                self.runtime.pin_restored_tree(
                    patched["artifact"],
                    SNAPSHOT_ID,
                    patched["root_pid"],
                    patched["pids"],
                )

        pin_once(**base)
        self.assertIn(100, self.runtime._restored)

        for name, overrides, expected in (
            ("not the leader", {"state": (1, 99, 100, 5)}, "process-group"),
            ("foreign command", {"command": ("python", "other.py")}, "command"),
            ("other artifact", {"owns": False}, "does not belong"),
            ("extra process", {"session": [100, 101, 102]}, "session"),
        ):
            with self.subTest(case=name):
                self.runtime._restored.clear()
                with self.assertRaisesRegex(SnapshotRuntimeFailure, expected):
                    pin_once(**{**base, **overrides})

    def test_cleanup_only_touches_owned_processes(self):
        self.runtime._restored[100] = ((100, 11), (101, 12))
        with (
            patch.object(runtime_module.signal, "pidfd_send_signal") as send,
            patch.object(self.runtime, "_pidfd_exited", return_value=True),
            patch.object(runtime_module.time, "sleep"),
            patch.object(runtime_module.os, "close") as close,
        ):
            self.runtime.cleanup_restored(100)
        self.assertEqual(
            [call.args[1] for call in send.call_args_list],
            [
                runtime_module.signal.SIGTERM,
                runtime_module.signal.SIGTERM,
                runtime_module.signal.SIGKILL,
                runtime_module.signal.SIGKILL,
            ],
        )
        self.assertEqual(close.call_count, 2)
        with self.assertRaisesRegex(SnapshotRuntimeFailure, "no pinned"):
            self.runtime.complete_restore(100)

        # The marker sweep requires both the per-artifact snapshot id and
        # membership in the target session/PIDs, so another engine mounted at
        # the same path in a shared PID namespace is untouched.
        with patch.object(runtime_module.os, "kill") as kill:
            self.runtime.cleanup_tagged(self.artifact_path, SNAPSHOT_ID)
        kill.assert_not_called()

        tagged = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            env=dict(
                os.environ,
                SGLANG_SNAPSHOT_DIR=str(self.artifact_path),
                SGLANG_SNAPSHOT_ID=SNAPSHOT_ID,
            ),
            start_new_session=True,
        )
        other_gpu = subprocess.Popen(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            env=dict(
                os.environ,
                SGLANG_SNAPSHOT_DIR=str(self.artifact_path),
                SGLANG_SNAPSHOT_ID="ffffffffffffffffffffffffffffffff",
            ),
            start_new_session=True,
        )
        try:
            self.runtime.cleanup_tagged(
                self.artifact_path,
                SNAPSHOT_ID,
                session=tagged.pid,
                allowed_pids=(tagged.pid,),
            )
            self.assertEqual(tagged.wait(timeout=5), -9)
            self.assertIsNone(other_gpu.poll())
        finally:
            for proc in (tagged, other_gpu):
                if proc.poll() is None:
                    proc.kill()
                    proc.wait()

        marker = (
            f"SGLANG_SNAPSHOT_DIR={self.artifact_path}\0"
            f"SGLANG_SNAPSHOT_ID={SNAPSHOT_ID}"
        ).encode()
        with (
            patch.object(Path, "iterdir", return_value=[Path("/proc/1234")]),
            patch.object(Path, "read_bytes", side_effect=[marker, b"unrelated"]),
            patch.object(runtime_module.os, "pidfd_open", return_value=72),
            patch.object(runtime_module.os, "close") as close,
            patch("signal.pidfd_send_signal") as signal_pidfd,
        ):
            self.runtime.cleanup_tagged(
                self.artifact_path, SNAPSHOT_ID, allowed_pids=(1234,)
            )
        signal_pidfd.assert_not_called()
        close.assert_called_once_with(72)

    # ------------------------------------------------------------------ #
    # readiness
    # ------------------------------------------------------------------ #
    def test_wait_until_reports_errors(self):
        control.write_error(
            self.artifact_path / "control", SnapshotRuntimeFailure("reload failed")
        )
        with self.assertRaisesRegex(SnapshotRuntimeFailure, "^reload failed$"):
            self.runtime.wait_until(
                self.artifact_path, lambda: True, ROOT_PID, 1, "engine did not start"
            )

        (self.artifact_path / "control" / control.ERROR).unlink()
        with patch.object(self.runtime, "alive", return_value=False):
            with self.assertRaisesRegex(SnapshotRuntimeFailure, "engine process"):
                self.runtime.wait_until(
                    self.artifact_path,
                    lambda: True,
                    ROOT_PID,
                    1,
                    "engine did not start",
                )

        with patch.object(self.runtime, "alive", return_value=True):
            with self.assertRaisesRegex(SnapshotRuntimeFailure, "timed out after"):
                self.runtime.wait_until(
                    self.artifact_path,
                    lambda: False,
                    ROOT_PID,
                    0.1,
                    "engine did not start",
                )

    def test_stdio_resource_ids(self):
        read_end, write_end = os.pipe()
        self.addCleanup(os.close, read_end)
        self.addCleanup(os.close, write_end)
        self.assertEqual(
            runtime_module._stdio_resource(write_end),
            f"pipe:[{os.fstat(write_end).st_ino}]",
        )

        path = self.artifact_path / "redirect.log"
        path.write_text("")
        descriptor = os.open(path, os.O_WRONLY)
        self.addCleanup(os.close, descriptor)
        self.assertEqual(
            runtime_module._stdio_resource(descriptor),
            os.path.realpath(path).removeprefix("/"),
        )

        with open(os.devnull, "w") as null:
            self.assertEqual(runtime_module._stdio_resource(null.fileno()), "dev/null")

        master, slave = os.openpty()
        self.addCleanup(os.close, master)
        self.addCleanup(os.close, slave)
        self.assertRegex(
            runtime_module._stdio_resource(slave), r"^tty\[[0-9a-f]+:[0-9a-f]+\]$"
        )

    def test_check_port_free_allows_time_wait_and_rejects_active_listener(self):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", 0))
            port = listener.getsockname()[1]
            listener.listen(1)

            with self.assertRaisesRegex(SnapshotUsageError, "already in use"):
                self.runtime.check_port_free("127.0.0.1", port)

            # Server-initiated close leaves the listening port in TIME_WAIT.
            with socket.create_connection(("127.0.0.1", port)) as client:
                accepted, _ = listener.accept()
                accepted.close()
                listener.close()
                client.recv(1)

        # SO_REUSEADDR lets a restore proceed immediately despite TIME_WAIT.
        self.runtime.check_port_free("127.0.0.1", port)

    def test_allocate_dist_port_and_verify_restorable_dist_port(self):
        dist_port = self.runtime.allocate_dist_port(exclude={30184})
        self.assertGreater(dist_port, 0)
        self.assertLess(dist_port, 65536)
        self.assertNotEqual(dist_port, 30184)
        self.runtime.check_dist_port_free(dist_port)

        manifest = self.manifest(dist_port=dist_port)
        with self.assertRaisesRegex(SnapshotUsageError, "collides"):
            self.runtime.verify_restorable(manifest, "127.0.0.1", dist_port)

        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            listener.bind(("127.0.0.1", 0))
            busy_dist_port = listener.getsockname()[1]
            listener.listen(1)

            free_listen_port = self.runtime.allocate_dist_port(exclude={busy_dist_port})
            busy_manifest = self.manifest(dist_port=busy_dist_port)
            with self.assertRaisesRegex(
                SnapshotUsageError, "distributed init port is already in use"
            ):
                self.runtime.verify_restorable(
                    busy_manifest, "127.0.0.1", free_listen_port
                )

        # Non-EADDRINUSE bind errors must not be mislabeled as port-in-use.
        with self.assertRaisesRegex(SnapshotUsageError, "cannot bind"):
            self.runtime.check_port_free("203.0.113.1", 30184)

        # An IPv6-only listener must also be caught by check_dist_port_free.
        try:
            v6 = socket.socket(socket.AF_INET6, socket.SOCK_STREAM)
        except OSError:
            return
        with v6:
            v6.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            v6.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
            try:
                v6.bind(("::1", 0))
            except OSError:
                return
            busy_v6_port = v6.getsockname()[1]
            v6.listen(1)
            with self.assertRaisesRegex(
                SnapshotUsageError, "distributed init port is already in use"
            ):
                self.runtime.check_dist_port_free(busy_v6_port)


if __name__ == "__main__":
    unittest.main()
