# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Low-level runtime for initialized engine snapshots.

Groups the process, CRIU (with its CUDA plugin), artifact-file and /dev/shm
operations the controller needs, so the controller stays a thin, transactional
orchestrator. Everything CRIU reopens is carried inside the artifact, and the
runtime only signals processes it owns: children it started, trees it pinned,
or processes carrying the artifact's marker.
"""

import contextlib
import ctypes
import errno
import math
import os
import random
import re
import select
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import msgspec
import psutil
import requests

from sglang.srt.engine_snapshot import control
from sglang.srt.engine_snapshot.errors import (
    SnapshotRuntimeFailure,
    SnapshotSecurityError,
    SnapshotUsageError,
    error_detail,
)
from sglang.srt.engine_snapshot.manifest import (
    SnapshotFile,
    build_identity,
    resolve_artifact_path,
    sha256_file,
    validate_artifact_path,
)
from sglang.srt.environ import envs

# Entry module of the captured engine; used to prove a pinned process tree is
# ours before any signal is sent to it.
_ENGINE_MODULE = "sglang.srt.engine_snapshot.startup"


def _cache_root_prefixes():
    """Default locations of the caches the controller redirects into the artifact.

    A cache file still referenced outside the artifact means a redirect was
    missed, and CRIU would reopen a path that can rotate between create and
    restore. Failing at create is the only cheap moment to notice.
    """
    home = os.path.expanduser("~").rstrip(os.sep)
    return (
        f"{home}/.cache/",
        f"{home}/.triton/",
        f"{home}/.humming/",
        f"{home}/.tilelang/",
        f"{home}/.nv/",
        f"{home}/.deep_gemm/",
        os.path.join(tempfile.gettempdir(), "torchinductor_"),
    )


_CACHE_ROOT_PREFIXES = _cache_root_prefixes()
_ALIVE_POLL_SECONDS = 0.05
_CLEANUP_GRACE_SECONDS = 0.5
_CLEANUP_TIMEOUT_SECONDS = 10.0
_MIN_CRIU_VERSION = (4, 3)
_MIN_DIRECT_DRIVER_MAJOR = 580
_CRIU_TIMEOUT_CUSHION_SECONDS = 5
_CUDA_PLUGIN_NAME = "cuda_plugin.so"
_LOOPBACK_IPS = frozenset({"127.0.0.1", "::1", "::ffff:127.0.0.1"})
_LOOPBACK_OR_WILDCARD_IPS = _LOOPBACK_IPS | frozenset({"0.0.0.0", "::"})
_SYS_PIDFD_GETFD = 438
_LIBC = None


def _get_libc():
    global _LIBC
    if _LIBC is None:
        _LIBC = ctypes.CDLL(None, use_errno=True)
    return _LIBC


_CRIU_VERSION_PATTERN = re.compile(r"\bVersion:\s*(\d+)\.(\d+)(?:\.(\d+))?")
_DRIVER_MAJOR_PATTERN = re.compile(r"^\s*(\d+)\b")


class EngineInventory(msgspec.Struct, forbid_unknown_fields=True, frozen=True):
    """What the host side knows about a captured engine."""

    root_pid: int
    pids: list[int]
    cuda_pids: list[int]
    gpu_uuid: str
    shared_paths: set[Path]
    files: list[SnapshotFile] = []
    dev_shm: list[SnapshotFile] = []


def _find_tool(name, configured, variable=None):
    path = shutil.which(configured)
    if path is None:
        hint = f" or set {variable} to its executable" if variable else ""
        raise SnapshotRuntimeFailure(f"Install {name}{hint}")
    return path


def _parse_criu_version(banner):
    match = _CRIU_VERSION_PATTERN.search(banner)
    if match is None:
        return None
    return tuple(int(part) for part in match.groups() if part is not None)


def _parse_driver_major(driver_version):
    match = _DRIVER_MAJOR_PATTERN.match(driver_version)
    return int(match.group(1)) if match is not None else None


def _is_under(path, prefix):
    normalized = os.path.abspath(path)
    root = os.path.abspath(prefix).rstrip(os.sep) + os.sep
    return normalized.startswith(root)


def _plugin_search_dirs(criu_path):
    raw = Path(os.path.abspath(criu_path))
    resolved = raw.resolve()
    candidates = [
        raw.parent.parent / "lib" / "criu",
        raw.parent.parent / "lib64" / "criu",
        raw.parent / "plugins",
        resolved.parent.parent / "lib" / "criu",
        resolved.parent.parent / "lib64" / "criu",
        resolved.parent / "plugins",
    ]
    # Only fall back to system plugin directories when CRIU itself lives under
    # the matching system prefix, so a custom CRIU 4.3 install never silently
    # loads an older system cuda_plugin.so.
    if _is_under(raw, "/usr/local") or _is_under(resolved, "/usr/local"):
        candidates.append(Path("/usr/local/lib/criu"))
    if any(
        _is_under(path, prefix)
        for path in (raw, resolved)
        for prefix in ("/usr", "/bin", "/sbin")
    ):
        candidates.extend((Path("/usr/lib/criu"), Path("/usr/lib64/criu")))
    seen = set()
    unique = []
    for candidate in candidates:
        key = os.path.abspath(candidate)
        if key not in seen:
            seen.add(key)
            unique.append(Path(key))
    return unique


def _check_plugin_file(directory, source=None):
    plugin = directory / _CUDA_PLUGIN_NAME
    if not plugin.is_file():
        if source is not None:
            raise SnapshotRuntimeFailure(
                f"CRIU CUDA plugin ({_CUDA_PLUGIN_NAME}) not found in "
                f"{source}={directory}"
            )
        return False
    if not os.access(plugin, os.R_OK):
        raise SnapshotRuntimeFailure(f"CRIU CUDA plugin is not readable: {plugin}")
    return True


def _criu_internal_timeout(timeout):
    # Leave a small cushion below `_run()`'s SIGKILL deadline so CRIU can
    # finish rollback, network unlock, and log flushing on timeout.
    if timeout > _CRIU_TIMEOUT_CUSHION_SECONDS * 2:
        return max(1, math.floor(timeout) - _CRIU_TIMEOUT_CUSHION_SECONDS)
    return max(1, math.floor(timeout))


def _inside(path, artifact_path):
    prefix = f"{os.path.abspath(artifact_path).rstrip(os.sep)}{os.sep}"
    return path.startswith(prefix)


def _stdio_resource(fd):
    """The ``--inherit-fd`` resource id CRIU gives the target of ``fd``.

    Terminals, pipes and sockets are identified by device or inode numbers;
    everything CRIU reopens by path must be a file the process can still name.
    """
    metadata = os.fstat(fd)
    target = os.readlink(f"/proc/self/fd/{fd}")
    if os.isatty(fd):
        return f"tty[{metadata.st_rdev:x}:{metadata.st_dev:x}]"
    if target.startswith("pipe:["):
        return f"pipe:[{metadata.st_ino}]"
    if target.startswith("socket:["):
        return f"socket:[{metadata.st_ino}]"
    if target.startswith("/"):
        return target.removeprefix("/").removesuffix(" (deleted)")
    raise SnapshotUsageError(
        f"snapshot create requires a terminal, pipe or file standard stream: {target}"
    )


class SnapshotRuntime:
    """CRIU (with cuda_plugin) / process / artifact-file / /dev/shm operations."""

    SHM_DIR = Path("/dev/shm")
    CRIU_ARGS = [
        "--shell-job",
        "--file-locks",
        "--link-remap",
        "--tcp-established",
        "--network-lock",
        "iptables",
    ]

    def __init__(self):
        # Resolve external tools lazily so the file, /dev/shm and process
        # helpers stay usable without criu on PATH (unit tests); preflight
        # resolves all of them before an operation starts.
        self._criu = None
        self._criu_plugin_dir = None
        self._nvidia_smi = None
        self._children = {}
        self._restored = {}

    @property
    def criu(self):
        if self._criu is None:
            self._criu = _find_tool("criu", envs.SGLANG_CRIU.get(), "SGLANG_CRIU")
        return self._criu

    @property
    def criu_plugin_dir(self):
        if self._criu_plugin_dir is None:
            for variable, configured in (
                ("SGLANG_CRIU_PLUGIN_DIR", envs.SGLANG_CRIU_PLUGIN_DIR.get()),
                ("CRIU_LIBS_DIR", os.environ.get("CRIU_LIBS_DIR", "")),
            ):
                if configured:
                    directory = Path(os.path.abspath(os.path.expanduser(configured)))
                    _check_plugin_file(directory, source=variable)
                    self._criu_plugin_dir = directory
                    return self._criu_plugin_dir
            for candidate in _plugin_search_dirs(self.criu):
                if _check_plugin_file(candidate):
                    self._criu_plugin_dir = candidate
                    return self._criu_plugin_dir
            raise SnapshotRuntimeFailure(
                f"Install CRIU 4.3+ with {_CUDA_PLUGIN_NAME} or set "
                "SGLANG_CRIU_PLUGIN_DIR to the directory containing it"
            )
        return self._criu_plugin_dir

    @property
    def cuda_plugin(self):
        return self.criu_plugin_dir / _CUDA_PLUGIN_NAME

    @property
    def nvidia_smi(self):
        if self._nvidia_smi is None:
            self._nvidia_smi = _find_tool("nvidia-smi", "nvidia-smi")
        return self._nvidia_smi

    # ------------------------------------------------------------------ #
    # subprocess helpers
    # ------------------------------------------------------------------ #
    def _run(self, command, log_path, timeout, pass_fds=(), env=None):
        with log_path.open("ab") as output:
            process = subprocess.Popen(
                command,
                stdout=output,
                stderr=output,
                pass_fds=pass_fds,
                start_new_session=True,
                env=env,
            )
            try:
                try:
                    code = process.wait(timeout=timeout)
                except subprocess.TimeoutExpired as error:
                    raise SnapshotRuntimeFailure(
                        f"{command[0]} timed out after {timeout:g}s; see {log_path}"
                    ) from error
                if code:
                    raise SnapshotRuntimeFailure(
                        f"{command[0]} exited with {code}; see {log_path}"
                    )
            except BaseException:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                process.wait()
                raise

    def _capture(self, command, timeout=30):
        """Run a query command, turning every failure mode into one error type."""
        try:
            result = subprocess.run(
                command,
                check=True,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except FileNotFoundError as error:
            raise SnapshotRuntimeFailure(f"{command[0]} is not installed") from error
        except subprocess.TimeoutExpired as error:
            raise SnapshotRuntimeFailure(
                f"{command[0]} did not answer within {timeout:g}s"
            ) from error
        except subprocess.CalledProcessError as error:
            detail = (error.stderr or error.stdout or "").strip().splitlines()
            suffix = f": {detail[-1]}" if detail else ""
            raise SnapshotRuntimeFailure(
                f"{command[0]} failed with {error.returncode}{suffix}"
            ) from error
        return result.stdout

    # ------------------------------------------------------------------ #
    # preflight and identity
    # ------------------------------------------------------------------ #
    def _criu_version(self):
        return self._tool_version([self.criu, "--version"])

    def _require_criu_version(self):
        banner = self._criu_version()
        parsed = _parse_criu_version(banner)
        if parsed is None or parsed < _MIN_CRIU_VERSION:
            min_text = ".".join(map(str, _MIN_CRIU_VERSION))
            raise SnapshotRuntimeFailure(
                f"CRIU {min_text} or newer is required (found: {banner})"
            )
        return banner

    def _host_driver_version(self):
        output = self._capture(
            [
                self.nvidia_smi,
                "--query-gpu=driver_version",
                "--format=csv,noheader",
            ]
        ).strip()
        lines = [line.strip() for line in output.splitlines() if line.strip()]
        if not lines:
            raise SnapshotRuntimeFailure("nvidia-smi reported no driver version")
        return lines[0]

    def _require_cuda_backend(self):
        if shutil.which("cuda-checkpoint") is not None:
            return
        driver_version = self._host_driver_version()
        major = _parse_driver_major(driver_version)
        if major is None or major < _MIN_DIRECT_DRIVER_MAJOR:
            raise SnapshotRuntimeFailure(
                f"NVIDIA driver {driver_version} requires cuda-checkpoint "
                "(with --action support) on PATH for CRIU cuda_plugin; "
                f"r{_MIN_DIRECT_DRIVER_MAJOR}+ drivers use the CUDA Driver API directly"
            )

    def preflight(self, action, artifact_path):
        """Refuse to start when this host cannot finish the operation."""
        unavailable = []
        criu_available = False
        try:
            self.criu
            criu_available = True
        except SnapshotRuntimeFailure as error:
            unavailable.append(f"criu: {error}")
        if criu_available:
            for name, check in (
                ("criu", self._require_criu_version),
                ("cuda_plugin", lambda: self.criu_plugin_dir),
            ):
                try:
                    check()
                except SnapshotRuntimeFailure as error:
                    unavailable.append(f"{name}: {error}")
        nvidia_available = False
        try:
            self.nvidia_smi
            nvidia_available = True
        except SnapshotRuntimeFailure as error:
            unavailable.append(f"nvidia-smi: {error}")
        if nvidia_available:
            try:
                self._require_cuda_backend()
            except SnapshotRuntimeFailure as error:
                unavailable.append(f"cuda_plugin: {error}")
        if unavailable:
            raise SnapshotRuntimeFailure(
                "snapshot dependencies are unavailable: " + "; ".join(unavailable)
            )
        if action == "restore" and not (
            callable(getattr(os, "pidfd_open", None))
            and callable(getattr(signal, "pidfd_send_signal", None))
        ):
            raise SnapshotRuntimeFailure(
                "snapshot restore requires Linux pidfd support"
            )
        validate_artifact_path(artifact_path)

    def current_identity(self, model_path, gpu_uuid, environment=None):
        gpu_name, driver_version = self._gpu_details(gpu_uuid)
        criu_version = self._require_criu_version()
        plugin_path = self.cuda_plugin
        try:
            plugin_sha256 = sha256_file(plugin_path)
        except OSError as error:
            raise SnapshotRuntimeFailure(
                f"cannot read CRIU CUDA plugin {plugin_path}: {error}"
            ) from error
        return build_identity(
            model_path=model_path,
            gpu_uuid=gpu_uuid,
            gpu_name=gpu_name,
            driver_version=driver_version,
            criu_version=criu_version,
            cuda_plugin_sha256=plugin_sha256,
            environment=environment,
        )

    def _gpu_details(self, gpu_uuid):
        output = self._capture(
            [
                self.nvidia_smi,
                "--query-gpu=name,uuid,driver_version",
                "--format=csv,noheader,nounits",
                f"--id={gpu_uuid}",
            ]
        ).strip()
        try:
            name, uuid, driver = (item.strip() for item in output.split(",", 2))
        except ValueError as error:
            raise SnapshotRuntimeFailure(
                f"nvidia-smi did not describe GPU {gpu_uuid}"
            ) from error
        if uuid != gpu_uuid:
            raise SnapshotRuntimeFailure(
                f"nvidia-smi reported GPU {uuid} for {gpu_uuid}"
            )
        return name, driver

    def _tool_version(self, command):
        """Version banner of an external tool, recorded in the identity."""
        try:
            result = subprocess.run(command, capture_output=True, text=True, timeout=15)
        except (OSError, subprocess.SubprocessError) as error:
            raise SnapshotRuntimeFailure(f"cannot run {command[0]}: {error}") from error
        if result.returncode:
            detail = (result.stderr or result.stdout or "").strip().splitlines()
            suffix = f": {detail[-1]}" if detail else ""
            raise SnapshotRuntimeFailure(
                f"{command[0]} failed with {result.returncode}{suffix}"
            )
        output = (result.stdout or result.stderr).strip().splitlines()
        if not output:
            raise SnapshotRuntimeFailure(f"{command[0]} reported no version")
        return output[0]

    # ------------------------------------------------------------------ #
    # process tree
    # ------------------------------------------------------------------ #
    def tree_pids(self, pid):
        try:
            children = psutil.Process(pid).children(recursive=True)
        except psutil.Error as error:
            raise SnapshotRuntimeFailure(
                f"cannot read the process tree of {pid}"
            ) from error
        return [pid] + [child.pid for child in children]

    def cuda_holders(self, pids):
        """Return the captured pids that hold GPU state, and that GPU's UUID.

        ``nvidia-smi`` reports the processes with a compute context, while
        processes that also opened a device node map ``/dev/nvidia*``; both
        views are unioned for the recorded CUDA holder list.
        """
        rows = self._capture(
            [
                self.nvidia_smi,
                "--query-compute-apps=pid,gpu_uuid",
                "--format=csv,noheader,nounits",
            ]
        ).splitlines()
        wanted = set(pids)
        holders = set()
        uuids = set()
        for row in rows:
            pid_text, _, uuid = row.partition(",")
            try:
                pid = int(pid_text.strip())
            except ValueError as error:
                raise SnapshotRuntimeFailure(
                    f"unreadable nvidia-smi row: {row!r}"
                ) from error
            if pid in wanted:
                holders.add(pid)
                uuids.add(uuid.strip())
        if not holders:
            raise SnapshotRuntimeFailure(
                "no process in the engine tree holds GPU memory"
            )
        if len(uuids) != 1:
            raise SnapshotRuntimeFailure(
                f"engine tree uses {len(uuids)} GPUs; exactly one is supported"
            )
        holders.update(
            pid
            for pid in pids
            if any(path.startswith("/dev/nvidia") for path in self._mapped_paths(pid))
        )
        return sorted(holders), uuids.pop()

    def alive(self, pid):
        """Whether ``pid`` is a live, non-zombie process.

        Callers use this to conclude that a process tree is gone, so only a
        missing process counts as dead: a status that cannot be read is an
        error, not evidence of death.
        """
        try:
            return psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            return False
        except psutil.Error as error:
            raise SnapshotRuntimeFailure(f"cannot read the status of {pid}") from error

    def descriptor_targets(self, pid):
        """Every target the process has open as a descriptor."""
        try:
            descriptors = tuple(Path(f"/proc/{pid}/fd").iterdir())
        except FileNotFoundError as error:
            raise SnapshotRuntimeFailure(
                f"engine process {pid} exited during inventory"
            ) from error
        targets = []
        for descriptor in descriptors:
            try:
                targets.append(os.readlink(descriptor))
            except FileNotFoundError:
                # Closed while it was being read; it is gone either way.
                continue
            except PermissionError as error:
                raise SnapshotRuntimeFailure(
                    f"cannot read descriptor {descriptor} of {pid}"
                ) from error
        return targets

    def _mapped_paths(self, pid):
        try:
            lines = Path(f"/proc/{pid}/maps").read_text().splitlines()
        except FileNotFoundError as error:
            raise SnapshotRuntimeFailure(
                f"engine process {pid} exited during inventory"
            ) from error
        except PermissionError as error:
            raise SnapshotRuntimeFailure(
                f"cannot read the mappings of {pid}"
            ) from error
        paths = []
        for line in lines:
            fields = line.split(None, 5)
            if len(fields) == 6:
                paths.append(fields[5].removesuffix(" (deleted)"))
        return paths

    def referenced_paths(self, pids):
        """Union of the descriptor targets and mappings the tree holds open."""
        paths = set()
        for pid in pids:
            paths.update(self.descriptor_targets(pid))
            paths.update(self._mapped_paths(pid))
        return paths

    def io_uring_pids(self, pids):
        """Pids holding io_uring state, which CRIU cannot dump."""
        return [
            pid
            for pid in pids
            if "anon_inode:[io_uring]" in self.descriptor_targets(pid)
        ]

    def _pidfd_tcp_sockets(self, pid):
        """Inspect TCP socket descriptors directly via ``pidfd_getfd``.

        Linux omits ``bind()``-without-``listen()`` TCP sockets (such as
        pre-reserved HTTP/metrics sockets) from ``/proc/net/tcp`` and
        ``NETLINK_SOCK_DIAG`` because they stay in ``TCP_CLOSE``. Duplicating
        each ``socket:[...]`` descriptor via ``pidfd_getfd`` lets us read its
        bound local address via ``getsockname()``.
        """
        if not callable(getattr(os, "pidfd_open", None)):
            return []
        try:
            fd_entries = list(Path(f"/proc/{pid}/fd").iterdir())
        except OSError:
            return []
        socket_fds = []
        for entry in fd_entries:
            try:
                if os.readlink(entry).startswith("socket:["):
                    socket_fds.append(int(entry.name))
            except (OSError, ValueError):
                continue
        if not socket_fds:
            return []
        try:
            pidfd = os.pidfd_open(pid)
        except OSError:
            return []
        libc = _get_libc()
        results = []
        try:
            for target_fd in socket_fds:
                dup = libc.syscall(_SYS_PIDFD_GETFD, pidfd, target_fd, 0)
                if dup < 0:
                    if ctypes.get_errno() == errno.ENOSYS:
                        break
                    continue
                sock = None
                try:
                    sock = socket.socket(fileno=dup)
                    if (
                        sock.family not in (socket.AF_INET, socket.AF_INET6)
                        or sock.type != socket.SOCK_STREAM
                    ):
                        continue
                    sockname = sock.getsockname()
                    lip, lport = sockname[0], sockname[1]
                    if lport == 0:
                        continue
                    try:
                        peername = sock.getpeername()
                        rip, rport = peername[0], peername[1]
                    except OSError:
                        rip, rport = None, None
                    if rip is not None:
                        status = psutil.CONN_ESTABLISHED
                    elif sock.getsockopt(socket.SOL_SOCKET, socket.SO_ACCEPTCONN):
                        status = psutil.CONN_LISTEN
                    else:
                        status = "BOUND"
                    results.append((lip, lport, rip, rport, status))
                except OSError:
                    continue
                finally:
                    if sock is not None:
                        sock.close()
                    else:
                        os.close(dup)
        finally:
            os.close(pidfd)
        return results

    def _process_tcp_sockets(self, pid):
        try:
            proc = psutil.Process(pid)
            getter = getattr(proc, "net_connections", None) or proc.connections
            connections = getter(kind="tcp")
        except psutil.Error as error:
            raise SnapshotRuntimeFailure(
                f"cannot inspect TCP sockets of PID {pid}"
            ) from error
        sockets = []
        seen = set()
        for conn in connections:
            if not conn.laddr or conn.laddr.port == 0:
                continue
            lip, lport = conn.laddr.ip, conn.laddr.port
            if conn.raddr:
                rip, rport = conn.raddr.ip, conn.raddr.port
            else:
                rip, rport = None, None
            key = (lip, lport, rip, rport)
            seen.add(key)
            sockets.append((lip, lport, rip, rport, conn.status))
        for lip, lport, rip, rport, status in self._pidfd_tcp_sockets(pid):
            key = (lip, lport, rip, rport)
            if key not in seen:
                seen.add(key)
                sockets.append((lip, lport, rip, rport, status))
        return sockets

    def unexpected_tcp_sockets(self, root_pid, pids, cuda_pids, dist_port):
        """Bound TCP sockets the snapshot boundary does not account for.

        At the capture barrier the root launcher must not hold any bound TCP
        socket (HTTP, metrics, etc. bind after release). Inside the GPU worker,
        PyTorch holds ``dist_port`` (loopback or wildcard listener plus its
        loopback peer connection) and ``ProcessGroupGloo`` holds loopback-only
        listeners bound via ``GLOO_SOCKET_IFNAME=lo``. Any other bound TCP
        socket — including a pre-bound non-listening socket or a non-loopback
        listener — would leak into the CRIU image unchecked.
        """
        cuda_set = set(cuda_pids)
        unexpected = []
        for pid in pids:
            for lip, lport, rip, rport, status in self._process_tcp_sockets(pid):
                if rip is not None:
                    if (
                        pid in cuda_set
                        and pid != root_pid
                        and lip in _LOOPBACK_IPS
                        and rip in _LOOPBACK_IPS
                        and (lport == dist_port or rport == dist_port)
                    ):
                        continue
                    unexpected.append(
                        f"pid={pid} {lip}:{lport}->{rip}:{rport} ({status})"
                    )
                    continue
                if pid in cuda_set and pid != root_pid and status == psutil.CONN_LISTEN:
                    if lport == dist_port and lip in _LOOPBACK_OR_WILDCARD_IPS:
                        continue
                    if lip in _LOOPBACK_IPS:
                        continue
                unexpected.append(f"pid={pid} {lip}:{lport} ({status})")
        return unexpected

    def cache_escapes(self, targets, artifact_path, model_path):
        """Cache files still referenced outside the artifact."""
        escapes = set()
        for target in targets:
            if target.endswith(" (deleted)") or _inside(target, artifact_path):
                continue
            if _inside(target, model_path):
                continue
            if target.startswith(_CACHE_ROOT_PREFIXES):
                escapes.add(target)
        return sorted(escapes)

    def occupied_pids(self, pids):
        """Captured PIDs that a restore would have to reuse."""
        return [pid for pid in pids if Path(f"/proc/{pid}").exists()]

    # ------------------------------------------------------------------ #
    # cleanup
    # ------------------------------------------------------------------ #
    def _attempt(self, failures, label, action, *arguments):
        """Run one cleanup step without hiding an earlier failure."""
        try:
            action(*arguments)
        except BaseException as error:
            failures.append(f"{label}: {error_detail(error)}")

    def _owns(self, pid, artifact_path, snapshot_id):
        """Whether ``pid`` carries this artifact's path and unique snapshot id.

        Both markers are inherited only by the captured engine tree and the
        helpers started for it, so an engine from another artifact mounted at
        the same path cannot match.
        """
        dir_marker = f"SGLANG_SNAPSHOT_DIR={artifact_path}".encode()
        id_marker = f"SGLANG_SNAPSHOT_ID={snapshot_id}".encode()
        try:
            environment = Path(f"/proc/{pid}/environ").read_bytes().split(b"\0")
        except OSError:
            return False
        return dir_marker in environment and id_marker in environment

    def _pid_in_cleanup_scope(self, pid, session, allowed):
        if pid in allowed:
            return True
        if session is None:
            return False
        try:
            return self._process_state(pid)[2] == session
        except SnapshotRuntimeFailure:
            return False

    def cleanup_tagged(
        self, artifact_path, snapshot_id, *, session=None, allowed_pids=None
    ):
        """Kill processes belonging to this snapshot's session or captured PIDs.

        Retained as the fallback owner check when a tree could not be pinned;
        requiring both the per-artifact snapshot id and membership in the
        captured session or PID set prevents a failed attempt from touching
        healthy engines restored from other artifacts in a shared PID namespace.
        """
        allowed = set(allowed_pids or ())
        if session is None and not allowed:
            return
        killed = []
        candidates = {
            int(path.name) for path in Path("/proc").iterdir() if path.name.isdecimal()
        }
        for pid in sorted(candidates, reverse=True):
            if pid <= 1 or pid == os.getpid():
                continue
            if not self._pid_in_cleanup_scope(pid, session, allowed):
                continue
            if not self._owns(pid, artifact_path, snapshot_id):
                continue
            try:
                pidfd = os.pidfd_open(pid)
                try:
                    # Re-check through the pinned handle: the PID may have been
                    # recycled between the scan and pidfd_open.
                    if not self._pid_in_cleanup_scope(
                        pid, session, allowed
                    ) or not self._owns(pid, artifact_path, snapshot_id):
                        continue
                    signal.pidfd_send_signal(pidfd, signal.SIGKILL)
                    killed.append(pid)
                finally:
                    os.close(pidfd)
            except OSError:
                continue
        deadline = time.monotonic() + _CLEANUP_TIMEOUT_SECONDS
        while any(self.alive(pid) for pid in killed):
            if time.monotonic() >= deadline:
                raise SnapshotRuntimeFailure(
                    f"Snapshot process cleanup timed out: {killed}"
                )
            time.sleep(_ALIVE_POLL_SECONDS)

    def _pidfd_exited(self, pidfd):
        poller = select.poll()
        poller.register(pidfd, select.POLLIN | select.POLLHUP | select.POLLERR)
        return bool(poller.poll(0))

    def _process_state(self, pid):
        """Return (ppid, process group, session, start time) for a PID."""
        try:
            stat_fields = Path(f"/proc/{pid}/stat").read_text()
        except OSError as error:
            raise SnapshotRuntimeFailure(
                f"cannot read process state of {pid}"
            ) from error
        end = stat_fields.rfind(")")
        fields = stat_fields[end + 2 :].split()
        if end < 0 or len(fields) < 20:
            raise SnapshotRuntimeFailure(f"invalid process state for PID {pid}")
        return tuple(int(fields[index]) for index in (1, 2, 3, 19))

    def _session_pids(self, session):
        """Every PID in ``session``.

        The result is compared against the captured process tree, so a PID that
        is present in /proc but cannot be read is an error, not a member to
        skip.
        """
        pids = []
        for entry in Path("/proc").iterdir():
            if not entry.name.isdecimal():
                continue
            pid = int(entry.name)
            if not Path(f"/proc/{pid}").exists():
                continue
            if self._process_state(pid)[2] == session:
                pids.append(pid)
        return pids

    def _process_command(self, pid):
        try:
            payload = Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError as error:
            raise SnapshotRuntimeFailure(
                f"cannot read the command line of {pid}"
            ) from error
        return tuple(
            os.fsdecode(argument) for argument in payload.split(b"\0") if argument
        )

    def pin_restored_tree(self, artifact_path, snapshot_id, root_pid, pids):
        """Take ownership of a restored tree, or refuse to signal it later.

        The tree is only ours if it carries this artifact's marker, every
        captured PID is alive, the root process is the session and process-group leader,
        its command line is this snapshot's entry module, and no process joined
        or left the session meanwhile.
        """
        if root_pid in self._restored:
            raise SnapshotRuntimeFailure(f"restored tree {root_pid} is already pinned")
        handles = []
        try:
            for pid in pids:
                try:
                    handles.append((pid, os.pidfd_open(pid)))
                except OSError as error:
                    raise SnapshotRuntimeFailure(
                        f"restored process {pid} is not available"
                    ) from error
            if any(self._pidfd_exited(pidfd) for _pid, pidfd in handles):
                raise SnapshotRuntimeFailure("a restored process exited during pinning")
            state = self._process_state(root_pid)
            if state[1] != root_pid or state[2] != root_pid:
                raise SnapshotRuntimeFailure(
                    "restored root process is not the session and process-group leader"
                )
            command = self._process_command(root_pid)
            if not any(
                command[index : index + 2] == ("-m", _ENGINE_MODULE)
                for index in range(len(command) - 1)
            ):
                raise SnapshotRuntimeFailure(
                    "restored root process command does not match the snapshot barrier"
                )
            if not self._owns(root_pid, artifact_path, snapshot_id):
                raise SnapshotRuntimeFailure(
                    "restored tree does not belong to this snapshot artifact"
                )
            session = self._session_pids(root_pid)
            if sorted(session) != sorted(pids):
                raise SnapshotRuntimeFailure(
                    "restored session does not match the captured process tree"
                )
            if any(self._pidfd_exited(pidfd) for _pid, pidfd in handles):
                raise SnapshotRuntimeFailure("a restored process exited during pinning")
        except BaseException:
            for _pid, pidfd in handles:
                os.close(pidfd)
            raise
        self._restored[root_pid] = tuple(handles)

    def cleanup_restored(self, root_pid):
        """Stop a pinned restored tree and release its process handles."""
        handles = self._restored.pop(root_pid, None)
        if handles is not None:
            signal_pid = signal.pidfd_send_signal
            for _pid, pidfd in handles:
                try:
                    signal_pid(pidfd, signal.SIGTERM)
                except ProcessLookupError:
                    pass
            time.sleep(min(_CLEANUP_GRACE_SECONDS, _CLEANUP_TIMEOUT_SECONDS))
            for _pid, pidfd in handles:
                try:
                    signal_pid(pidfd, signal.SIGKILL)
                except ProcessLookupError:
                    pass
            deadline = time.monotonic() + _CLEANUP_TIMEOUT_SECONDS
            pending = [pidfd for _pid, pidfd in handles]
            while pending:
                pending = [pidfd for pidfd in pending if not self._pidfd_exited(pidfd)]
                if not pending:
                    break
                if time.monotonic() >= deadline:
                    raise SnapshotRuntimeFailure(
                        f"restored process cleanup is incomplete: {root_pid}"
                    )
                time.sleep(_ALIVE_POLL_SECONDS)
            for _pid, pidfd in handles:
                os.close(pidfd)

    def complete_restore(self, root_pid):
        """Commit the restore transaction and release its process handles."""
        handles = self._restored.pop(root_pid, None)
        if handles is None:
            raise SnapshotRuntimeFailure("no pinned restore transaction to complete")
        for _pid, pidfd in handles:
            os.close(pidfd)

    # ------------------------------------------------------------------ #
    # criu
    # ------------------------------------------------------------------ #
    @contextlib.contextmanager
    def _isolated_plugin_dir(self, work):
        """Stage a private --libdir containing only the verified cuda_plugin.so.

        CRIU dlopens every ``*.so`` in ``--libdir`` and aborts if any sibling
        plugin (such as ``amdgpu_plugin.so`` installed alongside ``cuda_plugin.so``)
        fails to load or initialize on an NVIDIA host.
        """
        plugin_target = self.cuda_plugin.resolve()
        with tempfile.TemporaryDirectory(prefix="criu-plugin-", dir=work) as libdir:
            (Path(libdir) / _CUDA_PLUGIN_NAME).symlink_to(plugin_target)
            yield libdir

    def _criu_plugin_args(self, libdir, timeout):
        seconds = _criu_internal_timeout(timeout)
        args = [
            "--libdir",
            str(libdir),
            f"--plugin-option=cuda_plugin.timeout={seconds}",
        ]
        if shutil.which("cuda-checkpoint") is None:
            # Force Driver API when cuda-checkpoint is absent so CRIU fails
            # loudly if libcuda.so.1 cannot be loaded instead of silently
            # disabling cuda_plugin under auto selection.
            args.append("--plugin-option=cuda_plugin.backend=driver-api")
        return args

    def dump_process_tree(self, root_pid, artifact_path, snapshot_id, timeout):
        work = artifact_path / "work"
        seconds = _criu_internal_timeout(timeout)
        with self._isolated_plugin_dir(work) as libdir:
            self._run(
                [
                    self.criu,
                    "dump",
                    "--tree",
                    str(root_pid),
                    "--images-dir",
                    str(artifact_path / "images"),
                    "--work-dir",
                    str(work),
                    "--timeout",
                    str(seconds),
                    *self._criu_plugin_args(libdir, timeout),
                    *self.CRIU_ARGS,
                    "-o",
                    "dump.log",
                    "-v4",
                ],
                work / "dump-command.log",
                timeout,
                env=dict(
                    os.environ,
                    SGLANG_SNAPSHOT_DIR=str(artifact_path),
                    SGLANG_SNAPSHOT_ID=snapshot_id,
                ),
            )

    def restore_process_tree(
        self, artifact_path, snapshot_id, work, pidfile, streams, timeout
    ):
        # The captured streams are remapped onto the caller's descriptors, so
        # the restored engine logs where this command logs.
        inherit = [
            argument
            for resource, fd in streams
            for argument in ("--inherit-fd", f"fd[{fd}]:{resource}")
        ]
        with self._isolated_plugin_dir(work) as libdir:
            self._run(
                [
                    self.criu,
                    "restore",
                    "--images-dir",
                    str(artifact_path / "images"),
                    "--work-dir",
                    str(work),
                    *self._criu_plugin_args(libdir, timeout),
                    *self.CRIU_ARGS,
                    "--restore-detached",
                    "--pidfile",
                    str(pidfile),
                    *inherit,
                    "-o",
                    "restore.log",
                    "-v4",
                ],
                work / "command.log",
                timeout,
                pass_fds=tuple(fd for _resource, fd in streams),
                env=dict(
                    os.environ,
                    SGLANG_SNAPSHOT_DIR=str(artifact_path),
                    SGLANG_SNAPSHOT_ID=snapshot_id,
                ),
            )

    def _read_restored_pid(self, pidfile):
        try:
            payload = pidfile.read_text()
        except OSError as error:
            raise SnapshotRuntimeFailure("restored PID file is missing") from error
        match = re.fullmatch(r"([1-9][0-9]{0,9})\n?", payload)
        if match is None or int(match.group(1)) > 2**31 - 1:
            raise SnapshotRuntimeFailure("restored PID file is invalid")
        return int(match.group(1))

    # ------------------------------------------------------------------ #
    # artifact runtime files
    # ------------------------------------------------------------------ #
    def save_files(self, artifact_path):
        records = []
        for path in sorted((artifact_path / "runtime").rglob("*")):
            if path.is_symlink():
                raise SnapshotSecurityError(
                    f"Symlinks are not supported in snapshot runtime files: {path}"
                )
            relative = str(path.relative_to(artifact_path / "runtime"))
            copy = resolve_artifact_path(artifact_path / "files", relative)
            if path.is_dir():
                copy.mkdir(parents=True, exist_ok=True)
                continue
            if not path.is_file():
                # Sockets, FIFOs and device nodes are not carried as bytes:
                # CRIU restores those descriptors itself. A path that vanished
                # between the walk and the check lands here too.
                continue
            copy.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, copy)
            records.append(SnapshotFile(relative, sha256_file(copy)))
        return records

    def restore_files(self, artifact_path, records):
        for source in (artifact_path / "files").rglob("*"):
            if source.is_dir():
                resolve_artifact_path(
                    artifact_path / "runtime",
                    str(source.relative_to(artifact_path / "files")),
                ).mkdir(parents=True, exist_ok=True)
        for record in records:
            source = resolve_artifact_path(artifact_path / "files", record.path)
            try:
                digest = sha256_file(source)
            except FileNotFoundError as error:
                raise SnapshotRuntimeFailure(
                    f"Snapshot file is missing: {record.path}"
                ) from error
            if digest != record.sha256:
                raise SnapshotRuntimeFailure(f"Corrupt snapshot file: {record.path}")
            target = resolve_artifact_path(artifact_path / "runtime", record.path)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

    # ------------------------------------------------------------------ #
    # /dev/shm references
    # ------------------------------------------------------------------ #
    def save_dev_shm(self, artifact_path, paths):
        records = []
        for path in sorted(paths):
            if path.is_symlink() or not path.is_file():
                raise SnapshotSecurityError(f"Invalid /dev/shm file: {path}")
            target = artifact_path / "dev_shm" / path.name
            shutil.copy2(path, target)
            records.append(SnapshotFile(path.name, sha256_file(target)))
        return records

    def rollback_dev_shm(self, created):
        for path, identity in created.items():
            try:
                metadata = path.lstat()
            except FileNotFoundError:
                continue
            if (metadata.st_dev, metadata.st_ino) == identity:
                path.unlink()

    def restore_dev_shm(self, artifact_path, records):
        """Recreate /dev/shm files, replacing unreferenced owner-only leftovers.

        A restored engine updates files such as ``sglang_loads_*.shm`` while
        serving and does not unlink them on exit. Identical leftovers are
        reused; owner-only leftovers that no live process holds open or mapped
        are atomically replaced with the captured bytes; anything held by a
        live process, owned by another user, group/world-accessible, or a
        symlink is refused.
        """
        created = {}
        try:
            for record in records:
                if len(Path(record.path).parts) != 1:
                    raise SnapshotSecurityError(
                        f"Invalid /dev/shm file name: {record.path}"
                    )
                source = resolve_artifact_path(artifact_path / "dev_shm", record.path)
                if sha256_file(source) != record.sha256:
                    raise SnapshotRuntimeFailure(
                        f"Corrupt /dev/shm file: {record.path}"
                    )
                target = self.SHM_DIR / record.path
                if target.exists() or target.is_symlink():
                    if self._same_dev_shm(target, source):
                        continue
                    if not self._replaceable_dev_shm(target):
                        raise SnapshotSecurityError(
                            f"/dev/shm file already exists: {target}"
                        )
                    self._replace_dev_shm(target, source, created)
                    continue
                fd = os.open(
                    target, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600
                )
                with os.fdopen(fd, "wb") as output:
                    metadata = os.fstat(output.fileno())
                    created[target] = (metadata.st_dev, metadata.st_ino)
                    with source.open("rb") as data:
                        shutil.copyfileobj(data, output)
        except BaseException:
            self.rollback_dev_shm(created)
            raise
        return created

    def _same_dev_shm(self, target, source):
        try:
            metadata = target.lstat()
            if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
                return False
            if metadata.st_uid != os.geteuid():
                return False
            return sha256_file(target) == sha256_file(source)
        except OSError:
            return False

    def _replaceable_dev_shm(self, target):
        try:
            metadata = target.lstat()
        except OSError:
            return False
        if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISREG(metadata.st_mode):
            return False
        if metadata.st_uid != os.geteuid() or metadata.st_mode & 0o077:
            return False
        return not self._path_in_use(target, metadata)

    def _path_in_use(self, target, metadata):
        """Whether any live process has ``target`` open or memory-mapped."""
        target_str = str(target)
        target_deleted = f"{target_str} (deleted)"
        target_id = (metadata.st_dev, metadata.st_ino)
        target_dev = f"{os.major(metadata.st_dev):02x}:{os.minor(metadata.st_dev):02x}"
        target_ino = str(metadata.st_ino)
        shm_prefix = str(self.SHM_DIR) + os.sep
        euid = os.geteuid()
        for entry in Path("/proc").iterdir():
            if not entry.name.isdecimal():
                continue
            try:
                fd_entries = list((entry / "fd").iterdir())
            except FileNotFoundError:
                continue
            except PermissionError:
                try:
                    if entry.stat().st_uid == euid:
                        return True
                except OSError:
                    pass
                continue
            except OSError:
                continue
            for fd_entry in fd_entries:
                try:
                    link = os.readlink(fd_entry)
                except OSError:
                    continue
                if link == target_str or link == target_deleted:
                    return True
                if link.startswith(shm_prefix):
                    try:
                        fd_stat = os.stat(fd_entry)
                    except OSError:
                        continue
                    if (fd_stat.st_dev, fd_stat.st_ino) == target_id:
                        return True
            try:
                maps_text = (entry / "maps").read_text()
            except FileNotFoundError:
                continue
            except PermissionError:
                try:
                    if entry.stat().st_uid == euid:
                        return True
                except OSError:
                    pass
                continue
            except OSError:
                continue
            for line in maps_text.splitlines():
                fields = line.split(None, 5)
                if (
                    len(fields) >= 5
                    and fields[3] == target_dev
                    and fields[4] == target_ino
                ):
                    return True
                if len(fields) == 6 and fields[5] in (target_str, target_deleted):
                    return True
        return False

    def _replace_dev_shm(self, target, source, created):
        fd, name = tempfile.mkstemp(prefix=f".{target.name}.", dir=self.SHM_DIR)
        temporary = Path(name)
        try:
            with os.fdopen(fd, "wb") as output:
                metadata = os.fstat(output.fileno())
                with source.open("rb") as data:
                    shutil.copyfileobj(data, output)
            os.replace(temporary, target)
            created[target] = (metadata.st_dev, metadata.st_ino)
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise

    # ------------------------------------------------------------------ #
    # readiness
    # ------------------------------------------------------------------ #
    def wait_until(self, artifact_path, predicate, pid, timeout, description):
        deadline = time.monotonic() + timeout
        while True:
            if message := control.read_error(artifact_path / control.CONTROL_DIRNAME):
                raise SnapshotRuntimeFailure(message)
            if not self.alive(pid):
                raise SnapshotRuntimeFailure(
                    f"{description}: engine process {pid} exited"
                )
            if predicate():
                return
            if time.monotonic() >= deadline:
                raise SnapshotRuntimeFailure(
                    f"{description}: timed out after {timeout:g}s"
                )
            time.sleep(_ALIVE_POLL_SECONDS)

    def health_ok(self, host, port):
        if host in ("0.0.0.0", "::"):
            host = "127.0.0.1" if host == "0.0.0.0" else "[::1]"
        try:
            return (
                requests.get(f"http://{host}:{port}/health", timeout=2).status_code
                == 200
            )
        except requests.RequestException:
            return False

    def check_port_free(self, host, port):
        family = socket.AF_INET6 if ":" in host else socket.AF_INET
        try:
            with socket.socket(family) as probe:
                # Match the engine listener (uvicorn / _reserve_http_socket) so
                # TIME_WAIT sockets left by a stopped server do not block an
                # immediate restore, while active listeners still fail.
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                probe.bind((host, port))
        except OSError as error:
            if error.errno == errno.EADDRINUSE:
                raise SnapshotUsageError(
                    f"snapshot restore address is already in use: {host}:{port}"
                ) from error
            raise SnapshotUsageError(
                f"cannot bind snapshot restore address {host}:{port}: {error}"
            ) from error

    def _probe_wildcard_port(self, port, *, reuseaddr):
        """Probe wildcard IPv4 and IPv6 availability for PyTorch TCPStore.

        PyTorch c10d listens on wildcard [::]:port (or 0.0.0.0:port) even when
        the rendezvous URL pins the client side to 127.0.0.1, so both families
        must be free before create or CRIU restore.
        """
        for family, host in ((socket.AF_INET, "0.0.0.0"), (socket.AF_INET6, "::")):
            try:
                probe = socket.socket(family, socket.SOCK_STREAM)
            except OSError as error:
                if error.errno == errno.EAFNOSUPPORT:
                    continue
                raise
            with probe:
                if reuseaddr:
                    probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                if family == socket.AF_INET6:
                    probe.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 1)
                probe.bind((host, port))

    def check_dist_port_free(self, port):
        try:
            self._probe_wildcard_port(port, reuseaddr=True)
        except OSError as error:
            if error.errno == errno.EADDRINUSE:
                raise SnapshotUsageError(
                    f"snapshot distributed init port is already in use: {port}"
                ) from error
            raise SnapshotUsageError(
                f"cannot bind snapshot distributed init port {port}: {error}"
            ) from error

    def allocate_dist_port(self, exclude=()):
        """Pick a free TCPStore port below the kernel ephemeral range."""
        excluded = set(exclude)
        try:
            ephemeral_low = int(
                Path("/proc/sys/net/ipv4/ip_local_port_range").read_text().split()[0]
            )
        except (OSError, ValueError, IndexError):
            ephemeral_low = 32768
        low, high = 22000, min(29999, ephemeral_low - 1)
        if high >= low:
            candidates = [port for port in range(low, high + 1) if port not in excluded]
            for port in random.sample(candidates, min(64, len(candidates))):
                try:
                    self._probe_wildcard_port(port, reuseaddr=False)
                except OSError:
                    continue
                return port
        for _ in range(32):
            with socket.socket(socket.AF_INET) as probe:
                probe.bind(("0.0.0.0", 0))
                port = probe.getsockname()[1]
            if port in excluded:
                continue
            try:
                self._probe_wildcard_port(port, reuseaddr=False)
            except OSError:
                continue
            return port
        raise SnapshotRuntimeFailure(
            "could not allocate a free port for distributed init"
        )

    # ------------------------------------------------------------------ #
    # create steps
    # ------------------------------------------------------------------ #
    def stdio_resources(self):
        """The CRIU resource ids of this process's standard output and error.

        The engine child inherits these descriptors, so restore can map the
        captured streams back onto the restoring caller's streams.
        """
        return [_stdio_resource(1), _stdio_resource(2)]

    def launch_child(self, server_argv, environment):
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                _ENGINE_MODULE,
                *server_argv,
            ],
            env=environment,
            stdin=subprocess.DEVNULL,
            start_new_session=True,
        )
        self._children[process.pid] = process
        return process.pid

    def wait_ready(self, artifact_path, root_pid, timeout):
        control_dir = artifact_path / control.CONTROL_DIRNAME
        self.wait_until(
            artifact_path,
            lambda: (control_dir / control.READY).is_file(),
            root_pid,
            timeout,
            "engine did not finish initializing",
        )
        return control.read_json(control_dir, control.READY, control.EngineInfo)

    def inventory(
        self, artifact_path, root_pid, model_path, reported_gpu_uuid, dist_port
    ):
        """Collect the process tree, GPU holders and every external reference."""
        pids = self.tree_pids(root_pid)
        cuda_pids, gpu_uuid = self.cuda_holders(pids)
        if gpu_uuid != reported_gpu_uuid:
            raise SnapshotRuntimeFailure(
                f"engine reports {reported_gpu_uuid} but holds {gpu_uuid}"
            )
        if io_uring := self.io_uring_pids(pids):
            raise SnapshotUsageError(
                "engine owns io_uring state that CRIU cannot dump (pids: "
                f"{', '.join(map(str, io_uring))}); start it with USE_LIBUV=0, "
                "which snapshot create sets for its own child"
            )
        if sockets := self.unexpected_tcp_sockets(root_pid, pids, cuda_pids, dist_port):
            raise SnapshotUsageError(
                "engine holds unexpected bound TCP sockets at the snapshot "
                f"barrier: {', '.join(sockets)}"
            )
        targets = self.referenced_paths(pids)
        if escapes := self.cache_escapes(targets, artifact_path, model_path):
            raise SnapshotUsageError(
                "engine keeps caches outside the artifact: "
                f"{', '.join(escapes)}; redirect them with the matching cache "
                "environment variable (SGLANG_CACHE_DIR, TRITON_CACHE_DIR, "
                "TORCHINDUCTOR_CACHE_DIR, CUDA_CACHE_PATH, FLASHINFER_WORKSPACE_BASE)"
            )
        return EngineInventory(
            root_pid=root_pid,
            pids=pids,
            cuda_pids=cuda_pids,
            gpu_uuid=gpu_uuid,
            shared_paths={
                Path(target)
                for target in targets
                if Path(target).parent == self.SHM_DIR and Path(target).is_file()
            },
        )

    def dump(self, artifact_path, inventory, snapshot_id, timeout):
        remaps_before = set(self.SHM_DIR.glob("link_remap.*"))
        self.dump_process_tree(inventory.root_pid, artifact_path, snapshot_id, timeout)
        new_remaps = set(self.SHM_DIR.glob("link_remap.*")) - remaps_before
        return msgspec.structs.replace(
            inventory,
            files=self.save_files(artifact_path),
            dev_shm=self.save_dev_shm(
                artifact_path, inventory.shared_paths | new_remaps
            ),
        )

    def flush_artifact(self, artifact_path):
        """Flush the artifact to storage before the manifest marks it complete."""
        directories = [artifact_path.parent, artifact_path]
        for path in artifact_path.rglob("*"):
            if path.is_symlink():
                continue
            if path.is_dir():
                directories.append(path)
                continue
            if not path.is_file():
                # Sockets, FIFOs and device nodes are not fsynced: CRIU
                # restores those descriptors itself.
                continue
            descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
        directories.sort(key=lambda item: len(item.parts), reverse=True)
        for path in directories:
            descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)

    def verify_dead(self, inventory):
        """CRIU must have taken the whole tree down before the manifest is written."""
        process = self._children.pop(inventory.root_pid, None)
        if process is not None:
            try:
                process.wait(timeout=_CLEANUP_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired as error:
                raise SnapshotRuntimeFailure(
                    f"engine process {inventory.root_pid} survived the dump"
                ) from error
        surviving = [pid for pid in inventory.pids if self.alive(pid)]
        if surviving:
            raise SnapshotRuntimeFailure(
                f"processes survived the dump: {', '.join(map(str, surviving))}"
            )

    def abort_create(self, root_pid, artifact_path, snapshot_id, failures):
        """Stop the launched tree after a failed create."""
        process = self._children.pop(root_pid, None)
        if root_pid is not None:
            try:
                os.killpg(root_pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if process is not None:
            try:
                process.wait(timeout=_CLEANUP_TIMEOUT_SECONDS)
            except subprocess.TimeoutExpired:
                failures.append(f"engine process {root_pid} survived SIGKILL")
        if root_pid is not None:
            self._attempt(
                failures,
                "process sweep",
                lambda: self.cleanup_tagged(
                    artifact_path,
                    snapshot_id,
                    session=root_pid,
                    allowed_pids=(root_pid,),
                ),
            )

    def stop_restored_tree(self, root_pid, artifact_path, snapshot_id, pids, failures):
        """Best-effort teardown of a restore that will not be completed."""
        self._attempt(failures, "restore cleanup", self.cleanup_restored, root_pid)
        self._attempt(
            failures,
            "process sweep",
            lambda: self.cleanup_tagged(
                artifact_path,
                snapshot_id,
                session=root_pid,
                allowed_pids=pids,
            ),
        )

    def discard_new_link_remaps(self, before):
        for path in set(self.SHM_DIR.glob("link_remap.*")) - before:
            path.unlink(missing_ok=True)

    # ------------------------------------------------------------------ #
    # restore steps
    # ------------------------------------------------------------------ #
    def verify_restorable(self, manifest, host, port):
        """Fail early: occupied captured PID, busy listen or dist address."""
        if occupied := self.occupied_pids(manifest.pids):
            raise SnapshotUsageError(
                "captured PIDs are already in use ("
                f"{', '.join(map(str, occupied))}); stop the existing process "
                "tree or restore in a fresh container PID namespace"
            )
        if port == manifest.dist_port:
            raise SnapshotUsageError(
                f"snapshot restore port {port} collides with captured "
                f"distributed init port {manifest.dist_port}"
            )
        self.check_port_free(host, port)
        self.check_dist_port_free(manifest.dist_port)

    def restore(self, artifact_path, manifest, timeout):
        """Recreate the captured tree, return the restored root process PID."""
        self.restore_files(artifact_path, manifest.files)
        work = artifact_path / "work" / f"restore-{time.time_ns()}"
        work.mkdir()
        pidfile = work / "root-process.pid"
        created = {}
        restore_started = False
        try:
            created = self.restore_dev_shm(artifact_path, manifest.dev_shm)
            stream_fds = (os.dup(sys.stdout.fileno()), os.dup(sys.stderr.fileno()))
            restore_started = True
            try:
                self.restore_process_tree(
                    artifact_path,
                    manifest.snapshot_id,
                    work,
                    pidfile,
                    list(zip(manifest.stdio, stream_fds)),
                    timeout,
                )
            finally:
                for fd in stream_fds:
                    os.close(fd)
            restored = self._read_restored_pid(pidfile)
            if restored != manifest.root_pid:
                raise SnapshotRuntimeFailure(
                    "restored root process PID differs from manifest"
                )
            self.pin_restored_tree(
                artifact_path,
                manifest.snapshot_id,
                manifest.root_pid,
                manifest.pids,
            )
        except BaseException as error:
            failures = []
            if restore_started:
                self.stop_restored_tree(
                    manifest.root_pid,
                    artifact_path,
                    manifest.snapshot_id,
                    manifest.pids,
                    failures,
                )
            self._attempt(failures, "/dev/shm rollback", self.rollback_dev_shm, created)
            if failures:
                raise SnapshotRuntimeFailure(
                    f"Snapshot restore failed: {error_detail(error)}; "
                    + "; ".join(failures)
                ) from error
            raise
        return manifest.root_pid

    def wait_listener(self, artifact_path, manifest, host, port, timeout):
        control_dir = artifact_path / control.CONTROL_DIRNAME
        self.wait_until(
            artifact_path,
            lambda: (
                (control_dir / control.RESUMED).is_file() and self.health_ok(host, port)
            ),
            manifest.root_pid,
            timeout,
            "engine did not become healthy",
        )
