# SPDX-License-Identifier: Apache-2.0
"""Protocol definitions for the weight cache daemon.

The daemon and its engines compare LoadSpec dicts (msgspec.to_builtins) with
load_spec_mismatches. Also: quantization checks, the environment stamp, rank and
GPU ids, and the socket paths and messages.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import pickle
import signal
import struct
from typing import TYPE_CHECKING, Any, Dict, Optional

from sglang.srt.environ import envs
from sglang.srt.utils.serialization import safe_pickle_loads

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig

logger = logging.getLogger(__name__)


def load_spec_mismatches(
    ours: Dict[str, Any], theirs: Dict[str, Any]
) -> Dict[str, Any]:
    """Every field where two LoadSpec dicts differ, e.g. {"tp_rank": (0, 1)}."""
    return {
        name: (ours.get(name), theirs.get(name))
        for name in sorted(ours.keys() | theirs.keys())
        if name not in ours or name not in theirs or ours[name] != theirs[name]
    }


def hash_quant_config(quant_config: Any) -> str:
    """Compute a stable hash of the quantization config.

    Avoids str()/repr() on arbitrary objects because those embed memory
    addresses (e.g. "at 0x7f..."), producing different hashes across
    processes and causing permanent config mismatch.
    """
    if quant_config is None:
        return ""
    try:
        if hasattr(quant_config, "to_dict"):
            config_str = json.dumps(quant_config.to_dict(), sort_keys=True)
        elif isinstance(quant_config, dict):
            config_str = json.dumps(quant_config, sort_keys=True)
        elif hasattr(quant_config, "__dict__"):
            config_str = (
                type(quant_config).__name__
                + ":"
                + json.dumps(
                    {
                        k: v
                        for k, v in sorted(quant_config.__dict__.items())
                        if not k.startswith("_")
                        and isinstance(
                            v, (str, int, float, bool, type(None), list, dict)
                        )
                    },
                    sort_keys=True,
                )
            )
        else:
            config_str = type(quant_config).__name__
        return hashlib.sha256(config_str.encode()).hexdigest()
    except Exception:
        config_str = type(quant_config).__name__
        return hashlib.sha256(config_str.encode()).hexdigest()


def get_quant_method_name(quant_config: Any) -> str:
    """Extract the quantization method name from config."""
    if quant_config is None:
        return ""
    if isinstance(quant_config, str):
        return quant_config
    if hasattr(quant_config, "get_name"):
        return quant_config.get_name()
    if hasattr(quant_config, "name"):
        return quant_config.name
    return type(quant_config).__name__


def resolve_cache_quantization(model_config: ModelConfig) -> tuple[str, Any]:
    """Resolve the method and config used by IPC checks and LoadSpec."""
    config = getattr(model_config.hf_config, "quantization_config", None)
    if config is None:
        # compressed-tensors checkpoints may store config under compression_config.
        config = getattr(model_config.hf_config, "compression_config", None)
    method = get_quant_method_name(model_config.quantization)
    return method or get_quant_method_name(config), config


# ---------------------------------------------------------------------------
# IPC quantization-method allowlist
# ---------------------------------------------------------------------------
#
# CUDA IPC zero-copy sharing exports ONLY raw tensor data, so it is correct only
# when process_weights_after_loading's entire effect is captured by that data.
# Methods that stamp Python-side metadata (e.g. block-FP8's format_ue8m0) or
# repack/transpose weights into shapes the meta-init client can't reproduce
# (per-tensor FP8, Marlin, AWQ/GPTQ) would serve silently-wrong numerics. Only
# methods verified to round-trip through pure tensor export are allowed; every
# other method hard-errors. Extend the registry below only after verifying a
# method end-to-end.


class UnsupportedQuantForIPCError(RuntimeError):
    """Raised when a quantization method is not on the verified allowlist for
    CUDA IPC zero-copy weight sharing."""


def _get_quant_field(quant_config: Any, key: str) -> Any:
    """Read a field from a quant config that may be a dict or an object."""
    if quant_config is None:
        return None
    if isinstance(quant_config, dict):
        return quant_config.get(key)
    return getattr(quant_config, key, None)


def _always_supported(_quant_config: Any) -> bool:
    return True


# quant_method name -> predicate(quant_config) -> bool (True == verified safe).
# Under load-diff (#50943 D1), re-shaped/transposed weights (including
# per-tensor FP8) and post-load metadata attributes are replayed generically,
# and ModelOpt sidecar configs (hf_quant_config.json) are hashed into LoadSpec.
# A method absent from this registry is unsupported and hard-errors.
IPC_QUANT_ALLOWLIST = {
    "": _always_supported,  # unquantized
    "fp8": _always_supported,  # block-wise and per-tensor FP8
    "modelopt": _always_supported,
    "modelopt_fp8": _always_supported,
    "modelopt_fp4": _always_supported,
    "modelopt_mixed": _always_supported,
    "mxfp4": _always_supported,
    "compressed-tensors": _always_supported,
    "compressed_tensors": _always_supported,
}


def is_ipc_quant_supported(quant_method: str, quant_config: Any) -> bool:
    """Return True if `quant_method` is verified safe for weight snapshot sharing."""
    predicate = IPC_QUANT_ALLOWLIST.get(quant_method)
    if predicate is None:
        return False
    return bool(predicate(quant_config))


def check_ipc_quant_support(
    quant_method: str, quant_config: Any, *, where: str
) -> None:
    """Hard-error unless `quant_method` is verified safe for weight snapshot sharing.

    `where` is a short tag (e.g. "daemon"/"client") used only in the error
    message. Raises UnsupportedQuantForIPCError with an actionable message.
    """
    if is_ipc_quant_supported(quant_method, quant_config):
        return
    verified = ", ".join(
        (repr(m) if m else "'' (unquantized)") for m in IPC_QUANT_ALLOWLIST
    )
    raise UnsupportedQuantForIPCError(
        f"[weight_cache:{where}] quantization method {quant_method!r} is not "
        f"verified for weight snapshot sharing. Verified methods: {verified}. "
        f"Disable the weight cache (--weight-cache-mode off) for this model."
    )


# ---------------------------------------------------------------------------
# Socket protocol helpers
# ---------------------------------------------------------------------------


def post_load_packing(model: Any, name: str) -> Optional[str]:
    """The digest of the in-place re-layout process_weights_after_loading gave
    weight ``name``, when its module's quantization method declares one (see
    UnquantizedFusedMoEMethod.post_load_weight_packing); None otherwise."""
    module_name, _, param_name = name.rpartition(".")
    try:
        module = model.get_submodule(module_name)
    except AttributeError:
        return None
    packing = getattr(
        getattr(module, "quant_method", None), "post_load_weight_packing", None
    )
    return None if packing is None else packing(module, param_name)


def post_load_packings(model: Any) -> Dict[str, str]:
    """post_load_packing of every named parameter and buffer that declares one.

    The daemon sends its own with a snapshot; an engine installs the daemon's
    re-laid bytes without post-processing them and runs its own kernels on
    them, so it compares these with its own before it installs anything."""
    names = dict.fromkeys(
        name
        for named in (model.named_parameters, model.named_buffers)
        for name, _ in named(remove_duplicate=False)
    )
    return {
        name: packing
        for name in names
        if (packing := post_load_packing(model, name)) is not None
    }


MAX_MSG_SIZE = 256 * 1024 * 1024  # 256 MiB

# The socket protocol: a handshake, then "lookup", which answers the
# SnapshotManifest published for the engine's LoadSpec, and "fetch", which
# sends one version's storages through the daemon's transport
# (TorchIpcTransport, VmmFdTransport); see weight_cache/daemon_loader.py. The
# manifest carries load_diff bytes: a new load_diff format needs a new version.
PROTOCOL_VERSION = 5


class ProtocolVersionError(RuntimeError):
    """The peer does not use a compatible weight cache protocol."""


def check_protocol_version(version: Any) -> None:
    """Require an explicit, equal protocol version from the peer."""
    if type(version) is int and version == PROTOCOL_VERSION:
        return
    raise ProtocolVersionError(
        f"Weight cache protocol version mismatch: local={PROTOCOL_VERSION}, "
        f"peer={version!r}. Run the same SGLang version in the engine and the "
        f"daemon; stop the engines attached to a daemon before restarting it."
    )


def handshake_with_daemon(sock) -> None:
    """Check the daemon's protocol version before any config or weight
    request, so that a daemon of another version sends no handle or fd."""
    send_msg(sock, {"type": "handshake", "protocol_version": PROTOCOL_VERSION})
    response = recv_msg(sock)
    if not isinstance(response, dict):
        raise RuntimeError("Invalid weight cache handshake response: expected a dict.")
    check_protocol_version(response.get("protocol_version"))
    if response.get("status") != "ok":
        raise RuntimeError(
            f"Weight cache handshake failed: {response.get('message', response)}"
        )


def send_msg(sock, obj: Any) -> None:
    """Send a length-prefixed pickled message over a socket."""
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    if len(data) > MAX_MSG_SIZE:
        raise ValueError(f"Message size {len(data)} exceeds {MAX_MSG_SIZE} byte cap")
    header = struct.pack("!I", len(data))
    sock.sendall(header + data)


def recv_msg(sock) -> Any:
    """Receive a length-prefixed pickled message from a socket."""
    header = _recv_exact(sock, 4)
    if header is None:
        raise ConnectionError("Connection closed while reading message header")
    length = struct.unpack("!I", header)[0]
    if length > MAX_MSG_SIZE:
        raise ValueError(f"Message size {length} exceeds {MAX_MSG_SIZE} byte cap")
    data = _recv_exact(sock, length)
    if data is None:
        raise ConnectionError("Connection closed while reading message body")
    return safe_pickle_loads(data)


def _recv_exact(sock, n: int) -> Optional[bytes]:
    """Receive exactly n bytes from a socket."""
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def compute_env_stamp() -> Dict[str, str]:
    """Local environment fingerprint for the IPC weight cache.

    Returns the device compute capability and torch version of the current
    process. A daemon and a connecting client that differ on either may have run
    different post-processing / kernel-selection branches, producing weights that
    map cleanly over IPC yet serve garbage; stamping these into LoadSpec turns
    that into a clean mismatch. Imported lazily so protocol.py stays cheap to
    import and usable on CPU-only hosts (both fields degrade to "").
    """
    device_capability = ""
    torch_version = ""
    try:
        import torch

        torch_version = str(torch.__version__)
    except Exception:
        pass
    try:
        from sglang.srt.platforms import current_platform

        cap = current_platform.get_device_capability()
        if cap is not None:
            device_capability = f"{cap.major}.{cap.minor}"
    except Exception:
        pass
    return {"device_capability": device_capability, "torch_version": torch_version}


def compute_global_rank(tp_size: int, pp_rank: int, tp_rank: int) -> int:
    """Global rank for ``init_distributed_environment`` (tp_size * pp_rank + tp_rank)."""
    return tp_size * pp_rank + tp_rank


def compute_local_gpu_id(
    pp_rank: int,
    tp_rank: int,
    pp_size_per_node: int,
    tp_size_per_node: int,
    base_gpu_id: int = 0,
    gpu_id_step: int = 1,
) -> int:
    """Single source of truth for the local GPU id a daemon rank runs on.

    Mirrors the engine's device assignment so a daemon and the engine rank it
    serves always land on the same physical GPU (a prerequisite for CUDA IPC).
    ``base_gpu_id``/``gpu_id_step`` default to the identity mapping used by the
    standalone launcher; the engine passes its real ``--base-gpu-id`` /
    ``--gpu-id-step`` so every call site computes the id the same way instead of
    keeping three drifting copies of the formula.
    """
    return (
        base_gpu_id
        + (pp_rank % pp_size_per_node) * tp_size_per_node
        + (tp_rank % tp_size_per_node) * gpu_id_step
    )


def _format_daemon_path(env_field, device_uuid: str) -> str:
    """Fill in a daemon path template, rejecting one that drops the GPU identity.

    The template is user-overridable, and ``str.format`` silently ignores a
    missing placeholder. Every physical GPU would then derive the same path,
    letting one job's client discover another job's daemon, so refuse up
    front rather than serve wrong weights.
    """
    template = env_field.get()
    if "{device_uuid}" not in template:
        raise ValueError(
            f"{env_field.name}={template!r} must contain '{{device_uuid}}': "
            f"each physical GPU needs its own path, and a GPU-independent one "
            f"would point every caller at a single daemon."
        )
    return template.format(device_uuid=device_uuid)


def get_socket_path(device_uuid: str) -> str:
    """Get the Unix socket path for a weight cache daemon's physical GPU."""
    return _format_daemon_path(envs.SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE, device_uuid)


def discover_daemon_socket_paths() -> list[str]:
    """Discover all live same-node weight cache daemon Unix sockets matching
    ``SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE`` (sorted deterministically)."""
    import glob as glob_mod
    import stat as stat_mod

    template = envs.SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE.get()
    if "{device_uuid}" not in template:
        raise ValueError(
            f"{envs.SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE.name}={template!r} "
            f"must contain '{{device_uuid}}'"
        )
    parts = template.split("{device_uuid}")
    pattern = "*".join(glob_mod.escape(p) for p in parts)
    found: list[str] = []
    for path in sorted(glob_mod.glob(pattern)):
        try:
            st = os.stat(path)
            if stat_mod.S_ISSOCK(st.st_mode):
                found.append(path)
        except OSError:
            continue
    return found


def get_ready_path(device_uuid: str) -> str:
    """Get the ready-file path for a weight cache daemon's physical GPU."""
    return _format_daemon_path(envs.SGLANG_WEIGHT_CACHE_READY_TEMPLATE, device_uuid)


def _read_ready_pid(ready_path: str) -> Optional[int]:
    """Read the daemon PID from a .ready file. Returns None if unreadable."""
    try:
        with open(ready_path) as f:
            for line in f:
                if line.startswith("pid="):
                    return int(line.strip().split("=", 1)[1])
    except (OSError, ValueError):
        pass
    return None


def _is_pid_alive(pid: int) -> bool:
    """Check whether a process is still running."""
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def cleanup_stale_daemon_files(device_uuid: str, *, force: bool = False) -> None:
    """Validate and clean up .ready/.sock files for a daemon's physical GPU.

    If the .ready file exists and the recorded PID is still alive, the daemon
    is still running — raise RuntimeError so the caller doesn't clobber it,
    unless ``force`` is set, in which case the running daemon is killed and its
    files are taken over (stale-takeover path for a wedged/orphaned daemon).
    If the PID is dead (or unreadable), the files are stale leftovers from a
    crashed/killed daemon and are safe to remove.
    """
    ready_path = get_ready_path(device_uuid)
    socket_path = get_socket_path(device_uuid)

    if not os.path.exists(ready_path) and not os.path.exists(socket_path):
        return

    pid = _read_ready_pid(ready_path) if os.path.exists(ready_path) else None

    if pid is not None and _is_pid_alive(pid):
        if not force:
            raise RuntimeError(
                f"Weight cache daemon for GPU {device_uuid} is already running "
                f"(pid={pid}, ready={ready_path}). Stop the existing daemon before "
                f"launching a new one, or pass force=True (--force) to kill it and "
                f"take over."
            )
        logger.warning(
            f"[weight_cache] force takeover: killing existing daemon pid={pid} "
            f"for GPU {device_uuid} and reclaiming its socket/ready files."
        )
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    for path in (ready_path, socket_path):
        if os.path.exists(path):
            os.unlink(path)
            logger.info(f"Removed stale daemon file: {path}")
