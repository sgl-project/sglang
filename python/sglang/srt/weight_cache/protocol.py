# SPDX-License-Identifier: Apache-2.0
"""Protocol definitions for the weight cache daemon.

The daemon and its engines compare LoadSpec dicts (msgspec.to_builtins) with
load_spec_mismatches. Also: checkpoint metadata, the environment stamp, rank and
GPU ids, and the socket paths and messages.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.metadata
import json
import pickle
import struct
from typing import TYPE_CHECKING, Any, Dict, Optional

from sglang.srt.environ import envs
from sglang.srt.utils.serialization import safe_pickle_loads

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig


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
    """Resolve the method and config used by LoadSpec."""
    config = getattr(model_config.hf_config, "quantization_config", None)
    method = get_quant_method_name(model_config.quantization)
    return method or get_quant_method_name(config), config


# ---------------------------------------------------------------------------
# Socket protocol helpers
# ---------------------------------------------------------------------------


MAX_MSG_SIZE = 256 * 1024 * 1024  # 256 MiB
PROTOCOL_VERSION = 3


class ProtocolVersionError(RuntimeError):
    """The peer does not use a compatible weight cache protocol."""


def check_protocol_version(version: Any) -> None:
    """Require an explicit, equal protocol version from the peer."""
    if type(version) is int and version == PROTOCOL_VERSION:
        return
    raise ProtocolVersionError(
        f"Weight cache protocol version mismatch: local={PROTOCOL_VERSION}, "
        f"peer={version!r}. Use compatible SGLang versions for the engine and "
        "daemon. Stop attached engines before you restart the daemon."
    )


def handshake_with_daemon(
    sock, *, expected_publication: Optional[str] = None
) -> Optional[str]:
    """Check the daemon's protocol before any config or weight request."""
    send_msg(sock, {"type": "handshake", "protocol_version": PROTOCOL_VERSION})
    response = recv_msg(sock)
    if not isinstance(response, dict):
        raise RuntimeError("Invalid weight cache handshake response: expected a dict.")
    check_protocol_version(response.get("protocol_version"))
    if response.get("status") != "ok":
        raise RuntimeError(
            f"Weight cache handshake failed: {response.get('message', response)}"
        )
    if (
        expected_publication is not None
        and response.get("publication_id") != expected_publication
    ):
        raise RuntimeError("Weight cache daemon changed between lookup and fetch")
    transport = response.get("transport_backend")
    if transport is not None and not isinstance(transport, str):
        raise RuntimeError("Invalid weight cache handshake transport.")
    return transport


def send_msg(sock, obj: Any) -> None:
    """Send a length-prefixed pickled message over a socket."""
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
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


# Distributions besides sglang whose code post-processes or repacks weights.
_WEIGHT_CODE_DISTRIBUTIONS = (
    "sglang-kernel",
    "sgl-kernel",
    "flashinfer-python",
    "sgl-deep-gemm",
    "amd-aiter",
    "aiter",
)


@functools.lru_cache(maxsize=1)
def _code_versions() -> str:
    """The sglang version and those of the installed _WEIGHT_CODE_DISTRIBUTIONS,
    as "name=version" pairs joined by ";"."""
    versions = []
    try:
        from sglang.version import __version__

        versions.append(f"sglang={__version__}")
    except Exception:
        pass
    for name in _WEIGHT_CODE_DISTRIBUTIONS:
        try:
            versions.append(f"{name}={importlib.metadata.version(name)}")
        except importlib.metadata.PackageNotFoundError:
            pass
    return ";".join(versions)


def weight_cache_incompatibility(
    *,
    speculative_algorithm: Optional[str] = None,
    elastic_ep_backend: Optional[str] = None,
    enable_eplb: bool = False,
) -> Optional[str]:
    """Reason a launch cannot use shared/cached weights, or None if compatible.

    Shared by the launcher (``arg_groups/model_path_hook.py``), the weight
    cache daemon, and ``snapshot_support()`` so these launch-level checks stay
    in one place.
    """
    if speculative_algorithm is not None:
        return (
            "--weight-cache-mode is not supported together with speculative "
            "decoding (--speculative-algorithm): the weight cache daemon does "
            "not export the draft model's weights. Disable one of them "
            "(--weight-cache-mode off) for this configuration."
        )
    if elastic_ep_backend is not None:
        return (
            "--weight-cache-mode is not supported together with elastic EP "
            "(--elastic-ep-backend): a recovering or joining rank serves another "
            "expert shard than the weight cache daemon of its GPU holds, and "
            "elastic EP rebalancing would rewrite the weights the daemon shares. "
            "Disable one of them (--weight-cache-mode off) for this configuration."
        )
    if enable_eplb:
        return (
            "--weight-cache-mode is not supported together with --enable-eplb: "
            "EPLB rebalancing moves experts in place, which would rewrite the "
            "expert weights the weight cache daemon shares. A static expert "
            "layout (--init-expert-location, --ep-num-redundant-experts) needs no "
            "--enable-eplb. Disable one of them (--weight-cache-mode off) for "
            "this configuration."
        )
    return None


def compute_env_stamp() -> Dict[str, str]:
    """Local environment fingerprint for the IPC weight cache.

    Returns the platform name, device compute capability, torch version and the
    versions of the code that post-processes weights (sglang and its kernel
    libraries) in the current process. A daemon and a connecting client that
    differ on any may have run different post-processing / kernel-selection
    branches, producing weights that map cleanly over IPC yet serve garbage;
    stamping these into LoadSpec turns that into a clean mismatch, and a new
    release starts cold. Imported lazily so protocol.py stays cheap to import
    and usable on CPU-only hosts (unavailable fields degrade to "").
    """
    platform = ""
    device_capability = ""
    torch_version = ""
    try:
        import torch

        torch_version = str(torch.__version__)
    except Exception:
        pass
    try:
        from sglang.srt.platforms import current_platform

        platform = str(current_platform.device_name or "")
        cap = current_platform.get_device_capability()
        if cap is not None:
            device_capability = f"{cap.major}.{cap.minor}"
    except Exception:
        pass
    return {
        "platform": platform,
        "device_capability": device_capability,
        "torch_version": torch_version,
        "code_versions": _code_versions(),
    }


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


def get_ready_path(device_uuid: str) -> str:
    """Get the ready-file path for a weight cache daemon's physical GPU."""
    return _format_daemon_path(envs.SGLANG_WEIGHT_CACHE_READY_TEMPLATE, device_uuid)
