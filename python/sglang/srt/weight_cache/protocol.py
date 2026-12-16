# SPDX-License-Identifier: Apache-2.0
"""Protocol definitions for the weight cache daemon.

The daemon and its engines compare LoadSpec dicts (msgspec.to_builtins) with
load_spec_mismatches. Also: quantization checks, the environment stamp, rank and
GPU ids, and the socket paths and messages.
"""

from __future__ import annotations

import functools
import hashlib
import importlib.metadata
import json
import logging
import os
import pickle
import signal
import struct
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

import msgspec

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
    method = get_quant_method_name(model_config.quantization)
    return method or get_quant_method_name(config), config


# ---------------------------------------------------------------------------
# Per-platform quantization-method allowlist
# ---------------------------------------------------------------------------
#
# Zero-copy sharing exports ONLY raw tensor data, so it is correct only when
# process_weights_after_loading's entire effect is captured by that data.
# Methods that stamp Python-side metadata (e.g. block-FP8's format_ue8m0) or
# repack/transpose weights into shapes the meta-init client can't reproduce
# (per-tensor FP8, Marlin, AWQ/GPTQ) would serve silently-wrong numerics. Only
# methods verified to round-trip through pure tensor export are allowed; every
# other method hard-errors.
#
# Verification is per device, not global: each platform carries the weights over
# its own transport (CUDA IPC handles, Level Zero dma-buf) and runs its own
# create_weights branches, so a method proven on one says nothing about another.
# Each platform therefore names its own table through
# DeviceMixin.weight_cache_quant_support(), making the key that selects an entry
# (platform, quant_method). Extend a table only after verifying that pair
# end-to-end against a disk-loaded model.


class UnsupportedQuantForIPCError(RuntimeError):
    """Raised when a quantization method is not on the active platform's
    verified allowlist for zero-copy weight sharing."""


def _get_quant_field(quant_config: Any, key: str) -> Any:
    """Read a field from a quant config that may be a dict or an object."""
    if quant_config is None:
        return None
    if isinstance(quant_config, dict):
        return quant_config.get(key)
    return getattr(quant_config, key, None)


def _fp8_round_trips_via_ipc(quant_config: Any) -> bool:
    """Only block-wise FP8 is verified.

    Block-wise FP8 (weight_block_size set) preserves weight shape and the only
    post-load metadata it stamps is accounted for. Per-tensor FP8 transposes
    `layer.weight` during post-processing, a shape change the meta-init client
    cannot reproduce, so it is not supported.
    """
    return _get_quant_field(quant_config, "weight_block_size") is not None


class QuantIpcSupport(msgspec.Struct, frozen=True):
    """One allowlist entry: what a platform has verified for one quant method.

    ``dense`` and ``moe`` gate independently because an MoE checkpoint reaches
    different create_weights and process_weights_after_loading branches than a
    dense one -- on XPU those pad expert row strides, on CUDA they repack into
    block layouts -- so verifying one shape does not verify the other.
    ``requires`` is an extra condition on the quant config itself, None when the
    method needs none.
    """

    dense: bool = True
    moe: bool = True
    requires: Optional[Callable[[Any], bool]] = None

    def allows(self, quant_config: Any, *, is_moe: bool) -> bool:
        if not self.allows_shape(is_moe=is_moe):
            return False
        return self.requires is None or bool(self.requires(quant_config))

    def allows_shape(self, *, is_moe: bool) -> bool:
        return self.moe if is_moe else self.dense

    def shapes_label(self) -> str:
        shapes = [n for n, ok in (("dense", self.dense), ("MoE", self.moe)) if ok]
        return "+".join(shapes) if shapes else "nothing"


# The table every platform reached before this gate was per-platform. CUDA,
# ROCm, MUSA, SAIL and NPU all still reach it, through the DeviceMixin default,
# so their behavior is unchanged. XPU is the one device that overrides.
CUDA_IPC_QUANT_SUPPORT: Dict[str, QuantIpcSupport] = {
    "": QuantIpcSupport(),
    "fp8": QuantIpcSupport(requires=_fp8_round_trips_via_ipc),
}

# Intel XPU carries weights over the Level Zero vmm_fd transport, not CUDA IPC,
# and has only been verified for unquantized dense BF16 weights
# (sgl-project/sglang#49799 phase 5). Every quantized method is absent, so block
# FP8 -- verified on CUDA -- still fails closed here: its XPU post-processing
# and the manifest metadata it would need are unestablished.
#
# MoE stays off. Verified: real-weight Qwen3-30B-A3B at TP8 matches a disk load
# tensor for tensor (TestWeightCacheParityMoeTp8Xpu, run with moe=True here).
# Not verified: the padded expert row stride with real weights, which that
# checkpoint's hidden size never takes, and EP > 1. Set moe=True once both pass
# the same test.
XPU_VMM_QUANT_SUPPORT: Dict[str, QuantIpcSupport] = {
    "": QuantIpcSupport(dense=True, moe=False),
}


def is_moe_checkpoint(model_config: Any) -> bool:
    """Whether this checkpoint routes weights through the MoE expert path.

    Imported lazily so protocol.py stays cheap to import and usable without the
    model loader.
    """
    from sglang.srt.model_loader.utils import is_moe_model

    return is_moe_model(model_config, model_config.hf_config.architectures or [])


def is_ipc_quant_supported(
    quant_method: str, quant_config: Any, *, is_moe: bool
) -> bool:
    """Return True if this platform verified `quant_method` for zero-copy sharing."""
    from sglang.srt.platforms import current_platform

    support = current_platform.weight_cache_quant_support().get(quant_method)
    if support is None:
        return False
    return support.allows(quant_config, is_moe=is_moe)


def _check_ergo_host_backed_ipc(
    quant_method: str,
    quant_config: Any,
    *,
    where: str,
    model_config: Optional[ModelConfig],
    device: Any = None,
) -> None:
    if model_config is None:
        return
    hf_config = getattr(model_config, "hf_config", None)
    if hf_config is None:
        return
    architectures = getattr(hf_config, "architectures", None) or ()
    if (
        getattr(hf_config, "model_type", None) != "ergo"
        and "ErgoForCausalLM" not in architectures
    ):
        return

    # lazy: keep protocol.py torch-free at import time
    import torch

    from sglang.srt.layers.moe.host_backed_experts import (
        ergo_routed_layer_count,
        resolve_ergo_host_backed_plan,
    )

    try:
        num_routed = ergo_routed_layer_count(hf_config)
    except ValueError as exc:
        raise UnsupportedQuantForIPCError(
            f"[weight_cache:{where}] Cannot verify Ergo host-backed expert "
            f"placement for CUDA IPC weight sharing: {exc}. Disable the weight "
            f"cache (--weight-cache-mode off)."
        ) from exc
    if num_routed == 0:
        return

    if torch.get_default_device().type == "meta":
        return

    if device is not None:
        target_device = torch.device(device)
    elif torch.get_default_device().type == "cuda":
        target_device = torch.get_default_device()
    elif torch.cuda.is_available():
        target_device = torch.device("cuda", torch.cuda.current_device())
    else:
        return

    if target_device.type != "cuda":
        return

    raw_dtype = getattr(model_config, "dtype", None)
    compute_dtype = raw_dtype if isinstance(raw_dtype, torch.dtype) else torch.bfloat16
    try:
        plan = resolve_ergo_host_backed_plan(
            hf_config,
            quant_config,
            quant_method=quant_method,
            compute_dtype=compute_dtype,
            device=target_device,
            sync_ranks=False,
            add_model_bytes_to_free=(where == "client"),
        )
    except ValueError as exc:
        raise UnsupportedQuantForIPCError(
            f"[weight_cache:{where}] Cannot verify Ergo host-backed expert "
            f"placement for CUDA IPC weight sharing: {exc}. Disable the weight "
            f"cache (--weight-cache-mode off)."
        ) from exc

    if plan.host_expert_layers > 0:
        raise UnsupportedQuantForIPCError(
            f"[weight_cache:{where}] Free GPU memory "
            f"({plan.min_free_gpu_bytes / 2**30:.2f} GiB) places "
            f"{plan.host_expert_layers}/{plan.num_routed_layers} Ergo routed "
            f"expert layers in pinned host memory "
            f"({plan.gpu_expert_layers}/{plan.num_routed_layers} on GPU), "
            f"which CUDA IPC weight sharing does not support. Use more GPUs "
            f"so all routed experts fit in GPU memory, or disable the weight "
            f"cache (--weight-cache-mode off)."
        )


def check_ipc_quant_support(
    quant_method: str,
    quant_config: Any,
    *,
    where: str,
    is_moe: bool,
    model_config: Optional[ModelConfig] = None,
    device: Any = None,
) -> None:
    """Hard-error unless this platform verified `quant_method` for zero-copy sharing.

    `where` is a short tag (e.g. "daemon"/"client") used only in the error
    message. Raises UnsupportedQuantForIPCError with an actionable message.
    """
    # The checkpoint's quant config does not cover the KDA projections;
    # they are quantized to padded per-channel FP8 at load, which the client cannot rebuild.
    if envs.SGLANG_OPT_GLM53_KDA_PTPC_MODULES.get():
        raise UnsupportedQuantForIPCError(
            f"[weight_cache:{where}] SGLANG_OPT_GLM53_KDA_PTPC_MODULES quantizes "
            f"BF16 KDA projections at load, which CUDA IPC weight sharing does not "
            f"support. Unset it or disable the weight cache (--weight-cache-mode off)."
        )
    _check_ergo_host_backed_ipc(
        quant_method,
        quant_config,
        where=where,
        model_config=model_config,
        device=device,
    )
    if is_ipc_quant_supported(quant_method, quant_config, is_moe=is_moe):
        return
    from sglang.srt.platforms import current_platform

    device = current_platform.device_type
    support_table = current_platform.weight_cache_quant_support()
    shape = "MoE" if is_moe else "dense"
    verified = ", ".join(
        f"{method!r} ({support.shapes_label()})"
        if method
        else f"'' unquantized ({support.shapes_label()})"
        for method, support in support_table.items()
    )
    entry = support_table.get(quant_method)
    if entry is None:
        reason = (
            f"{device!r} has not verified quantization method {quant_method!r} at all"
        )
    elif not entry.allows_shape(is_moe=is_moe):
        reason = f"{device!r} has verified {quant_method!r} but not for a {shape} model"
    else:
        reason = (
            f"{device!r} verified {quant_method!r} only for configs its entry "
            f"accepts, and this config is not one"
        )
    raise UnsupportedQuantForIPCError(
        f"[weight_cache:{where}] {reason}, so zero-copy weight sharing is "
        f"refused for this {shape} model. Its process_weights_after_loading "
        f"may stamp Python-side metadata (e.g. format_ue8m0) or "
        f"repack/transpose weights into shapes the meta-initialized client "
        f"cannot reproduce, which would silently serve wrong-numerics weights. "
        f"Verified on {device!r}: {verified or 'nothing'}. Note: FP8 is only "
        f"verified for block-wise configs (weight_block_size set), not "
        f"per-tensor FP8, and only on CUDA-alike devices. Disable the weight "
        f"cache (--weight-cache-mode off) for this model."
    )


# ---------------------------------------------------------------------------
# Socket protocol helpers
# ---------------------------------------------------------------------------


MAX_MSG_SIZE = 256 * 1024 * 1024  # 256 MiB
PROTOCOL_VERSION = 2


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


def handshake_with_daemon(sock) -> Optional[str]:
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

    A platform adds its own identity through weight_cache_env_stamp(); it is
    joined into platform_env, which is empty on a device that adds none.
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
    # Not wrapped: a platform that needs extra identity must fail loudly rather
    # than let an unidentified device fingerprint as if it had identified itself.
    from sglang.srt.platforms import current_platform

    platform_env = ",".join(
        f"{key}={value}"
        for key, value in sorted(current_platform.weight_cache_env_stamp().items())
    )
    return {
        "platform": platform,
        "device_capability": device_capability,
        "torch_version": torch_version,
        "platform_env": platform_env,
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
