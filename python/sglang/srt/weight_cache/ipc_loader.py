# SPDX-License-Identifier: Apache-2.0
"""Weight cache model loader — loads model weights from a Weight Cache Daemon.

Zero-copy mode: param.data points directly to transport-mapped GPU memory.
The daemon picks the backend (--weight-cache-transport) and names it in its
response. With torch_ipc the engine depends on the daemon staying alive; with
vmm_fd the engine's own mappings keep the weights valid.
"""

import logging
import os
import signal
import stat
import threading
import time
from typing import List, Optional

import msgspec
import torch
import torch.nn as nn

from sglang.srt.configs.load_config import LoadConfig
from sglang.srt.model_loader.loader import (
    BaseModelLoader,
    _initialize_model,
)
from sglang.srt.platforms import current_platform

from .config import build_load_spec, path_checkpoint_id
from .protocol import (
    PROTOCOL_VERSION,
    check_ipc_quant_support,
    get_socket_path,
    handshake_with_daemon,
    load_spec_mismatches,
    recv_msg,
    resolve_cache_quantization,
    send_msg,
)
from .transport import (
    AUTO_BACKEND,
    TORCH_IPC_BACKEND,
    VMM_FD_BACKEND,
    WeightCacheTransportBackend,
    check_hip_vmm_support,
    check_served_transport,
    get_client_transport_backend,
)

logger = logging.getLogger(__name__)


# How often the client polls the serving daemon's PID for liveness.
_DAEMON_LIVENESS_POLL_INTERVAL = 5.0


def _daemon_alive(pid: int) -> bool:
    """Whether the daemon process ``pid`` is still running.

    A zombie counts as exited. Where nothing reaps exited processes (e.g. a
    container whose PID 1 does not), a killed daemon stays a zombie, and
    signal 0 still succeeds on a zombie.
    """
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists but owned by another user
    try:
        with open(f"/proc/{pid}/stat", "rb") as f:
            proc_stat = f.read()
    except FileNotFoundError:
        # Exited since the signal check, unless there is no procfs at all.
        return not os.path.exists("/proc/self/stat")
    except OSError:
        return True  # unreadable: the signal check decides
    # The command name is in parentheses and may contain spaces and
    # parentheses itself, so the state is the first field after the last ")".
    fields = proc_stat[proc_stat.rfind(b")") + 1 :].split()
    return not fields or fields[0] not in (b"Z", b"X")


# Transport backends of loaded models, kept until the process exits. For
# vmm_fd, a mapping keeps the daemon's memory alive, but the imported tensors
# sit on non-owning storages and a parameter or view can outlive the model
# object, so a loaded model's mappings must never be unmapped while this process
# runs. Keeping the backends here keeps the owner of those mappings reachable;
# nothing unmaps them on garbage collection, and the driver releases this
# process's mappings and address reservation when it exits.
_LOADED_MODEL_TRANSPORTS: List[WeightCacheTransportBackend] = []


class WeightCacheModelLoader(BaseModelLoader):
    """Load model weights from a Weight Cache Daemon through the transport the
    daemon serves: CUDA IPC handles (torch_ipc) or CUDA VMM allocations passed
    as file descriptors (vmm_fd).

    In daemon mode (weight_cache_mode="daemon"), the engine and daemon share
    the same GPU. Falling back to disk loading would cause OOM because both
    processes would hold weights on the same GPU. Therefore, daemon mode
    raises an error if the daemon is unavailable instead of falling back.

    In client mode, disk fallback is allowed ONLY when the daemon is genuinely
    absent (its Unix socket file does not exist). Every other failure is a hard
    error rather than a silent fallback, so a broken IPC path never masquerades
    as a healthy (but slow, disk-loaded) server:

    - socket missing on every rank at lookup -> fall back to disk load
    - mixed hits or changed publication      -> raise
    - connection refused             -> raise (daemon crashed after binding)
    - config mismatch                -> raise (do NOT disk-load on a shared GPU
                                        holding a different config's weights;
                                        also surfaces fingerprint drift bugs)
    - any protocol / transfer error  -> raise

    See _fetch_from_cache for the authoritative fallback-vs-raise contract.
    """

    def __init__(
        self,
        load_config: LoadConfig,
        socket_path: Optional[str] = None,
        fallback_loader_cls=None,
        weight_cache_mode: str = "client",
        fallback_load_format: str = "auto",
        weight_cache_transport: str = AUTO_BACKEND,
    ):
        super().__init__(load_config)
        self.socket_path = socket_path
        self.weight_cache_mode = weight_cache_mode
        self.weight_cache_transport = weight_cache_transport
        self._fallback_loader_cls = fallback_loader_cls
        self._fallback_load_format = fallback_load_format
        self.preloaded_weights_bytes = 0
        self._transport_backend = get_client_transport_backend(TORCH_IPC_BACKEND)

    def load_model(
        self,
        *,
        model_config,
        device_config,
    ) -> nn.Module:
        """Load model weights from the weight cache daemon.

        In daemon mode, raises RuntimeError if the daemon is unavailable
        (fallback to disk loading would cause OOM on shared GPUs).
        In client mode, falls back to DefaultModelLoader.
        """
        self.preloaded_weights_bytes = 0
        tic = time.perf_counter()

        prepared = self._fetch_from_cache(model_config, device_config)

        if prepared is None:
            if self.weight_cache_mode == "daemon":
                raise RuntimeError(
                    f"[WeightCacheModelLoader] Weight cache daemon not available at "
                    f"{self.socket_path}. In daemon mode, fallback to disk "
                    f"loading is disabled because the daemon process already "
                    f"holds weights on the same GPU — loading from disk would "
                    f"cause OOM. Please ensure the weight cache daemon is "
                    f"running and the config matches."
                )
            logger.warning(
                "[WeightCacheModelLoader] No rank found a daemon, loading from disk"
            )
            return self._fallback_load(model_config, device_config)

        cache_data, quant_config, preloaded_weights_bytes = prepared
        try:
            entries = cache_data["entries"]
            logger.info(
                f"[WeightCacheModelLoader] Fetched {len(entries)} tensors from daemon "
                f"(transport={self._transport_backend.name}) "
                f"in {time.perf_counter() - tic:.2f}s"
            )

            model = self._load_zero_copy_mode(
                model_config,
                device_config,
                entries,
                quant_config,
            )
        except BaseException:
            # Drop whatever the transport mapped for the failed load. A model
            # that did load keeps its mappings until the process exits.
            self._transport_backend.close()
            raise
        self.preloaded_weights_bytes = preloaded_weights_bytes

        # Skip _post_load_weights: the daemon already ran
        # process_weights_after_loading on the weights before exporting
        # IPC handles. Running it again would double-process (e.g.,
        # re-quantize already-quantized weights), corrupting tensor data.

        # Rebuild stale tensor views. Some modules store tensor views as
        # plain attributes (not parameters/buffers) during __init__. When
        # the model is initialized on meta device and then weights are
        # replaced via IPC mapping, these views still point to the old
        # meta storage. We must recreate them from the now-valid tensors.
        self._rebuild_stale_views(model)

        # With torch_ipc the model points into the daemon's GPU memory via CUDA
        # IPC. If the daemon dies, those pointers dangle, so watch it and fail
        # loud. vmm_fd mappings keep the memory alive, so a dead daemon is
        # only logged there.
        self._start_daemon_liveness_watchdog(
            cache_data.get("pid"),
            fatal=self._transport_backend.name == TORCH_IPC_BACKEND,
        )

        logger.info(
            f"[WeightCacheModelLoader] Loaded model via IPC "
            f"(mode={self.weight_cache_mode}), "
            f"total={time.perf_counter() - tic:.2f}s"
        )

        return model.eval()

    def _start_daemon_liveness_watchdog(
        self, daemon_pid: Optional[int], *, fatal: bool = True
    ) -> None:
        """Fail loud if the serving daemon dies while we hold its weights.

        With torch_ipc (``fatal=True``), in both client and (engine-spawned)
        daemon mode, the model's param.data points into the daemon's GPU memory
        via CUDA IPC, and CUDA graphs may capture those addresses. If the daemon
        exits, the pointers dangle:
        forward passes would read freed GPU memory -> illegal-address crashes or
        silent garbage. There is no safe in-place recovery, so a background
        thread polls the daemon PID and, on death, SIGKILLs this process with a
        clear message instead of letting it serve corrupt results.

        With ``fatal=False`` (vmm_fd, whose mappings keep the weights valid)
        the thread only logs that the daemon exited and stops.
        """
        if not daemon_pid or daemon_pid <= 0:
            logger.warning(
                "[WeightCacheModelLoader] Daemon did not report a PID; skipping the "
                "daemon-liveness watchdog. A daemon crash will not be detected."
            )
            return

        def _watch() -> None:
            while True:
                time.sleep(_DAEMON_LIVENESS_POLL_INTERVAL)
                if not _daemon_alive(daemon_pid):
                    if not fatal:
                        logger.warning(
                            f"[WeightCacheModelLoader] Weight cache daemon "
                            f"(pid={daemon_pid}) exited. This engine's own VMM "
                            f"mappings keep its weights valid; serving continues."
                        )
                        return
                    logger.critical(
                        f"[WeightCacheModelLoader] Weight cache daemon "
                        f"(pid={daemon_pid}) died while this engine holds its "
                        f"weights via CUDA IPC. The mapped weight pointers are "
                        f"now dangling; continuing would read freed GPU memory. "
                        f"Terminating this process."
                    )
                    os.kill(os.getpid(), signal.SIGKILL)
                    return

        threading.Thread(
            target=_watch, name="weight-cache-daemon-watchdog", daemon=True
        ).start()
        logger.info(
            f"[WeightCacheModelLoader] Started daemon-liveness watchdog for "
            f"pid={daemon_pid}"
        )

    @staticmethod
    def _rebuild_stale_views(model):
        """Rebuild tensor views that went stale after IPC weight replacement.

        RadixLinearAttention.conv_weights is a view of conv1d.weight created
        during __init__. After IPC mapping replaces conv1d.weight with a new
        tensor, the old view still points to meta-device storage. Recreate
        it from the now-valid parameter.
        """
        try:
            from sglang.srt.layers.radix_linear_attention import RadixLinearAttention
        except ImportError:
            return

        count = 0
        for _, module in model.named_modules():
            conv1d = getattr(module, "conv1d", None)
            attn = getattr(module, "attn", None)
            if conv1d is not None and isinstance(attn, RadixLinearAttention):
                if hasattr(conv1d, "weight") and conv1d.weight is not None:
                    attn.refresh_conv_weights(conv1d.weight)
                    if hasattr(conv1d, "bias") and conv1d.bias is not None:
                        attn.bias = conv1d.bias
                    count += 1

        if count > 0:
            logger.info(
                f"[WeightCacheModelLoader] Rebuilt {count} stale conv_weights views"
            )

    @staticmethod
    def _set_module_tensor(model, name, tensor, is_param=True, *, aiter_shuffled=False):
        """Replace or register a parameter/buffer in the model by its full dotted name.

        This is necessary because setting param.data on a meta-device tensor
        raises a type mismatch error (meta and CUDA tensors have incompatible
        dispatch keys). Instead, we walk the module tree and use setattr to
        replace the entire parameter/buffer object.

        If the attribute already exists as a parameter/buffer, it is replaced.
        If it doesn't exist (e.g. post-quantization params like weight_scale),
        it is registered as a new parameter or buffer.
        """
        parts = name.split(".")
        obj = model
        for part in parts[:-1]:
            obj = getattr(obj, part)
        leaf_name = parts[-1]
        if is_param:
            # requires_grad=False: the memory is shared with the daemon and must
            # be treated as read-only, and SGLang is inference-only, so autograd
            # must never write into it.
            new_param = nn.Parameter(tensor, requires_grad=False)
            if aiter_shuffled:
                new_param.is_shuffled = True
            setattr(obj, leaf_name, new_param)
        else:
            # register_buffer raises KeyError if the name already exists as a
            # parameter or plain attribute (not a buffer). This happens when
            # process_weights_after_loading converts a parameter to a buffer
            # (e.g. Mamba's A_log). Remove the old attribute first.
            if leaf_name in obj._parameters:
                del obj._parameters[leaf_name]
            elif hasattr(obj, leaf_name) and leaf_name not in obj._buffers:
                delattr(obj, leaf_name)
            obj.register_buffer(leaf_name, tensor)

    def _load_zero_copy_mode(
        self,
        model_config,
        device_config,
        entries,
        quant_config,
    ) -> nn.Module:
        """Zero-copy load: use the daemon's tensors as the model's weights.

        The model is initialized on the meta device (no memory allocation),
        then each parameter and buffer is replaced with, or registered as, the
        tensor imported through the selected transport. The engine and daemon
        share the same physical GPU memory.
        """
        from sglang.srt.model_loader.utils import set_default_torch_dtype

        # Initialize model on meta device to avoid any GPU/CPU memory allocation.
        # This creates the model structure with the correct parameter shapes/dtypes
        # but without allocating actual storage.
        with set_default_torch_dtype(model_config.dtype):
            with torch.device("meta"):
                model = _initialize_model(
                    model_config,
                    self.load_config,
                    quant_config,
                )

        # Build lookup dicts of existing parameter/buffer names in the
        # meta-device model. Post-quantization parameters (e.g. weight_scale
        # from FP8) are created by process_weights_after_loading, which the
        # daemon already ran. These params exist in the daemon's entries but
        # NOT in the meta-device model — we must register them as new attrs.
        # Use dicts (not sets) so we can do O(1) shape/dtype validation
        # without re-traversing the model tree on every lookup.
        # remove_duplicate=False mirrors the daemon's export (which keys tied
        # weights under every name) so a tied parameter is recognized under all
        # of its names here too.
        existing_params = {
            name: param
            for name, param in model.named_parameters(remove_duplicate=False)
        }
        existing_buffers = {name: buf for name, buf in model.named_buffers()}
        existing_names = set(existing_params) | set(existing_buffers)

        imported_refs = []
        imported_count = 0
        mismatched = []
        new_params_count = 0
        map_tic = time.perf_counter()

        # Iterate over ALL daemon entries (not just model params/buffers).
        # This ensures post-quantization parameters (weight_scale, etc.)
        # that were created by process_weights_after_loading are also mapped.
        for name, entry in entries.items():
            imported_tensor = self._transport_backend.import_tensor(entry)
            is_param = entry.get("is_param", True)

            if name in existing_names:
                # Existing parameter/buffer — validate shape/dtype
                if name in existing_params:
                    ref_param = existing_params[name]
                else:
                    ref_param = existing_buffers[name]
                if (
                    imported_tensor.shape != ref_param.shape
                    or imported_tensor.dtype != ref_param.dtype
                ):
                    mismatched.append(
                        f"  {name}: IPC={imported_tensor.shape}/{imported_tensor.dtype} "
                        f"vs model={ref_param.shape}/{ref_param.dtype}"
                    )
                    del imported_tensor
                    continue

            # Replace or register the tensor in the model
            self._set_module_tensor(
                model,
                name,
                imported_tensor,
                is_param=is_param,
                aiter_shuffled=entry.get("aiter_shuffled") is True,
            )
            imported_refs.append(imported_tensor)
            imported_count += 1

            if name not in existing_names:
                new_params_count += 1

        if mismatched:
            raise RuntimeError(
                f"[WeightCacheModelLoader] {len(mismatched)} tensor(s) have "
                f"shape/dtype mismatch between the IPC daemon and the "
                f"meta-initialized model. The quantization method passed the "
                f"IPC allowlist gate (check_ipc_quant_support), so this is NOT an "
                f"unsupported-quant case — it indicates the daemon's weight "
                f"fingerprint is incomplete or the daemon/client configs drifted "
                f"(a bug to fix), not merely uninitialized weights:\n"
                + "\n".join(mismatched)
            )

        # After mapping every daemon entry, any tensor still on the meta device
        # is one the daemon did NOT provide. Filling it with torch.empty() would
        # hand the model uninitialized GPU memory — silently producing wrong
        # output, the worst failure mode for a load path. Hard-error and list the
        # offenders instead.
        #
        # The daemon exports the full state_dict AND non-persistent buffers
        # (e.g. rotary embedding cos_sin_cache), so a correct setup leaves nothing
        # on meta here. A non-empty list means the daemon's export is incomplete,
        # or the model has a genuinely-recomputable buffer that must be recomputed
        # explicitly (not filled with garbage) — add that handling here if needed.
        still_on_meta_params = [
            name
            for name, param in model.named_parameters()
            if param.device.type == "meta"
        ]
        still_on_meta_buffers = [
            name for name, buf in model.named_buffers() if buf.device.type == "meta"
        ]

        if still_on_meta_params or still_on_meta_buffers:
            raise RuntimeError(
                f"[WeightCacheModelLoader] After IPC mapping, "
                f"{len(still_on_meta_params)} parameter(s) and "
                f"{len(still_on_meta_buffers)} buffer(s) remain on the meta device "
                f"— the daemon did not export them. Refusing to fill them with "
                f"uninitialized memory, which would silently produce wrong output. "
                f"This means the daemon's export is incomplete, or a recomputable "
                f"buffer needs explicit recompute logic here.\n"
                f"  params: {still_on_meta_params[:10]}"
                f"{'...' if len(still_on_meta_params) > 10 else ''}\n"
                f"  buffers: {still_on_meta_buffers[:10]}"
                f"{'...' if len(still_on_meta_buffers) > 10 else ''}"
            )

        map_elapsed = time.perf_counter() - map_tic

        # Keep the imported tensors referenced from the model. With torch_ipc
        # each one owns its IPC mapping, which GC would close; vmm_fd mappings
        # are owned by the transport backend kept below.
        if imported_refs:
            model._ipc_imported_tensors = imported_refs
        # Keep transport backend alive for the model lifetime (VMM backend owns
        # VA mappings that must stay mapped while tensors are in use). A tensor
        # can outlive the model object, so the mappings are not released with
        # the model: they stay until the process exits.
        model._weight_cache_transport_backend = self._transport_backend
        _LOADED_MODEL_TRANSPORTS.append(self._transport_backend)

        logger.info(
            f"[WeightCacheModelLoader] Zero-copy: mapped {imported_count} tensors "
            f"({new_params_count} new post-quant), time={map_elapsed:.3f}s"
        )

        return model

    def _connect_to_daemon(self, device_config):
        """Only a missing socket is a miss. Check ownership on both connections."""
        import socket as socket_mod

        if self.socket_path is None:
            device_uuid = current_platform.get_device_uuid(int(device_config.gpu_id))
            self.socket_path = get_socket_path(device_uuid)

        # Only connect to a real socket node owned by us: reject a symlink, a
        # plain file, or another user's socket planted at this /tmp path. An
        # absent socket means no daemon -> fall back to disk (return None).
        try:
            st = os.lstat(self.socket_path)
        except FileNotFoundError:
            logger.info(
                f"[WeightCacheModelLoader] Daemon socket not found at "
                f"{self.socket_path}."
            )
            return None
        if not stat.S_ISSOCK(st.st_mode) or st.st_uid != os.getuid():
            raise RuntimeError(
                f"[WeightCacheModelLoader] Refusing to connect: "
                f"{self.socket_path} is not a socket owned by this user."
            )

        sock = socket_mod.socket(socket_mod.AF_UNIX, socket_mod.SOCK_STREAM)
        try:
            sock.settimeout(30)
            sock.connect(self.socket_path)
        except FileNotFoundError:
            # Raced: socket removed between lstat and connect -> treat as absent.
            sock.close()
            return None
        except ConnectionRefusedError:
            sock.close()
            raise RuntimeError(
                f"[WeightCacheModelLoader] Daemon socket exists at "
                f"{self.socket_path} but refused the connection. The daemon may "
                f"have crashed after creating the socket. Check daemon logs."
            )
        except Exception as e:
            sock.close()
            raise RuntimeError(
                f"[WeightCacheModelLoader] Failed to connect to daemon at "
                f"{self.socket_path}: {e}"
            ) from e

        return sock

    @staticmethod
    def _request(sock, spec, *, announced, transport, version=None):
        """Validate the peer and its spec before any mapping or fd import."""
        config = msgspec.to_builtins(spec)
        send_msg(
            sock,
            {
                "type": "lookup" if version is None else "fetch_state",
                "protocol_version": PROTOCOL_VERSION,
                "config": config,
                "version": version,
            },
        )
        result = recv_msg(sock)
        status = result.get("status")
        if status not in ("ok", "mismatch"):
            raise RuntimeError(f"Daemon error: {result.get('message')}")
        remote = result["daemon_config" if status == "mismatch" else "config"]
        mismatches = load_spec_mismatches(remote, config)
        if status == "mismatch" or mismatches:
            raise RuntimeError(
                f"Daemon config mismatch, field: (daemon, engine): {mismatches}"
            )

        served = result["transport_backend"]
        check_served_transport(transport, served)
        if announced is not None and announced != served:
            raise RuntimeError(
                f"Weight cache daemon announced {announced!r} but served {served!r}."
            )
        if (
            announced is None
            and served == VMM_FD_BACKEND
            and not spec.quant_method
            and current_platform.is_rocm()
        ):
            raise RuntimeError(
                "HIP vmm_fd requires a daemon that advertises its transport "
                "to verify the unquantized weight layout. Upgrade the daemon."
            )
        check_hip_vmm_support(served, spec.quant_method)
        return result

    def _lookup(self, model_config, device_config):
        from .schema import SnapshotManifest

        # Unsupported quantization is a hard error even on a cache miss.
        method, config = resolve_cache_quantization(model_config)
        check_ipc_quant_support(method, config, where="client")
        sock = self._connect_to_daemon(device_config)
        if sock is None:
            return None
        with sock:
            announced = handshake_with_daemon(sock)
            spec = build_load_spec(
                model_config,
                checkpoint_id=path_checkpoint_id(),
                device=device_config.device,
                draft_model_idx=self.load_config.draft_model_idx,
            )
            reply = self._request(
                sock, spec, announced=announced, transport=self.weight_cache_transport
            )
        version = reply.get("version")
        if not isinstance(version, str) or not version:
            raise RuntimeError("Weight cache lookup returned no publication version")
        backend = reply["transport_backend"]
        if reply.get("manifest") is not None:
            manifest = msgspec.msgpack.decode(reply["manifest"], type=SnapshotManifest)
            if (
                manifest.version != version
                or manifest.spec_digest != spec.digest()
                or manifest.source["transport_backend"] != backend
            ):
                raise RuntimeError(
                    "IPC manifest does not match the selected publication"
                )
        return spec, version, backend

    @staticmethod
    def _agree(group, selection=None, error=None):
        """Prevent a partial miss or failed transfer from splitting the load group."""
        if group is None or group.world_size == 1:
            return
        peers = group.all_gather_object((selection, error))
        for rank, (_, failure) in zip(group.ranks, peers):
            if failure is not None:
                raise RuntimeError(
                    f"Weight cache load failed on rank {rank}: {failure}"
                )
        if any(other != selection for other, _ in peers):
            raise RuntimeError("Ranks disagree on the weight cache publication")

    def _fetch_from_cache(self, model_config, device_config):
        """Only a unanimous miss at lookup may fall back to the checkpoint."""
        from .utils import resolve_load_group

        group = resolve_load_group(self.load_config.load_group)
        try:
            lookup = self._lookup(model_config, device_config)
            selected = None
            if lookup is not None:
                spec, version, backend = lookup
                selected = (spec.digest(include_rank=False), version, backend)
        except Exception as exc:
            self._agree(group, error=repr(exc))
            raise

        # Each daemon serves one connection at a time. Release the lookup
        # socket before waiting for peers so concurrent engines cannot deadlock.
        self._agree(
            group, (selected, self.weight_cache_mode, self._fallback_load_format)
        )
        if lookup is None:
            return None

        try:
            quant_config = self.model_quant_config(model_config)
            result, receiver, nbytes = self._fetch_state(device_config, *lookup)
        except Exception as exc:
            self._agree(group, error=repr(exc))
            raise
        try:
            # Model constructors can run collectives. A peer that failed to
            # receive its handles cannot join them.
            self._agree(group)
        except BaseException:
            receiver.close()
            raise
        self._transport_backend = receiver
        return result, quant_config, nbytes

    def _fetch_state(self, device_config, spec, version, backend):
        sock = self._connect_to_daemon(device_config)
        if sock is None:
            raise RuntimeError("Weight cache daemon disappeared after lookup")
        with sock:
            announced = handshake_with_daemon(sock, expected_publication=version)
            result = self._request(
                sock, spec, announced=announced, transport=backend, version=version
            )
            if not isinstance(result.get("entries"), dict):
                raise RuntimeError("Invalid weight cache entries")
            nbytes = result.get("preloaded_weights_bytes")
            if nbytes is None:
                nbytes = 0
            if type(nbytes) is not int or nbytes < 0:
                raise RuntimeError(f"Invalid preloaded_weights_bytes={nbytes!r}")
            receiver = get_client_transport_backend(backend)
            try:
                result = receiver.recv_fetch_state_response(sock, result)
            except BaseException:
                receiver.close()
                raise
        return result, receiver, nbytes

    def _fallback_load(self, model_config, device_config) -> nn.Module:
        """Fall back to DefaultModelLoader for disk-based loading."""
        from sglang.srt.configs.load_config import LoadConfig
        from sglang.srt.model_loader.loader import DefaultModelLoader

        fallback_config = LoadConfig(
            load_format=self._fallback_load_format,
            download_dir=self.load_config.download_dir,
            model_loader_extra_config=self.load_config.model_loader_extra_config,
            tp_rank=self.load_config.tp_rank,
            load_group=self.load_config.load_group,
        )
        loader_cls = self._fallback_loader_cls or DefaultModelLoader
        fallback = loader_cls(fallback_config)
        return fallback.load_model(
            model_config=model_config, device_config=device_config
        )

    def download_model(self, model_config) -> None:
        """No-op: daemon handles its own model downloading."""
        pass
