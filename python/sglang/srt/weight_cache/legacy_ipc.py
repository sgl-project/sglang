# SPDX-License-Identifier: Apache-2.0
"""Import a legacy named-tensor publication after collective discovery."""

import logging
import os
import signal
import sys
import threading
import time
from typing import List, Optional

import torch
import torch.nn as nn

from sglang.srt.model_loader.loader import _initialize_model
from sglang.srt.model_loader.utils import set_default_torch_dtype

from .coordinator import sync_result
from .transport import TORCH_IPC_BACKEND, WeightCacheTransportBackend
from .utils import daemon_alive

logger = logging.getLogger(__name__)


# How often the client polls the serving daemon's PID for liveness.
_DAEMON_LIVENESS_POLL_INTERVAL = 5.0


# Keep transport backends that may have produced tensors until process exit.
# For vmm_fd, a mapping keeps the daemon's memory alive, but the imported tensors
# sit on non-owning storages and a parameter or view can outlive the model
# object, so a loaded model's mappings must never be unmapped while this process
# runs. Keeping the backends here keeps the owner of those mappings reachable;
# nothing unmaps them on garbage collection, and the driver releases this
# process's mappings and address reservation when it exits.
_LOADED_MODEL_TRANSPORTS: List[WeightCacheTransportBackend] = []


def start_daemon_liveness_watchdog(
    daemon_pid: Optional[int], *, fatal: bool = True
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
    # Snapshot and legacy clients both report their actual owner here.
    if recorder := sys.modules.get("sglang_live_update.recorder"):
        recorder.record_weight_peer(daemon_pid)

    if not daemon_pid or daemon_pid <= 0:
        logger.warning(
            "[weight_cache] Daemon did not report a PID; skipping the "
            "daemon-liveness watchdog. A daemon crash will not be detected."
        )
        return

    def _watch() -> None:
        while True:
            time.sleep(_DAEMON_LIVENESS_POLL_INTERVAL)
            if not daemon_alive(daemon_pid):
                if not fatal:
                    logger.warning(
                        f"[weight_cache] Weight cache daemon "
                        f"(pid={daemon_pid}) exited. This engine's own VMM "
                        f"mappings keep its weights valid; serving continues."
                    )
                    return
                logger.critical(
                    f"[weight_cache] Weight cache daemon "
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
    logger.info(f"[weight_cache] Started daemon-liveness watchdog for pid={daemon_pid}")


class LegacyIpcReader:
    """One local daemon hit. No source selection or checkpoint fallback."""

    def __init__(self, load_config, backend, fetch, discovery_key: bytes):
        self.load_config = load_config
        self._transport_backend = backend
        self._fetch = fetch
        self.discovery_key = discovery_key

    def close(self):
        """Release a rejected attachment unless model views may have escaped."""
        if self._transport_backend not in _LOADED_MODEL_TRANSPORTS:
            self._transport_backend.close()

    def install(self, *, model_config, group):
        tic = time.perf_counter()
        try:
            # Finish receiving and checking the entries on every rank before
            # constructors can enter collectives.
            with sync_result(group=group):
                data, nbytes, quant_config = self._prepare_install(
                    model_config, self._fetch()
                )
            with set_default_torch_dtype(model_config.dtype), torch.device("meta"):
                model = _initialize_model(model_config, self.load_config, quant_config)
            with sync_result(group=group):
                model = self._install_from_cache(model, data, tic)
            return model, nbytes
        except BaseException:
            self.close()
            raise

    def _prepare_install(self, model_config, cache_data):
        from sglang.srt.model_loader.loader import _get_quantization_config

        # Older daemons omit this field. No correction is needed in that case.
        nbytes = cache_data.get("preloaded_weights_bytes")
        if nbytes is None:
            nbytes = 0
        if type(nbytes) is not int or nbytes < 0:
            raise RuntimeError(
                "[weight_cache] Daemon returned invalid weight-memory "
                f"metadata: preloaded_weights_bytes={nbytes!r}"
            )
        if not isinstance(cache_data.get("entries"), dict):
            raise RuntimeError("Invalid weight cache entries")
        quant_config = _get_quantization_config(model_config, self.load_config)
        return cache_data, nbytes, quant_config

    def _install_from_cache(self, model, cache_data, tic):
        self._bind_entries(model, cache_data["entries"])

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
        start_daemon_liveness_watchdog(
            cache_data.get("pid"),
            fatal=self._transport_backend.name == TORCH_IPC_BACKEND,
        )

        logger.info(
            f"[weight_cache] Loaded model via IPC "
            f"(mode={self.load_config.weight_cache_mode}), "
            f"total={time.perf_counter() - tic:.2f}s"
        )

        return model.eval()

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
            logger.info(f"[weight_cache] Rebuilt {count} stale conv_weights views")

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

    def _bind_entries(self, model: nn.Module, entries) -> nn.Module:
        """Bind the daemon's tensors to a meta model and check every parameter and buffer."""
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

        # Importing can expose a tensor to the exception traceback or model
        # hooks even if installation subsequently fails.
        if entries:
            _LOADED_MODEL_TRANSPORTS.append(self._transport_backend)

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
                f"[weight_cache] {len(mismatched)} tensor(s) have "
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
                f"[weight_cache] After IPC mapping, "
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

        logger.info(
            f"[weight_cache] Zero-copy: mapped {imported_count} tensors "
            f"({new_params_count} new post-quant), time={map_elapsed:.3f}s"
        )

        return model
