"""Runner-owned monitor execution and compact forward results."""

from __future__ import annotations

import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import TYPE_CHECKING, Mapping, Sequence

import torch

from sglang.srt.activation_monitors.base import (
    ActivationMonitor,
    ModelIdentity,
    MonitorAllocation,
    MonitorStep,
    TapSpec,
)
from sglang.srt.activation_monitors.factory import load_monitors
from sglang.srt.activation_monitors.output import DeviceMonitorOutput
from sglang.srt.layers.aux_hidden_states import ResidualCaptureModel
from sglang.srt.layers.dp_attention import get_cuda_graph_max_batch_size
from sglang.srt.runtime_context import (
    get_exec,
    get_observability,
    get_parallel,
    get_schedule,
    max_speculative_num_draft_tokens,
)
from sglang.srt.utils.common import ceil_align, find_local_repo_dir

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig


def notify_sidecar_lifecycle(reqs, reason=None):
    # A sidecar binding exists only once its module is imported; skip the
    # config lookup and import on every output step when no sidecar runs.
    binding = sys.modules.get("sglang.srt.activation_monitors.sidecar_binding")
    if binding is not None:
        binding.notify_lifecycle(reqs, reason)


def notify_sidecar_decode_admitted(req):
    binding = sys.modules.get("sglang.srt.activation_monitors.sidecar_binding")
    if binding is not None:
        binding.notify_decode_admitted(req)


class MonitorRuntime:
    def __init__(
        self,
        *,
        monitors: Sequence[ActivationMonitor],
        tap_specs: Mapping[str, TapSpec],
        model_id: str,
        model_revision: str,
        allocation: MonitorAllocation,
        sidecar=None,
    ):
        self.monitors = monitors
        self._by_tap = defaultdict(list)
        self._columns = []
        offset = 0
        canonical_model_id = model_id
        for monitor in monitors:
            expected_model = monitor.identity.model
            if expected_model is not None and not _matches_model(
                expected_model, model_id, model_revision
            ):
                raise ValueError(
                    f"Monitor {monitor.name!r} requires model "
                    f"{expected_model.id}@{expected_model.revision}, "
                    f"got {model_id}@{model_revision}"
                )
            if expected_model is not None and expected_model.id is not None:
                canonical_model_id = expected_model.id
            for tap_id in monitor.tap_ids:
                if tap_id not in tap_specs:
                    raise ValueError(f"Unknown activation tap: {tap_id!r}")
                self._by_tap[tap_id].append(monitor)
            monitor.allocate(allocation)
            self._columns.append(slice(offset, offset + len(monitor.output_specs)))
            offset += len(monitor.output_specs)
        self.sidecar = sidecar
        if self.sidecar is not None:
            for tap_id in self.sidecar.tap_ids:
                self._by_tap[tap_id]
        self.tap_ids = tuple(self._by_tap)
        self.descriptors = tuple((m.name, m.output_specs) for m in monitors)
        self._width = offset
        self._device = allocation.device
        self._max_rows = allocation.max_rows
        self._deliver_scores = allocation.tp_rank == 0
        self._buffers = self._allocate(self._max_rows)
        self._real_rows = torch.zeros((), dtype=torch.int64, device=self._device)
        self.identity = self._fingerprint(
            tap_specs, canonical_model_id, model_revision, allocation.tp_size
        )

    def _allocate(self, rows):
        return (
            torch.empty((rows, self._width), dtype=torch.float32, device=self._device),
            torch.empty(
                (rows, len(self.monitors)), dtype=torch.bool, device=self._device
            ),
            torch.arange(rows, device=self._device),
        )

    def _storage(self, rows):
        if rows > self._max_rows:
            raise RuntimeError("Monitor rows exceed the allocated capacity")
        return self._buffers

    @property
    def token_metadata_bytes(self) -> int:
        return 16 if self.sidecar is not None else 0

    def bind_cache(self, kv_pool, request_pool, storage=None, runner_ids=None) -> None:
        if self.sidecar is not None:
            self.sidecar.bind_cache(kv_pool, request_pool, storage, runner_ids)

    def prepare(self, forward_batch) -> None:
        rows = forward_batch.input_ids.numel()
        self._storage(rows)
        self._real_rows.fill_(rows)
        if self.sidecar is not None:
            self.sidecar.prepare(forward_batch)

    def on_tap(self, tap_id: str, hidden: torch.Tensor) -> None:
        if self.sidecar is not None:
            self.sidecar.on_tap(tap_id, hidden)
        for monitor in self._by_tap.get(tap_id, ()):
            monitor.on_tap(tap_id, hidden)

    def run(self, rows: int) -> None:
        scores, available, indices = self._storage(rows)
        valid_rows = indices[:rows] < self._real_rows
        available[:rows].zero_()
        for i, (monitor, columns) in enumerate(zip(self.monitors, self._columns)):
            monitor.run(
                MonitorStep(
                    valid_rows=valid_rows,
                    out=scores[:rows, columns],
                    out_valid=available[:rows, i],
                )
            )

    def result(self, forward_batch):
        output = self._score_result(forward_batch)
        return (
            self.sidecar.result(forward_batch, output)
            if self.sidecar is not None
            else output
        )

    def _score_result(self, forward_batch):
        """Delivery opt-out does not skip monitor computation."""
        if (
            not self.monitors
            or not self._deliver_scores
            or not forward_batch.return_activation_monitors
        ):
            return None
        rows = forward_batch.input_ids.numel()
        scores, available, _ = self._storage(rows)
        if forward_batch.forward_mode.is_target_verify():
            scores = scores[:rows].clone()
            available = available[:rows].clone()
        elif forward_batch.forward_mode.is_decode() or rows == 0:
            scores = scores[: forward_batch.batch_size].clone()
            available = available[: forward_batch.batch_size].clone()
        else:
            indices = forward_batch.extend_seq_lens.cumsum(0) - 1
            scores = scores.index_select(0, indices)
            available = available.index_select(0, indices)
        return DeviceMonitorOutput(
            scores=scores, valid=available, descriptors=self.descriptors
        )

    def _fingerprint(self, tap_specs, model_id, model_revision, tp_size):
        payload = {
            "version": 1,
            "model": [model_id, model_revision],
            "tp_size": tp_size,
            "monitors": [
                {
                    "name": monitor.name,
                    "identity": [
                        monitor.identity.implementation,
                        monitor.identity.implementation_version,
                        monitor.identity.weights_digest,
                        monitor.identity.config_digest,
                    ],
                    "outputs": [[o.name, o.score_type] for o in monitor.output_specs],
                    "taps": [
                        [
                            spec.tap_id,
                            spec.layer_id,
                            spec.location,
                            spec.representation,
                            spec.token_shape,
                            str(spec.dtype),
                            spec.tp_layout,
                            spec.feature_order,
                        ]
                        for tap_id in monitor.tap_ids
                        for spec in [tap_specs[tap_id]]
                    ],
                }
                for monitor in self.monitors
            ],
        }
        return hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest()


def _matches_model(expected: ModelIdentity, model_id: str, revision: str) -> bool:
    if expected.revision is not None and expected.revision != revision:
        return False
    if expected.id is None or expected.id == model_id:
        return True
    if not Path(model_id).is_dir():
        return False
    snapshot = find_local_repo_dir(expected.id, revision)
    return snapshot is not None and Path(model_id).resolve() == Path(snapshot).resolve()


class ResidualProbeCapture:
    """Bind compact probe projections to the speculative hidden-capture contract."""

    def __init__(self, runtime: MonitorRuntime, tap_specs: Mapping[str, TapSpec]):
        self.runtime = runtime
        self.tap_specs = tap_specs
        self.capture_layers = {
            tap_specs[tap_id].layer_id: tap_id for tap_id in runtime.tap_ids
        }

    def capture(self, layer_id: int, hidden: torch.Tensor) -> None:
        tap_id = self.capture_layers[layer_id]
        spec = self.tap_specs[tap_id]
        if hidden.shape[1:] != spec.token_shape or hidden.dtype != spec.dtype:
            raise ValueError(f"Residual capture does not match declared tap {tap_id!r}")
        self.runtime.on_tap(tap_id, hidden)

    def finish(self, rows: int) -> None:
        self.runtime.run(rows)


def residual_tap_specs(model: ResidualCaptureModel, dtype: torch.dtype):
    count = model.config.num_hidden_layers
    return {
        tap_id: TapSpec(
            tap_id=tap_id,
            layer_id=i,
            location="layer_input" if i < count else "before_final_norm",
            representation="residual",
            token_shape=layout.token_shape,
            dtype=layout.dtype,
            feature_order=layout.feature_order,
        )
        for i in range(count + 1)
        for layout in [model.get_residual_capture_layout(i, dtype)]
        for tap_id in [f"layer.{i}.input" if i < count else "model.final_residual"]
    }


def create_monitor_runtime(
    *,
    model,
    model_config: ModelConfig,
    dtype: torch.dtype,
    device: torch.device,
) -> MonitorRuntime:
    config = get_observability().activation_monitors
    monitors = load_monitors(config or [])
    if not isinstance(model, ResidualCaptureModel):
        raise ValueError(f"{type(model).__name__} does not support residual capture")
    tap_specs = residual_tap_specs(model, dtype)
    revision = (
        getattr(model_config.hf_config, "_commit_hash", None) or model_config.revision
    )
    if not revision:
        raise ValueError("Activation monitors require a pinned model revision")
    graph = get_exec().graph.cuda_graph_config
    verify_width = max_speculative_num_draft_tokens() or 1
    capture_rows = [
        *(n * verify_width for n in (graph.decode.bs or ())),
        *(get_cuda_graph_max_batch_size(n) for n in (graph.prefill.bs or ())),
    ]
    schedule = get_schedule()
    chunk_size = schedule.chunked_prefill_size or 0
    parallel = get_parallel()
    max_rows = ceil_align(
        max(
            schedule.max_prefill_tokens,
            chunk_size,
            model_config.context_len if chunk_size <= 0 else 0,
            # resolve_max_num_reqs caps its automatic request count at 4096.
            (schedule.max_running_requests or 4096) * verify_width,
            (graph.decode.max_bs or 1) * verify_width,
            graph.prefill.max_bs or 1,
            *capture_rows,
        ),
        parallel.attn_tp_size,
    )
    allocation = MonitorAllocation(
        max_rows=max_rows,
        device=device,
        tap_specs=tap_specs,
        tp_rank=parallel.attn_tp_rank,
        tp_size=parallel.attn_tp_size,
    )
    sidecar = None
    if get_observability().activation_monitor_sidecar_probes:
        from sglang.srt.activation_monitors.sidecar_binding import SidecarBinding

        sidecar = SidecarBinding(allocation, model_config, revision)
    runtime = MonitorRuntime(
        monitors=monitors,
        tap_specs=tap_specs,
        model_id=model_config.model_path,
        model_revision=revision,
        allocation=allocation,
        sidecar=sidecar,
    )
    model.set_aux_hidden_state_consumer(ResidualProbeCapture(runtime, tap_specs))
    if getattr(model, "_derived_weight_cache_error", None) is None:
        model._derived_weight_cache_error = (
            "Online weight updates are not supported with activation monitors. "
            "Restart with a monitor qualified for the new model checkpoint."
        )
    return runtime
