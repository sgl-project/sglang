"""Read-only SSD codes and device-resident E8M0 scales for A5 Engram."""

import atexit
import json
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path

import torch
from torch import nn

from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE

_SESSION = None
_ERROR_CHECKS = ContextVar("engram_ssd_error_checks", default=None)


def has_ssd_session() -> bool:
    return _SESSION is not None


@contextmanager
def ssd_error_scope():
    """Collect graph status events for this batch, including multiple replays."""
    checks = []
    token = _ERROR_CHECKS.set(checks)
    try:
        yield checks
    finally:
        _ERROR_CHECKS.reset(token)


def check_ssd_errors():
    if _SESSION is not None:
        checks = _ERROR_CHECKS.get()
        if checks is None:
            _SESSION.check()
        else:
            checks.append(_SESSION.check_async())


def close_ssd_session():
    global _SESSION
    if _SESSION is not None:
        _SESSION.close()
        _SESSION = None


def _select_connection(path, parallel):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    if "workers" not in config:
        if parallel.tp_size != 1:
            raise ValueError(
                "Multiple TP workers require distinct SSD connection entries"
            )
        return config
    workers = config["workers"]
    if config.get("format") != "engram_ssd_connections_v1" or not isinstance(
        workers, list
    ):
        raise ValueError("Invalid SSD worker connection manifest")
    if any(
        not isinstance(worker, dict)
        or type(worker.get("tp_rank")) is not int
        or type(worker.get("physical_device")) is not int
        or not isinstance(worker.get("endpoint"), str)
        or not worker["endpoint"].strip()
        for worker in workers
    ):
        raise ValueError("Invalid SSD worker rank, endpoint or physical device")
    if len(workers) != parallel.tp_size or {w["tp_rank"] for w in workers} != set(
        range(parallel.tp_size)
    ):
        raise ValueError("SSD connections must cover each TP rank exactly once")
    for key in ("endpoint", "physical_device"):
        if len({w[key] for w in workers}) != len(workers):
            raise ValueError(f"SSD workers must not share {key}")
    selected = next(w for w in workers if w["tp_rank"] == parallel.tp_rank)
    result = {k: v for k, v in config.items() if k not in ("format", "workers")}
    result.update({k: v for k, v in selected.items() if k != "tp_rank"})
    return result


class NpuEngramSsdBackend:
    def __init__(self, layout, dim, layer_id, storage=None):
        global _SESSION
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
        from sglang.srt.runtime_context import get_exec, get_parallel

        parallel = get_parallel()
        if not is_npu_arch35() or any(
            getattr(parallel, k) != 1 for k in ("dp_size", "pp_size", "nnodes")
        ):
            raise ValueError("SSD Engram requires A5 and DP=PP=nnodes=1")
        config = get_exec().offload.engram_config.ssd
        manifest = json.loads(Path(config.manifest).read_text(encoding="utf-8"))
        if (
            manifest.get("format") != "engram_raw_v1"
            or manifest.get("model_revision") != config.model_revision
        ):
            raise ValueError("SSD manifest format/model_revision mismatch")
        entries = manifest["tables"]
        ids = [t["layer_id"] for t in entries]
        if len(set(ids)) != len(ids) or set(ids) != set(layout.layer_ids):
            raise ValueError(
                "SSD manifest must contain exactly one table per Engram layer"
            )
        table = next(t for t in entries if t["layer_id"] == layer_id)
        self._dim = dim
        self._rows = layout.num_embeddings[layout.layer_ids.index(layer_id)]
        self._dtype = torch.int8 if storage is not None else torch.float8_e4m3fn
        tag = "int8" if storage is not None else "fp8_e4m3fn"
        if (table["rows"], table["row_bytes"], table["dtype"]) != (
            self._rows,
            dim,
            tag,
        ) or dim % FP8_BLOCK_SIZE:
            raise ValueError("SSD table shape/dtype does not match the model")
        if _SESSION is None:
            try:
                from memfabric_hybrid.ssd_offload import SsdSession
            except ImportError as exc:
                raise ImportError(
                    "SSD Engram requires a MemFabric build with ssd_offload and MFlashKV"
                ) from exc

            _SESSION = SsdSession(_select_connection(config.connection, parallel))
            atexit.register(close_ssd_session)
        self._table = _SESSION.table(table["offset_bytes"], self._rows, dim)
        self._scale = None
        self._codes_loaded = self._scales_loaded = self._finalized = False

    def install_params(self, embed):
        embed._derived_weight_cache_error = (
            "SSD Engram weights are immutable; restart to change the manifest"
        )
        embed.rows, embed.row_start = self._rows, 0
        embed.weight = nn.Parameter(
            torch.empty(self._rows, self._dim, dtype=self._dtype, device="meta"),
            requires_grad=False,
        )
        embed.weight.weight_loader = self._load_weight_rows
        embed.scale = nn.Parameter(
            torch.empty(
                self._rows,
                self._dim // FP8_BLOCK_SIZE,
                dtype=torch.float8_e8m0fnu,
                device=_SESSION.device,
            ),
            requires_grad=False,
        )
        embed.scale.weight_loader = self._load_scale_rows
        self._scale = embed.scale

    def _load_weight_rows(self, param, weight):
        if self._finalized:
            raise RuntimeError("SSD Engram cannot update weights online")
        if (
            tuple(weight.shape) != (self._rows, self._dim)
            or weight.dtype != self._dtype
        ):
            raise ValueError("SSD manifest does not match checkpoint codes shape/dtype")
        # The codes already reside on SSD; keep the placeholder on meta.
        self._codes_loaded = True

    def _load_scale_rows(self, param, scales):
        if self._finalized:
            raise RuntimeError("SSD Engram cannot update scales online")
        if tuple(scales.shape) != tuple(param.shape) or scales.dtype not in (
            torch.uint8,
            torch.float8_e8m0fnu,
        ):
            raise ValueError("SSD Engram requires matching E8M0 scales")
        param.data.view(torch.uint8).copy_(scales.view(torch.uint8))
        self._scales_loaded = True

    def finish_load(self, label):
        if not self._codes_loaded or not self._scales_loaded:
            raise RuntimeError(
                f"SSD Engram {label}: checkpoint metadata/scales are incomplete"
            )
        self._finalized = True

    def gather(self, indices):
        from sglang.srt.layers.engram import _e8m0_to_float

        if not self._finalized:
            raise RuntimeError("SSD Engram finish_load must run before gather")
        if indices.dtype != torch.int64 or indices.device != _SESSION.device:
            raise ValueError("SSD Engram indices must be int64 on the session device")
        if indices.numel() == 0:
            return torch.empty(
                (*indices.shape, self._dim), dtype=torch.bfloat16, device=indices.device
            )
        parts = []
        for ids in indices.reshape(-1).split(_SESSION.capacity):
            raw = self._table.gather(ids)
            rows = raw.view(self._dtype).float().unflatten(-1, (-1, FP8_BLOCK_SIZE))
            scale = _e8m0_to_float(self._scale.view(torch.uint8)[ids]).unsqueeze(-1)
            parts.append((rows * scale).flatten(-2).to(torch.bfloat16))
        output = parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)
        return output.reshape(*indices.shape, self._dim)
