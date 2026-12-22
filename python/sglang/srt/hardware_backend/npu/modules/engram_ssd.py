"""MemFabric-backed external Engram parameters for A5."""

from contextlib import contextmanager

import torch
from torch import nn

from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
from sglang.srt.hardware_backend.npu import offload_backend


def _offload():
    from memfabric_hybrid import ssd_offload

    return ssd_offload


def has_ssd_session() -> bool:
    try:
        return _offload().has_session()
    except ImportError:
        return False


@contextmanager
def ssd_error_scope():
    """Collect graph status events for this batch, including multiple replays."""
    try:
        offload = _offload()
    except ImportError:
        yield []
        return
    with offload.error_scope() as checks:
        yield checks


def check_ssd_errors():
    try:
        offload = _offload()
    except ImportError:
        return
    offload.check_errors()


def close_ssd_session():
    try:
        _offload().close_session()
    except ImportError:
        pass


class NpuEngramExternalBackend(offload_backend.OffloadErrorBackend):
    def __init__(self, layout, dim, layer_id, storage=None):
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
        from sglang.srt.runtime_context import get_exec, get_parallel

        parallel = get_parallel()
        if not is_npu_arch35() or any(
            getattr(parallel, k) != 1 for k in ("dp_size", "pp_size", "nnodes")
        ):
            raise ValueError("SSD Engram requires an Ascend A5 NPU and DP=PP=nnodes=1")
        config = get_exec().offload.engram_config.external
        if config is None:
            raise ValueError("External Engram requires external settings")
        try:
            ssd_offload = _offload()
        except ImportError as exc:
            raise ImportError(
                "External Engram requires a MemFabric build with ssd_offload and MFlashKV"
            ) from exc
        self._session = ssd_offload.open_session(
            config.table, rank=parallel.tp_rank, size=parallel.tp_size
        )
        self._dim = dim
        self._rows = layout.num_embeddings[layout.layer_ids.index(layer_id)]
        self._dtype = torch.int8 if storage is not None else torch.float8_e4m3fn
        tag = "int8" if storage is not None else "fp8_e4m3fn"
        self._table = self._session.table(
            layer_id, rows=self._rows, width=dim, dtype=tag
        )
        if (
            self._table.row_start != 0
            or self._table.total_rows != self._rows
            or self._table.width != dim
            or self._table.dtype != tag
        ):
            raise ValueError("SSD manifest table does not match the Engram layout")
        self._scale = None
        self._codes_loaded = self._finalized = False
        self._scales_preloaded = self._table.scales_loaded
        self._scales_loaded = self._scales_preloaded
        offload_backend.set_active_backend(self)

    def error_scope(self):
        return ssd_error_scope()

    def check_errors(self):
        check_ssd_errors()

    @property
    def scales_preloaded(self) -> bool:
        return self._scales_preloaded

    def install_params(self, embed):
        embed._derived_weight_cache_error = (
            "SSD Engram weights are immutable; restart to change the manifest"
        )
        embed.rows, embed.row_start = self._rows, self._table.row_start
        embed.weight = nn.Parameter(
            torch.empty(self._rows, self._dim, dtype=self._dtype, device="meta"),
            requires_grad=False,
        )
        embed.weight.weight_loader = self._load_weight_rows
        embed.scale = nn.Parameter(
            torch.empty(
                self._rows,
                (self._dim + FP8_BLOCK_SIZE - 1) // FP8_BLOCK_SIZE,
                dtype=torch.float8_e8m0fnu,
                device="meta",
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
        if not self._table.scales_loaded:
            if scales.device != self._session.device:
                scales = scales.to(self._session.device)
            self._table.bind_scales(scales.contiguous())
        self._scales_loaded = True

    def finish_load(self, label):
        if not self._codes_loaded or not self._scales_loaded:
            raise RuntimeError(
                f"SSD Engram {label}: checkpoint metadata/scales are incomplete"
            )
        self._finalized = True

    def gather(self, indices):
        if not self._finalized:
            raise RuntimeError("SSD Engram finish_load must run before gather")
        return self._table.lookup(indices)
