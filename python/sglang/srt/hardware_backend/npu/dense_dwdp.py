"""HCCL weight prefetch for Kimi-K3 shared experts."""

import torch

from sglang.srt.distributed.utils import all_gather_single
from sglang.srt.layers.communication.dense_dwdp.manager import DwdpWeights
from sglang.srt.layers.communication.dense_dwdp.store import ShardStore
from sglang.srt.layers.quantization.modelslim.modelslim import ModelSlimLinearMethod
from sglang.srt.layers.quantization.modelslim.schemes.modelslim_mxfp8 import (
    ModelSlimMXFP8Scheme,
)
from sglang.srt.layers.quantization.modelslim.schemes.modelslim_w8a8_int8 import (
    ModelSlimW8A8Int8,
)


class NpuShardStore(ShardStore):
    """Gather directly into each slot except for column-split down projections."""

    def _allocate_shard(self, numel: int) -> None:
        self.shard = self.slots.new_empty(numel)

    def copy_unit(self, u: int, stream: torch.Stream) -> None:
        layout = self.layouts[u]
        n = layout.group_size
        # SlotPrefetcher has made its stream current. The synchronous c10d
        # API queues a wait there for HCCL before the slot-ready event.
        # Gather down_proj first. Its TP layout needs a transpose, for which
        # the yet-unfilled gate_up region of this slot is twice as large.
        for i in reversed(range(len(layout.pieces))):
            piece = layout.pieces[i]
            src = self._piece(u, i)
            dst = self.param_view(u, piece.param)
            # Transport the FP8 payload bit-for-bit, including the local
            # reorder, without depending on HCCL support for float8.
            if src.dtype == torch.float8_e4m3fn:
                src, dst = src.view(torch.uint8), dst.view(torch.uint8)
            if layout.specs[piece.param].row_blocks:
                # Gate and up are separate row blocks, each in rank order.
                start = layout.first_row(piece, 0)
                out = dst.narrow(0, start, n * piece.rows)
                all_gather_single(out, src, group=self.group)
            else:
                # TP-compatible down_proj stores columns per rank. HCCL
                # concatenates rows, so restore [rows, rank, cols] locally.
                gate_up = self.param_view(u, 0).view(src.dtype)
                tmp = gate_up.view(-1)[: dst.numel()].view(n * piece.rows, piece.cols)
                all_gather_single(tmp, src, group=self.group)
                dst.view(piece.rows, n, piece.cols).copy_(
                    tmp.view(n, piece.rows, piece.cols).transpose(0, 1)
                )


def _materialize_scales(proj, device, *, source=None):
    """Keep the ModelSlim parameter types and loaders when leaving meta."""
    for name in ("weight_scale", "weight_offset"):
        meta = getattr(proj, name, None)
        if meta is None:
            continue
        full = getattr(source, name) if source is not None else None
        if full is not None and full.shape == meta.shape:
            # Per-channel down-projection scales are replicated across TP.
            setattr(proj, name, torch.nn.Parameter(full.data, requires_grad=False))
            continue
        dims = {"output_dim": meta.output_dim}
        if hasattr(meta, "input_dim"):
            dims["input_dim"] = meta.input_dim
        param = type(meta)(
            data=torch.empty_like(meta, device=device),
            weight_loader=meta.weight_loader,
            **dims,
        )
        setattr(proj, name, param)
        if full is not None:
            param.weight_loader(param, full.data)


class _DwdpModelSlimLinearMethod(ModelSlimLinearMethod):
    def __init__(self, config, tp_proj):
        super().__init__(config)
        self.tp_proj = tp_proj

    def process_weights_after_loading(self, layer):
        # The unregistered TP MLP gets no load pass. Its regular loaders split
        # fused gate/up rows and down-projection blocks before MXFP8 repacking.
        if self.tp_proj is not None:
            _materialize_scales(self.tp_proj, layer.weight.device, source=layer)
            self._prepare(self.tp_proj)
        self._prepare(layer)

    def _prepare(self, layer):
        if isinstance(layer.scheme, ModelSlimMXFP8Scheme):
            super().process_weights_after_loading(layer)
            return
        # INT8's usual contiguous transpose and NZ cast would detach the
        # weight from the rotating slot or TP shard. Keep an ND view.
        layer.weight.data = layer.weight.data.t()
        layer.weight_scale.data = layer.weight_scale.data.flatten()
        if hasattr(layer, "weight_offset"):
            layer.weight_offset.data = layer.weight_offset.data.flatten()


class NpuDwdpWeights(DwdpWeights):
    store_cls = NpuShardStore

    @staticmethod
    def _supports_projection(proj):
        scheme = getattr(proj, "scheme", None)
        return (
            DwdpWeights._supports_projection(proj)
            or isinstance(scheme, ModelSlimMXFP8Scheme)
            or (isinstance(scheme, ModelSlimW8A8Int8) and scheme.is_dynamic)
        )

    def bind_pair(
        self, layer_idx, *, owner, in_proj, out_proj, tp_in_proj=None, tp_out_proj=None
    ):
        super().bind_pair(
            layer_idx,
            owner=owner,
            in_proj=in_proj,
            out_proj=out_proj,
            tp_in_proj=tp_in_proj,
            tp_out_proj=tp_out_proj,
        )
        for proj, tp in ((in_proj, tp_in_proj), (out_proj, tp_out_proj)):
            if not isinstance(proj.quant_method, ModelSlimLinearMethod):
                continue
            if getattr(tp, "mxfp8_tp_padding", None):
                raise ValueError("MXFP8 DWDP requires block-aligned TP weight shards")
            _materialize_scales(proj, self._device)
            proj.quant_method = _DwdpModelSlimLinearMethod(
                proj.quant_method.quantization_config, tp
            )
