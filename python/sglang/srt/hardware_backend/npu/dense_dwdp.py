"""HCCL weight prefetch for Kimi-K3 shared experts."""

import torch

from sglang.srt.distributed.utils import all_gather_single
from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
    NPUW8A8Int8DynamicLinearMethod,
)
from sglang.srt.layers.communication.dense_dwdp.manager import DwdpWeights
from sglang.srt.layers.communication.dense_dwdp.store import ShardStore
from sglang.srt.layers.linear import MergedColumnParallelLinear
from sglang.srt.layers.parameter import ChannelQuantScaleParameter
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
            if layout.specs[piece.param].row_blocks:
                # Gate and up are separate row blocks, each in rank order.
                start = layout.first_row(piece, 0)
                out = dst.narrow(0, start, n * piece.rows)
                all_gather_single(out, src, group=self.group)
            else:
                # TP-compatible down_proj stores columns per rank. HCCL
                # concatenates rows, so restore [rows, rank, cols] locally.
                assert piece.param == 1 and len(layout.specs) == 2
                gate_up = self.param_view(u, 0)
                tmp = gate_up.view(-1)[: dst.numel()].view(n * piece.rows, piece.cols)
                all_gather_single(tmp, src, group=self.group)
                dst.view(piece.rows, n, piece.cols).copy_(
                    tmp.view(n, piece.rows, piece.cols).transpose(0, 1)
                )


class _DwdpW8A8Kernel(NPUW8A8Int8DynamicLinearMethod):
    """Preserve the rotating slot and the non-SP TP view when preparing INT8."""

    def __init__(self, tp_proj):
        super().__init__()
        self.tp_proj = tp_proj

    def process_weights_after_loading(self, layer):
        # The regular contiguous transpose and NZ cast would detach the
        # parameter from its slot before the first gather. Use an ND view.
        layer.weight.data = layer.weight.data.t()
        tp = self.tp_proj
        if tp is not None:
            # The TP MLP is deliberately not a registered submodule. Its
            # parameters are views and get no independent load/post-load pass.
            tp.weight.data = tp.weight.data.t()
        for name in ("weight_scale", "weight_offset"):
            param = getattr(layer, name, None)
            if param is None:
                continue
            param.data = param.data.flatten()
            if tp is not None:
                values = param.data
                if isinstance(layer, MergedColumnParallelLinear):
                    group = tp.tp_group
                    values = values.view(len(layer.output_sizes), group.world_size, -1)
                    values = values[:, group.rank_in_group, :].reshape(-1)
                setattr(tp, name, torch.nn.Parameter(values, requires_grad=False))


class NpuDwdpWeights(DwdpWeights):
    store_cls = NpuShardStore

    @staticmethod
    def _supports_projection(proj):
        scheme = getattr(proj, "scheme", None)
        return DwdpWeights._supports_projection(proj) or (
            isinstance(scheme, ModelSlimW8A8Int8) and scheme.is_dynamic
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
            if not isinstance(getattr(proj, "scheme", None), ModelSlimW8A8Int8):
                continue
            # Both MLPs were built on meta. Only the full per-channel vectors
            # are loaded from the checkpoint, using their normal loaders.
            for name in ("weight_scale", "weight_offset"):
                param = getattr(proj, name, None)
                if param is not None:
                    setattr(
                        proj,
                        name,
                        ChannelQuantScaleParameter(
                            data=torch.empty_like(param, device=self._device),
                            output_dim=param.output_dim,
                            weight_loader=param.weight_loader,
                        ),
                    )
            proj.scheme.kernel = _DwdpW8A8Kernel(tp)
