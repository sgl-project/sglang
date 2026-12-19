from typing import Literal

import torch
from torch import nn

from sglang.kernels.ops.elementwise.inkling2_loop import message_controllers
from sglang.srt.models.inkling_common.inkling2_arch import supports_fa4
from sglang.srt.runtime_context import get_platform

CONTROLLER_MODULES = ("attn", "k", "v", "mlp")
_SIDE_ROWS = {"attn": slice(0, 3), "mlp": slice(3, 4)}


class Inkling2MessageController(nn.Module):
    def __init__(self, width: int, rank: int):
        super().__init__()
        self.down_weight = nn.Parameter(
            torch.empty(rank, 2 * width, dtype=torch.bfloat16)
        )
        self.gain_weight = nn.Parameter(torch.empty(width, rank, dtype=torch.bfloat16))
        self.forget_weight = nn.Parameter(
            torch.empty(width, rank, dtype=torch.bfloat16)
        )


def stack_controller_weights(controllers: nn.ModuleDict) -> tuple[torch.Tensor, ...]:
    """Stack each weight of the CONTROLLER_MODULES controllers into one tensor and
    point the parameters at its rows, so reloads update the stacked copy."""
    stacked = []
    for name in ("down_weight", "gain_weight", "forget_weight"):
        params = [getattr(controllers[m], name) for m in CONTROLLER_MODULES]
        weight = torch.stack([p.data for p in params])
        for param, row in zip(params, weight):
            param.data = row
        stacked.append(weight)
    return tuple(stacked)


def scaled_loop_queries(queries: torch.Tensor, kv_queries: torch.Tensor):
    """(core layers, CONTROLLER_MODULES, width) message queries times width**-0.5."""
    stacked = torch.stack(
        (queries[0::2], kv_queries[0::2], kv_queries[1::2], queries[1::2]), dim=1
    )
    return stacked.float() * (stacked.shape[-1] ** -0.5)


def _use_triton_attn_res() -> bool:
    return not get_platform().is_hip and not supports_fa4()


def _attn_res():
    if get_platform().is_hip:
        from sglang.kernels.ops.layernorm.inkling2_norm_hip import attn_res

        return attn_res
    if supports_fa4():
        from sglang.kernels.ops.attention.inkling2_attn_res import attn_res

        return attn_res
    from sglang.kernels.ops.attention.inkling2_attn_res_triton import (
        attn_res_fused,
    )

    return attn_res_fused


class LoopMessageBank:
    def __init__(self, blocks: tuple[torch.Tensor, ...], scaled_queries: torch.Tensor):
        assert blocks and scaled_queries.dtype == torch.float32
        self.blocks = [x.contiguous() for x in blocks]
        self.scaled_queries = scaled_queries
        self.precomputed = None

    def _messages(
        self, layer: int, side: Literal["attn", "mlp"]
    ) -> tuple[torch.Tensor, ...]:
        rows = _SIDE_ROWS[side]
        return _attn_res()(
            self.blocks, None, self.scaled_queries[layer, rows], normalize_values=True
        )

    def precompute(
        self,
        streams: list[torch.cuda.Stream] | None = None,
        starts: list[torch.cuda.Event] | None = None,
        dones: list[torch.cuda.Event] | None = None,
    ) -> None:
        """Compute every core layer's fixed-bank message once.

        The bank is immutable for the whole pass, so attn_res does not depend on
        the destinations. On pre-Hopper GPUs all rows are computed by one
        grid=(tokens, rows) Triton launch whose per-CTA math matches the baseline
        per-row kernel bit for bit. Hopper/Blackwell and HIP keep the same
        per-side calls as ``mix`` and overlap them on per-layer streams.
        """
        num_layers, rows, width = self.scaled_queries.shape
        if _use_triton_attn_res():
            from sglang.kernels.ops.attention.inkling2_attn_res_triton import (
                attn_res_rows_fused,
            )

            all_rows = attn_res_rows_fused(
                self.blocks,
                self.scaled_queries.reshape(num_layers * rows, width),
                normalize_values=True,
            )
            attn_rows = _SIDE_ROWS["attn"]
            mlp_rows = _SIDE_ROWS["mlp"]
            self.precomputed = [
                (
                    all_rows[
                        layer * rows + attn_rows.start : layer * rows + attn_rows.stop
                    ].unbind(0),
                    all_rows[
                        layer * rows + mlp_rows.start : layer * rows + mlp_rows.stop
                    ].unbind(0),
                )
                for layer in range(num_layers)
            ]
            return
        if streams is None or starts is None or dones is None:
            return
        current = torch.cuda.current_stream(self.blocks[0].device)
        prepared = []
        for layer in range(num_layers):
            starts[layer].record(current)
            streams[layer].wait_event(starts[layer])
            with torch.cuda.stream(streams[layer]):
                attn_messages = self._messages(layer, "attn")
                mlp_messages = self._messages(layer, "mlp")
            dones[layer].record(streams[layer])
            prepared.append((attn_messages, mlp_messages))
        for layer in range(num_layers):
            current.wait_event(dones[layer])
        self.precomputed = prepared

    def mix(
        self,
        layer: int,
        destinations: tuple[torch.Tensor, ...],
        weights: tuple[torch.Tensor, ...],
        side: Literal["attn", "mlp"],
    ) -> torch.Tensor:
        rows = _SIDE_ROWS[side]
        if self.precomputed is not None:
            messages = self.precomputed[layer][0 if side == "attn" else 1]
        else:
            messages = self._messages(layer, side)
        return message_controllers(
            tuple(d.float() for d in destinations),
            messages,
            *(w[rows] for w in weights),
        )
