# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Ahead-streamed full-head q_b / w_kc pair for DSA token-sharded extend.

Each rank keeps only its local q_b_proj / w_kc shard. A dedicated side stream
all-gathers layer l+1's full pair right after layer l consumes its own pair,
overlapping the HCCL gather with the rest of layer l. Independent of DCP.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple, Optional

import torch

from sglang.srt.hardware_backend.npu.utils import get_dsa_gather_stream
from sglang.srt.layers.moe.utils import is_tbo_enabled
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_prefill_graph_scope,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import is_npu, print_info_once

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA

logger = logging.getLogger(__name__)


class TokenShardedDsaQuery(NamedTuple):
    """q_nope_out already laid out as [local_rows, all_heads, kv_lora_rank]."""

    query: torch.Tensor


def qb_wkc_stream_requested() -> bool:
    # Controlled by --npu-dsa-stream-weights (see arg_groups/fields/parallel.py).
    # 'stream-qb-wkc-wvc-oproj' is reserved for the future w_vc/o_proj
    # streaming and already activates the q_b/w_kc pair streaming.
    return get_parallel().npu_dsa_stream_weights in (
        "stream-qb-wkc",
        "stream-qb-wkc-wvc-oproj",
    )


def qb_wkc_stream_enabled(m, shard_plan, forward_batch: ForwardBatch) -> bool:
    return (
        qb_wkc_stream_requested()
        and shard_plan is not None
        and not is_in_prefill_graph_scope()
        and getattr(m, "use_dsa", False)
        and getattr(m, "has_q_b_proj", False)
        and getattr(m, "q_b_stream_shard", None) is not None
        and getattr(m, "w_kc_stream_shard", None) is not None
    )


def _extract_q_b_shard(
    m: DeepseekV2AttentionMLA,
) -> Optional[tuple[torch.Tensor, Optional[torch.Tensor]]]:
    """Return (local [N/8, K] weight, optional [N/8, K/64, 2] MXFP8 scale)."""
    from sglang.srt.hardware_backend.npu.quantization.dtype_utils import (
        _get_float8_e8m0fnu_dtype,
    )
    from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
        NPUMXFP8LinearMethod,
    )
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    qp = m.q_b_proj
    kernel = getattr(getattr(qp, "scheme", None), "kernel", qp.quant_method)
    if isinstance(kernel, UnquantizedLinearMethod):
        local = qp.weight.data
        if local.dtype in (torch.bfloat16, torch.float16):
            return local.contiguous(), None
    elif isinstance(kernel, NPUMXFP8LinearMethod):
        # Both direct NPUMXFP8LinearMethod and wrappers such as
        # ModelSlimMXFP8Scheme store [K, N/8] FP8 weight and [K/64, N/8, 2]
        # UE8M0 scales as transpose views of contiguous [N/8, K] storage.
        raw_weight = getattr(qp, "weight", None)
        raw_scale = getattr(qp, "weight_scale_inv", None)
        scale_dtypes = (torch.uint8, _get_float8_e8m0fnu_dtype())
        if (
            raw_weight is not None
            and raw_scale is not None
            and raw_weight.dtype == torch.float8_e4m3fn
            and raw_weight.ndim == 2
            and raw_scale.dtype in scale_dtypes
            and raw_scale.shape == (raw_weight.shape[0] // 64, raw_weight.shape[1], 2)
            and not getattr(qp, "mxfp8_tp_padding", None)
        ):
            weight = raw_weight.transpose(0, 1)
            scale = raw_scale.transpose(0, 1)
            if weight.is_contiguous() and scale.is_contiguous():
                return weight, scale
        logger.warning(
            "q_b/w_kc streaming: layer %s unsupported or non-contiguous MXFP8 "
            "shard layout, falling back to bf16 dequantization",
            getattr(m, "layer_id", "?"),
        )
    try:
        # Identity GEMM dequantizes this rank's ColumnParallel shard in global
        # head order for other quantized checkpoints.
        dtype = (
            qp.weight.dtype
            if qp.weight.dtype in (torch.bfloat16, torch.float16)
            else torch.bfloat16
        )
        eye = torch.eye(m.q_lora_rank, device=qp.weight.device, dtype=dtype)
        return qp(eye)[0].t().contiguous(), None
    except Exception as exc:
        logger.warning(
            "q_b/w_kc streaming: layer %s q_b_proj shard extraction failed: %s",
            getattr(m, "layer_id", "?"),
            exc,
        )
        return None


def _extract_w_kc_shard(m: DeepseekV2AttentionMLA) -> Optional[torch.Tensor]:
    w_kc = m.w_kc
    if w_kc.dtype in (torch.bfloat16, torch.float16):
        local = w_kc
    elif w_kc.dtype in (torch.float8_e4m3fn, torch.float8_e4m3fnuz) and (
        isinstance(m.w_scale, (int, float)) or m.w_scale.numel() == 1
    ):
        local = (w_kc.to(torch.bfloat16) * m.w_scale).contiguous()
    else:
        logger.warning(
            "q_b/w_kc streaming: layer %s unsupported w_kc dtype %s",
            getattr(m, "layer_id", "?"),
            w_kc.dtype,
        )
        return None
    # Keep the loader's transposed K layout for batch_matmul_transpose.
    transposed = not local.is_contiguous()
    shard = (local.transpose(1, 2) if transposed else local).contiguous()
    m.w_kc_stream_transposed = transposed
    return shard


def _gather_full_q_b_scale(local: torch.Tensor) -> torch.Tensor:
    """All-gather one rank's [N/8, K/64, 2] scale shard to [K/64, N, 2]."""
    group = get_parallel().attn_tp_group
    full = local.new_empty((group.world_size * local.shape[0], *local.shape[1:]))
    group.all_gather_into_tensor(full.view(torch.uint8), local.view(torch.uint8))
    return full.transpose(0, 1)


def prepare_qb_wkc_stream_shards(model: torch.nn.Module) -> None:
    """Extract per-rank q_b / w_kc shards and link consecutive DSA layers."""
    if not is_npu() or get_parallel().attn_tp_size <= 1:
        return

    layers = []
    total_bytes = 0
    for m in model.modules():
        if not hasattr(m, "use_dsa"):
            continue
        m.q_b_stream_shard = None
        m.q_b_stream_full_scale = None
        m.w_kc_stream_shard = None
        if not getattr(m, "has_q_b_proj", False) or getattr(m, "w_kc", None) is None:
            continue
        extracted = _extract_q_b_shard(m)
        if extracted is None:
            continue
        q_b_shard, q_b_scale = extracted
        w_kc_shard = _extract_w_kc_shard(m)
        if w_kc_shard is None:
            continue
        m.q_b_stream_shard = q_b_shard
        if q_b_scale is not None:
            m.q_b_stream_full_scale = _gather_full_q_b_scale(q_b_scale)
            total_bytes += m.q_b_stream_full_scale.numel()
        m.w_kc_stream_shard = w_kc_shard
        layers.append(m)
        total_bytes += q_b_shard.numel() * q_b_shard.element_size()
        total_bytes += w_kc_shard.numel() * w_kc_shard.element_size()

    # Scheduling links live on the prefetcher, not on the modules: an
    # nn.Module attribute would register the next layer as a child and
    # pollute state_dict()/named_modules() with chained nested names.
    # Slots are indexed by position in this list, so consecutive eligible
    # layers always alternate parity even when full-attention layers sit
    # between them (hybrid Kimi/Ling-style stacks); the adjacency-gated
    # chain this replaces could not link across those gaps at all.
    layers.sort(key=lambda m: m.layer_id)
    prefetcher = get_qb_wkc_prefetcher()
    prefetcher.next_layer.clear()
    prefetcher.layer_slot.clear()
    for pos, m in enumerate(layers):
        # Slot, not position: precomputed once so the hot path (schedule /
        # take / release) is a plain lookup. Position parity keeps
        # consecutive eligible layers on opposite slots even across
        # full-attention gaps.
        prefetcher.layer_slot[m.layer_id] = pos % 2
    for cur, nxt in zip(layers, layers[1:]):
        prefetcher.next_layer[cur.layer_id] = nxt

    if layers:
        logger.info(
            "NPU q_b/w_kc pair streaming: prepared %d DSA layers, "
            "%.2f MiB/rank of local shards + pre-gathered scales",
            len(layers),
            total_bytes / (1 << 20),
        )


@dataclass
class _PairSlot:
    q_b_buf: torch.Tensor
    w_kc_buf: torch.Tensor
    layer_id: int = -1
    ready_event: Optional[torch.npu.Event] = None
    free_event: Optional[torch.npu.Event] = None


class _QbWkcPairPrefetcher:
    """Two parity slots on a side stream: the next eligible layer gathers
    while the current one computes.

    Slots are indexed by position in the eligible-layer list, not layer_id,
    so consecutive eligible DSA layers alternate parity even when
    full-attention layers sit between them (hybrid stacks); the previous
    occupant of the target slot is then always two eligible layers back,
    whose consumers provably finished.
    """

    def __init__(self) -> None:
        self.stream = get_dsa_gather_stream()
        # HCCL's default wait enqueues a dependency on the current NPU stream;
        # with blocking wait enabled, prefetch would stall the host instead.
        blocking_wait = os.getenv("TORCH_HCCL_BLOCKING_WAIT")
        if blocking_wait is None:
            blocking_wait = os.getenv("HCCL_BLOCKING_WAIT", "0")
        self.enabled = (
            blocking_wait.lower() not in ("1", "true", "t", "yes", "y")
            and not is_tbo_enabled()
        )
        self.slots: dict[int, _PairSlot] = {}
        # Scheduling links to the next streaming-eligible layer and each
        # layer's parity slot, keyed by layer_id. Owned here (not on the
        # modules) so the model tree stays clean.
        self.next_layer: dict[int, DeepseekV2AttentionMLA] = {}
        self.layer_slot: dict[int, int] = {}

    @staticmethod
    def _gather_q_b(
        group, out_w: torch.Tensor, shard_w: torch.Tensor, is_mxfp8: bool
    ) -> None:
        if is_mxfp8:
            # FP8 dtypes may not be exposed by HCCL; gather raw bytes.
            group.all_gather_into_tensor(
                out_w.view(torch.uint8), shard_w.view(torch.uint8)
            )
        else:
            group.all_gather_into_tensor(out_w, shard_w)

    def _schedule(self, m: DeepseekV2AttentionMLA) -> None:
        if not self.enabled or m is None:
            return
        shard_qb = getattr(m, "q_b_stream_shard", None)
        shard_kc = getattr(m, "w_kc_stream_shard", None)
        if shard_qb is None or shard_kc is None:
            return
        is_mxfp8 = getattr(m, "q_b_stream_full_scale", None) is not None

        group = get_parallel().attn_tp_group
        slot = self.layer_slot[m.layer_id]
        state = self.slots.get(slot)
        world_size = group.world_size
        q_b_shape = (shard_qb.shape[0] * world_size, *shard_qb.shape[1:])
        w_kc_shape = (shard_kc.shape[0] * world_size, *shard_kc.shape[1:])
        if (
            state is None
            or state.q_b_buf.shape != q_b_shape
            or state.w_kc_buf.shape != w_kc_shape
        ):
            state = _PairSlot(
                q_b_buf=shard_qb.new_empty(q_b_shape),
                w_kc_buf=shard_kc.new_empty(w_kc_shape),
            )
            self.slots[slot] = state

        # The previous reader of this parity slot (layer l - 1) must finish
        # before the side stream overwrites its buffers.
        if state.free_event is not None:
            self.stream.wait_event(state.free_event)
        with torch.npu.stream(self.stream):
            self._gather_q_b(group, state.q_b_buf, shard_qb, is_mxfp8)
            group.all_gather_into_tensor(state.w_kc_buf, shard_kc)
            state.ready_event = self.stream.record_event()
        state.layer_id = m.layer_id
        print_info_once("NPU DSA: streaming full-head q_b/w_kc pair one layer ahead")

    def prime(self, m: DeepseekV2AttentionMLA, forward_batch: ForwardBatch) -> None:
        if not getattr(forward_batch, "npu_qb_wkc_stream_started", False):
            forward_batch.npu_qb_wkc_stream_started = True
            self._schedule(m)

    def take(
        self, m: DeepseekV2AttentionMLA
    ) -> tuple[torch.Tensor, Optional[torch.Tensor], torch.Tensor]:
        """Return (q_b weight, optional pre-gathered MXFP8 scale, w_kc weight)."""
        scale_full = getattr(m, "q_b_stream_full_scale", None)
        is_mxfp8 = scale_full is not None
        state = self.slots.get(self.layer_slot[m.layer_id])
        if (
            state is not None
            and state.layer_id == m.layer_id
            and state.ready_event is not None
        ):
            torch.npu.current_stream().wait_event(state.ready_event)
            q_b_buf = state.q_b_buf
            w_kc_buf = state.w_kc_buf
        else:
            group = get_parallel().attn_tp_group
            shard_qb = m.q_b_stream_shard
            world_size = group.world_size
            q_b_buf = shard_qb.new_empty(
                (shard_qb.shape[0] * world_size, *shard_qb.shape[1:])
            )
            self._gather_q_b(group, q_b_buf, shard_qb, is_mxfp8)
            w_kc_buf = group.all_gather(m.w_kc_stream_shard, dim=0)

        # Schedule the next eligible layer immediately: its shard is static,
        # and its parity slot was freed by the previous eligible layer's
        # consumers.
        self._schedule(self.next_layer.get(m.layer_id))
        # Restore the [K, N] strided view quant_matmul expects for MXFP8.
        q_b_full = q_b_buf.transpose(0, 1) if is_mxfp8 else q_b_buf
        w_kc_full = w_kc_buf.transpose(1, 2) if m.w_kc_stream_transposed else w_kc_buf
        return q_b_full, scale_full, w_kc_full

    def release(self, m: DeepseekV2AttentionMLA) -> None:
        """Record that layer m's Q/KC consumers finished reading its slot."""
        state = self.slots.get(self.layer_slot[m.layer_id])
        if state is not None and state.layer_id == m.layer_id:
            state.free_event = torch.npu.current_stream().record_event()


_qb_wkc_prefetcher: Optional[_QbWkcPairPrefetcher] = None


def get_qb_wkc_prefetcher() -> _QbWkcPairPrefetcher:
    global _qb_wkc_prefetcher
    if _qb_wkc_prefetcher is None:
        _qb_wkc_prefetcher = _QbWkcPairPrefetcher()
    return _qb_wkc_prefetcher
