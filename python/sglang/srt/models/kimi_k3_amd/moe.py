"""Kimi-K3's latent MoE on ROCm.

Shared helpers are imported inside methods to avoid a cycle with ``kimi_k3``,
which imports this module on gfx950. ROCm keeps the multicast all-reduce fusion
disabled.
"""

from __future__ import annotations

import os
from functools import cache, cached_property
from typing import TYPE_CHECKING, Callable, Optional

import msgspec
import torch

from sglang.kernels.jit.utils import cache_once
from sglang.srt.configs.model_config import is_kimi_k31
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.layers.activation import SituAndMul
from sglang.srt.layers.communication import k3_ar_fusion
from sglang.srt.layers.dp_attention import is_allocation_symmetric
from sglang.srt.layers.layer_boundary.residual.attn_bank import AttnBank
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear, RowParallelLinear
from sglang.srt.layers.moe.topk import TopKOutputChecker
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.utils import is_gfx95_supported, print_info_once
from sglang.srt.utils.aiter import use_aiter
from sglang.srt.utils.common import cdiv

if TYPE_CHECKING:
    from sglang.kernels.ops.communication.k3_ll_comm_hip import LLComm
    from sglang.srt.models.kimi_k3 import KimiK3MoE

_is_gfx95 = is_gfx95_supported()
_use_aiter = use_aiter()
if _is_gfx95:
    from sglang.kernels.ops.attention import k3_attn_res_read_hip
    from sglang.kernels.ops.gemm import kimi_k3_latent_tail_hip
    from sglang.srt.layers import attn_residual_hip
    from sglang.srt.layers.layer_boundary.residual.attn_bank_hip import (
        RowShardRead,
        row_shard,
    )
# Up to this many rows the column tail's slice comes from split-K partials (faster than the
# replicated tail on MI350X); above it, from a GEMM of the RMSNorm'd latent.
_COLUMN_TAIL_PARTIALS_MAX_TOKENS = 64
# Kimi-K3.1's column-tail row cap: covers high-concurrency verify batches up to 1024 rows.
_COLUMN_TAIL_MAX_TOKENS_K31 = 1024
# From this many tokens each rank computes its 1/TP routed up_proj columns into the
# shared-expert all-reduce.
_UP_PROJ_COLUMN_SPLIT_MIN_TOKENS = 2048
_ROW_SHARDED_TAIL_MIN_TOKENS = 1024
# From this many per-rank rows (> 32768 total tokens at TP8) pipeline the A8W4
# routed MoE and latent reduce-scatter across two rank-major chunks on eager batches.
# Up to 32k tokens (rows=4096), 1-chunk BM=128 with per-chunk y_rsrc beats 2-chunk
# (~241 ms vs ~275 ms/92L) because 2-chunk doubles expert weight loads and tile padding.
_TWO_CHUNK_MOE_MIN_ROWS = 4097


class NextAttnRead(msgspec.Struct, frozen=True):
    """The next layer's attention read of the stream a latent MoE writes, which
    the column-parallel tail's all-gather runs ahead (gfx950 TP8)."""

    bank: AttnBank
    score_proj: ReplicatedLinear
    score_norm: RMSNorm
    norm: RMSNorm
    writes_block: bool
    comm: LLComm
    # the largest batch the column tail takes
    max_tokens: int


@cache
def _hip_moe_side_stream(device: torch.device) -> torch.cuda.Stream:
    # One per device, shared by every eager MoE/attention overlap site: layers
    # run in order, and each joins the side stream back before its consumer.
    # Default normal priority (0) avoids ROCm KFD high-priority queue preemption
    # resets and is faster across 16k/24k prefill and decode bursts now that
    # gateup_a4w4 runs at 4 waves/SIMD; override via
    # SGLANG_ROCM_K3_SIDE_STREAM_PRIORITY=-1 if needed.
    prio = int(os.environ.get("SGLANG_ROCM_K3_SIDE_STREAM_PRIORITY", "0"))
    return torch.cuda.Stream(device=device, priority=prio)


def _run_on_side_stream(
    side_stream: Optional[torch.cuda.Stream], collective: Callable[[], None]
) -> None:
    """collective() on the MoE side stream after the current stream's work, or
    in place without one (graph capture); the caller joins the side stream back."""
    if side_stream is None:
        collective()
        return
    side_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side_stream):
        collective()


def _eager_side_stream() -> Optional[torch.cuda.Stream]:
    """The MoE side stream in eager batches; None under (breakable) graph capture."""
    if torch.cuda.is_current_stream_capturing() or is_in_breakable_cuda_graph():
        return None
    return _hip_moe_side_stream(torch.cuda.current_stream().device)


def _vector_aligned(t: torch.Tensor) -> bool:
    """Rows the SiTU launch's cast can read as 16-byte vectors."""
    return (
        t.dim() == 2
        and t.stride(1) == 1
        and t.data_ptr() % 16 == 0
        and t.stride(0) * t.element_size() % 16 == 0
    )


class KimiK3MoEHip:
    """KimiK3MoE's ROCm paths; the layer builds one on gfx950 as ``_hip``."""

    def __init__(self, moe: KimiK3MoE) -> None:
        self.moe = moe
        # Set post-load by prepare_paths; the defaults keep every path off.
        # This rank's columns of the replicated routed up_proj, used for batches of at
        # least _UP_PROJ_COLUMN_SPLIT_MIN_TOKENS tokens.
        self._prefill_up_proj_cols: Optional[slice] = None
        self._defer_routed_cast_eligible = False
        self._fused_latent_tail_eligible = False
        # Set by link_column_tails_hip when the next layer's attention read can ride
        # the column-parallel tail's all-gather.
        self.next_attn_read: Optional[NextAttnRead] = None
        # Whether shard_front runs this layer's front on row shards, and what
        # shard_front gathered for the forward after it.
        self._row_front_on = False
        self.row_front_out: Optional[tuple] = None
        # Optional replicated BF16 shared-expert weights used in row-sharded
        # prefill only (decode keeps its TP-sharded slices).
        self._prefill_shared_gu_w: Optional[torch.Tensor] = None
        self._prefill_shared_dn_w: Optional[torch.Tensor] = None
        # Set by link_row_sharded_stream_hip when every later layer reads a stream
        # left on row shards (SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_STREAM, PP1).
        self.row_stream = False

    def prepare_paths(self) -> None:
        """Post-load, after KimiK3MoE._merge_front_weights: the ROCm paths this
        layer takes."""
        moe = self.moe
        self._select_prefill_up_proj_columns()
        self._build_row_sharded_front()
        self._build_replicated_prefill_shared_experts()
        # fp32 front with a SiTU shared expert: the routed input's bf16 cast can
        # ride the shared activation's launch instead of its own.
        shared = moe.shared_experts
        self._defer_routed_cast_eligible = (
            moe._front_fp32
            and shared is not None
            and isinstance(shared.act_fn, SituAndMul)
        )
        self._fused_latent_tail_eligible = (
            _is_gfx95
            and moe.routed_expert_norm is not None
            and moe.routed_expert_up_proj is not None
            and moe.routed_expert_up_proj.weight.dtype == torch.bfloat16
        )

    def _select_prefill_up_proj_columns(self) -> None:
        """Prefill-sized batches compute only this rank's 1/tp columns of the
        routed up_proj; the shared-expert all-reduce carries them."""
        moe = self.moe
        weight = moe.routed_expert_up_proj.weight if moe.use_latent_moe else None
        if not (
            moe.tp_size > 1
            and moe._eligible_for_fused_front
            and isinstance(weight, torch.Tensor)
            and weight.dtype == torch.bfloat16
            and weight.shape[0] % moe.tp_size == 0
        ):
            return
        rows = weight.shape[0] // moe.tp_size
        rank = get_parallel().tp_rank
        self._prefill_up_proj_cols = slice(rank * rows, (rank + 1) * rows)

    def forward_fused(
        self, hidden_states: torch.Tensor, *, prefix_sum: Optional[torch.Tensor]
    ) -> torch.Tensor:
        """KimiK3MoE._forward_fused on ROCm: the merged front, both TP-partial sums
        in one flat [latent | shared] buffer, then the tail the batch takes."""
        from sglang.srt.models.kimi_k3 import _add3

        moe = self.moe
        num_tokens, hidden_size = hidden_states.shape
        # The row-sharded tail also shards the up_proj (by rows), so it replaces the
        # column split where both apply.
        row_sharded = self._row_sharded_tail_eligible(
            num_tokens, prefix_sum is not None
        )
        up_proj_cols = (
            self._prefill_up_proj_cols
            if num_tokens >= _UP_PROJ_COLUMN_SPLIT_MIN_TOKENS and not row_sharded
            else None
        )
        # fp32 front, single-collective tail: the shared SiTU launch also casts the
        # routed input to bf16 (one launch a MoE layer fewer)
        defer_cast = self._defer_routed_cast_eligible and up_proj_cols is None
        gate_up, router_logits, routed_input = moe._fused_front(
            hidden_states, cast_routed=not defer_cast
        )
        if defer_cast and not _vector_aligned(routed_input):
            defer_cast = False
            routed_input = routed_input.to(hidden_states.dtype)

        # The row-sharded tail pads the rows to a multiple of TP for equal
        # reduce-scatter shards.
        rows = (
            cdiv(num_tokens, moe.tp_size) * moe.tp_size if row_sharded else num_tokens
        )
        if row_sharded:
            buf = hidden_states.new_empty(rows * (moe.moe_hidden_size + hidden_size))
        else:
            with use_symmetric_memory(
                get_parallel().tp_group, disabled=not is_allocation_symmetric()
            ):
                buf = hidden_states.new_empty(
                    rows * (moe.moe_hidden_size + hidden_size)
                )
        latent_numel = rows * moe.moe_hidden_size
        latent_rows = buf[:latent_numel].view(rows, moe.moe_hidden_size)
        shared_rows = buf[latent_numel:].view(rows, hidden_size)
        latent, shared_output = latent_rows[:num_tokens], shared_rows[:num_tokens]

        if up_proj_cols is not None:
            # the shared experts run on a side stream under the routed ones
            current_stream = torch.cuda.current_stream()
            side_stream = _hip_moe_side_stream(current_stream.device)
            side_stream.wait_stream(current_stream)
            with torch.cuda.stream(side_stream):
                moe._forward_shared(gate_up, shared_output)
            moe._forward_routed(hidden_states, router_logits, routed_input, latent)
            current_stream.wait_stream(side_stream)
            return self._column_split_tail(
                latent, shared_output, prefix_sum, cols=up_proj_cols
            )
        if defer_cast:
            routed_input = self._forward_shared_casting_routed(
                gate_up, shared_output, routed_input
            )
        else:
            moe._forward_shared(gate_up, shared_output)
        moe._forward_routed(hidden_states, router_logits, routed_input, latent)
        if row_sharded:
            return self._row_sharded_tail(
                latent_rows, shared_rows, num_tokens, prefix_sum
            )
        buf = moe._reduce_latent_and_shared(buf)

        latent = buf[:latent_numel].view(num_tokens, moe.moe_hidden_size)
        shared_output = buf[latent_numel:].view(num_tokens, hidden_size)
        if self.next_attn_read is not None:
            stream = self._column_tail_and_next_read(latent, shared_output, prefix_sum)
            if stream is not None:
                return stream
        if (
            self._fused_latent_tail_eligible
            and kimi_k3_latent_tail_hip.supports_latent_tail(
                latent,
                moe.routed_expert_up_proj.weight,
                shared_output,
                prefix_sum,
            )
        ):
            return kimi_k3_latent_tail_hip.k3_latent_tail(
                latent,
                moe.routed_expert_norm.weight,
                moe.routed_expert_norm.variance_epsilon,
                moe.routed_expert_up_proj.weight,
                shared_output,
                prefix_sum,
            )
        out, _ = moe.routed_expert_up_proj(moe._latent_norm(latent))

        return _add3(out, shared_output, prefix_sum, prefetch_bc=True)

    def _forward_shared_casting_routed(
        self,
        gate_up: torch.Tensor,
        shared_output: torch.Tensor,
        routed_input: torch.Tensor,
    ) -> torch.Tensor:
        """KimiK3MoE._forward_shared with the fp32 routed input's bf16 cast riding
        the SiTU launch; returns the cast routed input."""
        from sglang.kernels.ops.activation import situ_and_mul
        from sglang.srt.models.kimi_k3 import _k3_bf16_gemm

        routed_bf16 = torch.empty(
            routed_input.shape, dtype=shared_output.dtype, device=routed_input.device
        )
        shared = self.moe.shared_experts
        act = situ_and_mul(
            gate_up,
            None,
            shared.act_fn.beta,
            shared.act_fn.linear_beta,
            (routed_input, routed_bf16),
        )
        _k3_bf16_gemm(act, shared.down_proj.weight, out=shared_output)
        return routed_bf16

    def _column_split_tail(
        self,
        latent: torch.Tensor,
        shared_output: torch.Tensor,
        prefix_sum: Optional[torch.Tensor],
        cols: slice,
    ) -> torch.Tensor:
        """Latent all-reduce and norm, this rank's up_proj columns added into its
        columns of the TP-partial shared sum, then one all-reduce carries both."""
        from sglang.srt.models.kimi_k3 import _k3_bf16_gemm

        moe = self.moe
        latent = moe._latent_norm(tensor_model_parallel_all_reduce(latent))
        shared_output[:, cols] += _k3_bf16_gemm(
            latent, moe.routed_expert_up_proj.weight[cols]
        )
        out = tensor_model_parallel_all_reduce(shared_output)
        return out if prefix_sum is None else out + prefix_sum

    def _row_sharded_tail_eligible(self, num_tokens: int, has_prefix: bool) -> bool:
        """Whether the tail runs on this rank's 1/TP of the rows (gfx950 prefill
        batches; see _row_sharded_tail)."""
        moe = self.moe
        return (
            _is_gfx95
            and num_tokens >= _ROW_SHARDED_TAIL_MIN_TOKENS
            and moe.tp_size > 1
            and has_prefix
            and not k3_ar_fusion.enabled()
            and moe.routed_expert_up_proj is not None
        )

    def takes_row_sharded_tail(self, num_tokens: int) -> bool:
        """Whether a batch of num_tokens runs _row_sharded_tail, which then
        also takes the written residual on this rank's padded rows."""
        return self.moe._eligible_for_fused_front and self._row_sharded_tail_eligible(
            num_tokens, True
        )

    def _row_sharded_tail(
        self,
        latent_rows: torch.Tensor,
        shared_rows: torch.Tensor,
        num_tokens: int,
        prefix_sum: torch.Tensor,
    ) -> torch.Tensor:
        """Reduce-scatter the [latent | shared] partials by rows, run the latent
        norm, up-projection and shared + residual add on this rank's 1/TP of
        the rows, and all-gather the stream. latent_rows / shared_rows hold
        num_tokens rows padded to a multiple of TP; prefix_sum is the residual
        on every row or already on this rank's padded rows."""
        tp_group = get_parallel().tp_group
        padded_rows, hidden_size = shared_rows.shape
        rows = padded_rows // self.moe.tp_size
        if padded_rows > num_tokens:
            latent_rows[num_tokens:].zero_()
            shared_rows[num_tokens:].zero_()
        latent = latent_rows.new_empty(rows, latent_rows.shape[1])
        shared = shared_rows.new_empty(rows, hidden_size)
        tp_group.reduce_scatter_tensor(latent, latent_rows)
        tp_group.reduce_scatter_tensor(shared, shared_rows)
        return self._row_tail(latent, shared, num_tokens, prefix_sum)

    def _row_tail(
        self,
        latent: torch.Tensor,
        shared: torch.Tensor,
        num_tokens: int,
        prefix_sum: torch.Tensor,
        wait_shared_stream: Optional[torch.cuda.Stream] = None,
        lat_rs_events: Optional[list[tuple[int, int, torch.cuda.Event]]] = None,
    ) -> torch.Tensor:
        """The latent norm, up-projection and shared + residual add on this
        rank's rows of the complete latent and shared sums, then the all-gather
        of the stream, or the stream left on this rank's rows."""
        from sglang.srt.models.kimi_k3 import _add3

        moe = self.moe
        rows, hidden_size = shared.shape
        padded_rows = rows * moe.tp_size
        tp_rank = get_parallel().tp_rank
        start = tp_rank * rows
        if prefix_sum.shape[0] == num_tokens:
            prefix = prefix_sum[start : min(start + rows, num_tokens)]
        else:
            assert prefix_sum.shape[0] == rows
            prefix = prefix_sum
        if prefix.shape[0] < rows:
            prefix = torch.cat(
                [prefix, prefix.new_zeros(rows - prefix.shape[0], hidden_size)]
            )
        if lat_rs_events:
            from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
            from sglang.srt.models.kimi_k3 import _k3_bf16_gemm

            main = torch.cuda.current_stream(latent.device)
            out = shared.new_empty(rows, hidden_size)
            up = moe.routed_expert_up_proj
            up_w = getattr(up, "weight", None)
            direct_up = (
                isinstance(up.quant_method, UnquantizedLinearMethod)
                and getattr(up, "bias", None) is None
                and up_w is not None
                and type(up_w.data) is torch.Tensor
                and not getattr(up_w, "is_shuffled", False)
                and up_w.dtype == torch.bfloat16
                and up_w.is_contiguous()
            )
            for sc, ec, ev_c in lat_rs_events:
                main.wait_event(ev_c)
                normed_c = moe._latent_norm(latent[sc:ec])
                if direct_up:
                    _k3_bf16_gemm(normed_c, up_w, out=out[sc:ec])
                else:
                    out_c, _ = up(normed_c)
                    out[sc:ec].copy_(out_c)
        else:
            out, _ = moe.routed_expert_up_proj(moe._latent_norm(latent))
        if wait_shared_stream is not None:
            torch.cuda.current_stream(latent.device).wait_stream(wait_shared_stream)
        stream_rows = _add3(out, shared, prefix)
        if self.row_stream:
            # the next read takes this rank's rows (attn_bank._bank_rows)
            return stream_rows[: row_shard(num_tokens, moe.tp_size, tp_rank)[1]]
        stream = stream_rows.new_empty(padded_rows, hidden_size)
        get_parallel().tp_group.all_gather_into_tensor(stream, stream_rows)
        return stream[:num_tokens]

    def _build_row_sharded_front(self) -> None:
        """Post-load on gfx950: turn on shard_front, which runs the MoE front (router
        top-k, latent down-proj) on this rank's rows on top of the row-sharded tail,
        the shared experts TP-sharded (or replicated for prefill) on the normed input
        (SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_ROUTED_FRONT)."""
        moe = self.moe
        if not (
            envs.SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_ROUTED_FRONT.get()
            and _is_gfx95
            and moe.tp_size > 1
            and moe._eligible_for_fused_front
            # the merged front is [gate_up | router | latent] (not the EP pair)
            and len(moe._front_sizes) == 3
        ):
            return
        self._row_front_on = True

    def _build_replicated_prefill_shared_experts(self) -> None:
        """Optionally all-gather full BF16 shared-expert weights once at load time
        for row-sharded prefill batches, keeping TP-sharded weights intact for decode."""
        moe = self.moe
        shared = moe.shared_experts
        if not (
            envs.SGLANG_ENABLE_ROCM_K3_REPLICATED_PREFILL_SHARED_EXPERTS.get()
            and moe.layer_idx
            >= envs.SGLANG_ROCM_K3_PREFILL_SHARED_EXPERTS_START_LAYER.get()
            and self._row_front_on
            and shared is not None
            and shared.gate_up_proj.weight.dtype == torch.bfloat16
            and shared.down_proj.weight.dtype == torch.bfloat16
            and shared.gate_up_proj.weight.shape[0] % 2 == 0
        ):
            return
        parallel = get_parallel()
        group = parallel.tp_group.device_group
        tp = parallel.tp_size
        gu = shared.gate_up_proj.weight
        si_local = gu.shape[0] // 2
        gate_all = gu.new_empty(tp * si_local, gu.shape[1])
        up_all = gu.new_empty(tp * si_local, gu.shape[1])
        torch.distributed.all_gather_into_tensor(
            gate_all, gu[:si_local].contiguous(), group=group
        )
        torch.distributed.all_gather_into_tensor(
            up_all, gu[si_local:].contiguous(), group=group
        )
        self._prefill_shared_gu_w = torch.cat([gate_all, up_all], dim=0)
        del gate_all, up_all

        dn = shared.down_proj.weight
        dn_t_all = dn.new_empty(tp * dn.shape[1], dn.shape[0])
        torch.distributed.all_gather_into_tensor(
            dn_t_all, dn.t().contiguous(), group=group
        )
        self._prefill_shared_dn_w = dn_t_all.t().contiguous()
        del dn_t_all

    def _shared_chunk_bounds(
        self, rows: int
    ) -> Optional[list[tuple[int, int]]]:
        """Chunk bounds for non-replicated shared experts on eager batches.

        The default split uses three chunks. For 1536 < rows <
        _TWO_CHUNK_MOE_MIN_ROWS, the opt-in SGLANG_ROCM_K3_RS_64MB_CAP
        uses SGLANG_ROCM_K3_SHARED_RS_MAX_ROWS_PER_RANK (default 512)
        as the chunk limit. A nonpositive limit retains the default split.
        """
        if rows < 512:
            return None
        from sglang.srt.utils.common import get_bool_env_var

        if (
            get_bool_env_var("SGLANG_ROCM_K3_RS_64MB_CAP", "false")
            and rows > 1536
            and rows < _TWO_CHUNK_MOE_MIN_ROWS
        ):
            from sglang.srt.models.kimi_k3_amd.row_shard_o_proj import (
                _row_chunk_bounds,
            )

            max_r = int(
                os.environ.get("SGLANG_ROCM_K3_SHARED_RS_MAX_ROWS_PER_RANK", "512")
            )
            if max_r > 0:
                return _row_chunk_bounds(rows, 3, max_rows_per_rank=max_r)
        if rows < _TWO_CHUNK_MOE_MIN_ROWS:
            # 1-chunk MoE (e.g. 16k/24k): 35%/35%/30% split sizes sh2 to
            # cover RS(latent) while keeping RS(ch2) hidden under
            # routed_expert_norm + up_proj in _row_tail.
            c0 = ((rows * 7 // 20 + 63) // 64) * 64
            c1 = ((rows * 14 // 20 + 63) // 64) * 64
        else:
            c0 = ((rows // 3 + 63) // 64) * 64
            c1 = ((2 * rows // 3 + 63) // 64) * 64
        if 0 < c0 < c1 < rows:
            return [(0, c0), (c0, c1), (c1, rows)]
        return None

    def shard_front_chunked(
        self,
        rs,
        num_tokens: int,
        normed: torch.Tensor,
        read_chunk: Callable[[int, int], None],
    ) -> bool:
        """Chunked counterpart of ``shard_front`` driven by an in-flight
        ``ChunkedReduceScatter`` from ``row_shard_o_proj``.

        Waits per chunk on ``(ev_rs0, ev_rs1, ev_rs2)`` so AttnRes + front GEMM
        + topk + MXFP4 quant + pack for chunk c overlap o_proj's RS chunks
        c+1.. on the high-priority side stream, and enqueues AG(normed_0) as
        soon as ``normed[:c0]`` is ready so side_stream transitions out of
        RS(last) with zero gap. Returns False (before touching ``rs``) when the
        batch is not eligible for the A4W4 row-sharded front.
        """
        moe = self.moe
        min_tokens = self._a8w4_moe_min_tokens
        if (
            not self._row_front_on
            or normed.dtype != torch.bfloat16
            or min_tokens is None
            or not min_tokens <= num_tokens <= self._a8w4_moe_max_tokens
        ):
            return False

        import triton
        from sglang.kernels.ops.moe.k3_a8w4_gfx950 import quant_mxfp4
        from sglang.kernels.ops.moe.k3_prefill_pack_hip import _pack_mxfp8_topk_kernel
        from sglang.srt.models.kimi_k3 import _k3_bf16_gemm

        tp_group = get_parallel().tp_group
        side_stream = rs.side_stream
        main = torch.cuda.current_stream(normed.device)
        rows, hidden_size = normed.shape
        replicated_shared = self._prefill_shared_gu_w is not None
        bounds = None if replicated_shared else self._shared_chunk_bounds(rows)
        front_w = moe._front_w[moe._front_sizes[0] :]

        normed_all_0: Optional[torch.Tensor] = None
        ev_ag0: Optional[torch.cuda.Event] = None
        ag0_launched = False
        if bounds is not None:
            c0 = bounds[0][1]
            normed_all_0 = normed.new_empty(moe.tp_size * c0, hidden_size)

        packed: Optional[torch.Tensor] = None
        h_lat = h_scale = top_k = 0
        try:
            for idx, (a, b, ev_rs) in enumerate(rs.chunks):
                main.wait_event(ev_rs)
                rs.partials[idx] = None
                read_chunk(a, b)
                if bounds is not None and not ag0_launched and b >= bounds[0][1]:
                    ev_n0 = torch.cuda.Event()
                    ev_n0.record(main)
                    with torch.cuda.stream(side_stream):
                        side_stream.wait_event(ev_n0)
                        tp_group.all_gather_into_tensor(
                            normed_all_0, normed[: bounds[0][1]]
                        )
                        ev_ag0 = torch.cuda.Event()
                        ev_ag0.record(side_stream)
                    ag0_launched = True
                n_slice = normed[a:b]
                fused_c = _k3_bf16_gemm(n_slice, front_w, out_dtype=torch.float32)
                router_logits_c, routed_input_c = torch.split(
                    fused_c, moe._front_sizes[1:], dim=-1
                )
                topk_c = moe.topk(n_slice, router_logits_c)
                top_k = topk_c.topk_ids.shape[1]
                a_c, a_scale_c = quant_mxfp4(routed_input_c.to(normed.dtype))
                h_lat, h_scale = a_c.shape[1], a_scale_c.shape[1]
                if packed is None:
                    assert (h_lat + h_scale) % 4 == 0
                    raw_bytes = h_lat + h_scale + 8 * top_k
                    pack_width = ((raw_bytes + 15) // 16) * 16
                    packed = a_c.new_empty((rows, pack_width), dtype=torch.uint8)
                packed_slice = packed[a:b]
                packed_i32 = packed_slice.view(torch.int32)
                packed_f32 = packed_slice.view(torch.float32)
                _pack_mxfp8_topk_kernel[(b - a,)](
                    a_c,
                    a_scale_c,
                    topk_c.topk_ids,
                    topk_c.topk_weights,
                    packed_slice,
                    packed_i32,
                    packed_f32,
                    a_c.stride(0),
                    a_scale_c.stride(0),
                    topk_c.topk_ids.stride(0),
                    topk_c.topk_weights.stride(0),
                    packed_slice.stride(0),
                    packed_i32.stride(0),
                    packed_f32.stride(0),
                    H_LAT=h_lat,
                    H_SCALE=h_scale,
                    TOP_K=top_k,
                    BLOCK_A=1024,
                    BLOCK_S=triton.next_power_of_2(h_scale),
                    BLOCK_K=triton.next_power_of_2(top_k),
                    num_warps=4,
                )
                del (
                    fused_c,
                    router_logits_c,
                    routed_input_c,
                    topk_c,
                    a_c,
                    a_scale_c,
                    packed_slice,
                    packed_i32,
                    packed_f32,
                )
        except BaseException:
            main.wait_stream(side_stream)
            rs.partials.clear()
            raise
        rs.partials.clear()
        assert packed is not None

        # Allocate side-stream destination buffers on main before recording
        # ev_front_done so no prior main kernel can alias them.
        normed_all: Optional[torch.Tensor] = None
        normed_ready: Optional[torch.cuda.Event] = None
        normed_all_1: Optional[torch.Tensor] = None
        ev_ag1: Optional[torch.cuda.Event] = None
        if not replicated_shared and bounds is None:
            normed_all = normed.new_empty(moe.tp_size * rows, hidden_size)
        elif bounds is not None:
            b1_s, b1_e = bounds[1]
            normed_all_1 = normed.new_empty(moe.tp_size * (b1_e - b1_s), hidden_size)
        packed_all = packed.new_empty(moe.tp_size * rows, packed.shape[1])

        ev_front_done = torch.cuda.Event()
        ev_front_done.record(main)
        with torch.cuda.stream(side_stream):
            side_stream.wait_event(ev_front_done)
            if normed_all is not None:
                tp_group.all_gather_into_tensor(normed_all, normed)
                normed_ready = torch.cuda.Event()
                normed_ready.record(side_stream)
            tp_group.all_gather_into_tensor(
                packed_all.view(torch.bfloat16), packed.view(torch.bfloat16)
            )
            packed_ready = torch.cuda.Event()
            packed_ready.record(side_stream)
            if bounds is not None:
                b1_s, b1_e = bounds[1]
                tp_group.all_gather_into_tensor(normed_all_1, normed[b1_s:b1_e])
                ev_ag1 = torch.cuda.Event()
                ev_ag1.record(side_stream)

        shared_act: Optional[torch.Tensor] = None
        if replicated_shared:
            # On MI355X (2004857), bf16 output beats fp32 on large replicated
            # shared gate_up (rows>1024, i.e. 16K/24K prefill: -2.06/-4.90ms/91L,
            # cos=0.999995), while fp32 edges smaller rows<=1024.
            gu_out_dtype = None if rows > 1024 else torch.float32
            shared_gate_up = _k3_bf16_gemm(
                normed, self._prefill_shared_gu_w, out_dtype=gu_out_dtype
            )
            shared_act = moe.shared_experts.act_fn(shared_gate_up)

        shared_chunks = (
            (bounds, normed_all_0, ev_ag0, normed_all_1, ev_ag1)
            if bounds is not None
            else None
        )
        self.row_front_out = (
            packed,
            packed_all,
            packed_ready,
            normed,
            normed,
            normed_all,
            normed_ready,
            shared_chunks,
            shared_act,
            num_tokens,
            h_lat,
            h_scale,
            top_k,
        )
        return True

    def shard_front(self, normed: torch.Tensor, num_tokens: int) -> bool:
        """The row-sharded batch's front on this rank's padded rows of the
        normed FFN input: router top-k and latent from the merged front weight.
        Gathers the routed experts' MXFP4 input (rows quantize the same as after
        a gather, -46.9% AG bytes vs MXFP8) and the top-k; with replicated
        prefill shared experts skips the normed-input gather and overlaps shared
        gate_up+SiTU with the packed gather. False leaves the batch to the
        regular path."""
        from sglang.kernels.ops.moe.k3_a8w4_gfx950 import quant_mxfp4
        from sglang.kernels.ops.moe.k3_prefill_pack_hip import pack_mxfp8_topk
        from sglang.srt.models.kimi_k3 import _k3_bf16_gemm

        moe = self.moe
        min_tokens = self._a8w4_moe_min_tokens
        if (
            not self._row_front_on
            # the A8W4 kernels and the latent reduce write bf16
            or normed.dtype != torch.bfloat16
            or min_tokens is None
            or not min_tokens <= num_tokens <= self._a8w4_moe_max_tokens
        ):
            return False
        tp_group = get_parallel().tp_group
        side_stream = _eager_side_stream()
        rows = normed.shape[0]
        replicated_shared = self._prefill_shared_gu_w is not None
        normed_c: Optional[torch.Tensor] = None
        normed_all: Optional[torch.Tensor] = None
        normed_ready: Optional[torch.cuda.Event] = None
        # 3-chunk pipeline for non-replicated shared experts on eager batches:
        # overlap AG(normed_c) -> shared_experts -> RS(shared) across 3 aligned chunks
        # while keeping AG(packed) overlapped behind chunk 0's AG.
        shared_chunks: Optional[tuple] = None
        if not replicated_shared:
            normed_c = normed.contiguous()
            bounds = None if side_stream is None else self._shared_chunk_bounds(rows)
            if bounds is not None:
                c0 = bounds[0][1]
                normed_all_0 = normed.new_empty(
                    moe.tp_size * c0, normed.shape[1]
                )
                _run_on_side_stream(
                    side_stream,
                    lambda: tp_group.all_gather_into_tensor(
                        normed_all_0, normed_c[:c0]
                    ),
                )
                ev_ag0 = torch.cuda.Event()
                ev_ag0.record(side_stream)
                shared_chunks = (bounds, normed_all_0, ev_ag0)
            if shared_chunks is None:
                # the TP-sharded shared experts read every row; gathered under the front GEMM
                normed_all = normed.new_empty(moe.tp_size * rows, normed.shape[1])
                _run_on_side_stream(
                    side_stream,
                    lambda: tp_group.all_gather_into_tensor(normed_all, normed_c),
                )
                if side_stream is not None:
                    normed_ready = torch.cuda.Event()
                    normed_ready.record(side_stream)
        fused = _k3_bf16_gemm(
            normed, moe._front_w[moe._front_sizes[0] :], out_dtype=torch.float32
        )
        router_logits, routed_input = torch.split(fused, moe._front_sizes[1:], dim=-1)
        topk_output = moe.topk(normed, router_logits)
        top_k = topk_output.topk_ids.shape[1]
        a, a_scale = quant_mxfp4(routed_input.to(normed.dtype))
        h_lat, h_scale = a.shape[1], a_scale.shape[1]
        packed = pack_mxfp8_topk(
            a, a_scale, topk_output.topk_ids, topk_output.topk_weights
        )
        packed_all = packed.new_empty(moe.tp_size * rows, packed.shape[1])
        # behind the normed gather (if any) on the side stream
        _run_on_side_stream(
            side_stream,
            lambda: tp_group.all_gather_into_tensor(
                packed_all.view(torch.bfloat16), packed.view(torch.bfloat16)
            ),
        )

        shared_act: Optional[torch.Tensor] = None
        if replicated_shared:
            # Hide the packed all-gather under the replicated shared gate_up + SiTU.
            # bf16 output beats fp32 for rows>1024 (-2.06/-4.90ms/91L at 16K/24K, cos=0.999995).
            gu_out_dtype = None if rows > 1024 else torch.float32
            shared_gate_up = _k3_bf16_gemm(
                normed, self._prefill_shared_gu_w, out_dtype=gu_out_dtype
            )
            shared_act = moe.shared_experts.act_fn(shared_gate_up)

        packed_ready: Optional[torch.cuda.Event] = None
        if side_stream is not None:
            packed_ready = torch.cuda.Event()
            packed_ready.record(side_stream)

        # In 3-chunk mode, enqueue chunk 1's AG right after AG(packed) on side_stream
        # (no wait on main needed — normed_c was already ready before AG(chunk 0)).
        if shared_chunks is not None:
            bounds, normed_all_0, ev_ag0 = shared_chunks
            b1_s, b1_e = bounds[1]
            normed_all_1 = normed.new_empty(
                moe.tp_size * (b1_e - b1_s), normed.shape[1]
            )
            with torch.cuda.stream(side_stream):
                tp_group.all_gather_into_tensor(normed_all_1, normed_c[b1_s:b1_e])
                ev_ag1 = torch.cuda.Event()
                ev_ag1.record(side_stream)
            shared_chunks = (bounds, normed_all_0, ev_ag0, normed_all_1, ev_ag1)

        # Defer waiting on packed_all until forward_row_front so TP-sharded
        # shared experts (when not replicated) run while packed_all gathers.
        # Keep normed_c & packed referenced until main waits on their events
        # instead of record_stream(), which pins GBs across layers in ROCm's allocator.
        self.row_front_out = (
            packed,
            packed_all,
            packed_ready,
            normed,
            normed_c,
            normed_all,
            normed_ready,
            shared_chunks,
            shared_act,
            num_tokens,
            h_lat,
            h_scale,
            top_k,
        )
        return True

    def forward_row_front(self, prefix_sum: torch.Tensor) -> torch.Tensor:
        """The routed experts on what shard_front gathered and the latent
        reduce-scatter (pipelined in 2 chunks on large eager batches), then the
        row-sharded tail."""
        from sglang.kernels.ops.moe.k3_prefill_pack_hip import (
            unpack_mxfp8_topk_1chunk,
            unpack_mxfp8_topk_2chunk,
        )
        from sglang.srt.models.kimi_k3 import _add3, _k3_bf16_gemm

        moe = self.moe
        (
            _packed_keepalive,
            packed_all,
            packed_ready,
            normed,
            _normed_c_keepalive,
            normed_all,
            normed_ready,
            shared_chunks,
            shared_act,
            num_tokens,
            h_lat,
            h_scale,
            top_k,
        ) = self.row_front_out
        self.row_front_out = None
        rows, hidden_size = normed.shape
        tp_group = get_parallel().tp_group
        side_stream = _eager_side_stream()
        main = torch.cuda.current_stream(normed.device)
        shared: Optional[torch.Tensor] = None
        shared_rows: Optional[torch.Tensor] = None
        shared_rows_keepalive = None

        use_2chunk = side_stream is not None and rows >= _TWO_CHUNK_MOE_MIN_ROWS
        defer_chunk2 = None
        defer_chunks_12 = None

        # Non-replicated path: wait only for normed_all, run shared experts under
        # packed_all's gather, then enqueue RS(shared) before waiting for packed_all.
        if shared_act is None:
            if shared_chunks is not None:
                bounds, normed_all_0, ev_ag0, normed_all_1, ev_ag1 = shared_chunks
                n_sh = len(bounds)
                b0_s, b0_e = bounds[0]
                b1_s, b1_e = bounds[1]
                b2_s, b2_e = bounds[2]
                shared = normed.new_empty(rows, hidden_size)
                # Chunk 0: compute while side_stream finishes AG(packed) + AG(chunk 1).
                main.wait_event(ev_ag0)
                gu0 = _k3_bf16_gemm(
                    normed_all_0,
                    moe.shared_experts.gate_up_proj.weight,
                    out_dtype=torch.float32,
                )
                sr0 = _k3_bf16_gemm(
                    moe.shared_experts.act_fn(gu0),
                    moe.shared_experts.down_proj.weight,
                )
                del gu0, normed_all_0
                ev_sh0 = torch.cuda.Event()
                ev_sh0.record(main)
                normed_all_2 = normed.new_empty(
                    moe.tp_size * (b2_e - b2_s), hidden_size
                )
                with torch.cuda.stream(side_stream):
                    side_stream.wait_event(ev_sh0)
                    tp_group.reduce_scatter_tensor(shared[b0_s:b0_e], sr0)
                    tp_group.all_gather_into_tensor(
                        normed_all_2, _normed_c_keepalive[b2_s:b2_e]
                    )
                    ev_ag2 = torch.cuda.Event()
                    ev_ag2.record(side_stream)

                if use_2chunk:
                    # 2-chunk MoE (e.g. >32k prefill): run k3_a4w4_moe(A) immediately after
                    # chunk 0 (hiding AG(ch1)+RS(ch0)+AG(ch2)), then compute ch1+ch2 under
                    # RS(latent_A), then k3_a4w4_moe(B) hides RS(ch1)+RS(ch2).
                    defer_chunks_12 = (
                        normed_all_1,
                        ev_ag1,
                        b1_s,
                        b1_e,
                        normed_all_2,
                        ev_ag2,
                        b2_s,
                        b2_e,
                    )
                    shared_rows_keepalive = (sr0,)
                else:
                    # 1-chunk MoE (16k/24k/32k): compute chunks 1..n_sh-2 now, pipelining
                    # AG(k+1) behind chunk k's RS, and defer the final chunk n_sh-1
                    # behind k3_a4w4_moe so it overlaps RS(latent_0) and RS(shared_last)
                    # hides under routed_expert_norm + up_proj in _row_tail.
                    keepalive = [sr0]
                    cur_normed, cur_ev = normed_all_1, ev_ag1
                    nxt_normed, nxt_ev = normed_all_2, ev_ag2
                    for k in range(1, n_sh - 1):
                        bk_s, bk_e = bounds[k]
                        main.wait_event(cur_ev)
                        gu_k = _k3_bf16_gemm(
                            cur_normed,
                            moe.shared_experts.gate_up_proj.weight,
                            out_dtype=torch.float32,
                        )
                        sr_k = _k3_bf16_gemm(
                            moe.shared_experts.act_fn(gu_k),
                            moe.shared_experts.down_proj.weight,
                        )
                        del gu_k, cur_normed
                        ev_sh_k = torch.cuda.Event()
                        ev_sh_k.record(main)
                        after_normed = None
                        after_ev = None
                        if k + 2 < n_sh:
                            bn_s, bn_e = bounds[k + 2]
                            after_normed = normed.new_empty(
                                moe.tp_size * (bn_e - bn_s), hidden_size
                            )
                        with torch.cuda.stream(side_stream):
                            side_stream.wait_event(ev_sh_k)
                            tp_group.reduce_scatter_tensor(shared[bk_s:bk_e], sr_k)
                            if after_normed is not None:
                                tp_group.all_gather_into_tensor(
                                    after_normed, _normed_c_keepalive[bn_s:bn_e]
                                )
                                after_ev = torch.cuda.Event()
                                after_ev.record(side_stream)
                        keepalive.append(sr_k)
                        cur_normed, cur_ev = nxt_normed, nxt_ev
                        nxt_normed, nxt_ev = after_normed, after_ev
                    bl_s, bl_e = bounds[-1]
                    defer_chunk2 = (cur_normed, cur_ev, bl_s, bl_e)
                    shared_rows_keepalive = tuple(keepalive)
            else:
                if normed_ready is not None:
                    main.wait_event(normed_ready)
                del _normed_c_keepalive
                gate_up = _k3_bf16_gemm(
                    normed_all,
                    moe.shared_experts.gate_up_proj.weight,
                    out_dtype=torch.float32,
                )
                shared_rows = _k3_bf16_gemm(
                    moe.shared_experts.act_fn(gate_up),
                    moe.shared_experts.down_proj.weight,
                )
                del gate_up, normed_all
                shared = shared_rows.new_empty(rows, hidden_size)
                _run_on_side_stream(
                    side_stream,
                    lambda: tp_group.reduce_scatter_tensor(shared, shared_rows),
                )

        if packed_ready is not None:
            main.wait_event(packed_ready)
        del _packed_keepalive

        if not use_2chunk:
            from sglang.srt.utils.common import get_bool_env_var

            a_mx, topk_ids, topk_weights = unpack_mxfp8_topk_1chunk(
                packed_all, num_tokens, h_lat, h_scale, top_k
            )
            del packed_all
            latent_rows = normed.new_empty(rows * moe.tp_size, moe.moe_hidden_size)
            latent_shape = normed.new_empty(1, 1).expand(
                num_tokens, moe.moe_hidden_size
            )
            # Pipelined RS(latent) chunks overlapped with up_proj on side_stream.
            _lat_raw = os.environ.get(
                "SGLANG_ROCM_K3_LATENT_RS_MAX_ROWS_PER_RANK", ""
            ).strip()
            if side_stream is None:
                lat_chunk_rows = 0
            elif _lat_raw:
                lat_chunk_rows = max(0, int(_lat_raw))
            elif get_bool_env_var("SGLANG_ROCM_K3_RS_64MB_CAP", "false"):
                lat_chunk_rows = 1024
            else:
                lat_chunk_rows = 0
            use_chunked_lat_rs = lat_chunk_rows > 0 and rows > lat_chunk_rows
            self._run_a8w4(
                latent_shape,
                topk_ids,
                topk_weights,
                latent_rows if use_chunked_lat_rs else latent_rows[:num_tokens],
                a_mx=a_mx,
                rs_chunk_rows=lat_chunk_rows if use_chunked_lat_rs else 0,
                rs_world_size=moe.tp_size if use_chunked_lat_rs else 1,
            )
            if not use_chunked_lat_rs and latent_rows.shape[0] > num_tokens:
                latent_rows[num_tokens:].zero_()
            latent = latent_rows.new_empty(rows, moe.moe_hidden_size)
            lat_rs_events: Optional[list[tuple[int, int, torch.cuda.Event]]] = None
            if use_chunked_lat_rs:
                ev_moe_done = torch.cuda.Event()
                ev_moe_done.record(main)
                lat_rs_events = []
                with torch.cuda.stream(side_stream):
                    side_stream.wait_event(ev_moe_done)
                    for sc in range(0, rows, lat_chunk_rows):
                        ec = min(sc + lat_chunk_rows, rows)
                        tp_group.reduce_scatter_tensor(
                            latent[sc:ec],
                            latent_rows[moe.tp_size * sc : moe.tp_size * ec],
                        )
                        ev_c = torch.cuda.Event()
                        ev_c.record(side_stream)
                        lat_rs_events.append((sc, ec, ev_c))
            else:
                _run_on_side_stream(
                    side_stream,
                    lambda: tp_group.reduce_scatter_tensor(latent, latent_rows),
                )
            if defer_chunk2 is not None:
                ev_rs_lat = None
                if lat_rs_events is None:
                    ev_rs_lat = torch.cuda.Event()
                    ev_rs_lat.record(side_stream)
                normed_all_2, ev_ag2, b2_s, b2_e = defer_chunk2
                main.wait_event(ev_ag2)
                del _normed_c_keepalive
                gu2 = _k3_bf16_gemm(
                    normed_all_2,
                    moe.shared_experts.gate_up_proj.weight,
                    out_dtype=torch.float32,
                )
                sr2 = _k3_bf16_gemm(
                    moe.shared_experts.act_fn(gu2),
                    moe.shared_experts.down_proj.weight,
                )
                del gu2, normed_all_2
                ev_sh2 = torch.cuda.Event()
                ev_sh2.record(main)
                with torch.cuda.stream(side_stream):
                    side_stream.wait_event(ev_sh2)
                    tp_group.reduce_scatter_tensor(shared[b2_s:b2_e], sr2)
                shared_rows_keepalive = shared_rows_keepalive + (sr2,)
                if ev_rs_lat is not None:
                    # Wait only for RS(latent) so routed_expert_norm + up_proj overlap RS(chunk 2).
                    main.wait_event(ev_rs_lat)
                    del latent_rows
                out = self._row_tail(
                    latent,
                    shared,
                    num_tokens,
                    prefix_sum,
                    wait_shared_stream=side_stream,
                    lat_rs_events=lat_rs_events,
                )
                if lat_rs_events is not None:
                    del latent_rows
                del shared_rows, shared_rows_keepalive
                return out
            if shared_act is not None:
                # Hide latent reduce-scatter under replicated shared down_proj.
                shared = _k3_bf16_gemm(shared_act, self._prefill_shared_dn_w)
            if lat_rs_events is not None:
                out = self._row_tail(
                    latent,
                    shared,
                    num_tokens,
                    prefix_sum,
                    wait_shared_stream=side_stream,
                    lat_rs_events=lat_rs_events,
                )
                del latent_rows, shared_rows, shared_rows_keepalive
                return out
            if side_stream is not None:
                main.wait_stream(side_stream)
            del latent_rows, shared_rows, shared_rows_keepalive
            return self._row_tail(latent, shared, num_tokens, prefix_sum)

        # 2-chunk rank-major pipeline (eager, rows >= _TWO_CHUNK_MOE_MIN_ROWS)
        chunk_a, chunk_b, rows_a, rows_b = unpack_mxfp8_topk_2chunk(
            packed_all, num_tokens, moe.tp_size, rows, h_lat, h_scale, top_k
        )
        del packed_all
        (a_mx_a, ids_a, w_a) = chunk_a
        (a_mx_b, ids_b, w_b) = chunk_b

        latent = normed.new_empty(rows, moe.moe_hidden_size)
        n_a = moe.tp_size * rows_a
        n_b = moe.tp_size * rows_b
        latent_rows_a = normed.new_empty(n_a, moe.moe_hidden_size)
        shape_a = normed.new_empty(1, 1).expand(n_a, moe.moe_hidden_size)
        self._run_a8w4(shape_a, ids_a, w_a, latent_rows_a, a_mx=a_mx_a)
        _run_on_side_stream(
            side_stream,
            lambda: tp_group.reduce_scatter_tensor(latent[:rows_a], latent_rows_a),
        )
        ev_a = None
        if side_stream is not None:
            ev_a = torch.cuda.Event()
            ev_a.record(side_stream)

        ev_sh_done = None
        if defer_chunks_12 is not None:
            (
                normed_all_1,
                ev_ag1,
                b1_s,
                b1_e,
                normed_all_2,
                ev_ag2,
                b2_s,
                b2_e,
            ) = defer_chunks_12
            # Compute shared chunks 1 & 2 while side_stream runs RS(latent_A).
            main.wait_event(ev_ag1)
            gu1 = _k3_bf16_gemm(
                normed_all_1,
                moe.shared_experts.gate_up_proj.weight,
                out_dtype=torch.float32,
            )
            sr1 = _k3_bf16_gemm(
                moe.shared_experts.act_fn(gu1),
                moe.shared_experts.down_proj.weight,
            )
            del gu1, normed_all_1
            ev_sh1 = torch.cuda.Event()
            ev_sh1.record(main)
            with torch.cuda.stream(side_stream):
                side_stream.wait_event(ev_sh1)
                tp_group.reduce_scatter_tensor(shared[b1_s:b1_e], sr1)

            main.wait_event(ev_ag2)
            del _normed_c_keepalive
            gu2 = _k3_bf16_gemm(
                normed_all_2,
                moe.shared_experts.gate_up_proj.weight,
                out_dtype=torch.float32,
            )
            sr2 = _k3_bf16_gemm(
                moe.shared_experts.act_fn(gu2),
                moe.shared_experts.down_proj.weight,
            )
            del gu2, normed_all_2
            ev_sh2 = torch.cuda.Event()
            ev_sh2.record(main)
            with torch.cuda.stream(side_stream):
                side_stream.wait_event(ev_sh2)
                tp_group.reduce_scatter_tensor(shared[b2_s:b2_e], sr2)
                ev_sh_done = torch.cuda.Event()
                ev_sh_done.record(side_stream)
            shared_rows_keepalive = shared_rows_keepalive + (sr1, sr2)

        # Chunk B's A8W4 overlaps chunk A's latent RS (or RS(ch1)+RS(ch2)) on side_stream.
        latent_rows_b = normed.new_empty(n_b, moe.moe_hidden_size)
        shape_b = normed.new_empty(1, 1).expand(n_b, moe.moe_hidden_size)
        self._run_a8w4(shape_b, ids_b, w_b, latent_rows_b, a_mx=a_mx_b)
        _run_on_side_stream(
            side_stream,
            lambda: tp_group.reduce_scatter_tensor(latent[rows_a:], latent_rows_b),
        )

        # Replicated shared down_proj overlaps chunk B's latent reduce-scatter.
        if shared_act is not None:
            shared = _k3_bf16_gemm(shared_act, self._prefill_shared_dn_w)

        tp_rank = get_parallel().tp_rank
        start = tp_rank * rows
        if prefix_sum.shape[0] == num_tokens:
            prefix = prefix_sum[start : min(start + rows, num_tokens)]
        else:
            assert prefix_sum.shape[0] == rows
            prefix = prefix_sum
        if prefix.shape[0] < rows:
            prefix = torch.cat(
                [prefix, prefix.new_zeros(rows - prefix.shape[0], hidden_size)]
            )

        # Wait only for chunk A (+ all shared chunks if deferred) and overlap tail A
        # with chunk B's latent reduce-scatter.
        if ev_sh_done is not None:
            main.wait_event(ev_sh_done)
        elif ev_a is not None:
            main.wait_event(ev_a)
        stream_rows = shared.new_empty(rows, hidden_size)
        out_a, _ = moe.routed_expert_up_proj(moe._latent_norm(latent[:rows_a]))
        stream_rows[:rows_a] = _add3(out_a, shared[:rows_a], prefix[:rows_a])

        if side_stream is not None:
            main.wait_stream(side_stream)
        del latent_rows_a, latent_rows_b, shared_rows, shared_rows_keepalive
        out_b, _ = moe.routed_expert_up_proj(moe._latent_norm(latent[rows_a:]))
        stream_rows[rows_a:] = _add3(out_b, shared[rows_a:], prefix[rows_a:])

        if self.row_stream:
            return stream_rows[: row_shard(num_tokens, moe.tp_size, tp_rank)[1]]
        stream = stream_rows.new_empty(rows * moe.tp_size, hidden_size)
        tp_group.all_gather_into_tensor(stream, stream_rows)
        return stream[:num_tokens]

    def _column_tail_and_next_read(
        self,
        latent: torch.Tensor,
        shared_output: torch.Tensor,
        prefix_sum: Optional[torch.Tensor],
    ) -> Optional[torch.Tensor]:
        """The latent tail's GEMM on this rank's 1/TP of the up_proj rows (1/TP
        of the replicated weight), finished by the all-gather of the stream,
        which also stages the next layer's attention read. None, before
        anything runs, when the kernels do not take the batch."""
        moe = self.moe
        read = self.next_attn_read
        assert read is not None
        num_tokens = latent.shape[0]
        slice_width = shared_output.shape[1] // moe.tp_size
        bank = read.bank.require()
        if not (
            self._fused_latent_tail_eligible
            and num_tokens <= read.max_tokens
            and latent.shape[1] == k3_attn_res_read_hip.TAIL_LATENT
            and latent.stride(-1) == 1
            and k3_attn_res_read_hip.tail_covered(shared_output, prefix_sum)
            and attn_residual_hip.gather_covers(
                bank, num_tokens, slice_width, read.writes_block
            )
        ):
            return None
        rank = get_parallel().tp_rank
        up_weight = moe.routed_expert_up_proj.weight[
            rank * slice_width : (rank + 1) * slice_width
        ]
        if num_tokens <= _COLUMN_TAIL_PARTIALS_MAX_TOKENS:
            part, sq = kimi_k3_latent_tail_hip.k3_latent_tail_partials(
                latent,
                moe.routed_expert_norm.weight,
                up_weight,
            )
        else:
            # the replicated tail's up_proj GEMM on this rank's columns
            from sglang.srt.models.kimi_k3 import _k3_bf16_gemm

            part, sq = _k3_bf16_gemm(moe._latent_norm(latent), up_weight), None
        return attn_residual_hip.gather_tail_read(
            bank,
            part,
            sq,
            shared_output,
            prefix_sum,
            moe.routed_expert_norm.variance_epsilon,
            read.score_proj,
            read.score_norm,
            read.norm,
            read.writes_block,
            read.comm,
        )

    @cached_property
    def _a8w4_moe_min_tokens(self) -> Optional[int]:
        """First batch size using A4W4 on AITER's preshuffled weights.
        None keeps the AITER path for every batch size.
        """
        if not _use_aiter:
            return None
        from sglang.srt.layers.quantization.mxfp4 import (
            Mxfp4MoEMethod,
            _aiter_situ_uses_a8w4,
        )

        moe = self.moe
        experts = moe.experts
        method = experts.quant_method
        if not (
            _aiter_situ_uses_a8w4()
            and _is_gfx95
            and isinstance(method, Mxfp4MoEMethod)
            and experts.moe_runner_config.activation == "situ"
            and experts.num_local_experts == experts.num_experts
            and method.hidden_pad == 0
            and method.intermediate_pad == 0
            and moe.routed_scaling_factor == 1.0
            # [gate | up] rows: the down kernel is built for intermediate sizes 384 and 512
            and experts.w13_weight.shape[1] in (768, 1024)
            and moe.topk.topk_config.top_k == 16
            and experts.num_experts <= 1024
            and experts.moe_runner_config.gemm1_clamp_limit is not None
        ):
            print_info_once(
                "Kimi-K3 A8W4 MoE: layers not eligible, AITER fused_moe kept"
            )
            return None
        # The row-sharded front quantizes before the gather. It must use
        # the same cutoff as the routed GEMMs that consume those rows.
        return max(1024, envs.SGLANG_ROCM_K3_A4W4_MIN_TOKENS.get())

    @cached_property
    def _a8w4_moe_max_tokens(self) -> int:
        """The down GEMM's output holds up to T * top_k + E * block_m sorted rows;
        each 512-column chunk uses its own 32-bit raw_buffer descriptor (< 4 GiB)."""
        from sglang.kernels.ops.moe.k3_a8w4_gfx950 import _Y_CHUNK_COLS

        experts = self.moe.experts
        max_rows = ((1 << 32) - 1) // (2 * _Y_CHUNK_COLS)
        return (max_rows - experts.num_experts * 128) // 16

    def forward_routed_a8w4(
        self,
        hidden_states: torch.Tensor,
        router_logits: torch.Tensor,
        routed_input: torch.Tensor,
        latent: torch.Tensor,
    ) -> bool:
        """KimiK3MoE._forward_routed on sglang's gfx950 A8W4 grouped GEMMs, when
        they take the batch; False leaves it to the MoE runner."""
        min_tokens = self._a8w4_moe_min_tokens
        if not (
            min_tokens is not None
            and min_tokens <= routed_input.shape[0] <= self._a8w4_moe_max_tokens
            and routed_input.dtype == torch.bfloat16
            and routed_input.is_contiguous()
        ):
            return False
        topk_output = self.moe.topk(hidden_states, router_logits)
        assert TopKOutputChecker.format_is_standard(topk_output), topk_output.format
        self._run_a8w4(
            routed_input,
            topk_output.topk_ids.to(torch.int32),
            topk_output.topk_weights.to(torch.float32),
            latent,
        )
        return True

    def _run_a8w4(
        self,
        routed_input: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        latent: torch.Tensor,
        a_mx: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
        rs_chunk_rows: int = 0,
        rs_world_size: int = 1,
    ) -> None:
        """The gfx950 A4W4 grouped GEMMs (on AITER's A8W4 GU-interleaved weights)
        into latent; a_mx is routed_input already through quant_mxfp4."""
        from sglang.kernels.ops.moe.k3_a8w4_gfx950 import k3_a4w4_moe

        experts = self.moe.experts
        k3_a4w4_moe(
            routed_input,
            topk_ids,
            topk_weights,
            experts.w13_weight,
            experts.w13_weight_scale,
            experts.w2_weight,
            experts.w2_weight_scale,
            beta=experts.moe_runner_config.gemm1_alpha,
            linear_beta=experts.moe_runner_config.gemm1_clamp_limit,
            out=latent,
            a_mx=a_mx,
            rs_chunk_rows=rs_chunk_rows,
            rs_world_size=rs_world_size,
        )


def _moe_hip(layer) -> Optional[KimiK3MoEHip]:
    """A KimiK3DecoderLayer's latent-MoE ROCm paths; None for a dense MLP."""
    from sglang.srt.models.kimi_k3 import KimiK3MoE

    return layer.mlp._hip if isinstance(layer.mlp, KimiK3MoE) else None


def ffn_row_shards_hip(layer) -> Optional[Callable[[int], bool]]:
    """gfx950: the batch-size predicate under which a KimiK3DecoderLayer's FFN read
    completes the attention output's sum on this rank's rows and leaves the written
    residual there for the row-sharded latent-MoE tail, or None."""
    if layer._sp_moe or layer.all_reduce_fusion:
        return None
    moe_hip = _moe_hip(layer)
    if not (_is_gfx95 and layer._ffn_writes_stream and moe_hip is not None):
        return None
    if get_parallel().attn_tp_size != get_parallel().tp_size:
        return None
    return moe_hip.takes_row_sharded_tail


def _row_sharded_switch_on() -> bool:
    """Either opt-in gfx950 row-sharded switch: the routed front or the stream."""
    return (
        envs.SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_ROUTED_FRONT.get()
        or envs.SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_STREAM.get()
    )


def pad_o_proj_rows(
    o_proj: RowParallelLinear, *, tp_size: int, row_shards: Callable[[int], bool]
) -> None:
    """For a batch whose attention output is reduce-scattered onto row shards,
    o_proj writes into rows padded to a multiple of TP, which the
    reduce-scatter then reads in place instead of copying into a padded buffer."""
    inner_forward = o_proj.forward

    def _row_padded_o_proj_forward(x, *args, **kwargs):
        rows = x.shape[0]
        pad = -rows % tp_size
        if pad == 0 or kwargs.get("output_tensor") is not None or not row_shards(rows):
            return inner_forward(x, *args, **kwargs)
        output = x.new_empty(rows + pad, o_proj.weight.shape[0])
        return inner_forward(x, *args, output_tensor=output[:rows], **kwargs)

    o_proj.forward = _row_padded_o_proj_forward


def row_shard_bank_hooks_hip(layer) -> dict:
    """gfx950: a KimiK3DecoderLayer's row-sharded FFN read (ffn_row_shards_hip)
    as AttnBankState keywords, {} without one. Sets layer._row_shards, and runs
    after the attention built o_proj's wrappers: either o_proj keeps its input
    for chunked/row-sharded reduce-scatter, or writes into rows padded for it."""
    from sglang.srt.models.kimi_k3 import _o_proj_takes_output
    from sglang.srt.models.kimi_k3_amd.row_shard_o_proj import (
        is_row_shard_o_proj,
        take_o_proj_row_shard,
        take_o_proj_row_shard_async,
    )

    layer._row_shards = row_shards = ffn_row_shards_hip(layer)
    if row_shards is None:
        return {}
    o_proj = layer.self_attn.o_proj
    attn_rows = None
    attn_rows_async = None
    if is_row_shard_o_proj(o_proj):
        o_proj.row_shards = row_shards
        attn_rows = lambda num_tokens, o=o_proj: take_o_proj_row_shard(o, num_tokens)
        attn_rows_async = lambda num_tokens, o=o_proj: take_o_proj_row_shard_async(
            o, num_tokens
        )
    elif _row_sharded_switch_on() and _o_proj_takes_output(o_proj):
        pad_o_proj_rows(
            o_proj, tp_size=get_parallel().attn_tp_size, row_shards=row_shards
        )
    return dict(
        ffn_row_shard=RowShardRead(
            row_shards,
            shard_front=layer.mlp._hip.shard_front,
            attn_rows=attn_rows,
            attn_rows_async=attn_rows_async,
            shard_front_chunked=layer.mlp._hip.shard_front_chunked,
        )
    )


def prepare_hip_paths(layer) -> None:
    """Post-load, after _merge_front_weights: a MoE KimiK3DecoderLayer's ROCm
    paths and the fp32 next-layer norm weight its column tail reads."""
    layer.mlp._hip.prepare_paths()
    if (
        getattr(layer.self_attn.o_proj, "row_shards", None) is not None
        and envs.SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_O_PROJ.get()
        and layer.mlp.layer_idx
        >= envs.SGLANG_ROCM_K3_ROW_SHARDED_O_PROJ_START_LAYER.get()
    ):
        from sglang.srt.models.kimi_k3_amd.row_shard_o_proj import gather_full_o_proj

        gather_full_o_proj(layer.self_attn.o_proj)
    if (read := layer.mlp._hip.next_attn_read) is not None:
        from sglang.srt.layers.attn_residual_hip import get_fp32_norm_weight

        # a reload rewrites that norm in place; the tail reads only this copy
        get_fp32_norm_weight(read.norm, refresh=True)


def link_row_sharded_stream_hip(model) -> None:
    """Let a layer's row-sharded tail leave the stream on this rank's rows only
    when every later layer reads it there (its FFN takes the row-sharded read)
    and no pipeline stage boundary follows: a dense layer or a PP send would
    read every row of the stream and of the bank, which the shard left stale."""
    if not envs.SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_STREAM.get():
        return
    if get_parallel().pp_size > 1:
        return
    later_on_shards = True
    for i in reversed(range(model.start_layer, model.end_layer)):
        layer = model.layers[i]
        if (moe_hip := _moe_hip(layer)) is not None:
            moe_hip.row_stream = later_on_shards
        # set by row_shard_bank_hooks_hip, which a layer without a bank skips
        row_shards = getattr(layer, "_row_shards", None)
        later_on_shards = later_on_shards and row_shards is not None


def link_hip_paths(model) -> None:
    """A KimiK3LinearModel's links between its layers' ROCm paths, once every
    layer is built."""
    from sglang.srt.models.kimi_k3_amd.kimi_k3_hip import (
        link_pipelined_gather_inproj_hip,
    )

    link_column_tails_hip(model)
    link_row_sharded_stream_hip(model)
    link_pipelined_gather_inproj_hip(model)


# A collective over the TP group on its first call: the model makes it at
# construction, where every rank builds the same layers in the same order.
@cache_once
def _ll_comm() -> Optional[LLComm]:
    """None off gfx950 TP8, or under --disable-custom-all-reduce (the scratch is a
    dedicated aiter CustomAllreduce)."""
    if not is_gfx95_supported() or get_exec().comm.disable_custom_all_reduce:
        return None
    from sglang.kernels.ops.communication.k3_ll_comm_hip import (
        WORLD_SIZE,
        create_ll_comm,
    )

    parallel = get_parallel()
    if parallel.tp_size != WORLD_SIZE or parallel.attn_tp_size != parallel.tp_size:
        return None
    return create_ll_comm(
        parallel.tp_group.cpu_group,
        torch.device("cuda", torch.cuda.current_device()),
    )


def link_column_tails_hip(model) -> None:
    """Hand each stream-writing latent MoE of a KimiK3LinearModel the next layer's
    attention read, which its column-parallel tail's all-gather then runs (gfx950
    TP8)."""
    if model.attn_bank is None:
        return
    layers = model.layers
    pairs = [
        (layers[i], layers[i + 1])
        for i in range(model.start_layer, model.end_layer - 1)
        if _moe_hip(layers[i]) is not None
        and layers[i]._ffn_writes_stream
        and not layers[i]._sp_moe
        and not layers[i + 1]._sp_moe
    ]
    # Every TP rank builds the same layers, so they all skip the collective below.
    if not pairs:
        return
    comm = _ll_comm()
    if comm is None:
        return
    max_tokens = (
        _COLUMN_TAIL_MAX_TOKENS_K31
        if is_kimi_k31(model.config)
        else _COLUMN_TAIL_PARTIALS_MAX_TOKENS
    )
    for layer, next_layer in pairs:
        layer.mlp._hip.next_attn_read = NextAttnRead(
            bank=model.attn_bank,
            score_proj=next_layer.self_attention_res_proj,
            score_norm=next_layer.self_attention_res_norm,
            norm=next_layer.input_layernorm,
            writes_block=next_layer.is_block_write_layer,
            comm=comm,
            max_tokens=max_tokens,
        )
