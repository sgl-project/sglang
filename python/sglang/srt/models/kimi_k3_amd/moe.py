"""Kimi-K3's latent MoE on ROCm.

Shared helpers are imported inside methods to avoid a cycle with ``kimi_k3``,
which imports this module on gfx950. ROCm keeps the multicast all-reduce fusion
disabled.
"""

from __future__ import annotations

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
# Kimi-K3.1's column-tail row cap: its target verify (up to 64 requests x 6 rows) takes
# the tail. Other models stop at the partials' rows.
_COLUMN_TAIL_MAX_TOKENS_K31 = 384
# From this many tokens each rank computes its 1/TP routed up_proj columns into the
# shared-expert all-reduce.
_UP_PROJ_COLUMN_SPLIT_MIN_TOKENS = 2048
_ROW_SHARDED_TAIL_MIN_TOKENS = 1024
# From this many per-rank rows (>= 24576 total tokens at TP8) pipeline the A8W4
# routed MoE and latent reduce-scatter across two rank-major chunks on eager batches.
# Below ~24k tokens, 2-chunk doubles expert weight loads and padding (+28..36 ms) > RS saved.
_TWO_CHUNK_MOE_MIN_ROWS = 3072
# from here sglang's A8W4 GEMMs beat AITER's fused_moe (MI350X)
_A8W4_MOE_MIN_TOKENS = 2048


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
    # One per device, shared by every MoE layer: layers run in order, and each
    # joins the side stream back before its tail.
    return torch.cuda.Stream(device=device)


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
        # Set by link_row_sharded_stream_hip when every later layer reads a stream
        # left on row shards (SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_STREAM, PP1).
        self.row_stream = False

    def prepare_paths(self) -> None:
        """Post-load, after KimiK3MoE._merge_front_weights: the ROCm paths this
        layer takes."""
        moe = self.moe
        self._select_prefill_up_proj_columns()
        self._build_row_sharded_front()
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
        out, _ = moe.routed_expert_up_proj(moe._latent_norm(latent))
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

    def shard_front(self, normed: torch.Tensor, num_tokens: int) -> bool:
        """The row-sharded batch's front on this rank's padded rows of the
        normed FFN input: router top-k and latent from the merged front weight.
        Gathers the routed experts' MXFP8 input (rows quantize the same as after
        a gather) and the top-k while hiding the gather under the TP-sharded
        shared experts. False leaves the batch to the regular path."""
        from sglang.kernels.ops.moe.k3_a8w4_gfx950 import quant_mxfp8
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
        # the TP-sharded shared experts read every row; gathered under the front GEMM
        normed_all = normed.new_empty(moe.tp_size * rows, normed.shape[1])
        normed_c = normed.contiguous()
        _run_on_side_stream(
            side_stream,
            lambda: tp_group.all_gather_into_tensor(normed_all, normed_c),
        )
        normed_ready: Optional[torch.cuda.Event] = None
        if side_stream is not None:
            normed_ready = torch.cuda.Event()
            normed_ready.record(side_stream)
        fused = _k3_bf16_gemm(
            normed, moe._front_w[moe._front_sizes[0] :], out_dtype=torch.float32
        )
        router_logits, routed_input = torch.split(fused, moe._front_sizes[1:], dim=-1)
        topk_output = moe.topk(normed, router_logits)
        top_k = topk_output.topk_ids.shape[1]
        a, a_scale = quant_mxfp8(routed_input.to(normed.dtype))
        h_lat, h_scale = a.shape[1], a_scale.shape[1]
        packed = pack_mxfp8_topk(
            a, a_scale, topk_output.topk_ids, topk_output.topk_weights
        )
        packed_all = packed.new_empty(moe.tp_size * rows, packed.shape[1])
        # behind the normed gather on the side stream
        _run_on_side_stream(
            side_stream,
            lambda: tp_group.all_gather_into_tensor(
                packed_all.view(torch.bfloat16), packed.view(torch.bfloat16)
            ),
        )

        packed_ready: Optional[torch.cuda.Event] = None
        if side_stream is not None:
            packed_ready = torch.cuda.Event()
            packed_ready.record(side_stream)

        # Defer waiting on packed_all until forward_row_front so TP-sharded
        # shared experts run while packed_all gathers. Keep normed_c & packed
        # referenced until main waits on their events instead of record_stream(),
        # which pins GBs across layers in ROCm's allocator.
        self.row_front_out = (
            packed,
            packed_all,
            packed_ready,
            normed,
            normed_c,
            normed_all,
            normed_ready,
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

        # Wait only for normed_all, run shared experts under packed_all's gather,
        # then enqueue RS(shared) before waiting for packed_all.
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

        use_2chunk = side_stream is not None and rows >= _TWO_CHUNK_MOE_MIN_ROWS
        if not use_2chunk:
            a_mx, topk_ids, topk_weights = unpack_mxfp8_topk_1chunk(
                packed_all, num_tokens, h_lat, h_scale, top_k
            )
            del packed_all
            latent_rows = normed.new_empty(rows * moe.tp_size, moe.moe_hidden_size)
            latent_shape = normed.new_empty(1, 1).expand(
                num_tokens, moe.moe_hidden_size
            )
            self._run_a8w4(
                latent_shape,
                topk_ids,
                topk_weights,
                latent_rows[:num_tokens],
                a_mx=a_mx,
            )
            if latent_rows.shape[0] > num_tokens:
                latent_rows[num_tokens:].zero_()
            latent = latent_rows.new_empty(rows, moe.moe_hidden_size)
            _run_on_side_stream(
                side_stream,
                lambda: tp_group.reduce_scatter_tensor(latent, latent_rows),
            )
            if side_stream is not None:
                main.wait_stream(side_stream)
            del latent_rows, shared_rows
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

        # Chunk B's A8W4 overlaps chunk A's latent reduce-scatter on side_stream.
        latent_rows_b = normed.new_empty(n_b, moe.moe_hidden_size)
        shape_b = normed.new_empty(1, 1).expand(n_b, moe.moe_hidden_size)
        self._run_a8w4(shape_b, ids_b, w_b, latent_rows_b, a_mx=a_mx_b)
        _run_on_side_stream(
            side_stream,
            lambda: tp_group.reduce_scatter_tensor(latent[rows_a:], latent_rows_b),
        )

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

        # Wait only for chunk A (+ shared if non-replicated) and overlap tail A
        # with chunk B's latent reduce-scatter.
        if ev_a is not None:
            main.wait_event(ev_a)
        stream_rows = shared.new_empty(rows, hidden_size)
        out_a, _ = moe.routed_expert_up_proj(moe._latent_norm(latent[:rows_a]))
        stream_rows[:rows_a] = _add3(out_a, shared[:rows_a], prefix[:rows_a])

        if side_stream is not None:
            main.wait_stream(side_stream)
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
        """Token count from which the routed experts run sglang's gfx950 A8W4
        grouped GEMMs on AITER's preshuffled weights; None keeps AITER."""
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
        return _A8W4_MOE_MIN_TOKENS

    @cached_property
    def _a8w4_moe_max_tokens(self) -> int:
        """The down GEMM's output holds up to T * top_k + E * block_m sorted rows and
        must stay under 4 GB."""
        experts = self.moe.experts
        max_rows = ((1 << 32) - 1) // (2 * experts.w2_weight.shape[1])
        return (max_rows - experts.num_experts * 64) // 16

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
    ) -> None:
        """The gfx950 A8W4 grouped GEMMs into latent; a_mx is routed_input
        already through quant_mxfp8."""
        from sglang.kernels.ops.moe.k3_a8w4_gfx950 import k3_a8w4_moe

        experts = self.moe.experts
        k3_a8w4_moe(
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
    )

    layer._row_shards = row_shards = ffn_row_shards_hip(layer)
    if row_shards is None:
        return {}
    o_proj = layer.self_attn.o_proj
    attn_rows = None
    if is_row_shard_o_proj(o_proj):
        o_proj.row_shards = row_shards
        attn_rows = lambda num_tokens, o=o_proj: take_o_proj_row_shard(o, num_tokens)
    elif _row_sharded_switch_on() and _o_proj_takes_output(o_proj):
        pad_o_proj_rows(
            o_proj, tp_size=get_parallel().attn_tp_size, row_shards=row_shards
        )
    return dict(
        ffn_row_shard=RowShardRead(
            row_shards,
            shard_front=layer.mlp._hip.shard_front,
            attn_rows=attn_rows,
        )
    )


def prepare_hip_paths(layer) -> None:
    """Post-load, after _merge_front_weights: a MoE KimiK3DecoderLayer's ROCm
    paths and the fp32 next-layer norm weight its column tail reads."""
    layer.mlp._hip.prepare_paths()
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
    link_column_tails_hip(model)
    link_row_sharded_stream_hip(model)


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
