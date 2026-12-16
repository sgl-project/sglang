# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 interleave CP / single-node DP prefill collectives on SM90 (``dsv41_sm90_on("cp")``).

* Attention: the SWA KV all-gather and the low-ratio compressor's projection
  gather start on the copy engines before q_b and finish after it. The
  compressor projects this rank's rows and gathers the projections, not the
  hidden rows.
* MoE (``CpMoeSymmTransport``): the input rows travel over symmetric memory
  while the TP-sharded shared expert runs on the shards that have landed; the
  router may run on the CP-local rows, its top-k riding the same gather, and
  then each rank sends its rows already quantized for both experts; one launch
  writes the deferred humming weighted sum plus the shared output of every
  owner's rows into its slot, summed there in fp32 (one rounding).
* Input embedding and engram lookup: the owner of each row writes it to the CP
  rank that holds the token instead of an all-reduce of zero-filled rows.

Every gather and owner write is bitwise the NCCL collective it replaces; the
reduce-scatter is not (one fp32 rounding instead of one per ring hop). The router
runs at CP-local row counts only where its GEMM gives the gathered logits
(``_LOCAL_ROUTER_ROWS``). The compressor projects CP-local rows at any count; on
H20-3e that is bitwise the gathered projection except at 1024 rows per rank.
"""

import logging
import os
import weakref
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, Callable, ClassVar, List, Optional, Sequence, Tuple

import torch

from sglang.kernels.ops.communication.cp_prefill_symm import (
    embed_owner_scatter,
    pack_cp_routes,
)
from sglang.kernels.ops.quantization.fp8_block32_act_quant import (
    block32_act_quant_ue8m0_mn_major,
    dual_fp8_row_and_block32_act_quant_ue8m0_mn_major,
)
from sglang.srt.environ import envs
from sglang.srt.layers.communication.cp_prefill_symm import (
    DP_PREFILL_SYMM_MAX_SLOT_ROWS,
    CpMoeScatteredSlots,
    CpPendingGather,
    CpPrefillSymm,
    align4,
    cp_group_is_tp_group,
    get_cp_owner_scatter,
    get_cp_prefill_symm,
    get_cp_symm_staging,
)
from sglang.srt.layers.cp.base import get_cp_strategy
from sglang.srt.layers.cp.interleave import (
    InterleaveCPStrategy,
    interleave_gather_layout,
    interleave_global_order,
)
from sglang.srt.layers.cp.utils import cp_materialize_global_token_order
from sglang.srt.layers.dp_attention import (
    dp_all_gather_rows,
    dp_fuse_pad_sentinels_agreed,
    is_dp_max_padding,
    try_dp_all_gather_hidden_topk_3plane,
    try_dp_all_gather_topk_2plane,
)
from sglang.srt.layers.dsv41_sm90 import (
    dsv41_sm90_on,
    dsv41_sm90_row_invariant_router,
)
from sglang.srt.layers.layer_boundary.layout import TokenAxis
from sglang.srt.layers.layer_boundary.row_transport import ComputeTransport
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.layers.moe.topk import DpPadMaskedTopKOutput, StandardTopKOutput
from sglang.srt.layers.moe.utils import get_moe_runner_backend
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_common.moe_transport import every_row_routed
from sglang.srt.multimodal.dsv41.vl_routing import vision_topk
from sglang.srt.runtime_context import get_exec, get_forward, get_parallel

logger = logging.getLogger(__name__)
_DP_PREFILL_MOE_SYMM_LOGGED = False

if TYPE_CHECKING:
    from sglang.srt.layers.moe.moe_runner.humming import HummingDeferredMulSum

# CP-local slot rows from which the KV and compressor gathers use copy engines;
# measured on H20-3e, where shorter chunks keep NCCL.
_ATTN_SYMM_MIN_ROWS = 1024
# CP-local slot rows from which C2 pair-pools to bf16 before the CP all-gather
# (1/8 gather payload: 512 B/tok vs 4096 B/tok).
_CP_C2_LOCAL_DEFAULT_MIN_ROWS = 256
# CP-local rows from which the MoE takes symmetric memory. H20-3e CP4 layer GPU
# time: -546 us at 4096 rows, -281 at 2048, -136 at 1024, where the extra
# launches cost more than that unless the host runs ahead. Under CP8, 16K
# chunked prefills land at 1960..2040 physical rows per rank after page
# alignment and SWA reservation, and late-layer SWA tails land at >= 512 rows.
_MOE_SYMM_MIN_ROWS = 2048
_MOE_SYMM_MIN_ROWS_CP8 = 512
# (CP-local rows, CP size) -> rows to route them as: the 384 x 5120 router GEMM
# gives these the logits of the gathered CP * rows GEMM bit for bit, with cuBLAS
# and DeepGEMM, on the devices below (test_dsv41_cp_local_router_gemm.py). 1024
# rows under CP8 do not, so they route as 2048 repeated rows; 512..2040 rows
# under CP8 zero-pad to the same M=2048 GEMM unless disabled via
# SGLANG_DSV4_CP_LOCAL_ROUTER_PAD2048=0.
_LOCAL_ROUTER_ROWS = {
    (1024, 8): 2048,
    (2048, 4): 2048,
    (2048, 8): 2048,
    (4096, 4): 4096,
}
_LOCAL_ROUTER_DEVICES = ("NVIDIA H20", "NVIDIA H20-3e")
# int32 side-payload columns behind the top-k for the fp8 gather's humming scales
# (one per row with per-row fp8; arbitrary room for a few groups).
_MAX_SCALE_COLS = 4
# Parts of the fp8 gather (_start_fp8_gather) that the shared expert reads shard
# by shard: its block32 fp8 gate_up input and that input's scales. Part 0 (the
# humming rows) and the side payload are read only after the whole gather.
_SHARED_EXPERT_PARTS = (1, 2)
_LOCAL_ROUTER_WEIGHT_SHAPE = (384, 5120)
_DRAFT_LOCAL_ROUTER_WEIGHT_SHAPE = (128, 5120)


def _attn_symm_min_rows() -> int:
    raw = os.environ.get("SGLANG_DSV4_CP_ATTN_SYMM_MIN_ROWS")
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return _ATTN_SYMM_MIN_ROWS


def _moe_symm_min_rows(cp_size: int) -> int:
    raw = os.environ.get("SGLANG_DSV4_CP_MOE_SYMM_MIN_ROWS")
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return _MOE_SYMM_MIN_ROWS_CP8 if cp_size >= 8 else _MOE_SYMM_MIN_ROWS


def _cp_local_router_pad2048_enabled() -> bool:
    return os.environ.get(
        "SGLANG_DSV4_CP_LOCAL_ROUTER_PAD2048", "1"
    ).strip().lower() not in (
        "0",
        "false",
        "no",
        "off",
    )


def _cp_symm_ragged_enabled() -> bool:
    if envs.SGLANG_OPT_DSV41_CP_SYMM_RAGGED.is_set():
        return envs.SGLANG_OPT_DSV41_CP_SYMM_RAGGED.get()
    return dsv41_sm90_on("cp")


def _align4(rows: int) -> int:
    return ((rows + 3) // 4) * 4


def _local_router_target_rows(rows: int, cp_size: int) -> Optional[int]:
    route_rows = _LOCAL_ROUTER_ROWS.get((rows, cp_size))
    if route_rows is not None:
        return route_rows
    if cp_size == 8 and _cp_local_router_pad2048_enabled():
        # _route_rows pads or repeats rows < 2048 to M=2048 and keeps [:rows].
        # Decouple router eligibility from SGLANG_DSV4_CP_MOE_SYMM_MIN_ROWS:
        # below 512, admit 256 explicitly (256 * 8 == 2048 gathered GEMM) so
        # unverified intermediate shapes keep gathered routing.
        if rows == 256 or _MOE_SYMM_MIN_ROWS_CP8 <= rows < 2048:
            return 2048
        if _cp_symm_ragged_enabled() and 2048 < rows <= 8192:
            if rows <= 2560:
                return 2560
            if rows <= 4096:
                return 4096
            if rows <= 6144:
                return 6144
            return 8192
    return None


def same_cp_tail_moe_path(before: int, after: int, cp_size: int) -> bool:
    """Changing the symmetric MoE's slot width can change its reduction,
    router, shared-expert GEMM, or whether its staging buffers fit."""
    return before == after or max(before, after) < _moe_symm_min_rows(cp_size)


def _interleave_plan(
    *,
    local_rows: int,
    forward_batch,
    user: str,
    width: int,
) -> Optional[Tuple[CpPrefillSymm, int, int]]:
    """(buffers, rows sent, rows per slot) of a symmetric interleave CP all-gather
    of ``local_rows``-row parts, or None for the NCCL path."""
    if (
        not isinstance(get_cp_strategy(), InterleaveCPStrategy)
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    parallel = get_parallel()
    send_rows, slot_rows = interleave_gather_layout(
        forward_batch.attn_cp_metadata,
        cp_rank=parallel.attn_cp_rank,
        cp_size=parallel.attn_cp_size,
        local_rows=local_rows,
    )
    # slot_rows is the largest rank's row count, so every rank agrees here.
    if slot_rows < _attn_symm_min_rows():
        return None
    comm = get_cp_prefill_symm(parallel.attn_cp_group, user=user, width=width)
    return None if comm is None else (comm, send_rows, slot_rows)


def _start_interleave_gather(
    plan: Tuple[CpPrefillSymm, int, int], parts: List[torch.Tensor], forward_batch
) -> Optional[Callable[[], Tuple[torch.Tensor, ...]]]:
    """Start the planned gather of ``parts`` (this rank's rows); the returned call
    gives each part's rows of every rank in global token order."""
    comm, send_rows, slot_rows = plan
    parts = [part[:send_rows] for part in parts]
    # Shapes and dtypes only, so every rank takes the same branch.
    if not comm.fits(parts, rows=slot_rows):
        return None
    pending = comm.start_gather(parts, rows=slot_rows)
    metadata = forward_batch.attn_cp_metadata
    cp_size = get_parallel().attn_cp_size
    return lambda: tuple(
        interleave_global_order(
            part, metadata, cp_size=cp_size, physical_rank_len=slot_rows
        )
        for part in pending.finish_parts()
    )


def start_cp_kv_gather(
    *, kv: torch.Tensor, forward_batch
) -> Optional[Callable[[], torch.Tensor]]:
    """Start the CP all-gather of this rank's SWA KV rows on the copy engines; the
    returned call finishes it, bitwise cp_materialize_global_token_order. None:
    take that path instead."""
    plan = _interleave_plan(
        local_rows=kv.shape[0],
        forward_batch=forward_batch,
        user="kv",
        width=kv.shape[1],
    )
    if plan is None:
        return None
    finish = _start_interleave_gather(plan, [kv], forward_batch)
    return None if finish is None else lambda: finish()[0]


def start_cp_compressor_gather(
    *, compressor, x: torch.Tensor, forward_batch
) -> Callable[[], Tuple[Optional[torch.Tensor], ...]]:
    """Project this rank's rows for the low-ratio compressor and start their CP
    all-gather; the returned call gives the projections of every CP row in global
    token order (``forward_low_ratio_sources(cp_projected=...)``)."""
    local_c2_finish = _try_start_cp_c2_local_compress(
        compressor=compressor, x=x, forward_batch=forward_batch
    )
    if local_c2_finish is not None:
        return local_c2_finish
    projected = compressor.project(x)
    parts = [value for value in projected if value is not None]
    total = int(forward_batch.attn_cp_metadata.total_seq_lens)
    plan = _interleave_plan(
        local_rows=x.shape[0],
        forward_batch=forward_batch,
        user="compressor",
        # The widest row, ratio 2's fp32 kv and score, in bf16 columns; ratio 1
        # shares these buffers.
        width=4 * parts[0].shape[1],
    )
    finish = (
        _start_interleave_gather(plan, parts, forward_batch)
        if plan is not None
        else None
    )
    if finish is None:

        def finish() -> Tuple[torch.Tensor, ...]:
            return tuple(
                cp_materialize_global_token_order(
                    part.contiguous(), forward_batch, torch.cuda.current_stream()
                )
                for part in parts
            )

    def finish_projected() -> Tuple[Optional[torch.Tensor], ...]:
        gathered = iter(finish())
        return tuple(
            next(gathered)[:total] if value is not None else None for value in projected
        )

    return finish_projected


def _cp_c2_local_compress_enabled() -> bool:
    """Whether ``SGLANG_OPT_DSV41_CP_C2_LOCAL_COMPRESS`` is active (default ``"1"``
    when ``dsv41_sm90_on("cp")`` and ``SGLANG_DSV4_CP_FUSED_C2=1``)."""
    if os.environ.get("SGLANG_DSV4_CP_FUSED_C2", "0").strip().lower() not in (
        "1",
        "true",
        "yes",
        "on",
    ):
        return False
    raw = os.environ.get("SGLANG_OPT_DSV41_CP_C2_LOCAL_COMPRESS")
    if raw is not None and raw.strip() != "":
        return raw.strip().lower() not in ("0", "false", "no", "off")
    return dsv41_sm90_on("cp")


def _cp_c2_local_min_rows() -> int:
    raw = os.environ.get("SGLANG_DSV4_CP_C2_LOCAL_MIN_ROWS")
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return _CP_C2_LOCAL_DEFAULT_MIN_ROWS


def resolve_cp_c2_local_min_rows(group) -> Optional[int]:
    """Agree on the effective threshold once, before any rank chooses a gather."""
    local = (
        _cp_c2_local_min_rows()
        if dsv41_sm90_on("cp") and _cp_c2_local_compress_enabled()
        else None
    )
    thresholds: List[Optional[int]] = [None] * group.world_size
    torch.distributed.all_gather_object(thresholds, local, group=group.cpu_group)
    if any(threshold != local for threshold in thresholds):
        raise ValueError(
            f"CP C2 local compression settings differ across ranks: {thresholds}"
        )
    return local


def _as_cpu_int_list(values) -> Optional[List[int]]:
    if values is None:
        return None
    if isinstance(values, torch.Tensor):
        if values.device.type != "cpu":
            return None
        values = values.tolist()
    return [int(v) for v in values]


def cp_c2_src_idx(g: int, cp_size: int, slot_groups: int) -> int:
    """Rank-major gathered buffer row of global C2 group ``g``."""
    return (g % cp_size) * slot_groups + (g // cp_size)


@dataclass(frozen=True)
class CpLocalC2CpuPlan:
    """Pure-CPU C2 group completion layout across ragged multi-request batches."""

    total_tokens: int
    num_groups: int
    slot_groups: int
    cp_size: int
    # Per-request arithmetic progressions (start_row, stop_row) with step 2.
    request_spans: Tuple[Tuple[int, int], ...]

    def materialize_group_rows_cpu(self) -> List[int]:
        rows: List[int] = []
        for start, stop in self.request_spans:
            rows.extend(range(start, stop, 2))
        return rows

    def materialize_rank_group_rows_cpu(self, cp_rank: int) -> List[int]:
        assert 0 <= cp_rank < self.cp_size
        rows = self.materialize_group_rows_cpu()
        pad = self.slot_groups * self.cp_size - len(rows)
        if pad > 0:
            rows.extend([-1] * pad)
        return rows[cp_rank :: self.cp_size]


def plan_cp_c2_local_groups_cpu(
    seq_lens_cpu: Sequence[int],
    extend_lens_cpu: Sequence[int],
    cp_size: int,
) -> Optional[CpLocalC2CpuPlan]:
    """Build the exact completing-row schedule for C2 prefill over ``num_reqs``
    requests, handling odd cached prefixes and ragged multi-request boundaries."""
    if cp_size <= 0:
        return None
    num_reqs = len(extend_lens_cpu)
    if len(seq_lens_cpu) < num_reqs:
        return None
    spans: List[Tuple[int, int]] = []
    row_start = 0
    num_groups = 0
    for seq_raw, len_raw in zip(seq_lens_cpu[:num_reqs], extend_lens_cpu):
        seq_i = int(seq_raw)
        len_i = int(len_raw)
        if len_i < 0 or seq_i < len_i:
            return None
        cached_i = seq_i - len_i
        first_k = 1 - (cached_i & 1)
        if len_i > first_k:
            start = row_start + first_k
            stop = row_start + len_i
            num_groups += (stop - start + 1) // 2
            spans.append((start, stop))
        row_start += len_i
    slot_groups = (num_groups + cp_size - 1) // cp_size if num_groups > 0 else 0
    return CpLocalC2CpuPlan(
        total_tokens=row_start,
        num_groups=num_groups,
        slot_groups=slot_groups,
        cp_size=cp_size,
        request_spans=tuple(spans),
    )


@dataclass(frozen=True)
class CpLocalC2Prepared:
    """Phase-1 output handed from ``finish_projected()`` to ``_forward_low_ratio_sources_cp``."""

    is_cp_c2_local_prepared: ClassVar[bool] = True

    gathered_bf16: torch.Tensor
    group_rows: torch.Tensor
    slot_groups: int
    cp_size: int
    total_tokens: int


def _get_or_build_cp_c2_group_tensors(
    forward_batch,
    cpu_plan: CpLocalC2CpuPlan,
    *,
    cp_rank: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
        is_in_breakable_cuda_graph,
    )
    from sglang.srt.utils.device import async_h2d_tensor

    can_cache = (
        not torch.cuda.is_current_stream_capturing()
        and not is_in_breakable_cuda_graph()
    )
    key = (
        cpu_plan.total_tokens,
        cpu_plan.num_groups,
        cpu_plan.cp_size,
        cp_rank,
        cpu_plan.request_spans,
        device,
    )
    if can_cache:
        cached = getattr(forward_batch, "_dsv4_cp_c2_group_tensors", None)
        if cached is not None and cached[0] == key:
            return cached[1]

    pad = cpu_plan.slot_groups * cpu_plan.cp_size - cpu_plan.num_groups
    if len(cpu_plan.request_spans) == 1:
        start, stop = cpu_plan.request_spans[0]
        group_rows = torch.arange(start, stop, 2, dtype=torch.int32, device=device)
        padded = (
            group_rows
            if pad == 0
            else torch.nn.functional.pad(group_rows, (0, pad), value=-1)
        )
        group_rows_r = padded[cp_rank :: cpu_plan.cp_size].contiguous()
    else:
        chunks = [
            torch.arange(s, e, 2, dtype=torch.int32) for s, e in cpu_plan.request_spans
        ]
        group_rows_cpu = torch.cat(chunks, dim=0)
        padded_cpu = (
            group_rows_cpu
            if pad == 0
            else torch.nn.functional.pad(group_rows_cpu, (0, pad), value=-1)
        )
        group_rows_r_cpu = padded_cpu[cp_rank :: cpu_plan.cp_size].contiguous()
        packed_gpu = async_h2d_tensor(
            torch.cat([group_rows_cpu, group_rows_r_cpu], dim=0), device
        )
        group_rows = packed_gpu[: cpu_plan.num_groups]
        group_rows_r = packed_gpu[cpu_plan.num_groups :]

    pair = (group_rows, group_rows_r)
    if can_cache:
        forward_batch._dsv4_cp_c2_group_tensors = (key, pair)
    return pair


def _resolve_compressor_layer(compressor, attn_backend):
    layer_ref = getattr(compressor, "_cp_c2_layer_ref", None)
    if layer_ref is not None:
        return layer_ref()
    direct_layer = getattr(compressor, "_cp_c2_layer", None)
    if direct_layer is not None:
        return direct_layer
    model = getattr(getattr(attn_backend, "model_runner", None), "model", None)
    if model is not None:
        for mod in model.modules():
            if getattr(mod, "compressor", None) is compressor and hasattr(
                mod, "layer_id"
            ):
                compressor._cp_c2_layer_ref = weakref.ref(mod)
                return mod
    return None


def _try_start_cp_c2_local_compress(
    *, compressor, x: torch.Tensor, forward_batch
) -> Optional[Callable[[], CpLocalC2Prepared]]:
    """Attempt Phase-1 CP C2 local/neighbor pair-pooling into 1/8-payload BF16
    all-gather before ``wq_b``. Every check here is strictly rank-uniform across
    ``attn_cp_group`` so all CP ranks take the identical branch."""
    if (
        compressor is None
        or getattr(compressor, "compress_ratio", None) != 2
        or not getattr(compressor, "use_fused_gate", False)
        or not x.is_cuda
        or torch.version.hip is not None
        or compressor.cp_c2_local_min_rows is None
        or not isinstance(get_cp_strategy(), InterleaveCPStrategy)
        or torch.cuda.is_current_stream_capturing()
    ):
        return None

    cp_meta = getattr(forward_batch, "attn_cp_metadata", None)
    if cp_meta is None or getattr(cp_meta, "gather_index", None) is not None:
        return None

    from sglang.srt.model_executor.forward_context import (
        get_attn_backend,
        has_forward_context,
    )

    if not has_forward_context():
        return None
    attn_backend = get_attn_backend()
    prepare_fn = getattr(attn_backend, "prepare_cp_c2_local_compress", None)
    if prepare_fn is None:
        return None

    parallel = get_parallel()
    cp_size = parallel.attn_cp_size
    cp_rank = parallel.attn_cp_rank
    send_rows, slot_rows = interleave_gather_layout(
        cp_meta,
        cp_rank=cp_rank,
        cp_size=cp_size,
        local_rows=x.shape[0],
    )
    if slot_rows < compressor.cp_c2_local_min_rows:
        return None

    extend_lens_cpu = _as_cpu_int_list(
        getattr(forward_batch, "extend_seq_lens_cpu", None)
    )
    seq_lens_cpu = _as_cpu_int_list(getattr(forward_batch, "seq_lens_cpu", None))
    if extend_lens_cpu is None or seq_lens_cpu is None:
        return None
    cpu_plan = plan_cp_c2_local_groups_cpu(seq_lens_cpu, extend_lens_cpu, cp_size)
    if (
        cpu_plan is None
        or cpu_plan.num_groups == 0
        or cpu_plan.total_tokens <= 0
        or cpu_plan.total_tokens > int(cp_meta.total_seq_lens)
    ):
        return None

    layer = _resolve_compressor_layer(compressor, attn_backend)
    if layer is None:
        return None
    backend_inputs = prepare_fn(layer, forward_batch, total=cpu_plan.total_tokens)
    if backend_inputs is None:
        return None

    req_global, pos_global, raw_out_loc, fused_offsets, ring_size, kv_state = (
        backend_inputs
    )
    head_dim = int(compressor.norm.weight.shape[0])
    symm_proj = get_cp_symm_staging(
        parallel.attn_cp_group,
        user="c2_proj_fp32",
        cols=2 * head_dim,
        dtype=torch.float32,
    )
    comm_bf16 = get_cp_prefill_symm(
        parallel.attn_cp_group,
        user="c2_pool_bf16",
        width=head_dim,
    )
    slot_groups = cpu_plan.slot_groups
    if (
        symm_proj is None
        or comm_bf16 is None
        or not symm_proj.fits(slot_rows, 2 * head_dim)
        or not comm_bf16.fits_rows(slot_groups, head_dim, torch.bfloat16)
    ):
        return None

    from sglang.kernels.ops.attention.dsv4.low_ratio_compress import (
        c2_cp_local_pool_and_store_tail,
    )

    group_rows, group_rows_r = _get_or_build_cp_c2_group_tensors(
        forward_batch,
        cpu_plan,
        cp_rank=cp_rank,
        device=x.device,
    )

    # Keep M = x.shape[0] identical to compressor.project(x) so cuBLAS selects the
    # exact same GEMM tile (0-ULP bitwise match even on bucket-padded chunks).
    proj_local = compressor.project_fused(x)
    peer_ptrs = symm_proj.publish(proj_local, send_rows=send_rows)
    start_loc_i32, extend_seq_lens_i32 = fused_offsets

    def _pool_into_own(own_bf16: torch.Tensor) -> None:
        c2_cp_local_pool_and_store_tail(
            peer_ptrs,
            kv_state,
            pos_global,
            req_global,
            raw_out_loc,
            group_rows_r,
            start_loc_i32,
            extend_seq_lens_i32,
            ring_size=ring_size,
            out=own_bf16,
        )

    pending_bf16 = comm_bf16.start_gather_direct(
        rows=slot_groups,
        width=head_dim,
        dtype=torch.bfloat16,
        write_own=_pool_into_own,
    )
    total_tokens = cpu_plan.total_tokens

    def finish_projected() -> CpLocalC2Prepared:
        return CpLocalC2Prepared(
            gathered_bf16=pending_bf16.finish_parts()[0],
            group_rows=group_rows,
            slot_groups=slot_groups,
            cp_size=cp_size,
            total_tokens=total_tokens,
        )

    return finish_projected


# ---------------------------------------------------------------------------
# MoE
# ---------------------------------------------------------------------------


def cp_moe_symm_supported(mlp) -> bool:
    """Whether ``mlp`` splits into what CpMoeSymmTransport runs: routed experts
    on the Humming runner and a separate, TP-sharded shared expert whose output
    the MoE adds to the routed rows before the TP sum."""
    return (
        mlp.shared_experts is not None
        and mlp.num_fused_shared_experts == 0
        and not mlp._shared_expert_tp1
        and not mlp._fuse_shared_experts_inside_sbo
        and not mlp._enable_a2a_moe
        and not mlp.reduce_results
        and get_moe_runner_backend().is_humming()
        and not envs.SGLANG_OPT_MOE_QUANT_ONCE.get()
    )


def cp_local_router_supported(mlp, *, allow_draft: bool = False) -> bool:
    """Whether ``mlp`` may route a CP rank's own rows and take their gathered
    top-k: a Humming runner reads only the ids and weights, and nothing else
    observes the rows routed together (EPLB, recorders, expert simulation).

    CP prefill stays strictly at ``_LOCAL_ROUTER_WEIGHT_SHAPE`` (384, 5120);
    decode ``dp_local_router`` opts in ``allow_draft=True`` for the 128-expert
    DSpark draft when ``SGLANG_OPT_DSV41_DRAFT_DP_LOCAL_ROUTER=1``.
    """
    gate = mlp.gate
    weight_shape = tuple(gate.weight.shape)
    shape_ok = weight_shape == _LOCAL_ROUTER_WEIGHT_SHAPE or (
        allow_draft and weight_shape == _DRAFT_LOCAL_ROUTER_WEIGHT_SHAPE
    )
    return (
        get_moe_runner_backend().is_humming()
        and torch.cuda.get_device_name() in _LOCAL_ROUTER_DEVICES
        and gate.weight.dtype == torch.bfloat16
        and shape_ok
        and envs.SGLANG_OPT_BF16_FP32_GEMM_ALGO.get() in ("cublas", "deep_gemm")
        and not get_exec().deterministic.enable_deterministic_inference
        and not get_exec().moe.enable_eplb
        and get_exec().moe.expert_distribution_recorder_mode is None
        and not get_exec().features.enable_return_routed_experts
        and not envs.SGLANG_SIMULATE_UNIFORM_EXPERTS.get()
        and not envs.SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS.get()
    )


def _pack_topk(topk_ids: torch.Tensor, topk_weights: torch.Tensor) -> torch.Tensor:
    """[rows, 2 * topk] int32: the ids, then the fp32 weights' bits."""
    return torch.cat([topk_ids, topk_weights.view(torch.int32)], dim=1)


def _unpack_topk(packed: torch.Tensor, topk: int) -> StandardTopKOutput:
    return StandardTopKOutput(
        packed[:, topk : 2 * topk].contiguous().view(torch.float32),
        packed[:, :topk].contiguous(),
        None,
    )


def _routes_by_token_id(mlp) -> bool:
    # Hash routing, and the VL bias that image-token rows take, read each row's id.
    gate = getattr(mlp, "gate", None)
    return bool(
        getattr(mlp, "is_hash", False)
        or getattr(gate, "e_score_correction_bias_vl", None) is not None
    )


def _route_local_rows(
    mlp, hidden_states: torch.Tensor, input_ids_global, *, route_rows: int
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """(top-k ids, weights) of this rank's CP rows, routed as ``route_rows`` rows
    (the rows repeated), or None when their dtypes cannot ride the side payload."""
    parallel = get_parallel()
    local_ids = None
    if _routes_by_token_id(mlp):
        # Rank-major like the gathered rows: this rank's ids are one block.
        local_ids = input_ids_global.tensor_split(parallel.attn_cp_size)[
            parallel.attn_cp_rank
        ]
    return _route_rows(mlp, hidden_states, local_ids, route_rows=route_rows)


def _route_rows_with_mask(
    mlp,
    hidden_states: torch.Tensor,
    local_ids,
    *,
    route_rows: int,
    local_live_rows: Optional[torch.Tensor] = None,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, bool]]:
    rows = hidden_states.shape[0]
    route_states = hidden_states
    if route_rows != rows:
        assert route_rows > rows
        if route_rows % rows == 0:
            repeats = route_rows // rows
            route_states = hidden_states.repeat(repeats, 1)
            if local_ids is not None:
                local_ids = local_ids.repeat(repeats)
        else:
            route_states = hidden_states.new_empty((route_rows, hidden_states.shape[1]))
            route_states[:rows].copy_(hidden_states)
            route_states[rows:].zero_()
            if local_ids is not None:
                padded_ids = local_ids.new_empty((route_rows,))
                padded_ids[:rows].copy_(local_ids)
                padded_ids[rows:].zero_()
                local_ids = padded_ids
    logits = mlp.gate(route_states)
    can_fuse_pad = local_live_rows is not None and route_rows == rows
    ctx = (
        get_forward().scoped(dp_moe_live_rows=local_live_rows)
        if can_fuse_pad
        else nullcontext()
    )
    with ctx:
        # The top-k the gathered rows take in DeepseekV2MoE.forward_normal.
        if not mlp.is_hash and mlp.gate.e_score_correction_bias_vl is not None:
            topk = vision_topk(mlp, logits, local_ids)
        else:
            kwargs = {"input_ids": local_ids} if mlp.is_hash else {}
            topk = mlp.topk(route_states, logits, **kwargs)
    ids = topk.topk_ids if route_rows == rows else topk.topk_ids[:rows]
    weights = topk.topk_weights if route_rows == rows else topk.topk_weights[:rows]
    if ids.dtype != torch.int32 or weights.dtype != torch.float32:
        return None
    pad_masked = (
        can_fuse_pad
        and isinstance(topk, DpPadMaskedTopKOutput)
        and getattr(topk, "dp_live_rows", None) is local_live_rows
    )
    return ids, weights, pad_masked


def _route_rows(
    mlp,
    hidden_states: torch.Tensor,
    local_ids,
    *,
    route_rows: int,
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    routed = _route_rows_with_mask(
        mlp,
        hidden_states,
        local_ids,
        route_rows=route_rows,
    )
    if routed is None:
        return None
    ids, weights, _ = routed
    return ids, weights


class DpLocalRouteHandle:
    """This DP rank's top-k, routed on the MoE's alt stream. Calling it all-gathers
    the top-k in the row order of the hidden gather; a caller that carries the
    top-k in its own gather takes ``local_packed`` and ``unpack`` instead."""

    def __init__(
        self,
        *,
        stream: Optional[torch.cuda.Stream],
        ids: torch.Tensor,
        weights: torch.Tensor,
        gathered_rows: int,
        release_guarded: bool = False,
        dp_live_rows: Optional[torch.Tensor] = None,
        ag_global_tokens: Optional[torch.Tensor] = None,
    ):
        self._stream = stream
        self._ids = ids
        self._weights = weights
        self._gathered_rows = gathered_rows
        self._release_guarded = release_guarded
        self._dp_live_rows = dp_live_rows
        self._ag_global_tokens = ag_global_tokens

    def _wait_ready(self) -> None:
        if self._stream is not None:
            current = torch.cuda.current_stream()
            current.wait_stream(self._stream)
            if self._ids.is_cuda:
                self._ids.record_stream(current)
            if self._weights.is_cuda:
                self._weights.record_stream(current)

    def _wrap_topk(
        self, weights: torch.Tensor, ids: torch.Tensor
    ) -> StandardTopKOutput:
        if self._dp_live_rows is not None:
            return DpPadMaskedTopKOutput(weights, ids, None, self._dp_live_rows)
        return StandardTopKOutput(weights, ids, None)

    @property
    def packed_cols(self) -> int:
        return 2 * self._ids.shape[1]

    def local_packed(self) -> torch.Tensor:
        """[rows, 2 * topk] int32 on the current stream, after the routing landed."""
        self._wait_ready()
        return _pack_topk(self._ids, self._weights)

    def unpack(self, gathered: torch.Tensor) -> StandardTopKOutput:
        unpacked = _unpack_topk(gathered, self._ids.shape[1])
        return self._wrap_topk(unpacked.topk_weights, unpacked.topk_ids)

    def try_gather_with_hidden(
        self,
        global_hidden: torch.Tensor,
        local_hidden: torch.Tensor,
        forward_batch,
        *,
        release_guarded: bool = False,
    ) -> Optional[StandardTopKOutput]:
        """Fuse hidden states and (topk_ids, topk_weights) into one 3-plane
        1-barrier NVLink multicast pull, or return None for the two-step path."""
        if global_hidden.shape[0] != self._gathered_rows:
            return None
        gathered = try_dp_all_gather_hidden_topk_3plane(
            global_hidden,
            local_hidden,
            self._ids,
            self._weights,
            forward_batch,
            release_guarded=release_guarded and self._release_guarded,
            before_launch=self._wait_ready,
        )
        if gathered is None:
            return None
        out_ids, out_weights = gathered
        return self._wrap_topk(out_weights, out_ids)

    def __call__(self) -> StandardTopKOutput:
        self._wait_ready()
        gathered_2plane = try_dp_all_gather_topk_2plane(
            self._ids,
            self._weights,
            gathered_rows=self._gathered_rows,
            release_guarded=self._release_guarded,
            ag_global_tokens=self._ag_global_tokens,
        )
        if gathered_2plane is not None:
            out_ids, out_weights = gathered_2plane
            return self._wrap_topk(out_weights, out_ids)
        packed = _pack_topk(self._ids, self._weights)
        gathered = packed.new_empty((self._gathered_rows, packed.shape[1]))
        dp_all_gather_rows(gathered, packed)
        return self.unpack(gathered)


def start_dp_local_route(
    mlp,
    local_hidden_states: torch.Tensor,
    *,
    gathered_rows: int,
    input_ids_global,
    release_guarded: bool = False,
    dp_live_rows: Optional[torch.Tensor] = None,
    ag_global_tokens: Optional[torch.Tensor] = None,
) -> Optional[DpLocalRouteHandle]:
    """Route this DP rank's (padded) rows on the MoE's alt stream, overlapping the
    hidden all-gather the caller issues next. None: the MoE routes the gathered rows."""
    parallel = get_parallel()
    rows, world = local_hidden_states.shape[0], parallel.attn_dp_size
    if (
        not is_dp_max_padding()
        or rows == 0
        or rows * world != gathered_rows
        or mlp.alt_stream is None
        or (
            _routes_by_token_id(mlp)
            and (input_ids_global is None or input_ids_global.shape[0] != gathered_rows)
        )
    ):
        return None
    dp_rank = parallel.attn_dp_rank
    # Rank-major like the gathered rows: this rank's ids are one block.
    local_ids = (
        input_ids_global.tensor_split(world)[dp_rank]
        if _routes_by_token_id(mlp)
        else None
    )
    # 1-element view into the graph-owned [world] live-row buffer so each rank
    # masks its own padded tail [dp_live_rows[dp_rank] .. rows) in the local
    # router before gathering, eliminating post-gather _mask_pad_routes.
    local_live_rows = None
    if (
        dp_live_rows is not None
        and dp_live_rows.ndim == 1
        and dp_live_rows.numel() == world
        and dp_live_rows.dtype == torch.int32
        and dp_live_rows.is_contiguous()
        and dp_live_rows.device == local_hidden_states.device
        and 0 <= dp_rank < world
    ):
        local_live_rows = dp_live_rows[dp_rank : dp_rank + 1]
    stream = mlp.alt_stream
    stream.wait_stream(torch.cuda.current_stream())
    if local_hidden_states.is_cuda:
        local_hidden_states.record_stream(stream)
    if local_ids is not None and local_ids.is_cuda:
        local_ids.record_stream(stream)
    if local_live_rows is not None and local_live_rows.is_cuda:
        local_live_rows.record_stream(stream)
    with torch.cuda.stream(stream):
        local = _route_rows_with_mask(
            mlp,
            local_hidden_states,
            local_ids,
            route_rows=rows,
            local_live_rows=local_live_rows,
        )
    assert local is not None, "the DP local router needs int32 / fp32 top-k"
    ids, weights, pad_masked = local
    promoted_live_rows = (
        dp_live_rows if pad_masked and dp_fuse_pad_sentinels_agreed() else None
    )
    return DpLocalRouteHandle(
        stream=stream,
        ids=ids,
        weights=weights,
        gathered_rows=gathered_rows,
        release_guarded=release_guarded,
        dp_live_rows=promoted_live_rows,
        ag_global_tokens=ag_global_tokens,
    )


def shared_on_landed_shards(
    shared_fn: Callable[[torch.Tensor], torch.Tensor], pending: CpPendingGather
) -> List[torch.Tensor]:
    """``shared_fn`` (the TP-sharded shared expert) of every shard's rows, one call
    per block of landed shards; entry p holds shard p's rows. Bitwise one call on
    all the rows only where its GEMMs give a row the same bits at every row count."""
    rows = pending.rows
    shared: List[Optional[torch.Tensor]] = [None] * pending.world_size
    for lo, hi in pending.runs():
        out = shared_fn(pending.rows_of(lo, hi))
        for p in range(lo, hi):
            shared[p] = out[(p - lo) * rows : (p - lo + 1) * rows]
    return shared


def _comm_coalesced_shared_expert_enabled(comm) -> bool:
    if isinstance(comm, CpPrefillSymm):
        return comm.coalesced_shared_expert_enabled
    return bool(getattr(comm, "coalesced_shared_expert_enabled", False))


def _comm_pipelined_gather_enabled(comm) -> bool:
    if isinstance(comm, CpPrefillSymm):
        return comm.pipelined_gather_enabled
    return bool(getattr(comm, "pipelined_gather_enabled", False))


def reduce_scatter_with_shared(
    comm: CpPrefillSymm,
    *,
    routed: torch.Tensor,
    shared: List[torch.Tensor],
    rows: int,
    deferred: Optional["HummingDeferredMulSum"] = None,
    defer_sum_rows: Optional[int] = None,
) -> "torch.Tensor | CpMoeScatteredSlots":
    """This rank's ``rows`` rows of the TP sum of ``routed + shared`` ([W * rows,
    hidden] partials on every rank): the MoE's ``routed += shared`` (one bf16
    rounding) is written straight into each owner's slot, then summed there.

    With ``deferred`` (the humming run left its weighted sum unwritten, ``routed``
    is not read) one launch computes every owner's rows and writes them there."""
    reduce_kwargs = {} if defer_sum_rows is None else {"defer_sum_rows": defer_sum_rows}
    if deferred is not None:

        def write_all(outs: List[torch.Tensor]) -> None:
            if comm.reduce_peer_bases is not None:
                from sglang.kernels.ops.communication.cp_moe_scatter import (
                    try_moe_fused_mul_sum_scatter_cp8,
                )

                kwargs = deferred.mul_sum_kwargs
                assert kwargs is not None
                if try_moe_fused_mul_sum_scatter_cp8(
                    kwargs["inputs"],
                    kwargs["topk_weights"],
                    kwargs["topk_ids"],
                    rows=rows,
                    rank=comm.rank,
                    peer_bases=comm.reduce_peer_bases,
                    shared=shared,
                    routed_scaling_factor=kwargs["routed_scaling_factor"],
                ):
                    return
            deferred.write_all_rows_with_shared_add(
                rows=rows, rank=comm.rank, outputs=outs, shared=shared
            )

        return comm.reduce_scatter(rows, write_all=write_all, **reduce_kwargs)

    def write_rows(p: int, out: torch.Tensor) -> None:
        torch.add(routed[p * rows : (p + 1) * rows], shared[p], out=out)

    return comm.reduce_scatter(rows, write_rows, **reduce_kwargs)


def _fp8_gather_cols(hidden: int) -> int:
    # bf16 columns of an fp8-gathered row: two fp8 copies of it (the humming w13
    # input, the shared gate_up input) and its fp32 per-32-column scales.
    return hidden + hidden // 32 * 2


def _shared_gate_up_takes_prequant(
    mlp,
    rows: int,
    *,
    world_size: Optional[int] = None,
    coalesced: bool = False,
) -> bool:
    """Whether the TP-sharded shared expert's gate_up GEMM, run on blocks of ``rows``
    and ``2 * rows`` gathered rows (or ``1..(world_size - 1) * rows`` when peer
    chunks are coalesced), takes their block32 ue8m0 quant (row-major scales) to
    the GEMM its bf16 input would take: the SM90 block32 routes put none of those
    row counts on the swap-AB or Triton GEMM, so every block takes DeepGEMM."""
    shared = getattr(mlp, "shared_experts", None)
    gate_up = getattr(shared, "gate_up_proj", None)
    if gate_up is None:
        return False

    from sglang.kernels.ops.gemm.fp8_block32_swapab import lookup_swapab
    from sglang.srt.layers.quantization.fp8 import (
        Fp8Config,
        Fp8LinearMethod,
        _dsv41_block32_routes,
    )
    from sglang.srt.layers.quantization.fp8_utils import (
        _deepgemm_block_fp8_supported,
    )

    method = gate_up.quant_method
    if not (
        isinstance(method, Fp8LinearMethod)
        and isinstance(method.quant_config, Fp8Config)
        and method.block_quant
        and not method.use_mxfp8
        and not method.block_fp8_as_mxfp8
        and list(method.weight_block_size) == [32, 32]
        and method.quant_config.scale_fmt == "ue8m0"
    ):
        return False
    routes = _dsv41_block32_routes(weight_block_size=[32, 32], act_scale_ue8m0=True)
    n, k = gate_up.weight.shape
    if coalesced and world_size is not None:
        # Coalesced peer chunks across ranks span 1..max(world_size, 2)-1 shards
        # (e.g. (rows,) for W==2, (rows, ..., 7*rows) for W==8); check the full
        # rank-uniform set so every CP rank agrees on prequant.
        chunk_counts = tuple(shards * rows for shards in range(1, max(world_size, 2)))
    else:
        chunk_counts = (rows, 2 * rows)
    if not (
        routes is not None
        and _deepgemm_block_fp8_supported((n, k), [32, 32], torch.bfloat16)
        and all(
            m > routes.triton_max_m and lookup_swapab(routes.swapab, n, k, m) is None
            for m in chunk_counts
        )
    ):
        return False
    if coalesced:
        # Also verify down_proj keeps DeepGEMM bits across all coalesced chunk
        # sizes (no swap-AB split > 1 K-reduction divergence).
        down = getattr(shared, "down_proj", None)
        if down is not None and hasattr(down, "weight"):
            dn, dk = down.weight.shape
            for m in chunk_counts:
                cfg = lookup_swapab(routes.swapab, dn, dk, m)
                if cfg is not None and getattr(cfg, "split", 1) > 1:
                    return False
    return True


def _start_fp8_gather(
    comm: CpPrefillSymm,
    mlp,
    hidden_states: torch.Tensor,
    topk: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    *,
    slot_rows: Optional[int] = None,
    stage1: Optional[
        Callable[
            [torch.Tensor, torch.Tensor], Optional[Tuple[torch.Tensor, torch.Tensor]]
        ]
    ] = None,
    route_before_quant: Optional[
        Callable[[], Optional[Tuple[torch.Tensor, torch.Tensor]]]
    ] = None,
    join_route: Optional[
        Callable[
            [Optional[Tuple[torch.Tensor, torch.Tensor]]],
            Optional[Tuple[torch.Tensor, torch.Tensor]],
        ]
    ] = None,
) -> Optional[Tuple[CpPendingGather, int]]:
    """Gather this rank's rows already quantized for both consumers instead of the
    bf16 rows they would each quantize again on every rank: the humming w13 input
    (fp8, per-row scales riding the side payload behind the top-k) and the shared
    gate_up input (block32 fp8 + scales), about the bf16 bytes. Both quants are
    row-local, so the consumers' results are bitwise. None: not this layer.

    ``stage1(q_shared, scale_shared)``, in place of ``topk``, runs between the
    quant and the gather and returns the top-k the side payload carries: the
    intra-layer overlap routes this rank's rows on a side stream there while this
    rank's own shared-expert shard runs on those two quantized tensors here.

    Under ``SGLANG_OPT_DSV41_CP_PIPELINED_GATHER=1``, ``route_before_quant`` /
    ``join_route`` fork local routing before quantization (overlapping router
    GEMM with dual FP8 quantization), write the quantized planes and packed
    routes directly into this rank's symmetric slots (zero copy), and publish
    NVLink peer pulls before this rank's own shared-expert shard runs."""
    if route_before_quant is not None:
        assert stage1 is None and topk is None and join_route is not None
    elif stage1 is None and topk is None:
        return None
    rows = hidden_states.shape[0] if slot_rows is None else slot_rows
    if rows % 4 != 0:
        return None
    coalesced = _comm_coalesced_shared_expert_enabled(comm)
    takes_prequant = (
        _shared_gate_up_takes_prequant(
            mlp, rows, world_size=comm.world_size, coalesced=True
        )
        if coalesced
        else _shared_gate_up_takes_prequant(mlp, rows)
    )
    if not takes_prequant:
        return None
    from sglang.srt.layers.moe.moe_runner.humming import (
        humming_quant_input_rows,
        humming_supports_row_pre_quant,
    )

    ragged_dual = (
        envs.SGLANG_OPT_DSV41_CP_RAGGED_DUAL_QUANT.get() and comm.world_size in (4, 8)
    )
    use_dual = (
        (ragged_dual or envs.SGLANG_OPT_DSV41_CP_DUAL_FP8_QUANT.get())
        and humming_supports_row_pre_quant(mlp.experts)
        and hidden_states.is_cuda
        and hidden_states.dtype in (torch.bfloat16, torch.float16)
        and hidden_states.ndim == 2
        and hidden_states.stride(1) == 1
        and 0 < hidden_states.shape[1] <= 8192
        and hidden_states.shape[1] % 32 == 0
    )
    if _comm_pipelined_gather_enabled(comm) and stage1 is None and use_dual:
        hidden = hidden_states.shape[1]
        top_k = topk[0].shape[1] if topk is not None else mlp.config.num_experts_per_tok
        part_specs = (
            (hidden, torch.float8_e4m3fn),
            (hidden, torch.float8_e4m3fn),
            (hidden // 32, torch.float32),
        )
        side_cols = 2 * top_k + 1
        if not (
            comm.fits_planar(rows, part_specs) and comm.fits_side_shape(rows, side_cols)
        ):
            return None

        def _write_own(
            own_parts: Tuple[torch.Tensor, ...],
            own_side: Optional[torch.Tensor],
        ) -> bool:
            routed_in_flight = (
                route_before_quant() if route_before_quant is not None else None
            )
            own_q, own_q_shared, own_scale_shared = own_parts
            _, scale, _, _ = dual_fp8_row_and_block32_act_quant_ue8m0_mn_major(
                hidden_states,
                quanted_row_out=own_q,
                quanted_blk_out=own_q_shared,
                scale_blk_out=own_scale_shared,
                padded_rows=rows,
                row_major_scales=True,
            )
            local_topk = (
                join_route(routed_in_flight) if route_before_quant is not None else topk
            )
            if local_topk is None:
                return False
            assert own_side is not None
            ids, weights = local_topk
            assert ids.shape[1] == top_k and weights.shape[1] == top_k
            if (
                ids.is_cuda
                and weights.is_cuda
                and scale.is_cuda
                and ids.dtype == torch.int32
                and weights.dtype == torch.float32
                and scale.dtype == torch.float32
                and scale.shape == (rows, 1)
                and scale.is_contiguous()
                and ids.stride(1) == 1
                and weights.stride(1) == 1
            ):
                pack_cp_routes(ids, weights, scale, out=own_side)
            else:
                padded_ids, padded_weights = _pad_topk_inactive(ids, weights, rows)
                torch.cat(
                    [
                        padded_ids,
                        padded_weights.contiguous().view(torch.int32),
                        scale.contiguous().view(torch.int32),
                    ],
                    dim=1,
                    out=own_side,
                )
            return True

        pending = comm.start_gather_planar_direct(
            rows=rows,
            part_specs=part_specs,
            side_cols=side_cols,
            early_parts=_SHARED_EXPERT_PARTS,
            write_own=_write_own,
        )
        if pending is None:
            return None
        return pending, 1

    routed_in_flight = route_before_quant() if route_before_quant is not None else None
    if use_dual:
        if ragged_dual:
            q, scale, q_shared, scale_shared = (
                dual_fp8_row_and_block32_act_quant_ue8m0_mn_major(
                    hidden_states, padded_rows=rows, row_major_scales=True
                )
            )
        else:
            q, scale, q_shared, scale_shared = (
                dual_fp8_row_and_block32_act_quant_ue8m0_mn_major(
                    _pad_rows_zero(hidden_states, rows)
                )
            )
    else:
        gather_states = _pad_rows_zero(hidden_states, rows)
        quant = humming_quant_input_rows(mlp.experts, gather_states)
        if quant is None:
            if route_before_quant is not None:
                join_route(routed_in_flight)
            return None
        q, scale = quant
        q_shared, scale_shared = block32_act_quant_ue8m0_mn_major(gather_states)
    parts = [q, q_shared, scale_shared.contiguous()]
    if route_before_quant is not None:
        topk = join_route(routed_in_flight)
    elif stage1 is not None:
        assert topk is None, "stage1 produces the top-k the side payload carries"
        # The exact tensors this rank's own slot is filled from, so the shard the
        # caller runs on them is bitwise the shard it would run on the gathered
        # planes.
        topk = stage1(parts[1], parts[2])
    if topk is None:
        return None
    if (
        ragged_dual
        and scale.is_cuda
        and scale.shape[1] == 1
        and scale.is_contiguous()
        and all(t.stride(1) == 1 for t in topk)
    ):
        side = pack_cp_routes(*topk, scale)
    else:
        topk = _pad_topk_inactive(*topk, rows)
        side = torch.cat([_pack_topk(*topk), scale.view(torch.int32)], dim=1)
    if not (comm.fits(parts) and comm.fits_side(side, rows)):
        return None
    pending = comm.start_gather_planar(
        parts, side=side, early_parts=_SHARED_EXPERT_PARTS
    )
    return pending, scale.shape[1]


def _shared_on_landed_planes(
    mlp, pending: CpPendingGather, own_shared: Optional[torch.Tensor] = None
) -> List[torch.Tensor]:
    """shared_on_landed_shards of an fp8 gather: the shared expert takes each
    block's gathered block32 quant as its gate_up input, waiting only for those
    planes under a two-phase pull.

    ``own_shared`` is this rank's shard, already run on its local quant: the
    plan's first run is always this rank's single shard, so that run is skipped
    and its rows come from there instead."""
    rows = pending.rows
    shared: List[Optional[torch.Tensor]] = [None] * pending.world_size
    for lo, hi in pending.runs():
        if own_shared is not None and (lo, hi) == (pending.rank, pending.rank + 1):
            shared[pending.rank] = own_shared
            continue
        q, scale = pending.planes_of(lo, hi, parts=_SHARED_EXPERT_PARTS)
        out = mlp._forward_shared_experts(q, pre_quant_input=(q, scale))
        for p in range(lo, hi):
            shared[p] = out[(p - lo) * rows : (p - lo + 1) * rows]
    return shared


def _side_humming_scale(
    side: torch.Tensor, top_k: int, scale_cols: int
) -> torch.Tensor:
    """The gathered per-row humming fp8 scales riding behind the top-k."""
    return side[:, 2 * top_k : 2 * top_k + scale_cols].contiguous().view(torch.float32)


def _pad_rows_zero(x: torch.Tensor, target_rows: int) -> torch.Tensor:
    if x.shape[0] == target_rows:
        return x
    assert x.shape[0] < target_rows
    padded = x.new_empty((target_rows, *x.shape[1:]))
    padded[: x.shape[0]].copy_(x)
    padded[x.shape[0] :].zero_()
    return padded


def _pad_topk_inactive(
    ids: torch.Tensor, weights: torch.Tensor, target_rows: int
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Pad top-k outputs to ``target_rows`` with inactive sentinel routes (-1, 0.0)
    so Humming indexed/grouped MoE and fused mul-sum skip dummy rows completely."""
    orig_rows = ids.shape[0]
    if orig_rows == target_rows:
        return ids, weights
    assert orig_rows < target_rows
    padded_ids = ids.new_empty((target_rows, ids.shape[1]))
    padded_ids[:orig_rows].copy_(ids)
    padded_ids[orig_rows:].fill_(-1)
    padded_weights = weights.new_empty((target_rows, weights.shape[1]))
    padded_weights[:orig_rows].copy_(weights)
    padded_weights[orig_rows:].zero_()
    return padded_ids, padded_weights


def _resolve_local_token_ids(
    *,
    orig_rows: int,
    cp_rank: int,
    cp_size: int,
    input_ids: Optional[torch.Tensor],
    input_ids_global: Optional[torch.Tensor],
    actual_tokens: Optional[List[int]],
) -> Optional[torch.Tensor]:
    if input_ids is not None and input_ids.shape[0] == orig_rows:
        return input_ids
    if input_ids_global is None:
        return None
    if actual_tokens is not None and len(actual_tokens) == cp_size:
        if all(n == actual_tokens[0] for n in actual_tokens) and input_ids_global.shape[
            0
        ] == sum(actual_tokens):
            return input_ids_global[cp_rank * orig_rows : (cp_rank + 1) * orig_rows]
        return None
    if input_ids_global.shape[0] == orig_rows * cp_size:
        return input_ids_global[cp_rank * orig_rows : (cp_rank + 1) * orig_rows]
    return None


class CpMoeSymmTransport(ComputeTransport):
    """The CP rows of one V4.1 MoE invocation over symmetric memory, in place of
    MoeTransport's NCCL all-gather and all-reduce; same source rows and sum."""

    def __init__(
        self,
        *,
        layer,
        hidden_states: torch.Tensor,
        forward_batch,
        call,
        rows,
        comm: CpPrefillSymm,
        local_router: bool,
        slot_rows: Optional[int] = None,
        min_actual_rows: Optional[int] = None,
        actual_tokens: Optional[List[int]] = None,
    ):
        mlp = layer.mlp
        self.rows = rows
        orig_rows = hidden_states.shape[0]
        self.orig_source_rows = orig_rows
        self.source_rows = orig_rows if slot_rows is None else slot_rows
        self._min_actual_rows = (
            orig_rows if min_actual_rows is None else min_actual_rows
        )
        if actual_tokens is not None:
            self._actual_tokens = actual_tokens
        else:
            cp_meta = getattr(forward_batch, "attn_cp_metadata", None)
            self._actual_tokens = getattr(cp_meta, "per_rank_actual_token", None)
        self._ragged_route = (
            local_router
            and envs.SGLANG_OPT_DSV41_CP_RAGGED_DUAL_QUANT.get()
            and comm.world_size in (4, 8)
        )
        self._row_invariant_route = (
            self._ragged_route
            and envs.SGLANG_OPT_BF16_FP32_GEMM_ALGO.get() == "cublas"
            and dsv41_sm90_row_invariant_router()
        )
        self._new_route_shape = (
            self._ragged_route
            and _local_router_target_rows(self.source_rows, comm.world_size) is None
        )
        self.input_ids, self.input_ids_global = call.input_ids, call.input_ids_global
        # The shared expert runs here, on the shards as they land.
        self.do_shared_local = True
        self.return_moe_output = False
        self.sum_in_return = True
        self._comm = comm
        self._fuse_slots = (
            envs.SGLANG_OPT_DSV41_CP_FUSED_SUM_SLOTS_MHC.get()
            and comm.world_size == 8
            and hidden_states.shape[1] == 5120
            and layer.boundary_pre_from_prev
            and layer.hc_cfg.sm90 is not None
            and layer.hc_cfg.mult == 4
            and layer.hc_cfg.hidden == 5120
            and envs.SGLANG_OPT_USE_TILELANG_MHC_POST.get()
            and not envs.SGLANG_OPT_USE_FLASHINFER_MHC.get()
        )
        self._batch = forward_batch
        self._deferred: Optional[HummingDeferredMulSum] = None
        # (fp8 gathered rows, their humming scales) of an fp8 gather, else None.
        self._pre_quant: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        top_k = mlp.config.num_experts_per_tok
        # Stage 2 of the intra-layer overlap runs on this stream; run_experts joins
        # it and hands the alignments it precomputed to the humming run.
        self._qstream: Optional[torch.cuda.Stream] = None
        self._precomputed_alignments: Optional[dict] = None
        self._precomputed_topk_ids: Optional[torch.Tensor] = None
        self._humming_scale: Optional[torch.Tensor] = None
        staged = (
            self._start_fp8_gather_intra_overlap(
                comm=comm, mlp=mlp, hidden_states=hidden_states, top_k=top_k
            )
            if self._intra_overlap_supported(mlp=mlp, local_router=local_router)
            else None
        )
        if staged is not None:
            # Stage 1 and 2 set input, _pre_quant and topk_output.
            self._shared, self.input, self._pre_quant, self.topk_output = staged
            self._gathered_rows = every_row_routed(forward_batch, self.input.shape[0])
            return
        topk = self._route_local_rows(
            mlp=mlp, hidden_states=hidden_states, local_router=local_router
        )
        fp8 = (
            _start_fp8_gather(
                comm, mlp, hidden_states, topk, slot_rows=self.source_rows
            )
            if topk is not None
            else None
        )
        if fp8 is not None:
            pending, scale_cols = fp8
            self._shared = _shared_on_landed_planes(mlp, pending)
            q = pending.finish_parts()[0]
            side = pending.finish_side()
            self._pre_quant = (q, _side_humming_scale(side, top_k, scale_cols))
            self.input = q
            self.topk_output = _unpack_topk(side, top_k)
        else:
            if topk is not None and self.source_rows > orig_rows:
                topk = _pad_topk_inactive(*topk, self.source_rows)
            side = _pack_topk(*topk) if topk is not None else None
            id_side_dtype: Optional[torch.dtype] = None
            if side is not None and not comm.fits_side(side, self.source_rows):
                side = None
            if (
                side is None
                and topk is None
                and _routes_by_token_id(mlp)
                and (
                    self.input_ids_global is None
                    or self.input_ids_global.shape[0]
                    != self.source_rows * self._comm.world_size
                )
            ):
                local_ids = _resolve_local_token_ids(
                    orig_rows=orig_rows,
                    cp_rank=self._comm.rank,
                    cp_size=self._comm.world_size,
                    input_ids=self.input_ids,
                    input_ids_global=self.input_ids_global,
                    actual_tokens=self._actual_tokens,
                )
                if local_ids is not None:
                    id_cand = _pad_rows_zero(local_ids, self.source_rows).to(
                        torch.int32
                    )[:, None]
                    if comm.fits_side(id_cand, self.source_rows):
                        side = id_cand
                        id_side_dtype = local_ids.dtype
            pending = comm.start_gather(hidden_states, rows=self.source_rows, side=side)
            self._shared = shared_on_landed_shards(mlp._forward_shared_experts, pending)
            self.input = pending.finish()
            if id_side_dtype is not None:
                self.input_ids_global = pending.finish_side()[:, 0].to(id_side_dtype)
                self.topk_output = None
            else:
                self.topk_output = (
                    _unpack_topk(pending.finish_side(), top_k)
                    if side is not None
                    else None
                )
        self._gathered_rows = every_row_routed(forward_batch, self.input.shape[0])

    def _group_rank_world(self) -> Tuple[int, int]:
        comm = getattr(self, "_comm", None)
        if comm is not None:
            return comm.rank, comm.world_size
        parallel = get_parallel()
        return getattr(parallel, "attn_cp_rank", 0), parallel.attn_cp_size

    def _local_route_eligible(
        self, *, mlp, local_router: bool, rows: Optional[int] = None
    ) -> bool:
        """The rank-uniform half of _route_local_rows' gate: whether this rank's
        own rows route to the top-k the gathered rows would take."""
        slot_rows = getattr(self, "source_rows", rows)
        if slot_rows is None:
            return False
        actual_tokens = getattr(self, "_actual_tokens", None)
        if actual_tokens is not None:
            active_rows = [t for t in actual_tokens if t > 0]
            if not active_rows:
                return False
            min_active = min(active_rows)
        else:
            min_active = getattr(self, "_min_actual_rows", rows)
            if min_active is None or min_active <= 0:
                return False
        _, world = self._group_rank_world()
        route_rows = _local_router_target_rows(slot_rows, world)
        # An admitted router target only: a shape without one would need the
        # gathered gate layout, whose zero scratch costs a [W * slot_rows, H]
        # allocation per layer.
        return (
            local_router
            and route_rows is not None
            and min_active > mlp.gate.tiny_router_gemm_max_tokens
        )

    def _route_local_rows(
        self, *, mlp, hidden_states: torch.Tensor, local_router: bool
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        rows = hidden_states.shape[0]
        slot_rows = getattr(self, "source_rows", rows)
        rank, world = self._group_rank_world()
        route_rows = _local_router_target_rows(slot_rows, world)
        if not self._local_route_eligible(
            mlp=mlp, local_router=local_router, rows=rows
        ):
            return None
        if rows == 0:
            # Idle DP rank: return empty routes before token-id lookup so all
            # ranks stay on the same local-routing collective path.
            top_k = mlp.config.num_experts_per_tok
            return (
                hidden_states.new_empty((0, top_k), dtype=torch.int32),
                hidden_states.new_empty((0, top_k), dtype=torch.float32),
            )
        local_ids = None
        if _routes_by_token_id(mlp):
            local_ids = _resolve_local_token_ids(
                orig_rows=rows,
                cp_rank=rank,
                cp_size=world,
                input_ids=getattr(self, "input_ids", None),
                input_ids_global=getattr(self, "input_ids_global", None),
                actual_tokens=getattr(self, "_actual_tokens", None),
            )
            if local_ids is None:
                return None
        if getattr(self, "_row_invariant_route", False):
            from sglang.kernels.ops.gemm.bf16_fp32_router_sm90 import (
                row_invariant_router_ready,
            )

            if row_invariant_router_ready(hidden_states, mlp.gate.weight):
                route_rows = rows
        # Eligibility already required an admitted target for these slot rows.
        assert route_rows is not None
        return _route_rows(mlp, hidden_states, local_ids, route_rows=route_rows)

    def _intra_overlap_supported(self, *, mlp, local_router: bool) -> bool:
        """Whether this MoE takes the intra-layer overlap. Rank-uniform: the flag,
        the router's eligibility, the side stream and the routing mode are the same
        on every CP rank, so all of them fork the same work.

        Routing by token id is out: the ids this rank would route on are resolved
        from a gather the overlap has not finished."""
        return (
            envs.SGLANG_OPT_DSV41_CP_PREFILL_INTRA_OVERLAP.get()
            and mlp.routed_quant_stream is not None
            and not _routes_by_token_id(mlp)
            and self._local_route_eligible(mlp=mlp, local_router=local_router)
            # New router shapes must use the same stream/counter reservation as
            # the gathered gate they replace.
            and not getattr(self, "_new_route_shape", False)
        )

    def _start_fp8_gather_intra_overlap(
        self, *, comm: CpPrefillSymm, mlp, hidden_states: torch.Tensor, top_k: int
    ) -> Optional[Tuple[List[torch.Tensor], torch.Tensor, Tuple, StandardTopKOutput]]:
        """Stages 1 and 2 of the intra-layer overlap, giving ``(shared, input,
        pre_quant, topk_output)``; None falls back to the unoverlapped path (which
        routes again, so only a shape that fails the gather's capacity check pays
        for the routing here).

        Stage 1 quantizes this rank's rows, forks their routing onto the MoE's
        routed-quant stream and runs this rank's own shared-expert shard beside it,
        joining before the gather publishes. Stage 2 then unpacks the top-k off the
        early side payload and precomputes the humming alignments on that stream
        while the peers' shards run here. Both are bitwise the unoverlapped path:
        the quants are row-local, the router GEMM keeps its M, and this rank's
        shard is a single-shard run either way. No cross-rank barrier ever runs on
        the side stream."""
        if _comm_pipelined_gather_enabled(comm):
            return self._start_fp8_gather_pipelined_overlap(
                comm=comm, mlp=mlp, hidden_states=hidden_states, top_k=top_k
            )
        qstream = mlp.routed_quant_stream
        current = torch.cuda.current_stream()
        staged: dict = {}

        def stage1(q_shared: torch.Tensor, scale_shared: torch.Tensor):
            ev_quant = current.record_event()
            qstream.wait_event(ev_quant)
            if hidden_states.is_cuda:
                hidden_states.record_stream(qstream)
            with torch.cuda.stream(qstream):
                routed = self._route_local_rows(
                    mlp=mlp, hidden_states=hidden_states, local_router=True
                )
            staged["own_shared"] = mlp._forward_shared_experts(
                q_shared, pre_quant_input=(q_shared, scale_shared)
            )
            current.wait_stream(qstream)
            if routed is None:
                return None
            for value in routed:
                if value.is_cuda:
                    value.record_stream(current)
            return routed

        fp8 = _start_fp8_gather(
            comm, mlp, hidden_states, slot_rows=self.source_rows, stage1=stage1
        )
        own_shared = staged.get("own_shared")
        if fp8 is None or own_shared is None:
            return None
        pending, scale_cols = fp8
        if pending.early_side:
            self._qstream = qstream
            self._stage2_side(
                mlp=mlp, pending=pending, top_k=top_k, scale_cols=scale_cols
            )
        shared = _shared_on_landed_planes(mlp, pending, own_shared=own_shared)
        q = pending.finish_parts()[0]
        if self._qstream is None:
            side = pending.finish_side()
            self.topk_output = _unpack_topk(side, top_k)
            self._humming_scale = _side_humming_scale(side, top_k, scale_cols)
        return shared, q, (q, self._humming_scale), self.topk_output

    def _start_fp8_gather_pipelined_overlap(
        self, *, comm: CpPrefillSymm, mlp, hidden_states: torch.Tensor, top_k: int
    ) -> Optional[Tuple[List[torch.Tensor], torch.Tensor, Tuple, StandardTopKOutput]]:
        """Pipelined intra-layer overlap (``SGLANG_OPT_DSV41_CP_PIPELINED_GATHER=1``).

        Forks local routing onto ``routed_quant_stream`` before dual FP8
        quantization (which writes directly into this rank's symmetric gather
        slots), packs routes directly into the symmetric side slot, publishes
        and starts NVLink peer pulls BEFORE running this rank's own
        shared-expert shard, and then launches Stage 2 on ``routed_quant_stream``.
        ``_shared_on_landed_planes`` executes ``(rank, rank + 1)`` first with
        zero event waits, hiding the first 2 peers' NVLink pulls inside
        ``own_shared``, followed by pipelined peer runs (<= 2 then <= 5 shards).
        No cross-rank barrier ever runs on ``routed_quant_stream``."""
        qstream = mlp.routed_quant_stream
        current = torch.cuda.current_stream()

        def route_before_quant():
            ev_in = current.record_event()
            qstream.wait_event(ev_in)
            if hidden_states.is_cuda:
                hidden_states.record_stream(qstream)
            with torch.cuda.stream(qstream):
                return self._route_local_rows(
                    mlp=mlp, hidden_states=hidden_states, local_router=True
                )

        def join_route(routed):
            current.wait_stream(qstream)
            if routed is None:
                return None
            for value in routed:
                if value.is_cuda:
                    value.record_stream(current)
            return routed

        fp8 = _start_fp8_gather(
            comm,
            mlp,
            hidden_states,
            slot_rows=self.source_rows,
            route_before_quant=route_before_quant,
            join_route=join_route,
        )
        if fp8 is None:
            return None
        pending, scale_cols = fp8
        if pending.early_side:
            self._qstream = qstream
            self._stage2_side(
                mlp=mlp, pending=pending, top_k=top_k, scale_cols=scale_cols
            )
        shared = _shared_on_landed_planes(mlp, pending)
        q = pending.finish_parts()[0]
        if self._qstream is None:
            side = pending.finish_side()
            self.topk_output = _unpack_topk(side, top_k)
            self._humming_scale = _side_humming_scale(side, top_k, scale_cols)
        return shared, q, (q, self._humming_scale), self.topk_output

    def _stage2_side(
        self, *, mlp, pending: CpPendingGather, top_k: int, scale_cols: int
    ) -> None:
        """Stage 2 on the routed-quant stream: the early side payload's top-k, the
        humming scales behind it, and the indexed alignments of that top-k.

        The side stream waits for the dispatcher mapping and first-phase landing
        events before computing the alignments."""
        from sglang.srt.layers.moe.moe_runner.humming import (
            _prepare_dispatcher_local_expert_mapping,
            humming_precompute_indexed_alignments,
        )

        # Ensure StandardDispatcher.local_expert_mapping exists on the main
        # stream before Stage 2 reads it on the side stream.
        _prepare_dispatcher_local_expert_mapping(mlp.experts)
        if self._qstream is not None and torch.cuda.is_available():
            mapping_ready = torch.cuda.current_stream().record_event()
            self._qstream.wait_event(mapping_ready)
        with torch.cuda.stream(self._qstream):
            side = pending.finish_side_early()
            self.topk_output = _unpack_topk(side, top_k)
            self._humming_scale = _side_humming_scale(side, top_k, scale_cols)
            topk_ids = self.topk_output.topk_ids
            self._precomputed_topk_ids = topk_ids
            self._precomputed_alignments = humming_precompute_indexed_alignments(
                mlp.experts, topk_ids
            )

    def _join_side_stream(self) -> Optional[dict]:
        """Join Stage 2 and hand back the alignments it precomputed, when they
        belong to the top-k this run feeds the humming GEMMs. Every tensor Stage 2
        allocated is recorded on the joining stream, so the allocator cannot hand
        its memory out while that stream still reads it."""
        qstream = self._qstream
        if qstream is None:
            return None
        self._qstream = None
        current = torch.cuda.current_stream()
        current.wait_stream(qstream)
        topk_output = self.topk_output
        produced = [self._humming_scale]
        alignments = None
        if topk_output is not None:
            produced += [topk_output.topk_ids, topk_output.topk_weights]
            if (
                self._precomputed_alignments is not None
                and self._precomputed_topk_ids is topk_output.topk_ids
            ):
                alignments = self._precomputed_alignments
                produced += [v for parts in alignments.values() for v in parts]
        for value in produced:
            if isinstance(value, torch.Tensor) and value.is_cuda:
                value.record_stream(current)
        return alignments

    def run_experts(self, mlp) -> torch.Tensor:
        """The routed experts' rows of the gathered input, scaled, not TP-summed
        and without the shared expert's output. An indexed humming run leaves its
        weighted sum to return_output (the returned rows are then unwritten)."""
        from sglang.srt.layers.moe.moe_runner.humming import (
            humming_deferred_mul_sum_context,
            humming_precomputed_alignments_context,
        )

        alignments = self._join_side_stream()
        # The MoE's own deferral is for the shared add it skips here, so the
        # humming run sees this context, also through mlp().
        with (
            humming_precomputed_alignments_context(alignments),
            humming_deferred_mul_sum_context() as deferred,
        ):
            if self.topk_output is not None:
                routed = mlp.experts(
                    self.input, self.topk_output, pre_quant_input=self._pre_quant
                )
            else:
                routed = mlp(
                    self.input,
                    self._batch,
                    input_ids=self.input_ids,
                    input_ids_global=self.input_ids_global,
                    skip_shared_experts=True,
                    leave_output_sum=True,
                ).routed
        if deferred.mul_sum_kwargs is not None:
            self._deferred = deferred
        return routed

    @contextmanager
    def scope(self):
        with (
            get_forward().scoped(mlp_reduce_scatter=True, defer_moe_finalize=False),
            self._gathered_rows,
        ):
            yield

    def prepare_output(self, routed: torch.Tensor) -> torch.Tensor:
        self.input = self._pre_quant = self._humming_scale = None
        return routed

    def return_output(self, routed: torch.Tensor) -> torch.Tensor | CpMoeScatteredSlots:
        orig_rows = getattr(self, "orig_source_rows", self.source_rows)
        value = reduce_scatter_with_shared(
            self._comm,
            routed=routed,
            shared=self._shared,
            rows=self.source_rows,
            deferred=self._deferred,
            defer_sum_rows=orig_rows if getattr(self, "_fuse_slots", False) else None,
        )
        self._shared = self._deferred = None
        if isinstance(value, CpMoeScatteredSlots):
            return value
        return value[:orig_rows] if orig_rows < value.shape[0] else value

    def release(self):
        # A transport released without run_experts still has to join Stage 2
        # before its tensors go back to the allocator.
        self._join_side_stream()
        self.input = self._shared = self.topk_output = None
        self._deferred = self._pre_quant = self._humming_scale = None
        self._precomputed_alignments = self._precomputed_topk_ids = None


def bind_cp_moe_symm_transport(
    layer, hidden_states: torch.Tensor, forward_batch, call, rows
) -> Optional[CpMoeSymmTransport]:
    """The symmetric-memory transport for this invocation, or None for
    MoeTransport. Every input of the decision is rank-uniform across the
    collective group (CP or single-node DP prefill)."""
    global _DP_PREFILL_MOE_SYMM_LOGGED

    use_cp = layer.dsa_enable_prefill_cp and TokenAxis.ATTN_CP in rows.source.sharded
    use_dp = (
        not layer.dsa_enable_prefill_cp
        and getattr(layer, "dp_prefill_moe_symm", False)
        and TokenAxis.ATTN_DP in rows.source.sharded
    )
    if not (use_cp or use_dp):
        return None

    parallel = get_parallel()
    if (
        not get_moe_a2a_backend().is_none()
        or parallel.attn_tp_size != 1
        or hidden_states.dim() != 2
        or torch.cuda.is_current_stream_capturing()
    ):
        return None

    ragged_ok = _cp_symm_ragged_enabled()
    orig_rows = hidden_states.shape[0]

    if use_cp:
        world = parallel.attn_cp_size
        rank = getattr(parallel, "attn_cp_rank", 0)
        group = parallel.attn_cp_group
        if parallel.attn_dp_size != 1 or parallel.tp_size != world:
            return None
        cp_meta = getattr(forward_batch, "attn_cp_metadata", None)
        actual_tokens = getattr(cp_meta, "per_rank_actual_token", None)
        if actual_tokens is None:
            is_uniform = True
            min_actual = max_actual = orig_rows
            sum_actual = orig_rows * world
        else:
            if len(actual_tokens) != world:
                return None
            is_uniform = all(n == actual_tokens[0] for n in actual_tokens)
            if not ragged_ok:
                if not is_uniform or orig_rows != actual_tokens[0]:
                    return None
            else:
                if not (0 <= rank < world) or orig_rows != actual_tokens[rank]:
                    return None
            min_actual = min(actual_tokens)
            max_actual = max(actual_tokens)
            sum_actual = sum(actual_tokens)

        min_symm_rows = _moe_symm_min_rows(world)
        if min_actual <= 0 or max_actual < min_symm_rows:
            return None
        if not ragged_ok and orig_rows < min_symm_rows:
            return None
        slot_rows = _align4(max_actual) if ragged_ok else max_actual
    else:
        world = parallel.attn_dp_size
        rank = getattr(parallel, "attn_dp_rank", None)
        group = parallel.tp_group
        if (
            rank is None
            or getattr(layer, "is_nextn", False)
            or world != parallel.tp_size
            or world <= 1
        ):
            return None
        dp_padding_mode = getattr(forward_batch, "dp_padding_mode", None)
        if dp_padding_mode is None or not dp_padding_mode.is_sum_len():
            return None
        mode = getattr(forward_batch, "recv_skipper_forward_mode", None)
        is_prefill = (
            mode == ForwardMode.EXTEND
            if mode is not None
            else forward_batch.forward_mode.is_extend_without_speculative()
        )
        if not is_prefill:
            return None
        raw_actual = getattr(forward_batch, "global_num_tokens_cpu", None)
        if raw_actual is None or len(raw_actual) != world:
            return None
        actual_tokens = [int(t) for t in raw_actual]
        if not (0 <= rank < world) or orig_rows != actual_tokens[rank]:
            return None
        is_uniform = all(n == actual_tokens[0] for n in actual_tokens)
        min_actual = min(actual_tokens)
        max_actual = max(actual_tokens)
        sum_actual = sum(actual_tokens)
        min_symm_rows = _moe_symm_min_rows(world)
        if min_actual < 0 or max_actual < min_symm_rows:
            return None
        slot_rows = align4(max_actual) if ragged_ok else max_actual
        if slot_rows > DP_PREFILL_SYMM_MAX_SLOT_ROWS:
            return None
        # Keep heavily skewed batches (e.g. 1-rank prefill + 7 idle) on NCCL
        # SUM_LEN rather than paying 8x dense shared-expert FLOPs on zeros.
        if sum_actual < max(world * min_symm_rows, (world * slot_rows) // 2):
            return None
        if slot_rows * world != sum_actual or min_actual == 0:
            # Padded tail rows require local routing + (-1, 0.0) sentinel
            # masking; guarantee _local_route_eligible() is True on every rank
            # so padded rows never fall through to unmasked gathered routing.
            if (
                not layer.cp_local_router
                or _local_router_target_rows(slot_rows, world) is None
                or not all(
                    t > layer.mlp.gate.tiny_router_gemm_max_tokens
                    for t in actual_tokens
                    if t > 0
                )
            ):
                return None

    if slot_rows * world != sum_actual and _routes_by_token_id(layer.mlp):
        has_local_ids = (
            getattr(call, "input_ids", None) is not None
            and call.input_ids.shape[0] == orig_rows
        )
        has_global_ids = (
            is_uniform
            and getattr(call, "input_ids_global", None) is not None
            and call.input_ids_global.shape[0] == sum_actual
        )
        if not (has_local_ids or has_global_ids):
            return None

    comm = get_cp_prefill_symm(
        group,
        user="moe",
        width=hidden_states.shape[1],
        with_reduce=True,
        side_cols=2 * layer.mlp.config.num_experts_per_tok + _MAX_SCALE_COLS,
        gather_cols=_fp8_gather_cols(hidden_states.shape[1]),
        per_rank_budget=use_dp,
    )
    if comm is None or not comm.fits(hidden_states, rows=slot_rows):
        return None
    transport = CpMoeSymmTransport(
        layer=layer,
        hidden_states=hidden_states,
        forward_batch=forward_batch,
        call=call,
        rows=rows,
        comm=comm,
        local_router=layer.cp_local_router,
        slot_rows=slot_rows,
        min_actual_rows=min_actual,
        actual_tokens=list(actual_tokens) if actual_tokens is not None else None,
    )
    if use_dp and rank == 0 and not _DP_PREFILL_MOE_SYMM_LOGGED:
        _DP_PREFILL_MOE_SYMM_LOGGED = True
        logger.info(
            "DP%d prefill CpMoeSymmTransport active: max_rows=%d, "
            "slot_rows=%d, sum_actual=%d, local_router=%s, fuse_slots=%s",
            world,
            comm.max_rows,
            slot_rows,
            sum_actual,
            layer.cp_local_router,
            transport._fuse_slots,
        )
    return transport


# ---------------------------------------------------------------------------
# Owner-scattered lookups
# ---------------------------------------------------------------------------


def cp_shard_input_embeds(
    embed, input_ids: torch.Tensor, forward_batch
) -> Optional[torch.Tensor]:
    """This CP rank's interleaved rows of the vocab-parallel embedding of the
    chunk, each written by its id's vocab-shard owner: the rows the full-chunk
    all-reduce and shard (plus physical zero-padding) would give. None: take
    that path."""
    if not isinstance(embed, VocabParallelEmbedding):
        return None
    mm_inputs = getattr(forward_batch, "mm_inputs", None)
    if mm_inputs is not None and any(x is not None for x in mm_inputs):
        return None
    metadata = forward_batch.attn_cp_metadata
    parallel = get_parallel()
    cp = parallel.attn_cp_size
    shard = embed.shard_indices
    if (
        metadata is None
        or input_ids.dim() != 1
        or not isinstance(get_cp_strategy(), InterleaveCPStrategy)
        or not cp_group_is_tp_group()
        or embed.tp_size != cp
        or embed.weight.dtype != torch.bfloat16
        or not embed.weight.is_contiguous()
        or getattr(embed, "num_added_embeddings", 0) != 0
        or shard.added_vocab_end_index != shard.added_vocab_start_index
        or torch.cuda.is_current_stream_capturing()
    ):
        return None
    num_tokens = input_ids.shape[0]
    total_tokens = int(metadata.total_seq_lens)
    if total_tokens <= 0 or total_tokens > num_tokens:
        return None

    base_rows, extra_ranks = divmod(total_tokens, cp)
    expected_logical = [base_rows + (1 if r < extra_ranks else 0) for r in range(cp)]
    logical_tokens = metadata.per_rank_logical_token
    actual_tokens = metadata.per_rank_actual_token
    if logical_tokens is not None and list(logical_tokens) != expected_logical:
        return None

    local_logical = expected_logical[parallel.attn_cp_rank]
    if logical_tokens is None:
        if actual_tokens is not None and list(actual_tokens) != expected_logical:
            return None
        target_rows = local_logical
    elif actual_tokens is not None and list(logical_tokens) == list(actual_tokens):
        target_rows = local_logical
    else:
        if (
            actual_tokens is None
            or len(actual_tokens) != cp
            or any(int(n) != int(actual_tokens[0]) for n in actual_tokens)
        ):
            return None
        target_rows = int(actual_tokens[0])
        if target_rows < max(expected_logical):
            return None

    # Rank-uniform capacity check so every CP rank agrees before entering the
    # collective scatter barrier.
    max_logical = base_rows + (1 if extra_ranks else 0)
    comm = get_cp_owner_scatter(
        parallel.attn_cp_group, user="embed", width=embed.embedding_dim
    )
    if comm is None or max_logical > comm.max_rows:
        return None

    live_ids = input_ids[:total_tokens] if total_tokens < num_tokens else input_ids
    if not live_ids.is_contiguous():
        live_ids = live_ids.contiguous()
    embed_owner_scatter(
        live_ids,
        embed.weight,
        comm.dst_table,
        shard.org_vocab_start_index,
        shard.org_vocab_end_index,
    )
    if target_rows == local_logical:
        return comm.finish(local_logical)
    return comm.finish(local_logical, padded_rows=target_rows)
