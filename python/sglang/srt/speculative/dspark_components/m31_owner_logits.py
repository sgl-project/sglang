# SPDX-License-Identifier: Apache-2.0
"""Mega-Stack V15: Cyclic Batch-Sharded Target Verify + Markov Draft + SamplerAllGather (TP4 gfx950)."""
from __future__ import annotations

import functools
import logging
import os

import torch

WORLD = 4
VOCAB = 200064
WIDTH = 50016
MIN_BS = 1 if os.getenv("M31_V23_OWNER_LOGITS_BS1", "1") != "0" else 4
MAX_BS = 128

logger = logging.getLogger(__name__)
_COMM = None
_SAMPLER_GATHER = None
_DRAFT_A2A = None
_DRAFT_GATHER = None
_DRAFT_SMALL_WALKER = None
_DRAFT_SMALL_W2_SHARD: torch.Tensor | None = None
_DRAFT_SMALL_W1: torch.Tensor | None = None
_IDENTITY_IDX: torch.Tensor | None = None
_SENTINEL_BASE: torch.Tensor | None = None
_PUBLISH_ENABLED: bool = False
_SAMPLER_GATHER_ENABLED: bool = False
_DRAFT_MARKOV_ENABLED: bool = False
_DRAFT_MARKOV_MIN_BS: int = 16
_DRAFT_MARKOV_REAL_MIN_BS: int = 13
_DRAFT_MARKOV_MAX_BS: int = 0
_DRAFT_MARKOV_GAMMA: int = 0
_LAST_TARGET_GRAPH_BS: int | None = None
_LAST_DRAFT_GRAPH_BS: int | None = None

# Persistent scratch buffers (preallocated once before CUDA graph capture)
_TARGET_PULL_BUF: torch.Tensor | None = None
_DM_OWNED_CACHE: torch.Tensor | None = None
_DM_BASE_BUF: torch.Tensor | None = None
_DM_BIAS_BUF: torch.Tensor | None = None
_DM_PACKED_BUFS: dict[int, torch.Tensor] = {}
_DM_LMAX_BUF: torch.Tensor | None = None
_DM_LARG_BUF: torch.Tensor | None = None
_DM_TOKENS7_BUF: torch.Tensor | None = None
_DM_PREV_OUT_BUF: torch.Tensor | None = None
_DM_OUT7_BUF: torch.Tensor | None = None
_SG_ZEROS_I32: torch.Tensor | None = None
_SG_ARANGE_I32: torch.Tensor | None = None
_SG_OUT_TOK: torch.Tensor | None = None
_SG_OUT_NS: torch.Tensor | None = None
_SG_OUT_NR: torch.Tensor | None = None

# Cached plans & index tables
_PLANS: dict[tuple[int, int], tuple[tuple[int, int], list[tuple[int, int]], torch.Tensor]] = {}
_CYCLIC_SEND_ROWS: dict[tuple[int, int], torch.Tensor] = {}
_CYCLIC_INV_ROWS: dict[tuple[int, int], torch.Tensor] = {}
_CYCLIC_COUNTS: dict[tuple[int, int], torch.Tensor] = {}
_CYCLIC_SRC: dict[tuple[int, int], torch.Tensor] = {}
_CONTIG_SRC: dict[tuple[int, int], torch.Tensor] = {}
_LOCAL_SLOTS_I32: dict[int, torch.Tensor] = {}
_LOCAL_ROWS_I64: dict[int, torch.Tensor] = {}
_LOCAL_SEEDS_I64: dict[tuple[int, int, int], torch.Tensor] = {}


def _supported_bs(bs: int, max_bs: int = MAX_BS) -> bool:
    if MIN_BS == 1:
        return 1 <= bs <= max_bs
    return _DRAFT_MARKOV_REAL_MIN_BS <= bs <= max_bs or bs in (4, 8, 12)


def _use_cyclic(bs: int) -> bool:
    if not _DRAFT_MARKOV_ENABLED:
        return False
    if _LAST_TARGET_GRAPH_BS is not None:
        return _LAST_TARGET_GRAPH_BS >= _DRAFT_MARKOV_MIN_BS
    return bs >= _DRAFT_MARKOV_MIN_BS


def cyclic_active(bs: int | None = None) -> bool:
    if bs is None:
        return _DRAFT_MARKOV_ENABLED
    return _use_cyclic(bs)


def get_owned_draft_cache() -> torch.Tensor | None:
    return _DM_OWNED_CACHE if _DRAFT_MARKOV_ENABLED else None


def note_target_graph_bs(bs: int | None) -> None:
    global _LAST_TARGET_GRAPH_BS
    _LAST_TARGET_GRAPH_BS = int(bs) if bs is not None else None


def note_draft_graph_bs(bs: int | None) -> None:
    global _LAST_DRAFT_GRAPH_BS
    _LAST_DRAFT_GRAPH_BS = int(bs) if bs is not None else None


def cyclic_local_bs(bs: int, rank: int) -> int:
    return (bs - 1 - rank) // WORLD + 1 if bs > rank else 0


def owner_span(bs: int, rank: int) -> tuple[int, int, int]:
    if not _supported_bs(bs) or not 0 <= rank < WORLD:
        raise ValueError(f"Outside TP4 owner logits range: bs={bs}, rank={rank}")
    m = (bs + WORLD - 1) // WORLD
    start = min(bs, m * rank)
    return m, start, min(bs, start + m)


def owner_slice_and_count(bs: int, rank: int) -> tuple[slice, int, int]:
    """Return (slice_obj, local_bs, stride_per_rank) for active ownership layout."""
    cap = (bs + WORLD - 1) // WORLD
    if _use_cyclic(bs):
        return slice(rank, bs, WORLD), cyclic_local_bs(bs, rank), cap
    m, start, end = owner_span(bs, rank)
    return slice(start, end), end - start, m


def _cyclic_tables(bs: int, stride: int, device: torch.device):
    key = (bs, stride)
    send = _CYCLIC_SEND_ROWS.get(key)
    if send is None:
        rows: list[int] = []
        counts: list[int] = []
        for r in range(WORLD):
            reqs = list(range(r, bs, WORLD))
            counts.append(len(reqs) * stride)
            for req in reqs:
                base = req * stride
                for s in range(stride):
                    rows.append(base + s)
        inv = [0] * (bs * stride)
        for pos, orig in enumerate(rows):
            inv[orig] = pos
        send = torch.tensor(rows, dtype=torch.int64, device=device)
        _CYCLIC_SEND_ROWS[key] = send
        _CYCLIC_INV_ROWS[key] = torch.tensor(inv, dtype=torch.int64, device=device)
        _CYCLIC_COUNTS[key] = torch.tensor(counts, dtype=torch.int32, device=device)
    return send, _CYCLIC_INV_ROWS[key], _CYCLIC_COUNTS[key]


def _gather_src(bs: int, src_stride: int, cyclic: bool, device: torch.device) -> torch.Tensor:
    table = _CYCLIC_SRC if cyclic else _CONTIG_SRC
    key = (bs, src_stride)
    src = table.get(key)
    if src is None:
        if cyclic:
            vals = [(i % WORLD) * src_stride + (i // WORLD) for i in range(bs)]
        else:
            vals = [(i // src_stride) * src_stride + (i % src_stride) for i in range(bs)]
        src = torch.tensor(vals, dtype=torch.int64, device=device)
        table[key] = src
    return src


def _plan_entry(bs: int, stride: int, device: torch.device):
    key = (bs, stride)
    entry = _PLANS.get(key)
    if entry is None:
        counts = []
        recv_shapes = []
        for r in range(WORLD):
            _, s, e = owner_span(bs, r)
            c = (e - s) * stride
            counts.append(c)
            recv_shapes.append((c, VOCAB))
        entry = ((bs * stride, WIDTH), recv_shapes, torch.tensor(counts, device=device, dtype=torch.int32))
        _PLANS[key] = entry
    return entry


def _reset_comm_pair(comm) -> None:
    if comm is None:
        return
    import torch.distributed as dist
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    _DevicePointer = _require_amd_op("comm.minimax_m31.bf16.all_to_all_n50016_ranks4_host")._DevicePointer

    torch.cuda.synchronize(comm.device)
    dist.barrier(group=comm.group)
    comm.counter.zero_()
    torch.as_tensor(_DevicePointer(comm.flags[comm.rank], 256), device=comm.device).zero_()
    torch.cuda.synchronize(comm.device)
    dist.barrier(group=comm.group)


def setup_comm(worker) -> None:
    """Initialize TP4 AKR RowAllToAll + SamplerAllGather + publish GEMM before target graph capture."""
    global _COMM, _SAMPLER_GATHER, _IDENTITY_IDX, _SENTINEL_BASE
    global _PUBLISH_ENABLED, _SAMPLER_GATHER_ENABLED, _TARGET_PULL_BUF
    global _SG_ZEROS_I32, _SG_ARANGE_I32, _SG_OUT_TOK, _SG_OUT_NS, _SG_OUT_NR

    if not getattr(worker, "_m31_owner_logits", False) or _COMM is not None:
        return
    shard = worker.draft_model.markov_head.vocab_shard
    if shard is None:
        return
    group = shard.gather.group
    rank = group.rank_in_group
    dev = torch.device(worker.device)
    device = torch.device("cuda", dev.index if dev.index is not None else torch.cuda.current_device())
    gamma = worker.gamma
    stride = gamma + 1
    max_bs = min(MAX_BS, max(64, int(os.getenv("M31_VERIFY_MAX_BS", "128"))))
    max_rows = max_bs * stride
    max_cap = (max_bs + WORLD - 1) // WORLD
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    RowAllToAll = _require_amd_op("comm.minimax_m31.bf16.all_to_all_n50016_ranks4").RowAllToAll

    _COMM = RowAllToAll(rank, group.cpu_group, device, max_rows=max_rows)
    _COMM.warmup()
    _TARGET_PULL_BUF = torch.empty((max_cap * stride, VOCAB), dtype=torch.bfloat16, device=device)
    _PUBLISH_ENABLED = (
        os.getenv("M31_V13_PUBLISH_LM_HEAD", "1") != "0"
        and os.getenv("M31_V6_OWNED_SIM_BONUS", "1") != "0"
    )
    if _PUBLISH_ENABLED:
        from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
        warmup_bf16_gemm_n50016_k6144 = _require_amd_op("gemm.minimax_m31.bf16.n50016_k6144.host").warmup_bf16_gemm_n50016_k6144

        warmup_bf16_gemm_n50016_k6144(device, shuffled=True, mode="publish")
        _IDENTITY_IDX = torch.arange(max_rows, dtype=torch.int64, device=device)
        _SENTINEL_BASE = _COMM.pool[: max_rows * WIDTH * 2].view(torch.bfloat16).view(max_rows, WIDTH)

    if os.getenv("M31_V15_SAMPLER_GATHER", "1") != "0":
        from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
        SamplerAllGather = _require_amd_op("comm.minimax_m31.i64.all_gather_sampler_c8_ranks4").SamplerAllGather

        _SAMPLER_GATHER = SamplerAllGather(rank, group.cpu_group, device)
        _SAMPLER_GATHER.warmup()
        _SAMPLER_GATHER_ENABLED = True
        _SG_ZEROS_I32 = torch.zeros(MAX_BS + 2, dtype=torch.int32, device=device)
        _SG_ARANGE_I32 = torch.arange(MAX_BS + 2, dtype=torch.int32, device=device)
        _SG_OUT_TOK = torch.empty((MAX_BS, 8), dtype=torch.int64, device=device)
        _SG_OUT_NS = torch.empty(MAX_BS, dtype=torch.int32, device=device)
        _SG_OUT_NR = torch.empty(MAX_BS, dtype=torch.int32, device=device)

    for bs in range(MIN_BS, max_bs + 1):
        if not _supported_bs(bs, max_bs):
            continue
        _plan_entry(bs, gamma, device)
        _plan_entry(bs, stride, device)
        _cyclic_tables(bs, gamma, device)
        _cyclic_tables(bs, stride, device)
        cap = (bs + WORLD - 1) // WORLD
        _gather_src(bs, cap, True, device)
        _gather_src(bs, cap, False, device)

    # Pre-enable cyclic mode flag before target graph capture so target publish matches draft!
    _maybe_arm_cyclic_flag(worker, max_bs)
    logger.info(
        "M31_V15_OWNER_LOGITS ready on TP%d (gamma=%d, BS=%d..%d, publish=%s, sg=%s, cyclic_markov=%s)",
        rank, gamma, MIN_BS, max_bs, _PUBLISH_ENABLED, _SAMPLER_GATHER_ENABLED, _DRAFT_MARKOV_ENABLED,
    )


def _maybe_arm_cyclic_flag(worker, max_bs: int) -> None:
    global _DRAFT_MARKOV_ENABLED, _DRAFT_MARKOV_MAX_BS, _DRAFT_MARKOV_GAMMA
    if os.getenv("M31_V15_BATCH_MARKOV", "1") == "0":
        return
    if not _PUBLISH_ENABLED or _COMM is None:
        return
    from sglang.srt.models.dspark import VanillaMarkov
    from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

    head = getattr(worker.draft_model, "markov_head", None)
    lm_head = getattr(worker.draft_model, "lm_head", None)
    if (
        type(head) is VanillaMarkov
        and not worker._greedy_draft
        and worker._sharded_accept
        and worker._decode_graph_allowed
        and worker.gamma in (3, 7)
        and head.step_logits_activation is None
        and head.vocab_shard is not None
        and head.vocab_shard.width == WIDTH
        and head.markov_w1.weight.shape == (VOCAB, 256)
        and head.markov_w2.weight.shape == (VOCAB, 256)
        and head.markov_w1.weight.dtype == torch.bfloat16
        and head.markov_w2.weight.dtype == torch.bfloat16
        and head.markov_w1.weight.is_contiguous()
        and head.markov_w2.weight.is_contiguous()
        and lm_head is not None
        and getattr(lm_head, "_minimax_gfx950_weight", None) is not None
        and getattr(worker.draft_model, "logits_mup_width_multiplier", None) is None
        and getattr(worker.draft_model, "confidence_head", None) is None
        and getattr(worker, "_acceptance_estimator", None) is None
        and not worker._tp_sync.enabled(SpecTpSyncSite.DSPARK_DRAFT)
    ):
        _DRAFT_MARKOV_ENABLED = True
        _DRAFT_MARKOV_MAX_BS = max_bs
        _DRAFT_MARKOV_GAMMA = worker.gamma


def setup_draft_markov(worker) -> None:
    """Initialize TP4 Batch-Sharded Cyclic Markov communicators & buffers before draft graph capture."""
    global _DRAFT_A2A, _DRAFT_GATHER, _DM_OWNED_CACHE, _DM_BASE_BUF, _DM_BIAS_BUF
    global _DM_LMAX_BUF, _DM_LARG_BUF, _DM_TOKENS7_BUF, _DM_PREV_OUT_BUF, _DM_OUT7_BUF
    global _DRAFT_SMALL_WALKER, _DRAFT_SMALL_W2_SHARD, _DRAFT_SMALL_W1

    if not _DRAFT_MARKOV_ENABLED or _DRAFT_A2A is not None:
        return
    shard = worker.draft_model.markov_head.vocab_shard
    group = shard.gather.group
    rank = group.rank_in_group
    dev = torch.device(worker.device)
    device = torch.device("cuda", dev.index if dev.index is not None else torch.cuda.current_device())
    gamma = _DRAFT_MARKOV_GAMMA
    max_bs = _DRAFT_MARKOV_MAX_BS
    max_cap = (max_bs + WORLD - 1) // WORLD

    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    I64C7AllGather = _require_amd_op("comm.minimax_m31.i64.all_gather_c7_ranks4").I64C7AllGather
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    RowAllToAll = _require_amd_op("comm.minimax_m31.bf16.all_to_all_n50016_ranks4").RowAllToAll
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    _op_mod = _require_amd_op("gemm.minimax_m31.bf16.n200064_k256.host")
    padded_rows = _op_mod.padded_rows
    warmup_bf16_gemm_packed_rows = _op_mod.warmup_bf16_gemm_packed_rows
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    warmup_gumbel_combine_markov_embed = _require_amd_op("sampling.minimax_m31.bf16.gumbel_combine_markov_embed_v200064_r256_host").warmup_gumbel_combine_markov_embed
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    warmup_gumbel_partials_bias = _require_amd_op("sampling.minimax_m31.bf16.gumbel_partials_bias_v200064_host").warmup_gumbel_partials_bias
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    NB = _require_amd_op("sampling.minimax_m31.bf16.gumbel_partials_bias_v200064_ref").NB

    _DRAFT_A2A = RowAllToAll(rank, group.cpu_group, device, max_rows=max_bs * gamma)
    _DRAFT_GATHER = I64C7AllGather(rank, group.cpu_group, device)
    _DRAFT_A2A.warmup()
    _DRAFT_GATHER.warmup()
    warmup_bf16_gemm_packed_rows(device)
    warmup_gumbel_partials_bias(device)
    warmup_gumbel_combine_markov_embed(device)
    if os.getenv("M31_V20_MXFP8_DRAFT_LM_HEAD", "1") != "0":
        _mx_mod = _require_amd_op("gemm.minimax_m31.mxfp8.n50016_k6144")
        _mx_mod.warmup_mxfp8_gemm_n50016_k6144(device, publish=True)
        _mx_mod.warmup_mxfp8_gemm_n50016_k6144(device, publish=False)
    if os.getenv("M31_V22_MARKOV_FUSED", "1") != "0":
        _mw_mod = _require_amd_op("sampling.minimax_m31.bf16.markov_w2_gumbel_argmax")
        _head = worker.draft_model.markov_head
        _DRAFT_SMALL_W1 = _head.markov_w1.weight
        _DRAFT_SMALL_W2_SHARD = _head.markov_w2.weight[rank * WIDTH : (rank + 1) * WIDTH].contiguous()
        _DRAFT_SMALL_WALKER = _mw_mod.MarkovTP4Walker(rank, group.cpu_group, device)
        _DRAFT_SMALL_WALKER.warmup(_DRAFT_SMALL_W1, _DRAFT_SMALL_W2_SHARD, gamma=gamma)

    _DM_OWNED_CACHE = torch.empty((max_cap, gamma, VOCAB), dtype=torch.bfloat16, device=device)
    _DM_BASE_BUF = torch.empty((max_cap * gamma, VOCAB), dtype=torch.bfloat16, device=device)
    _DM_BIAS_BUF = torch.empty((max_cap, VOCAB), dtype=torch.bfloat16, device=device)
    _DM_LMAX_BUF = torch.empty((max_cap, NB), dtype=torch.float32, device=device)
    _DM_LARG_BUF = torch.empty((max_cap, NB), dtype=torch.int64, device=device)
    _DM_TOKENS7_BUF = torch.empty((max_cap, 7), dtype=torch.int64, device=device)
    _DM_PREV_OUT_BUF = torch.empty(max_cap, dtype=torch.int64, device=device)
    _DM_OUT7_BUF = torch.empty((max_bs, 7), dtype=torch.int64, device=device)
    for pad in (16, 32, 64):
        _DM_PACKED_BUFS[pad] = torch.empty((pad, 256), dtype=torch.bfloat16, device=device)
    for n in range(1, max_cap + 1):
        _LOCAL_SLOTS_I32[n] = torch.arange(n, dtype=torch.int32, device=device)
        _LOCAL_ROWS_I64[n] = torch.arange(n, dtype=torch.int64, device=device)

    logger.info(
        "M31_V15_BATCH_MARKOV communicators ready on TP%d (gamma=%d, max_bs=%d, max_cap=%d)",
        rank, gamma, max_bs, max_cap,
    )


def reset_comm_counters() -> None:
    """Collectively reset target RowAllToAll + SamplerAllGather counters after target graph capture."""
    _reset_comm_pair(_COMM)
    _reset_comm_pair(_SAMPLER_GATHER)


def reset_draft_comm_counters() -> None:
    """Collectively reset draft RowAllToAll + I64C7AllGather + small Markov walker counters after draft graph capture."""
    _reset_comm_pair(_DRAFT_A2A)
    _reset_comm_pair(_DRAFT_GATHER)
    _reset_comm_pair(_DRAFT_SMALL_WALKER)


def can_run_small_draft_markov(bs: int, gamma: int, sharded_accept: bool) -> bool:
    return (
        _DRAFT_SMALL_WALKER is not None
        and _DRAFT_SMALL_W1 is not None
        and _DRAFT_SMALL_W2_SHARD is not None
        and sharded_accept
        and gamma == _DRAFT_MARKOV_GAMMA
        and 1 <= bs <= 12
        and os.getenv("M31_V22_MARKOV_FUSED", "1") != "0"
    )


def run_small_draft_markov(
    *,
    base_logits: torch.Tensor,
    anchor: torch.Tensor,
    out: torch.Tensor,
    corrected_out: torch.Tensor | None,
    temperatures: torch.Tensor | None,
    noise,
    verify_ids: torch.Tensor | None,
    greedy_draft: bool,
) -> torch.Tensor:
    bs, gamma, _ = base_logits.shape
    return _DRAFT_SMALL_WALKER.walk(
        w1=_DRAFT_SMALL_W1,
        w2_shard=_DRAFT_SMALL_W2_SHARD,
        base_logits=base_logits,
        anchor=anchor,
        out=out[: bs * gamma].view(bs, gamma),
        corrected_out=None if greedy_draft else corrected_out,
        temperatures=None if greedy_draft else temperatures,
        key=int(noise.key) if not greedy_draft else 0,
        offset=None if greedy_draft else noise.offset,
        verify_ids=verify_ids,
    )


def can_run_draft_markov(bs: int, gamma: int, greedy_draft: bool, sharded_accept: bool) -> bool:
    return (
        _DRAFT_MARKOV_ENABLED
        and _DRAFT_A2A is not None
        and _DRAFT_GATHER is not None
        and not greedy_draft
        and sharded_accept
        and gamma == _DRAFT_MARKOV_GAMMA
        and _DRAFT_MARKOV_MIN_BS <= bs <= _DRAFT_MARKOV_MAX_BS
    )


def _get_seeds_i64(key: int, bs: int, rank: int, device: torch.device) -> torch.Tensor:
    k = (int(key), bs, rank)
    t = _LOCAL_SEEDS_I64.get(k)
    if t is None:
        reqs = list(range(rank, bs, WORLD))
        vals = [((int(key) ^ (((req + 1) * 0x9E3779B97F4A7C15) & 0x7FFFFFFFFFFFFFFF)) & 0x7FFFFFFFFFFFFFFF) for req in reqs]
        t = torch.tensor(vals, dtype=torch.int64, device=device)
        _LOCAL_SEEDS_I64[k] = t
    return t


def run_draft_markov(
    model_hidden: torch.Tensor,
    lm_head,
    markov_head,
    anchor: torch.Tensor,
    step_temperatures: torch.Tensor,
    noise,
    bs: int,
    gamma: int,
    tokens_out: torch.Tensor,
) -> torch.Tensor:
    """Graph-capturable TP4 Batch-Sharded Cyclic Markov Draft (0 per-step RCCL collectives!)."""
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    _op_mod = _require_amd_op("gemm.minimax_m31.bf16.n200064_k256.host")
    bf16_gemm_packed_rows = _op_mod.bf16_gemm_packed_rows
    pack_bf16_rows = _op_mod.pack_bf16_rows
    padded_rows = _op_mod.padded_rows
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    bf16_gemm_n50016_k6144 = _require_amd_op("gemm.minimax_m31.bf16.n50016_k6144").bf16_gemm_n50016_k6144
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    gumbel_combine_markov_embed_packed = _require_amd_op("sampling.minimax_m31.bf16.gumbel_combine_markov_embed_v200064_r256_host").gumbel_combine_markov_embed_packed
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    gumbel_partials_bias = _require_amd_op("sampling.minimax_m31.bf16.gumbel_partials_bias_v200064_host").gumbel_partials_bias

    rank = _DRAFT_A2A.rank
    device = model_hidden.device
    packed_w = lm_head._minimax_gfx950_weight
    w1 = markov_head.markov_w1.weight
    w2 = markov_head.markov_w2.weight
    send_rows, _, counts = _cyclic_tables(bs, gamma, device)
    local_bs = cyclic_local_bs(bs, rank)
    cap = (bs + WORLD - 1) // WORLD

    # 1. Draft lm_head publishes directly into _DRAFT_A2A in cyclic owner order
    _mx_q = getattr(lm_head, "_minimax_gfx950_mxfp8_q", None)
    if _mx_q is not None and os.getenv("M31_V20_MXFP8_DRAFT_LM_HEAD", "1") != "0":
        mxfp8_gemm_n50016_k6144 = _require_amd_op("gemm.minimax_m31.mxfp8.n50016_k6144").mxfp8_gemm_n50016_k6144
        mxfp8_gemm_n50016_k6144(
            model_hidden, (_mx_q, lm_head._minimax_gfx950_mxfp8_s),
            row_indices=send_rows, publish=_DRAFT_A2A.slot(),
        )
    else:
        bf16_gemm_n50016_k6144(
            model_hidden, packed_w, shuffled=True, row_indices=send_rows, publish=_DRAFT_A2A.slot()
        )
    base = _DM_BASE_BUF[: local_bs * gamma]
    _DRAFT_A2A.pull(bs * gamma, counts, base)
    base_3d = base.view(local_bs, gamma, VOCAB)

    # 2. Rank-local Markov steps (zero inter-GPU communication per step!)
    prev = anchor[rank:bs:WORLD].to(torch.int64).contiguous()
    temps = step_temperatures[rank:bs:WORLD].contiguous()
    pos = noise.offset.expand(local_bs).contiguous()
    slots = _LOCAL_SLOTS_I32[local_bs]
    rows_ar = _LOCAL_ROWS_I64[local_bs]
    seeds = _get_seeds_i64(noise.key, bs, rank, device)

    pad = padded_rows(local_bs)
    packed = _DM_PACKED_BUFS[pad]
    pack_bf16_rows(w1, prev, packed)

    cache_view = _DM_OWNED_CACHE[:local_bs]
    bias = _DM_BIAS_BUF[:local_bs]
    lmax = _DM_LMAX_BUF[:local_bs]
    larg = _DM_LARG_BUF[:local_bs]
    tokens7 = _DM_TOKENS7_BUF[:local_bs]
    prev_out = _DM_PREV_OUT_BUF[:local_bs]

    for i in range(gamma):
        bf16_gemm_packed_rows(packed, w2, local_bs, bias)
        gumbel_partials_bias(
            base_3d[:, i], slots, temps, seeds, pos, cache_view, i, bias, rows_ar, lmax, larg, pos_offset=0
        )
        gumbel_combine_markov_embed_packed(lmax, larg, rows_ar, w1, tokens7, i, prev_out, packed)

    noise.offset.add_(1)

    # 3. Gather all requests' draft token IDs into batch order (1 WG, ~3 us)
    src = _gather_src(bs, cap, True, device)
    out_view = tokens_out[: bs * gamma].view(bs, gamma)
    if gamma == 7:
        _DRAFT_GATHER(tokens7, src, cap, out_view)
    else:
        out7 = _DM_OUT7_BUF[:bs]
        _DRAFT_GATHER(tokens7, src, cap, out7)
        out_view.copy_(out7[:, :gamma])
    return out_view


def is_published_sentinel(t: torch.Tensor | None) -> bool:
    return (
        _PUBLISH_ENABLED
        and _COMM is not None
        and t is not None
        and t.is_cuda
        and t.data_ptr() == _COMM.ptrs[_COMM.rank]
    )


def materialize_published(rows: int, stride: int | None = None) -> torch.Tensor:
    """Eager fallback: return batch-ordered [rows, 50016] bf16 logits from the last-written slot."""
    assert _COMM is not None and 0 < rows <= _COMM.max_rows
    slot = (int(_COMM.counter.item()) - 1) & 1
    off = slot * _COMM.slot_bytes
    if _DRAFT_MARKOV_ENABLED and stride is not None and _LAST_TARGET_GRAPH_BS is not None:
        pub_bs = _LAST_TARGET_GRAPH_BS
        pub_rows = pub_bs * stride
        if pub_bs >= _DRAFT_MARKOV_MIN_BS and rows <= pub_rows and _supported_bs(pub_bs, _DRAFT_MARKOV_MAX_BS):
            raw = _COMM.pool[off : off + pub_rows * WIDTH * 2].view(torch.bfloat16).view(pub_rows, WIDTH)
            _, inv, _ = _cyclic_tables(pub_bs, stride, _COMM.device)
            return raw.index_select(0, inv[:rows]).contiguous()
    return _COMM.pool[off : off + rows * WIDTH * 2].view(torch.bfloat16).view(rows, WIDTH)


def publish_target_lm_head(hidden: torch.Tensor, lm_head, stride: int) -> torch.Tensor | None:
    """Run bf16_gemm_n50016_k6144 directly into _COMM.slot() and return sentinel view."""
    if not _PUBLISH_ENABLED or _COMM is None or _IDENTITY_IDX is None or _SENTINEL_BASE is None:
        return None
    packed = getattr(lm_head, "_minimax_gfx950_weight", None)
    if (
        packed is None
        or hidden.ndim != 2
        or hidden.shape[1] != 6144
        or hidden.dtype != torch.bfloat16
        or not hidden.is_contiguous()
        or hidden.device != packed.device
        or hidden.device != _COMM.device
        or not 0 < hidden.shape[0] <= _COMM.max_rows
        or hidden.numel() * 2 > 0xFFFFFFFF
    ):
        return None
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    bf16_gemm_n50016_k6144 = _require_amd_op("gemm.minimax_m31.bf16.n50016_k6144").bf16_gemm_n50016_k6144

    m = hidden.shape[0]
    bs = m // stride
    if _DRAFT_MARKOV_ENABLED and m == bs * stride and _DRAFT_MARKOV_MIN_BS <= bs <= _DRAFT_MARKOV_MAX_BS:
        row_idx, _, _ = _cyclic_tables(bs, stride, _COMM.device)
        if not torch.cuda.is_current_stream_capturing():
            note_target_graph_bs(bs)
    else:
        row_idx = _IDENTITY_IDX[:m]
        if not torch.cuda.is_current_stream_capturing():
            note_target_graph_bs(bs)
    bf16_gemm_n50016_k6144(
        hidden, packed, shuffled=True, row_indices=row_idx, publish=_COMM.slot()
    )
    return _SENTINEL_BASE[:m]


def _akr_exchange(group, source: torch.Tensor, bs: int, stride: int, out: torch.Tensor | None = None) -> torch.Tensor:
    rank = group.rank_in_group
    assert _COMM is not None and _COMM.rank == rank and group.world_size == WORLD
    assert source.dtype == torch.bfloat16
    if _use_cyclic(bs):
        real_local = cyclic_local_bs(bs, rank)
        if is_published_sentinel(source):
            pub_bs = _LAST_TARGET_GRAPH_BS if _LAST_TARGET_GRAPH_BS is not None else bs
            assert pub_bs >= bs and _DRAFT_MARKOV_MIN_BS <= pub_bs <= _DRAFT_MARKOV_MAX_BS, (pub_bs, bs)
            pub_local = cyclic_local_bs(pub_bs, rank)
            _, _, counts = _cyclic_tables(pub_bs, stride, source.device)
            buf = _TARGET_PULL_BUF[: pub_local * stride]
            _COMM.pull(pub_bs * stride, counts, buf)
            res = buf[: real_local * stride]
            if out is not None and out.data_ptr() != res.data_ptr():
                out.copy_(res)
                return out
            return res
        # Eager (non-sentinel) source in batch order -> reorder to cyclic before exchange
        send_rows, _, counts = _cyclic_tables(bs, stride, source.device)
        ordered = source.index_select(0, send_rows).contiguous()
        if out is None or tuple(out.shape) != (real_local * stride, VOCAB):
            out = torch.empty((real_local * stride, VOCAB), dtype=torch.bfloat16, device=source.device)
        return _COMM(ordered, counts, out)

    send_shape, recv_shapes, counts = _plan_entry(bs, stride, source.device)
    assert tuple(source.shape) == send_shape
    if out is None or tuple(out.shape) != tuple(recv_shapes[rank]) or out.dtype != torch.bfloat16 or not out.is_contiguous():
        out = torch.empty(recv_shapes[rank], dtype=torch.bfloat16, device=source.device)
    if is_published_sentinel(source):
        return _COMM.pull(bs * stride, counts, out)
    return _COMM(source.contiguous(), counts, out)


def owned_target(group, local: torch.Tensor, bs: int, stride: int, out: torch.Tensor | None = None) -> torch.Tensor:
    if _COMM is not None:
        rank = group.rank_in_group
        _want_dtype = out.dtype if (out is not None and out.dtype in (torch.bfloat16, torch.float32)) else torch.float32
        if _use_cyclic(bs):
            real_local = cyclic_local_bs(bs, rank)
            if out is None or tuple(out.shape) != (real_local * stride, VOCAB) or out.dtype != _want_dtype or not out.is_contiguous():
                out = torch.empty((real_local * stride, VOCAB), dtype=_want_dtype, device=local.device)
            if is_published_sentinel(local):
                pub_bs = _LAST_TARGET_GRAPH_BS if _LAST_TARGET_GRAPH_BS is not None else bs
                _, _, counts = _cyclic_tables(pub_bs, stride, local.device)
                return _COMM.pull(pub_bs * stride, counts, out)
            send_rows, _, counts = _cyclic_tables(bs, stride, local.device)
            return _COMM(local.index_select(0, send_rows).contiguous(), counts, out)
        send_shape, recv_shapes, counts = _plan_entry(bs, stride, local.device)
        if out is None or tuple(out.shape) != tuple(recv_shapes[rank]) or out.dtype != _want_dtype or not out.is_contiguous():
            out = torch.empty(recv_shapes[rank], dtype=_want_dtype, device=local.device)
        if is_published_sentinel(local):
            return _COMM.pull(bs * stride, counts, out)
        return _COMM(local.contiguous(), counts, out)
    from sglang.srt.distributed.device_communicators.vocab_exchange import row_all_to_all

    m, start, end = owner_span(bs, group.rank_in_group)
    pad = (m * WORLD - bs) * stride
    if pad:
        local = torch.cat((local, local[:pad]), dim=0)
    return row_all_to_all(group, local, local_rows=(end - start) * stride, vocab_size=VOCAB, softcap=None)


def exchange_draft_logits(group, local: torch.Tensor, bs: int, gamma: int, m: int, out: torch.Tensor | None = None) -> torch.Tensor:
    if _COMM is not None:
        return _akr_exchange(group, local.reshape(bs * gamma, WIDTH), bs, gamma, out=out)
    import sglang.srt.speculative.dspark_components.batch_sharded_verify as verifier

    return verifier.exchange_draft_logits(group, local, m)


def _draft_markov_owned_ready(bs: int) -> bool:
    return (
        _use_cyclic(bs)
        and _DM_OWNED_CACHE is not None
        and _LAST_DRAFT_GRAPH_BS is not None
        and bs <= _LAST_DRAFT_GRAPH_BS
        and _DRAFT_MARKOV_MIN_BS <= _LAST_DRAFT_GRAPH_BS <= _DRAFT_MARKOV_MAX_BS
    )


def _materialize_draft_shard_fallback(group, bs: int, gamma: int, dst: torch.Tensor) -> None:
    """Rare non-greedy fallback: transpose cyclic owned [local_bs, gamma, 200064] back to [bs, gamma, 50016]."""
    rank = group.rank_in_group
    cap = (bs + WORLD - 1) // WORLD
    local_bs = cyclic_local_bs(bs, rank)
    send = torch.zeros((WORLD, cap, gamma, WIDTH), dtype=torch.bfloat16, device=dst.device)
    if local_bs > 0:
        # Owned [local_bs, gamma, 4, 50016] -> [4, local_bs, gamma, 50016]
        send[:, :local_bs].copy_(_DM_OWNED_CACHE[:local_bs].view(local_bs, gamma, WORLD, WIDTH).permute(2, 0, 1, 3))
    recv = torch.empty_like(send)
    group.all_to_all_single(recv, send)
    # recv[owner, local_row] corresponds to batch idx = local_row * 4 + owner
    # Permute [4, cap, gamma, WIDTH] -> [cap, 4, gamma, WIDTH] -> [4*cap, gamma, WIDTH][:bs]
    dst[:bs].copy_(recv.permute(1, 0, 2, 3).reshape(WORLD * cap, gamma, WIDTH)[:bs])


def _gather_decisions_akr(group, bs: int, cap: int, lengths: torch.Tensor, bonus: torch.Tensor):
    if _SAMPLER_GATHER_ENABLED and _SAMPLER_GATHER is not None and bs <= MAX_BS:
        n = bonus.shape[0]
        tok_in = bonus.to(torch.int64).view(n, 1)
        ns_in = lengths.to(torch.int32).contiguous()
        nr_in = _SG_ZEROS_I32[:n]
        cu_in = _SG_ZEROS_I32[: n + 1]
        src = _gather_src(bs, cap, _use_cyclic(bs), bonus.device)
        out_tok = _SG_OUT_TOK[:bs]
        out_ns = _SG_OUT_NS[:bs]
        out_nr = _SG_OUT_NR[:bs]
        _SAMPLER_GATHER(tok_in, ns_in, nr_in, None, cu_in, src, cap, out_tok, out_ns, out_nr, None)
        out_lens = out_ns.to(lengths.dtype).clone()
        out_bonus = out_tok[:, 0].contiguous()
        return out_lens, out_bonus, _SG_ZEROS_I32[:bs].to(out_lens.dtype) if out_lens.dtype != torch.int32 else _SG_ZEROS_I32[:bs]
    import sglang.srt.speculative.dspark_components.batch_sharded_verify as verifier

    if not _use_cyclic(bs):
        return verifier._gather_decisions(group, bs, cap, lengths, bonus)
    # Cyclic fallback via RCCL all_gather
    res = torch.stack((lengths.to(torch.int64), bonus.to(torch.int64)), dim=1)
    if res.shape[0] < cap:
        res = torch.nn.functional.pad(res, (0, 0, 0, cap - res.shape[0]))
    gathered = group.all_gather(res, dim=0).view(WORLD, cap, 2).permute(1, 0, 2).reshape(WORLD * cap, 2)[:bs]
    out_lens = gathered[:, 0].to(lengths.dtype).contiguous()
    return out_lens, gathered[:, 1].contiguous(), torch.zeros_like(out_lens)


def selected_target(group, local: torch.Tensor, bs: int, correct_len: torch.Tensor, stride: int) -> torch.Tensor:
    from sglang.kernels.ops.activation.softcap import gathered_softcap_logits
    from sglang.srt.speculative.dspark_components.dspark_verify import _simulated_rows

    rows = local.index_select(0, _simulated_rows(correct_len, stride))
    stacked = torch.empty((WORLD, bs, WIDTH), dtype=local.dtype, device=local.device)
    group.all_gather_into_tensor(stacked.view(-1), rows.view(-1))
    out = torch.empty((bs, VOCAB), dtype=torch.float32, device=local.device)
    return gathered_softcap_logits(stacked, None, out)


def accept_owned(group, target: torch.Tensor, bs: int, gamma: int, ids, draft, info, graph, *, gather: bool = True):
    import sglang.srt.speculative.dspark_components.batch_sharded_verify as verifier

    owned, local_bs, cap = owner_slice_and_count(bs, group.rank_in_group)
    if _draft_markov_owned_ready(bs):
        logits = _DM_OWNED_CACHE[:local_bs].view(local_bs * gamma, VOCAB)
    else:
        draft_dst = graph.draft[: local_bs * gamma] if graph is not None else None
        logits = exchange_draft_logits(group, draft.corrected_logits, bs, gamma, cap, out=draft_dst)
    if os.getenv("M31_V19_LOCAL_COINS", "1") != "0":
        if local_bs > 0:
            _coins = torch.rand((local_bs * (gamma + 1),), dtype=torch.float32, device=logits.device)
            accept_local = _coins[: local_bs * gamma].view(local_bs, gamma)
            final_local = _coins[local_bs * gamma :]
    else:
        accept_all, final_all = verifier._accept_coins(group, bs, gamma, logits.device)
        accept_local = accept_all[owned]
        final_local = final_all[owned]
    if local_bs > 0:
        lengths, bonus = graph.replay(
            bs=bs,
            candidates=ids[owned],
            target_logits=target,
            draft_logits=logits,
            draft_temperatures=draft.temperatures[owned],
            temperatures=info.temperatures[owned],
            top_ps=info.top_ps[owned],
            accept=accept_local,
            final=final_local,
        )
    else:
        lengths = torch.empty((0,), dtype=torch.int32, device=logits.device)
        bonus = torch.empty((0,), dtype=torch.int64, device=logits.device)
    if not gather:
        return lengths, bonus, None
    return _gather_decisions_akr(group, bs, cap, lengths, bonus)


class _OwnedSamplingInfo:
    """Lightweight slice view of SamplingBatchInfo for an owner rank's slice."""

    def __init__(self, info, owned: slice, bs: int):
        self._info = info
        self._owned = owned
        self._bs = bs
        self.facts = info.facts

    def __getattr__(self, name: str):
        val = getattr(self._info, name)
        if isinstance(val, torch.Tensor) and val.ndim >= 1 and val.shape[0] == self._bs:
            return val[self._owned]
        return val


_BONUS_GENS: dict[int, torch.Generator] = {}


def _isolated_multinomial(probs: torch.Tensor, seed: int, rank: int = 0) -> torch.Tensor:
    if torch.cuda.is_current_stream_capturing():
        return torch.multinomial(probs, num_samples=1)
    idx = probs.device.index if probs.device.index is not None else torch.cuda.current_device()
    gen = _BONUS_GENS.get(idx)
    if gen is None:
        gen = torch.Generator(device=probs.device)
        _BONUS_GENS[idx] = gen
    gen.manual_seed((int(seed) * 1000003 + int(rank) * 97 + 1) & 0x7FFFFFFF)
    return torch.multinomial(probs, num_samples=1, generator=gen)


def simulated_bonus_owned(group, current: torch.Tensor, bs: int, stride: int, lengths: torch.Tensor, bonus: torch.Tensor, info, seed: int, graph=None) -> torch.Tensor:
    from sglang.srt.speculative.dspark_components.dspark_verify import sample_simulated_bonus

    owned, local_bs, cap = owner_slice_and_count(bs, group.rank_in_group)
    if local_bs > 0:
        if (
            graph is not None
            and getattr(graph, "target_probs", None) is not None
            and info.facts.truncates
            and not info.facts.need_top_k
            and not info.facts.need_min_p
            and os.getenv("M31_V12_REUSE_PROBS", "1") != "0"
        ):
            if os.getenv("M31_V23_FLY_MULTINOMIAL", "1") != "0":
                from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
                _mn = _require_amd_op("sampling.minimax_m31.f32.multinomial_indexed_v200064").multinomial_indexed
                _mn_seed = (int(seed) * 1000003 + int(group.rank_in_group) * 97 + 1) & 0x7FFFFFFF
                _ridx = lengths[owned].contiguous()
                local_bonus = _mn(graph.target_probs[:local_bs], _ridx, _mn_seed).to(bonus.dtype).view(local_bs)
            else:
                idx = torch.arange(local_bs, device=bonus.device)
                probs = graph.target_probs[idx, lengths[owned].long()]
                local_bonus = _isolated_multinomial(probs, seed, group.rank_in_group).to(bonus.dtype).view(local_bs)
        else:
            sub_info = _OwnedSamplingInfo(info, owned, bs)
            local_bonus = sample_simulated_bonus(
                target_logits=current,
                correct_len=lengths[owned],
                greedy_bonus=bonus[owned],
                sampling_info=sub_info,
                bs=local_bs,
                verify_num_draft_tokens=stride,
                seed=seed,
            )
    else:
        local_bonus = torch.empty((0,), dtype=bonus.dtype, device=bonus.device)

    if _SAMPLER_GATHER_ENABLED and _SAMPLER_GATHER is not None and bs <= MAX_BS:
        tok_in = local_bonus.to(torch.int64).view(local_bs, 1)
        z = _SG_ZEROS_I32[:local_bs]
        cu_in = _SG_ZEROS_I32[: local_bs + 1]
        src = _gather_src(bs, cap, _use_cyclic(bs), bonus.device)
        out_tok = _SG_OUT_TOK[:bs]
        _SAMPLER_GATHER(tok_in, z, z, None, cu_in, src, cap, out_tok, _SG_OUT_NS[:bs], _SG_OUT_NR[:bs], None)
        return out_tok[:, 0].to(bonus.dtype).contiguous()

    if local_bs < cap:
        padded = torch.zeros((cap,), dtype=bonus.dtype, device=bonus.device)
        if local_bs > 0:
            padded[:local_bs].copy_(local_bonus)
    else:
        padded = local_bonus.contiguous()
    gathered = torch.empty((WORLD * cap,), dtype=bonus.dtype, device=bonus.device)
    group.all_gather_into_tensor(gathered, padded)
    if _use_cyclic(bs):
        return gathered.view(WORLD, cap).transpose(0, 1).reshape(WORLD * cap)[:bs].contiguous()
    return gathered[:bs]


def simulated_bonus(group, local, bs, stride, lengths, bonus, info, seed):
    from sglang.srt.speculative.dspark_components.dspark_verify import sample_simulated_bonus

    chosen = selected_target(group, local, bs, lengths, stride)
    return sample_simulated_bonus(
        target_logits=chosen,
        correct_len=torch.zeros_like(lengths),
        greedy_bonus=bonus,
        sampling_info=info,
        bs=bs,
        verify_num_draft_tokens=1,
        seed=seed,
    )


def enable(worker, parallel, envs) -> bool:
    if os.getenv("M31_OWNER_LOGITS", "1") == "0":
        return False
    model = worker.model_runner.model
    proc = model.logits_processor
    gamma = worker.gamma
    stride = gamma + 1
    ok = (
        torch.version.hip is not None
        and torch.cuda.get_device_properties(worker.device).gcnArchName.split(":")[0] == "gfx950"
        and type(proc).__name__ == "LogitsProcessor"
        and model.lm_head.weight.shape == (WIDTH, 6144)
        and model.lm_head.weight.dtype == torch.bfloat16
        and parallel.tp_size == WORLD and parallel.pp_size == 1
        and not parallel.attn_dp_enabled and not worker._is_pd_prefill
        and worker._sharded_accept and worker._decode_graph_allowed
        and gamma in (3, 7) and worker.verify_num_draft_tokens == stride
        and worker._verify_planner.mode_value == "static"
        and worker._verify_executor._block_verification
        and worker._verify_executor.verify_epilogue is None
        and not worker._simulate_acc_greedy
        and envs.SGLANG_ROCM_DSPARK_BATCH_SHARDED_VERIFY.get()
        and envs.SGLANG_ROCM_DSPARK_LOCAL_VERIFY_GRAPH.get()
        and not envs.SGLANG_ENABLE_NAN_LOGITS_CHECK.get()
        and proc.vocab_size == VOCAB and proc.valid_vocab_limit == VOCAB
        and proc.logit_scale in (None, 1.0)
        and not proc.final_logit_softcapping and not proc.use_attn_tp_group
        and not proc.use_fp32_lm_head and not proc.use_fp32_lm_head_output
        and proc.do_tensor_parallel_all_gather and not proc.do_tensor_parallel_all_gather_dp_attn
        and not proc.defer_verify_gather and not proc.sharded_verify
        and not proc.use_tp_lm_head_all_to_all and proc._lm_head_vp_group is None
        and not proc.return_full_logits and proc.verify_lm_head is None
    )
    if not ok:
        logger.warning("Skipping M31_V15_OWNER_LOGITS: unsupported configuration")
        return False
    max_bs = min(MAX_BS, max(64, int(os.getenv("M31_VERIFY_MAX_BS", "128"))))
    proc._m31_owner_logits = True
    proc._m31_owner_min_rows = MIN_BS * stride
    proc._m31_owner_max_rows = max_bs * stride
    proc._m31_owner_stride = stride
    if os.getenv("M31_V23_FLY_MULTINOMIAL", "1") != "0":
        from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
        _require_amd_op("sampling.minimax_m31.f32.multinomial_indexed_v200064").warmup_multinomial_indexed(worker.device)
    logger.info("M31_V15_OWNER_LOGITS enabled for TP4 graphs BS=%d..%d gamma=%d", MIN_BS, max_bs, gamma)
    return True


@functools.cache
def _log_dispatch(simulated: bool, gamma: int, owned_draft: bool):
    logger.info("M31_V15_OWNER_LOGITS active (simulated=%s, gamma=%d, zero_copy_draft=%s)", simulated, gamma, owned_draft)


def route(worker, output, *, bs, batch, info, draft, ids, layout, folded, compact, sim_info, host_tree) -> bool:
    from sglang.srt.speculative.dspark_components.batch_sharded_verify import supports_batch_sharded_verify

    gamma = worker.gamma
    stride = gamma + 1
    logits = output.next_token_logits
    desc = output.next_token_logits_layout
    if desc is None:
        return False
    simulated = worker._simulated_num_correct_drafts is not None
    graph = worker._verify_executor._local_graph
    if (
        _supported_bs(bs)
        and desc.kind == "vocab" and desc.group == "tp" and desc.vocab is not None
        and desc.softcap is None and desc.valid_vocab_size in (None, VOCAB)
        and desc.vocab.vocab_size == VOCAB and desc.vocab.valid == WIDTH
        and desc.vocab.start == worker._target_tp_rank * WIDTH
        and logits.shape == (bs * stride, WIDTH) and logits.dtype == torch.bfloat16
        and not folded and not compact and layout is None
        and not batch.return_logprob and host_tree is None
        and info is batch.sampling_info and not info.facts.edits_logits
        and info.sampling_mask_batch_indices is None
        and getattr(info, "sampling_support_logprobs_capture_indices", None) is None
        and ((simulated and sim_info is info) or (not simulated and sim_info is None))
        and graph is not None
        and supports_batch_sharded_verify(bs=bs, gamma=gamma, draft_block=draft, sampling_info=info)
        and graph.can_run(candidates=ids, target_logits=logits, draft_block=draft,
                          sampling_info=info, gamma=gamma, target_shard=True)
    ):
        _log_dispatch(simulated, gamma, _draft_markov_owned_ready(bs))
        return True

    # Fallback path: materialize target sentinel (reordering cyclic -> batch order)
    # and if draft ran cyclic batch-sharded Markov for a non-greedy fallback, restore shard logits.
    if is_published_sentinel(logits):
        output.replace_next_token_logits(materialize_published(bs * stride, stride=stride), desc)
    if (
        _draft_markov_owned_ready(bs)
        and draft is not None
        and draft.corrected_logits is not None
        and draft.vocab_shard is not None
        and not info.facts.all_greedy
    ):
        _materialize_draft_shard_fallback(draft.vocab_shard.gather.group, bs, gamma, draft.corrected_logits)
    output.gather_vocab_shard()
    return False


def finalize(worker, *, bs, ids, target, draft, info, prefix_lens, draft_tokens):
    from sglang.srt.speculative.dspark_components.dspark_verify import build_block_accept
    from sglang.srt.speculative.spec_tp_sync import SpecTpSyncSite

    gamma = worker.gamma
    stride = gamma + 1
    executor = worker._verify_executor
    group = draft.vocab_shard.gather.group
    _g = executor._local_graph
    _, _lbs, _ = owner_slice_and_count(bs, group.rank_in_group)
    _tdst = _g.target[: _lbs * stride] if _g is not None else None
    current = owned_target(group, target, bs, stride, out=_tdst)
    forced = worker._simulated_num_correct_drafts
    use_owned_sim = forced is not None and os.getenv("M31_V6_OWNED_SIM_BONUS", "1") != "0"
    if use_owned_sim:
        seed = executor._simulated_bonus_seed
        if seed is None:
            raise RuntimeError("Missing DSpark simulated bonus seed")
        local_lengths, local_bonus, _ = accept_owned(
            group, current, bs, gamma, ids, draft, info, _g, gather=False
        )
        # Skip redundant first _SAMPLER_GATHER: forced overwrites lengths, simulated_bonus_owned gathers bonus once.
        lengths = forced.expand(bs).to(local_lengths.dtype)
        trim = (
            _SG_ZEROS_I32[:bs]
            if (_SG_ZEROS_I32 is not None and bs <= MAX_BS and local_lengths.dtype == torch.int32)
            else torch.zeros((bs,), dtype=local_lengths.dtype, device=local_lengths.device)
        )
        bonus_stub = (
            _SG_OUT_TOK[:bs, 0].to(local_bonus.dtype)
            if (_SG_OUT_TOK is not None and bs <= MAX_BS)
            else torch.empty((bs,), dtype=local_bonus.dtype, device=local_bonus.device)
        )
        bonus = simulated_bonus_owned(
            group, current, bs, stride, lengths, bonus_stub, info, seed, graph=_g
        )
        sync_site = None
    else:
        lengths, bonus, trim = accept_owned(group, current, bs, gamma, ids, draft, info, _g)
        sync_site = None
        if forced is not None:
            seed = executor._simulated_bonus_seed
            if seed is None:
                raise RuntimeError("Missing DSpark simulated bonus seed")
            bonus = simulated_bonus(group, target, bs, stride, forced.expand(bs), bonus, info, seed)
            sync_site = SpecTpSyncSite.DSPARK_ACCEPT_SAMPLE
    return build_block_accept(
        correct_len=lengths, bonus=bonus, cap_trim_lens=trim, prefix_lens=prefix_lens,
        draft_tokens=draft_tokens, gamma=gamma, verify_num_draft_tokens=stride,
        tp_sync=worker._tp_sync, sync_site=sync_site,
        simulated_num_correct_drafts=None if use_owned_sim else forced, target_logits=None,
        simulate_bonus_sampling_info=None, simulated_bonus_seed=executor._simulated_bonus_seed,
        sync_cap_trim=False,
    )
