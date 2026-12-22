"""MXFP4 index keys of the Kimi-K3.1 DSA indexer on gfx950, in AITER's FP4 MQA-logits pages.

A 64-key page holds the e2m1 payload as [4 chunks, 64 keys, 16 bytes] (4096 B) and the
ue8m0 exponents as [4 chunks, 64 keys] with the key axis a transposed 16 x 4 tile (256 B);
chunk c covers head dims [32c, 32c + 32). Decode and target verify score the pages with
AITER's row-group kernel, a request's rows off one read of each key; prefill gathers the
keys of every DCP rank and scores them, staged back into pages, with its prefill kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import os
from typing import NamedTuple, Optional

import torch
import triton
import triton.language as tl

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.quantization.fp4_indexer_quant import (
    _fp4_e2m1_code_rne,
    quantize_fp4_indexer_row,
)

PAGE_KEYS = 64
SUPPORTED_PAGE_SIZES = (8, 64)
HEAD_DIM = 128
PAYLOAD_PAGE_BYTES = PAGE_KEYS * HEAD_DIM // 2
SCALE_PAGE_BYTES = PAGE_KEYS * HEAD_DIM // 32
# a gathered key: 64 payload bytes, then its 4 exponents in chunk order
ROW_BYTES = HEAD_DIM // 2 + HEAD_DIM // 32
_Q_HEADS_PER_PROGRAM = 16


def _page_keys_from_buffers(payload: torch.Tensor, scale: torch.Tensor) -> int:
    assert payload.dtype == scale.dtype == torch.uint8
    assert payload.ndim == 2 and scale.ndim == 2
    assert payload.shape[1] % (HEAD_DIM // 2) == 0
    page_keys = payload.shape[1] // (HEAD_DIM // 2)
    assert page_keys in SUPPORTED_PAGE_SIZES, (
        f"unsupported FP4 index-K page_size={page_keys}; expected one of {SUPPORTED_PAGE_SIZES}"
    )
    assert scale.shape[1] == page_keys * (HEAD_DIM // 32)
    return page_keys


@dataclass(frozen=True)
class Fp4IndexQuery:
    """MXFP4 indexer queries; they slice by row like the FP8 query tensor they replace."""

    payload: torch.Tensor  # [T, H, 64] e2m1
    # [T, 1, 4, 16, 4] ue8m0, head h of chunk c at [t, 0, c, h % 16, h // 16]
    scale: torch.Tensor

    @property
    def shape(self) -> torch.Size:
        return self.payload.shape

    @property
    def device(self) -> torch.device:
        return self.payload.device

    def __getitem__(self, rows: slice) -> Fp4IndexQuery:
        return Fp4IndexQuery(self.payload[rows], self.scale[rows])


class Fp4IndexKeys(NamedTuple):
    """Gathered FP4 keys staged into pages in order, the first num_keys of them real."""

    payload: torch.Tensor  # [P, 4096]
    scale: torch.Tensor  # [P, 256]
    num_keys: int


@triton.jit
def _q_fp4_head_gate_kernel(
    Q,
    G,
    QP,
    QS,
    W,
    HEADS: tl.constexpr,
    Q_STRIDE: tl.constexpr,
    GATE_STRIDE: tl.constexpr,
    GATE_SCALE: tl.constexpr,
    SOFTMAX_SCALE: tl.constexpr,
    HB: tl.constexpr,
):
    # HB of a token's heads, as quantize_fp4_indexer_row quantizes each of them; the
    # scale tile spans 64 heads and AITER reads the unused slots, which get 0
    t = tl.program_id(0)
    h = tl.program_id(1) * HB + tl.arange(0, HB)
    live = h < HEADS
    values = tl.load(
        Q + t * Q_STRIDE + h[:, None] * 128 + tl.arange(0, 128)[None, :],
        mask=live[:, None],
        other=0.0,
    ).to(tl.float32)
    groups = tl.reshape(values, (HB, 4, 32))
    amax = tl.max(tl.abs(groups), axis=2)
    bits = tl.maximum(amax / 6.0, 1.0e-4).to(tl.int32, bitcast=True)
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0)
    exp = tl.minimum(tl.maximum(exp, 1), 254)
    scaled = groups / (exp << 23).to(tl.float32, bitcast=True)[:, :, None]
    lo, hi = tl.split(tl.reshape(scaled, (HB, 4, 16, 2)))
    packed = (_fp4_e2m1_code_rne(lo) & 0x0F) | ((_fp4_e2m1_code_rne(hi) & 0x0F) << 4)
    tl.store(
        QP + (t * HEADS + h)[:, None] * 64 + tl.arange(0, 64)[None, :],
        tl.reshape(packed, (HB, 64)),
        mask=live[:, None],
    )
    chunks = tl.arange(0, 4)
    tl.store(
        QS + t * 256 + chunks[None, :] * 64 + (h % 16 * 4 + h // 16)[:, None],
        tl.where(live[:, None], exp, 0).to(tl.uint8),
    )
    # the FP8 path's BF16 rounding point of the gate, without a query scale
    gate = tl.load(G + t * GATE_STRIDE + h, mask=live, other=0.0).to(tl.float32)
    gate = (gate * GATE_SCALE).to(tl.bfloat16).to(tl.float32)
    tl.store(
        W + t * HEADS + h, (gate * SOFTMAX_SCALE).to(W.dtype.element_ty), mask=live
    )


@cache_once
def _fp4_q_gate_hip_module():
    return load_jit(
        "fp4_q_gate_gfx950",
        cuda_files=["dsa/fp4_q_gate_gfx950.cuh"],
        cuda_wrappers=[("fp4_q_head_gate", "Fp4QGateGfx950Kernel::run")],
        extra_cuda_cflags=["-O3", "-ffp-contract=off"],
    )


def _use_fp4_q_gate_hip() -> bool:
    if os.environ.get("SGLANG_ROCM_FP4_Q_GATE_HIP", "1") == "0":
        return False
    from sglang.srt.utils import is_gfx95_supported

    return is_gfx95_supported()


def indexer_q_fp4_head_gate(
    query: torch.Tensor,
    gate: torch.Tensor,
    softmax_scale: float,
    weights_dtype: torch.dtype = torch.float32,
) -> tuple[Fp4IndexQuery, torch.Tensor]:
    """MXFP4 of the no-RoPE indexer query and its weights
    float(bf16(gate * heads**-0.5)) * softmax_scale [T, H, 1], as indexer_q_quant_head_gate returns
    them but without a query scale (the kernels apply the group scales). The prefill kernel reads
    bf16 weights: pass softmax_scale 1 and apply it as its weight_scale."""
    assert query.is_cuda and query.dtype == torch.bfloat16
    assert (
        query.ndim == 3
        and query.shape[-1] == HEAD_DIM
        and query.stride(-1) == 1
        and query.stride(1) == HEAD_DIM
    )
    tokens, heads, _ = query.shape
    assert heads % 16 == 0 and heads <= 64, (
        f"{heads} heads: AITER takes 16-head groups up to 64"
    )
    assert gate.shape == (tokens, heads) and gate.stride(-1) == 1
    payload = torch.empty(
        (tokens, heads, HEAD_DIM // 2), dtype=torch.uint8, device=query.device
    )
    scale = torch.empty((tokens, 1, 4, 16, 4), dtype=torch.uint8, device=query.device)
    weights = torch.empty((tokens, heads, 1), dtype=weights_dtype, device=query.device)
    if tokens:
        if (
            _use_fp4_q_gate_hip()
            and gate.dtype in (torch.bfloat16, torch.float32)
            and weights_dtype in (torch.bfloat16, torch.float32)
            and query.data_ptr() % 16 == 0
            and query.stride(0) % 8 == 0
        ):
            _fp4_q_gate_hip_module().fp4_q_head_gate(
                query,
                gate,
                payload,
                scale,
                weights,
                float(heads**-0.5),
                float(softmax_scale),
            )
        else:
            hb = _Q_HEADS_PER_PROGRAM
            _q_fp4_head_gate_kernel[(tokens, 64 // hb)](
                query,
                gate,
                payload,
                scale,
                weights,
                heads,
                query.stride(0),
                gate.stride(0),
                heads**-0.5,
                softmax_scale,
                hb,
            )
    return Fp4IndexQuery(payload, scale), weights


@triton.jit
def _store_fp4_index_k_kernel(
    K, LOC, PAYLOAD, SCALE, K_STRIDE: tl.constexpr, PAGE_KEYS: tl.constexpr
):
    t = tl.program_id(0)
    loc = tl.load(LOC + t).to(tl.int64)
    if loc < 0:
        return
    values = tl.load(K + t * K_STRIDE + tl.arange(0, 128)).to(tl.float32)
    v0, v1 = tl.split(tl.reshape(values, (64, 2)))
    packed, packed_sf = quantize_fp4_indexer_row(
        values, v0, v1, BLOCK_N=128, GROUP_N=32, RNE=True
    )
    page, slot = loc // PAGE_KEYS, loc % PAGE_KEYS
    byte = tl.arange(0, 64)
    chunks = tl.arange(0, 4)
    if PAGE_KEYS >= 64:
        tl.store(
            PAYLOAD
            + page * (PAGE_KEYS * 64)
            + (byte // 16) * (PAGE_KEYS * 16)
            + slot * 16
            + (byte % 16),
            packed,
        )
        tl.store(
            SCALE
            + page * (PAGE_KEYS * 4)
            + chunks * PAGE_KEYS
            + (slot % 16) * 4
            + (slot // 16),
            ((packed_sf >> (8 * chunks)) & 0xFF).to(tl.uint8),
        )
    else:
        # AITER lane-major layout for page_size < 64 (e.g. 8):
        # [page, k_tile=1, slot%4, chunk, slot//4, byte%16] and [page, k_tile=1, chunk, slot]
        tl.store(
            PAYLOAD
            + page * (PAGE_KEYS * 64)
            + (slot % 4) * (PAGE_KEYS * 16)
            + (byte // 16) * (PAGE_KEYS * 4)
            + (slot // 4) * 16
            + (byte % 16),
            packed,
        )
        tl.store(
            SCALE + page * (PAGE_KEYS * 4) + chunks * PAGE_KEYS + slot,
            ((packed_sf >> (8 * chunks)) & 0xFF).to(tl.uint8),
        )


def store_fp4_index_k(
    key: torch.Tensor, payload: torch.Tensor, scale: torch.Tensor, loc: torch.Tensor
) -> None:
    """Quantize [T, 128] keys into their pages at row ``loc``; a negative loc skips the key."""
    assert key.shape[-1] == HEAD_DIM and key.stride(-1) == 1
    page_keys = _page_keys_from_buffers(payload, scale)
    tokens = min(key.shape[0], loc.shape[0])
    if tokens:
        _store_fp4_index_k_kernel[(tokens,)](
            key, loc, payload, scale, key.stride(0), page_keys
        )


@triton.jit
def _gather_fp4_rows_kernel(
    PAYLOAD,
    SCALE,
    TABLE,
    LENS,
    CU,
    OUT,
    TABLE_STRIDE,
    BLOCK: tl.constexpr,
    PAGE_KEYS: tl.constexpr,
):
    b = tl.program_id(0)
    rows = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    valid = rows < tl.load(LENS + b)
    page = tl.load(TABLE + b * TABLE_STRIDE + rows // PAGE_KEYS, valid, 0).to(tl.int64)
    slot = rows % PAGE_KEYS
    dst = (tl.load(CU + b) + rows).to(tl.int64) * 68
    byte = tl.arange(0, 64)
    chunks = tl.arange(0, 4)
    if PAGE_KEYS >= 64:
        keys = tl.load(
            PAYLOAD
            + page[:, None] * (PAGE_KEYS * 64)
            + (byte[None, :] // 16) * (PAGE_KEYS * 16)
            + slot[:, None] * 16
            + (byte[None, :] % 16),
            valid[:, None],
        )
        exps = tl.load(
            SCALE
            + page[:, None] * (PAGE_KEYS * 4)
            + chunks[None, :] * PAGE_KEYS
            + (slot[:, None] % 16) * 4
            + (slot[:, None] // 16),
            valid[:, None],
        )
    else:
        keys = tl.load(
            PAYLOAD
            + page[:, None] * (PAGE_KEYS * 64)
            + (slot[:, None] % 4) * (PAGE_KEYS * 16)
            + (byte[None, :] // 16) * (PAGE_KEYS * 4)
            + (slot[:, None] // 4) * 16
            + (byte[None, :] % 16),
            valid[:, None],
        )
        exps = tl.load(
            SCALE
            + page[:, None] * (PAGE_KEYS * 4)
            + chunks[None, :] * PAGE_KEYS
            + slot[:, None],
            valid[:, None],
        )
    tl.store(OUT + dst[:, None] + byte[None, :], keys, valid[:, None])
    tl.store(OUT + dst[:, None] + 64 + chunks[None, :], exps, valid[:, None])


def gather_fp4_index_k_rows(
    payload: torch.Tensor,
    scale: torch.Tensor,
    page_table: torch.Tensor,
    lens: torch.Tensor,
    total: int,
    max_len: int,
) -> torch.Tensor:
    """Each request's first ``lens`` keys from its pages, back to back as [total, 68] bytes."""
    page_keys = _page_keys_from_buffers(payload, scale)
    out = torch.empty((total, ROW_BYTES), dtype=torch.uint8, device=payload.device)
    if total:
        cu = torch.cumsum(lens, 0, dtype=torch.int64) - lens
        block = 32
        _gather_fp4_rows_kernel[(lens.shape[0], triton.cdiv(max_len, block))](
            payload,
            scale,
            page_table,
            lens,
            cu,
            out,
            page_table.stride(0),
            block,
            page_keys,
        )
    return out


@lru_cache(maxsize=1024)
def _rowgroup_plan(
    num_seqs: int,
    max_qlen: int,
    num_rows: int,
    heads: int,
    max_seq_len: int,
    page_size: int = PAGE_KEYS,
):
    from aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_rowgroup import (
        make_fp4_mqa_plan,
    )

    # On gfx950 (256 CUs), for speculative verify (L=6, page_size=64):
    # - H=32 with static graph max_seq_len <= 131072 (Kimi-K3.1 DCP8): at real
    #   AgentX C48 contexts (128K..673K global / 16K..84K local, run 2004884),
    #   rows_per_wave=1 re-reads KV pages 6x and regresses +0.09..+0.13 ms/step,
    #   while default rows_per_wave=6, num_warps=8, workgroups=256 with out_nt=True
    #   (non-temporal streaming stores for the 44+ MiB/layer logits buffer) is
    #   bit-exact and beats both default (-0.02..-0.04 ms) and r1w6 (-0.12..-0.17 ms)
    #   across B=16..40 while preserving L2 for KV/weights.
    # - H=64 with max_seq_len <= 4096: avoids default_workgroups capping CTAs to B,
    #   bit-exact (max_diff=0.0), -0.075..-0.197 ms/step on MI355X.
    plan_kwargs = {}
    if (
        page_size == 64
        and max_qlen == 6
        and os.environ.get("SGLANG_ROCM_FP4_MQA_WIDE_PLAN", "1") != "0"
    ):
        if heads == 32 and max_seq_len <= 131072 and 4 <= num_seqs <= 48:
            plan_kwargs = dict(out_nt=True)
        elif heads == 64 and max_seq_len <= 4096 and 4 <= num_seqs <= 24:
            plan_kwargs = dict(rows_per_wave=1, num_warps=6, workgroups=256)

    return make_fp4_mqa_plan(
        num_seqs=num_seqs,
        max_qlen=max_qlen,
        num_rows=num_rows,
        heads=heads,
        page_size=page_size,
        max_seq_len=max_seq_len,
        **plan_kwargs,
    )


def fp4_paged_mqa_logits(
    query: Fp4IndexQuery,
    weights: torch.Tensor,
    payload: torch.Tensor,
    scale: torch.Tensor,
    block_tables: torch.Tensor,
    query_start_loc: torch.Tensor,
    row_ends: torch.Tensor,
    max_seq_len: int,
) -> torch.Tensor:
    """[rows, max_seq_len] logits of each request's ``query_start_loc`` rows over its
    ``block_tables`` pages; row r's columns past row_ends[r] are left unwritten."""
    from aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_rowgroup import (
        flydsl_pa_mqa_logits_fp4_rowgroup,
    )

    page_keys = _page_keys_from_buffers(payload, scale)
    rows, heads = query.shape[:2]
    num_seqs = block_tables.shape[0]
    plan = _rowgroup_plan(
        num_seqs, max(1, rows // max(num_seqs, 1)), rows, heads, max_seq_len, page_keys
    )
    logits = torch.empty(
        (rows, max_seq_len), dtype=torch.float32, device=payload.device
    )
    kv_view = (
        payload.view(-1, 1, 4, page_keys, 16)
        if page_keys >= 64
        else payload.view(-1, 1, 4, 4, page_keys // 4, 16)
    )
    return flydsl_pa_mqa_logits_fp4_rowgroup(
        plan,
        query.payload,
        query.scale,
        kv_view,
        scale.view(-1, 1, 4, page_keys),
        block_tables,
        weights,
        query_start_loc,
        row_ends,
        out=logits,
    )


@triton.jit
def _stage_fp4_rows_kernel(ROWS, PAYLOAD, SCALE, N, BLOCK: tl.constexpr):
    r = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    valid = r < N
    src = r.to(tl.int64)[:, None] * 68
    page, slot = (r // 64).to(tl.int64)[:, None], (r % 64)[:, None]
    byte = tl.arange(0, 64)[None, :]
    keys = tl.load(ROWS + src + byte, valid[:, None])
    tl.store(
        PAYLOAD + page * 4096 + byte // 16 * 1024 + slot * 16 + byte % 16,
        keys,
        valid[:, None],
    )
    chunks = tl.arange(0, 4)[None, :]
    exps = tl.load(ROWS + src + 64 + chunks, valid[:, None])
    tl.store(
        SCALE + page * 256 + chunks * 64 + slot % 16 * 4 + slot // 16,
        exps,
        valid[:, None],
    )


def stage_fp4_index_k_rows(rows: torch.Tensor) -> Fp4IndexKeys:
    """[N, 68] keys -> the pages they fill in order."""
    n = rows.shape[0]
    pages = max(triton.cdiv(n, PAGE_KEYS), 1)
    payload = torch.empty(
        (pages, PAYLOAD_PAGE_BYTES), dtype=torch.uint8, device=rows.device
    )
    scale = torch.empty(
        (pages, SCALE_PAGE_BYTES), dtype=torch.uint8, device=rows.device
    )
    if n:
        block = 32
        _stage_fp4_rows_kernel[(triton.cdiv(n, block),)](rows, payload, scale, n, block)
    return Fp4IndexKeys(payload, scale, n)


def _get_fp4_logits_buf(
    device: torch.device, rows: int, num_keys: int
) -> torch.Tensor:
    from sglang.kernels.ops.prefill_scratch_hip import get_prefill_scratch_bytes

    return get_prefill_scratch_bytes(device, rows * num_keys * 4).view(torch.float32).view(rows, num_keys)


def fp4_ragged_mqa_logits(
    query: Fp4IndexQuery,
    weights: torch.Tensor,
    weight_scale: float,
    keys: Fp4IndexKeys,
    ks: torch.Tensor,
    ke: torch.Tensor,
    plans: Optional[dict] = None,
    ks_cpu: Optional[torch.Tensor] = None,
    plan_key: Optional[tuple] = None,
) -> torch.Tensor:
    """Prefill logits [rows, num_keys] of each row over keys [ks, ke), as fp8_mqa_logits
    lays them out; AITER writes only each row's window. weights: bf16 [rows, H], scaled
    by weight_scale in the kernel. plans, a dict that lives as long as the batch whose
    ks/ke these rows slice, keeps their schedules for the batch's other layers.
    ks_cpu: ks on the host, read back when None."""
    rows = query.shape[0]
    logits = _get_fp4_logits_buf(keys.payload.device, rows, keys.num_keys)
    if rows == 0:
        return logits
    # ks/ke rows of the batch's metadata, read the same by every layer
    key = (
        (plan_key, rows, keys.payload.shape[0], keys.num_keys)
        if plan_key is not None
        else (ks.data_ptr(), ke.data_ptr(), rows, keys.payload.shape[0], keys.num_keys)
    )
    runs = None if plans is None else plans.get(key)
    if runs is None:
        runs = _fp4_request_runs(keys, ks, ke, ks_cpu)
        if plans is not None:
            plans[key] = runs
    from aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_prefill import (
        flydsl_pa_mqa_logits_fp4_prefill,
    )

    total_pages = keys.payload.shape[0]
    for run in runs:
        rows_q = query[run.r0 : run.r1]
        out = logits[run.r0 : run.r1, run.base :]
        flydsl_pa_mqa_logits_fp4_prefill(
            rows_q.payload,
            rows_q.scale,
            keys.payload.view(total_pages, 1, 4, PAGE_KEYS, 16),
            keys.scale.view(total_pages, 1, 4, PAGE_KEYS),
            run.table,
            weights[run.r0 : run.r1],
            run.row_to_batch,
            run.ks,
            run.ke,
            out.shape[1],
            weight_scale=weight_scale,
            cta_info=run.cta_info,
            n_ctas=run.n_ctas,
            out=out,
        )
    return logits


class _Fp4RequestRun(NamedTuple):
    """One request's rows [r0, r1) of a ragged prefill and the AITER schedule that
    scores them on a key table starting at the request's first page (key base)."""

    r0: int
    r1: int
    base: int
    table: torch.Tensor
    row_to_batch: torch.Tensor
    ks: torch.Tensor
    ke: torch.Tensor
    cta_info: torch.Tensor
    n_ctas: int


def _fp4_request_runs(
    keys: Fp4IndexKeys,
    ks: torch.Tensor,
    ke: torch.Tensor,
    ks_cpu: Optional[torch.Tensor],
) -> list[_Fp4RequestRun]:
    from aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_prefill import (
        compute_prefill_schedule,
    )

    rows = ks.shape[0]
    total_pages = keys.payload.shape[0]
    device = keys.payload.device
    # AITER scans keys [0, ke) of a row's table, so each request (a run of rows with one
    # ks) gets a table starting at its first page instead of paying for the keys before it
    ks_cpu = ks.cpu() if ks_cpu is None else ks_cpu
    cuts = (torch.nonzero(ks_cpu[1:] != ks_cpu[:-1]).flatten() + 1).tolist()
    runs = []
    for r0, r1 in zip([0, *cuts], [*cuts, rows]):
        base = int(ks_cpu[r0]) // PAGE_KEYS * PAGE_KEYS
        first_page = base // PAGE_KEYS
        pages = total_pages - first_page
        # AITER compiles per table width: a power of two (the pages plus the block the
        # scorer prefetches past the last) keeps one variant per doubling of the context
        width = max(1024, 1 << (pages + 4 - 1).bit_length())
        table = torch.zeros((1, width), dtype=torch.int32, device=device)
        table[0, :pages] = torch.arange(
            first_page, total_pages, dtype=torch.int32, device=device
        )
        row_to_batch = torch.zeros(r1 - r0, dtype=torch.int32, device=device)
        run_ks, run_ke = ks[r0:r1] - base, ke[r0:r1] - base
        # a precomputed schedule spares the kernel its -inf fill of every column
        _, cta_info, n_ctas = compute_prefill_schedule(
            row_to_batch, run_ks, run_ke, 256, max(4096, r1 - r0), width * PAGE_KEYS
        )
        runs.append(
            _Fp4RequestRun(
                r0, r1, base, table, row_to_batch, run_ks, run_ke, cta_info, n_ctas
            )
        )
    return runs


# ---- the DSA pool's FP4 index-K (DSATokenToKVPool with --enable-dsa-fp4-indexer)


@lru_cache(maxsize=1)
def aiter_has_fp4_mqa_logits() -> bool:
    try:
        from aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_prefill import (  # noqa: F401
            compute_prefill_schedule,
            flydsl_pa_mqa_logits_fp4_prefill,
        )
        from aiter.ops.flydsl.kernels.mqa_logits.pa_mqa_logits_fp4_rowgroup import (  # noqa: F401
            flydsl_pa_mqa_logits_fp4_rowgroup,
            make_fp4_mqa_plan,
        )
    except ImportError:
        return False
    return True


def check_pool(dcp_replicated: bool, index_kpool: int, page_size: int) -> None:
    """Refuse a pool these keys cannot serve."""
    from sglang.srt.layers.attention.dsa.utils import (
        aiter_can_use_preshuffle_paged_mqa,
    )
    from sglang.srt.utils import is_gfx95_supported

    if not (
        is_gfx95_supported()
        and aiter_can_use_preshuffle_paged_mqa()
        and aiter_has_fp4_mqa_logits()
        and not dcp_replicated
        and index_kpool == 1
        and page_size in SUPPORTED_PAGE_SIZES
    ):
        raise ValueError(
            "--enable-dsa-fp4-indexer needs AITER's FP4 logits (ROCm gfx950) on "
            f"{SUPPORTED_PAGE_SIZES}-key pages with index_kpool=1 and non-replicated index-K"
        )


def scale_pool_info(index_info, scale_buffers):
    """The INDEXER_SCALE pool: the exponents of index_info's FP4 keys, in their own
    buffers on the same page ids and model layers."""
    import msgspec

    from sglang.srt.mem_cache.device_pool_info import IndexKeyLayout
    from sglang.srt.mem_cache.hicache_storage import PoolName

    return msgspec.structs.replace(
        index_info,
        pool_name=PoolName.INDEXER_SCALE,
        buffer_info=msgspec.structs.replace(
            index_info.buffer_info,
            buffers=tuple(scale_buffers),
            key_layout=IndexKeyLayout.PAGED_FP4_SCALES,
        ),
    )
