from __future__ import annotations

import logging
import time
from typing import Optional

import msgspec
import torch
import triton
import triton.language as tl

from sglang.srt.environ import envs
from sglang.srt.utils.device import async_h2d

logger = logging.getLogger(__name__)

_WARM_PREFILL_METADATA = envs.SGLANG_OPT_DSV4_PREFILL_METADATA_WARMUP.get()


def _inputs_on_cuda(*args, **kwargs) -> bool:
    """Route kernel dispatch by input placement: the first tensor argument
    decides. CUDA and ROCm inputs take the fused triton kernel; every other
    device takes the torch implementation, which is what DeepSeek-V4 on XPU
    runs, and CPU unit tests reach it through the backend."""
    for value in (*args, *kwargs.values()):
        if isinstance(value, torch.Tensor):
            return value.is_cuda
    raise AssertionError("kernel dispatch requires at least one tensor argument")


class ExpandPrefillCausallyResult(msgspec.Struct):
    seq_lens_casual: torch.Tensor
    req_pool_indices_repeated: torch.Tensor


class ExpandPrefillCausally:
    @classmethod
    def execute(cls, *args, **kwargs) -> ExpandPrefillCausallyResult:
        if _inputs_on_cuda(*args, **kwargs):
            return cls.triton(*args, **kwargs)
        return cls.torch(*args, **kwargs)

    @classmethod
    def torch(
        cls,
        *,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        extend_seq_lens: torch.Tensor,
        extend_start_loc: Optional[torch.Tensor],
        seq_lens_cpu: Optional[list[int]],
        extend_seq_lens_cpu: Optional[list[int]],
        num_tokens: int,
        padded_num_tokens: Optional[int],
    ) -> ExpandPrefillCausallyResult:
        return expand_prefill_causally(
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            extend_seq_lens=extend_seq_lens,
            extend_start_loc=extend_start_loc,
            seq_lens_cpu=seq_lens_cpu,
            extend_seq_lens_cpu=extend_seq_lens_cpu,
            num_tokens=num_tokens,
            padded_num_tokens=padded_num_tokens,
        )

    @classmethod
    def triton(
        cls,
        *,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        extend_seq_lens: torch.Tensor,
        extend_start_loc: Optional[torch.Tensor],
        seq_lens_cpu: Optional[list[int]],
        extend_seq_lens_cpu: Optional[list[int]],
        num_tokens: int,
        padded_num_tokens: Optional[int],
    ) -> ExpandPrefillCausallyResult:
        return expand_prefill_causally_triton(
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            extend_seq_lens=extend_seq_lens,
            num_tokens=num_tokens,
            padded_num_tokens=padded_num_tokens,
        )


def expand_prefill_causally(
    *,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    extend_start_loc: Optional[torch.Tensor],
    seq_lens_cpu: Optional[list[int]],
    extend_seq_lens_cpu: Optional[list[int]],
    num_tokens: int,
    padded_num_tokens: Optional[int],
) -> ExpandPrefillCausallyResult:
    device = req_pool_indices.device
    cuda_int32_kwargs = {"dtype": torch.int32, "device": device}

    if extend_start_loc is None and (
        seq_lens_cpu is None or extend_seq_lens_cpu is None
    ):
        # Without host lists, start from the device lengths like the Triton kernel.
        extend_start_loc = torch.cumsum(extend_seq_lens, dim=0) - extend_seq_lens
    if extend_start_loc is not None:
        repeats = extend_seq_lens.to(torch.int64)
        req_pool_indices_repeated = torch.repeat_interleave(
            req_pool_indices, repeats, output_size=num_tokens
        )
        start_positions = seq_lens.to(torch.int32) - extend_seq_lens.to(torch.int32) + 1
        start_positions_repeated = torch.repeat_interleave(
            start_positions, repeats, output_size=num_tokens
        )
        start_locs_repeated = torch.repeat_interleave(
            extend_start_loc.to(torch.int32), repeats, output_size=num_tokens
        )
        token_offsets = (
            torch.arange(num_tokens, **cuda_int32_kwargs) - start_locs_repeated
        )
        seq_lens_casual = start_positions_repeated + token_offsets

        if padded_num_tokens is not None and padded_num_tokens > num_tokens:
            pad_size = padded_num_tokens - num_tokens
            seq_lens_casual = torch.nn.functional.pad(
                seq_lens_casual, (0, pad_size), value=1
            )
            req_pool_indices_repeated = torch.cat(
                (
                    req_pool_indices_repeated,
                    req_pool_indices_repeated[-1:].expand(pad_size),
                )
            )
        return ExpandPrefillCausallyResult(
            seq_lens_casual=seq_lens_casual,
            req_pool_indices_repeated=req_pool_indices_repeated,
        )

    assert seq_lens_cpu is not None and extend_seq_lens_cpu is not None
    seq_lens_casual = torch.empty(num_tokens, **cuda_int32_kwargs)
    idx_to_req_repeated = torch.empty(num_tokens, **cuda_int32_kwargs)
    offset = 0
    for i, (kv_len, qo_len) in enumerate(zip(seq_lens_cpu, extend_seq_lens_cpu)):
        out = seq_lens_casual[offset : offset + qo_len]
        offset += qo_len
        torch.arange(kv_len - qo_len + 1, kv_len + 1, out=out)
        idx_to_req_repeated[offset - qo_len : offset].fill_(i)

    assert offset == num_tokens
    req_pool_indices_repeated = req_pool_indices[idx_to_req_repeated]

    if padded_num_tokens is not None and padded_num_tokens > num_tokens:
        pad_size = padded_num_tokens - num_tokens
        seq_lens_casual = torch.nn.functional.pad(
            seq_lens_casual, (0, pad_size), value=1
        )
        req_pool_indices_repeated = torch.cat(
            (
                req_pool_indices_repeated,
                req_pool_indices_repeated[-1:].expand(pad_size),
            )
        )
    return ExpandPrefillCausallyResult(
        seq_lens_casual=seq_lens_casual,
        req_pool_indices_repeated=req_pool_indices_repeated,
    )


@triton.jit(do_not_specialize=["bs", "num_tokens", "total_tokens"])
def _expand_prefill_causally_kernel(
    req_pool_ptr,
    seq_lens_ptr,
    extend_seq_lens_ptr,
    seq_lens_casual_ptr,
    req_pool_repeated_ptr,
    bs,
    num_tokens,
    total_tokens,
    BLOCK: tl.constexpr,
    BS_P2: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < total_tokens

    b = tl.arange(0, BS_P2)
    bmask = b < bs
    extend = tl.load(extend_seq_lens_ptr + b, mask=bmask, other=0).to(tl.int32)
    start_locs = tl.cumsum(extend, axis=0) - extend

    is_real = offs < num_tokens
    t = tl.where(is_real, offs, 0).to(tl.int32)
    started = (start_locs[None, :] <= t[:, None]) & bmask[None, :]
    r = tl.sum(started.to(tl.int32), axis=1) - 1
    r = tl.where(is_real, r, bs - 1).to(tl.int64)

    seq_len = tl.load(seq_lens_ptr + r, mask=mask, other=0).to(tl.int32)
    ext = tl.load(extend_seq_lens_ptr + r, mask=mask, other=0).to(tl.int32)
    # start_loc == start_locs[r]. `started` selects the contiguous prefix b <= r
    # and start_locs is monotonic, so max-reduce over the selected cumsum yields start_locs[r].
    start_loc = tl.max(tl.where(started, start_locs[None, :], -1), axis=1)
    causal = (seq_len - ext + 1) + (t - start_loc)
    causal = tl.where(is_real, causal, 1)

    rp = tl.load(req_pool_ptr + r, mask=mask, other=0)
    tl.store(seq_lens_casual_ptr + offs, causal, mask=mask)
    tl.store(req_pool_repeated_ptr + offs, rp, mask=mask)


def expand_prefill_causally_triton(
    *,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    extend_seq_lens: torch.Tensor,
    num_tokens: int,
    padded_num_tokens: Optional[int],
) -> ExpandPrefillCausallyResult:
    if _WARM_PREFILL_METADATA:
        _warm_expand_prefill_causally(
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            extend_seq_lens=extend_seq_lens,
        )
    bs = req_pool_indices.shape[0]
    device = req_pool_indices.device
    total_tokens = (
        padded_num_tokens
        if padded_num_tokens is not None and padded_num_tokens > num_tokens
        else num_tokens
    )

    seq_lens_casual = torch.empty(total_tokens, dtype=torch.int32, device=device)
    req_pool_indices_repeated = torch.empty(
        total_tokens, dtype=req_pool_indices.dtype, device=device
    )
    bs_p2 = triton.next_power_of_2(max(bs, 1))
    BLOCK = min(256, max(16, 2048 // bs_p2))
    _expand_prefill_causally_kernel[(triton.cdiv(total_tokens, BLOCK),)](
        req_pool_indices,
        seq_lens,
        extend_seq_lens,
        seq_lens_casual,
        req_pool_indices_repeated,
        bs,
        num_tokens,
        total_tokens,
        BLOCK=BLOCK,
        BS_P2=bs_p2,
    )
    return ExpandPrefillCausallyResult(
        seq_lens_casual=seq_lens_casual,
        req_pool_indices_repeated=req_pool_indices_repeated,
    )


class PageTablePositionsResult(msgspec.Struct):
    seq_lens_casual: torch.Tensor
    positions_casual: torch.Tensor
    page_table: torch.Tensor
    swa_topk_lengths: torch.Tensor


class BuildPageTablePositions:
    @classmethod
    def execute(cls, *args, **kwargs) -> PageTablePositionsResult:
        if _inputs_on_cuda(*args, **kwargs):
            return cls.triton(*args, **kwargs)
        return cls.torch(*args, **kwargs)

    @classmethod
    def torch(
        cls,
        *,
        req_to_token: torch.Tensor,
        req_pool_indices_repeated: torch.Tensor,
        seq_lens_casual: torch.Tensor,
        max_seq_len: int,
        page_size: int,
        swa_window: int,
    ) -> PageTablePositionsResult:
        return build_page_table_positions(
            req_to_token=req_to_token,
            req_pool_indices_repeated=req_pool_indices_repeated,
            seq_lens_casual=seq_lens_casual,
            max_seq_len=max_seq_len,
            page_size=page_size,
            swa_window=swa_window,
        )

    @classmethod
    def triton(
        cls,
        *,
        req_to_token: torch.Tensor,
        req_pool_indices_repeated: torch.Tensor,
        seq_lens_casual: torch.Tensor,
        max_seq_len: int,
        page_size: int,
        swa_window: int,
    ) -> PageTablePositionsResult:
        return build_page_table_positions_triton(
            req_to_token=req_to_token,
            req_pool_indices_repeated=req_pool_indices_repeated,
            seq_lens_casual=seq_lens_casual,
            max_seq_len=max_seq_len,
            page_size=page_size,
            swa_window=swa_window,
        )


def build_page_table_positions(
    *,
    req_to_token: torch.Tensor,
    req_pool_indices_repeated: torch.Tensor,
    seq_lens_casual: torch.Tensor,
    max_seq_len: int,
    page_size: int,
    swa_window: int,
) -> PageTablePositionsResult:
    seq_lens_casual = seq_lens_casual.to(torch.int32)
    positions_casual = seq_lens_casual - 1
    page_table = req_to_token[
        req_pool_indices_repeated.to(torch.int64), :max_seq_len:page_size
    ]
    page_table = (page_table // page_size).to(torch.int32)
    swa_topk_lengths = torch.clamp(seq_lens_casual, max=swa_window)
    return PageTablePositionsResult(
        seq_lens_casual=seq_lens_casual,
        positions_casual=positions_casual,
        page_table=page_table,
        swa_topk_lengths=swa_topk_lengths,
    )


@triton.jit
def _page_table_positions_kernel(
    req_to_token_ptr,
    req_pool_ptr,
    seq_lens_ptr,
    seq_lens_out_ptr,
    positions_out_ptr,
    page_table_ptr,
    topk_out_ptr,
    rt_stride,
    num_pages,
    page_size,
    swa_window,
    BLOCK_P: tl.constexpr,
):
    row = tl.program_id(0)
    seq_len = tl.load(seq_lens_ptr + row).to(tl.int32)
    tl.store(seq_lens_out_ptr + row, seq_len)
    tl.store(positions_out_ptr + row, seq_len - 1)
    tl.store(topk_out_ptr + row, tl.minimum(seq_len, swa_window))

    rp = tl.load(req_pool_ptr + row).to(tl.int64)
    base = req_to_token_ptr + rp * rt_stride
    out_base = page_table_ptr + row.to(tl.int64) * num_pages
    for p0 in range(0, num_pages, BLOCK_P):
        p = p0 + tl.arange(0, BLOCK_P)
        pmask = p < num_pages
        tok = tl.load(base + p.to(tl.int64) * page_size, mask=pmask, other=0).to(
            tl.int32
        )
        tl.store(out_base + p, tok // page_size, mask=pmask)


def build_page_table_positions_triton(
    *,
    req_to_token: torch.Tensor,
    req_pool_indices_repeated: torch.Tensor,
    seq_lens_casual: torch.Tensor,
    max_seq_len: int,
    page_size: int,
    swa_window: int,
) -> PageTablePositionsResult:
    num_q = seq_lens_casual.shape[0]
    num_pages = (max_seq_len + page_size - 1) // page_size
    device = seq_lens_casual.device

    seq_lens_out = torch.empty(num_q, dtype=torch.int32, device=device)
    positions_out = torch.empty(num_q, dtype=torch.int32, device=device)
    page_table = torch.empty((num_q, num_pages), dtype=torch.int32, device=device)
    topk_out = torch.empty(num_q, dtype=torch.int32, device=device)
    BLOCK_P = 256
    _page_table_positions_kernel[(num_q,)](
        req_to_token,
        req_pool_indices_repeated,
        seq_lens_casual,
        seq_lens_out,
        positions_out,
        page_table,
        topk_out,
        req_to_token.stride(0),
        num_pages,
        page_size,
        swa_window,
        BLOCK_P=BLOCK_P,
    )
    return PageTablePositionsResult(
        seq_lens_casual=seq_lens_out,
        positions_casual=positions_out,
        page_table=page_table,
        swa_topk_lengths=topk_out,
    )


class BuildCausalSwaPageIndices:
    @classmethod
    def execute(cls, *args, **kwargs) -> torch.Tensor:
        if _inputs_on_cuda(*args, **kwargs):
            return cls.triton(*args, **kwargs)
        return cls.torch(*args, **kwargs)

    @classmethod
    def torch(
        cls,
        *,
        req_to_token: torch.Tensor,
        full_to_swa_mapping: torch.Tensor,
        req_pool_indices_repeated: torch.Tensor,
        seq_lens_casual: torch.Tensor,
        swa_window: int,
        page_index_aligned_size: int,
        swa_replay_start: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return build_causal_swa_page_indices(
            req_to_token=req_to_token,
            full_to_swa_mapping=full_to_swa_mapping,
            req_pool_indices_repeated=req_pool_indices_repeated,
            seq_lens_casual=seq_lens_casual,
            swa_window=swa_window,
            page_index_aligned_size=page_index_aligned_size,
            swa_replay_start=swa_replay_start,
        )

    @classmethod
    def triton(
        cls,
        *,
        req_to_token: torch.Tensor,
        full_to_swa_mapping: torch.Tensor,
        req_pool_indices_repeated: torch.Tensor,
        seq_lens_casual: torch.Tensor,
        swa_window: int,
        page_index_aligned_size: int,
        swa_replay_start: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return build_causal_swa_page_indices_triton(
            req_to_token=req_to_token,
            full_to_swa_mapping=full_to_swa_mapping,
            req_pool_indices_repeated=req_pool_indices_repeated,
            seq_lens_casual=seq_lens_casual,
            swa_window=swa_window,
            page_index_aligned_size=page_index_aligned_size,
            swa_replay_start=swa_replay_start,
        )


def late_layer_tail_lens(
    extend_lens_cpu: list[int],
    tail_len: int,
    whole_extend: Optional[list[bool]] = None,
) -> list[int]:
    """Each request's late-layer tail: its last min(tail_len, extend_len) tokens,
    or its whole extend where whole_extend is set."""
    if whole_extend is None:
        return [min(tail_len, n) for n in extend_lens_cpu]
    return [
        n if whole else min(tail_len, n)
        for n, whole in zip(extend_lens_cpu, whole_extend)
    ]


def late_layer_tail_layout(
    *,
    extend_lens_cpu: list[int],
    seq_lens_cpu: list[int],
    tail_len: int,
    device: torch.device,
    whole_extend: Optional[list[bool]] = None,
) -> tuple[torch.Tensor, list[int], torch.Tensor]:
    """Tail rows of each prefill extend: its last min(tail_len, extend_len) tokens,
    or its whole extend where whole_extend is set.
    Returns (token indices into the extend, per-request tail lengths, per-row
    absolute window floor). The floor is seq_len - tail_len, so a tail shorter
    than tail_len reads rows the request wrote before this extend. A whole
    extend keeps every row's plain window."""
    if whole_extend is not None and any(whole_extend):
        return _whole_extend_tail_layout(
            extend_lens_cpu=extend_lens_cpu,
            seq_lens_cpu=seq_lens_cpu,
            tail_len=tail_len,
            device=device,
            whole_extend=whole_extend,
        )
    tail_lens_cpu = late_layer_tail_lens(extend_lens_cpu, tail_len)
    if len(extend_lens_cpu) == 1:
        n, t, s = extend_lens_cpu[0], tail_lens_cpu[0], seq_lens_cpu[0]
        floor = torch.full((t,), max(0, s - tail_len), dtype=torch.int32, device=device)
        return torch.arange(n - t, n, device=device), tail_lens_cpu, floor
    # One H2D copy for the three length vectors; launch count does not grow with bs.
    lens = async_h2d(
        [extend_lens_cpu, tail_lens_cpu, seq_lens_cpu], dtype=torch.int64, device=device
    )
    extend_lens, tail_lens, seq_lens = lens[0], lens[1], lens[2]
    total = sum(tail_lens_cpu)
    req = torch.repeat_interleave(
        torch.arange(len(tail_lens_cpu), device=device), tail_lens, output_size=total
    )
    offs = (
        torch.arange(total, device=device)
        - (torch.cumsum(tail_lens, 0) - tail_lens)[req]
    )
    token_indices = (torch.cumsum(extend_lens, 0) - tail_lens)[req] + offs
    floor = (seq_lens - tail_len).clamp_min(0)[req].to(torch.int32)
    return token_indices, tail_lens_cpu, floor


def _whole_extend_tail_layout(
    *,
    extend_lens_cpu: list[int],
    seq_lens_cpu: list[int],
    tail_len: int,
    device: torch.device,
    whole_extend: list[bool],
) -> tuple[torch.Tensor, list[int], torch.Tensor]:
    tail_lens_cpu = late_layer_tail_lens(extend_lens_cpu, tail_len, whole_extend)
    token_indices, floor, start = [], [], 0
    for n, t, s, whole in zip(
        extend_lens_cpu, tail_lens_cpu, seq_lens_cpu, whole_extend
    ):
        token_indices.append(torch.arange(start + n - t, start + n))
        # A whole extend's rows sit at s - t or later, so its floor never cuts
        # their plain window.
        row_floor = max(0, s - t - tail_len) if whole else max(0, s - tail_len)
        floor.append(torch.full((t,), row_floor, dtype=torch.int32))
        start += n
    return (
        torch.cat(token_indices).to(device, non_blocking=True),
        tail_lens_cpu,
        torch.cat(floor).to(device, non_blocking=True),
    )


def build_causal_swa_page_indices(
    *,
    req_to_token: torch.Tensor,
    full_to_swa_mapping: torch.Tensor,
    req_pool_indices_repeated: torch.Tensor,
    seq_lens_casual: torch.Tensor,
    swa_window: int,
    page_index_aligned_size: int,
    swa_replay_start: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Window slots each query attends to, -1 where empty. swa_replay_start floors
    each row's window at that absolute position; None is the plain causal window."""
    device = seq_lens_casual.device
    pos_causal = seq_lens_casual - 1
    num_qo_tokens = seq_lens_casual.size(0)
    offsets = pos_causal.unsqueeze(1) - torch.arange(
        swa_window, dtype=torch.int32, device=device
    ).unsqueeze(0)
    if swa_replay_start is None:
        invalid_offset_mask = offsets < 0
    else:
        invalid_offset_mask = offsets < swa_replay_start.to(offsets.dtype).unsqueeze(1)
    offsets.masked_fill_(invalid_offset_mask, 0)
    raw_indices = req_to_token[req_pool_indices_repeated[:, None], offsets]
    assert raw_indices.shape == (num_qo_tokens, swa_window)
    raw_indices.masked_fill_(invalid_offset_mask, -1)
    swa_indices = full_to_swa_mapping[raw_indices]
    swa_indices = swa_indices.to(torch.int32)

    padded_width = (
        (swa_window + page_index_aligned_size - 1) // page_index_aligned_size
    ) * page_index_aligned_size
    if padded_width == swa_window:
        return swa_indices
    return torch.nn.functional.pad(
        swa_indices, (0, padded_width - swa_window), value=-1
    )


@triton.jit
def _causal_swa_page_indices_kernel(
    req_to_token_ptr,
    full_to_swa_ptr,
    req_pool_ptr,
    seq_lens_ptr,
    swa_replay_start_ptr,
    out_ptr,
    rt_stride,
    swa_window,
    padded_width,
    HAS_SWA_REPLAY_START: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    pos = tl.load(seq_lens_ptr + row).to(tl.int64) - 1
    rp = tl.load(req_pool_ptr + row).to(tl.int64)
    base = req_to_token_ptr + rp * rt_stride
    out_base = out_ptr + row.to(tl.int64) * padded_width
    if HAS_SWA_REPLAY_START:
        floor = tl.load(swa_replay_start_ptr + row).to(tl.int64)
    else:
        floor = tl.zeros((), dtype=tl.int64)

    for k0 in range(0, padded_width, BLOCK_K):
        k = k0 + tl.arange(0, BLOCK_K)
        kmask = k < padded_width
        off = pos - k.to(tl.int64)
        valid = (k < swa_window) & (off >= floor) & kmask
        full_loc = tl.load(base + tl.where(valid, off, 0), mask=valid, other=-1).to(
            tl.int64
        )
        swa = tl.load(full_to_swa_ptr + full_loc, mask=valid, other=-1).to(tl.int32)
        tl.store(out_base + k, tl.where(valid, swa, -1), mask=kmask)


def build_causal_swa_page_indices_triton(
    *,
    req_to_token: torch.Tensor,
    full_to_swa_mapping: torch.Tensor,
    req_pool_indices_repeated: torch.Tensor,
    seq_lens_casual: torch.Tensor,
    swa_window: int,
    page_index_aligned_size: int,
    swa_replay_start: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    num_qo_tokens = seq_lens_casual.size(0)
    padded_width = (
        (swa_window + page_index_aligned_size - 1) // page_index_aligned_size
    ) * page_index_aligned_size
    out = torch.empty(
        (num_qo_tokens, padded_width),
        dtype=torch.int32,
        device=seq_lens_casual.device,
    )
    BLOCK_K = 256
    has_swa_replay_start = swa_replay_start is not None
    _causal_swa_page_indices_kernel[(num_qo_tokens,)](
        req_to_token,
        full_to_swa_mapping,
        req_pool_indices_repeated,
        seq_lens_casual,
        # Unused when HAS_SWA_REPLAY_START is False; any valid pointer will do.
        swa_replay_start if has_swa_replay_start else seq_lens_casual,
        out,
        req_to_token.stride(0),
        swa_window,
        padded_width,
        HAS_SWA_REPLAY_START=has_swa_replay_start,
        BLOCK_K=BLOCK_K,
    )
    return out


@triton.jit
def _small_page_table(
    REQ_TO_TOKEN,
    REQS,
    LENS,
    OUT_LENS,
    POS,
    PAGES,
    SWA,
    STRIDE: tl.constexpr,
    NUM_PAGES: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    WINDOW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, tile = tl.program_id(0), tl.program_id(1)
    if tile == 0:
        length = tl.load(LENS + row).to(tl.int32)
        tl.store(OUT_LENS + row, length)
        tl.store(POS + row, length - 1)
        tl.store(SWA + row, tl.minimum(length, WINDOW))
    req = tl.load(REQS + row).to(tl.int64)
    p = tile * BLOCK + tl.arange(0, BLOCK)
    slot = tl.load(
        REQ_TO_TOKEN + req * STRIDE + p.to(tl.int64) * PAGE_SIZE,
        mask=p < NUM_PAGES,
        other=0,
    ).to(tl.int32)
    tl.store(PAGES + row * NUM_PAGES + p, slot // PAGE_SIZE, mask=p < NUM_PAGES)


def build_page_table_positions_small(
    *,
    req_to_token,
    req_pool_indices_repeated,
    seq_lens_casual,
    max_seq_len,
    page_size,
    swa_window,
):
    assert page_size > 0 and page_size & (page_size - 1) == 0
    rows = seq_lens_casual.numel()
    pages = triton.cdiv(max_seq_len, page_size)
    kw = dict(device=seq_lens_casual.device, dtype=torch.int32)
    lengths, positions, swa = [torch.empty(rows, **kw) for _ in range(3)]
    table = torch.empty((rows, pages), **kw)
    _small_page_table[(rows, triton.cdiv(pages, 256))](
        req_to_token,
        req_pool_indices_repeated,
        seq_lens_casual,
        lengths,
        positions,
        table,
        swa,
        req_to_token.stride(0),
        pages,
        page_size,
        swa_window,
        256,
    )
    return PageTablePositionsResult(
        seq_lens_casual=lengths,
        positions_casual=positions,
        page_table=table,
        swa_topk_lengths=swa,
    )


# 1 to 256 requests; a larger batch compiles its BS_P2 variant at first use.
_EXPAND_BS_P2 = (1, 2, 4, 8, 16, 32, 64, 128, 256)
_expand_warmed: set[tuple] = set()


def _warm_expand_prefill_causally(
    *,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    extend_seq_lens: torch.Tensor,
) -> None:
    """One compiled variant per BS_P2: BS_P2 requests of one token each."""
    key = (
        req_pool_indices.device,
        req_pool_indices.dtype,
        seq_lens.dtype,
        extend_seq_lens.dtype,
    )
    if key in _expand_warmed or torch.cuda.is_current_stream_capturing():
        return
    _expand_warmed.add(key)
    t0 = time.perf_counter()
    device = req_pool_indices.device
    for bs_p2 in _EXPAND_BS_P2:
        expand_prefill_causally_triton(
            req_pool_indices=torch.zeros(
                bs_p2, dtype=req_pool_indices.dtype, device=device
            ),
            seq_lens=torch.ones(bs_p2, dtype=seq_lens.dtype, device=device),
            extend_seq_lens=torch.ones(
                bs_p2, dtype=extend_seq_lens.dtype, device=device
            ),
            num_tokens=bs_p2,
            padded_num_tokens=None,
        )
    logger.info(
        "dsv4 prefill bucket warm-up: _expand_prefill_causally_kernel %d BS_P2 "
        "variants in %.2f s",
        len(_EXPAND_BS_P2),
        time.perf_counter() - t0,
    )


@triton.jit
def _refresh_dspark_draft_block_metadata_kernel(
    req_to_token_ptr,
    req_pool_indices_ptr,
    seq_lens_ptr,
    out_cache_loc_ptr,
    raw_out_loc_ptr,
    seq_lens_casual_ptr,
    positions_casual_ptr,
    page_table_ptr,
    rt_stride,
    out_loc_len,
    n_q,
    BLOCK_SIZE: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_Q: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK_Q + tl.arange(0, BLOCK_Q)
    mask = offs < n_q
    req_i = offs // BLOCK_SIZE
    step = offs % BLOCK_SIZE
    base_len = tl.load(seq_lens_ptr + req_i, mask=mask, other=0).to(tl.int32)
    seq_len_causal = base_len + step + 1
    pos_causal = base_len + step
    rp = tl.load(req_pool_indices_ptr + req_i, mask=mask, other=0).to(tl.int64)
    tok0 = tl.load(req_to_token_ptr + rp * rt_stride, mask=mask, other=0).to(tl.int32)
    out_val = tl.load(
        out_cache_loc_ptr + offs, mask=mask & (offs < out_loc_len), other=0
    )
    tl.store(
        raw_out_loc_ptr + offs,
        out_val.to(raw_out_loc_ptr.dtype.element_ty),
        mask=mask,
    )
    tl.store(seq_lens_casual_ptr + offs, seq_len_causal, mask=mask)
    tl.store(positions_casual_ptr + offs, pos_causal, mask=mask)
    tl.store(page_table_ptr + offs, tok0 // PAGE_SIZE, mask=mask)


def refresh_dspark_draft_block_metadata_inplace(
    *,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    out_cache_loc: torch.Tensor,
    raw_out_loc: torch.Tensor,
    seq_lens_casual: torch.Tensor,
    positions_casual: torch.Tensor,
    page_table: torch.Tensor,
    block_size: int,
    page_size: int,
) -> None:
    """Refresh captured DSpark draft-block metadata buffers in one launch.

    Replaces the multi-kernel prefill rebuild plus D2D ``copy_`` chain in
    ``init_forward_metadata_out_graph`` (which otherwise emits a cast kernel
    plus three 20 B D2D memcpy graph nodes on the forked head-prep stream).
    """
    bs = int(seq_lens.numel())
    n_q = bs * block_size
    block_q = min(256, max(16, triton.next_power_of_2(n_q)))
    num_warps = 1 if block_q <= 32 else 4
    _refresh_dspark_draft_block_metadata_kernel[(triton.cdiv(n_q, block_q),)](
        req_to_token,
        req_pool_indices,
        seq_lens,
        out_cache_loc,
        raw_out_loc,
        seq_lens_casual,
        positions_casual,
        page_table,
        req_to_token.stride(0),
        int(out_cache_loc.numel()),
        n_q,
        BLOCK_SIZE=block_size,
        PAGE_SIZE=page_size,
        BLOCK_Q=block_q,
        num_warps=num_warps,
    )
