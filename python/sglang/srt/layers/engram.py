"""Engram: gated n-gram hash memory added to the hc residual stream.

The token map, hash multipliers and prime layout must match
sglang.kernels.ops.embeddings.engram_hash to produce identical hash ids.
"""

from __future__ import annotations

import ctypes
import dataclasses
import errno
import functools
import glob
import json
import logging
import mmap
import os
import re
import time
from enum import IntEnum
from typing import Optional, Protocol, Tuple

import msgspec
import numpy as np
import torch
import triton
import triton.language as tl
from torch import nn

from sglang.kernels.ops.communication.cp_prefill_symm import engram_owner_scatter
from sglang.kernels.ops.communication.engram_gather_peer import engram_gather_peer
from sglang.kernels.ops.embeddings.engram_gate import (
    engram_gate_pack_width,
    fused_engram_gate,
    fused_engram_gate_apply,
    fused_engram_gate_pack,
)
from sglang.kernels.ops.embeddings.engram_gather import (
    engram_gather,
    engram_rows_to_token_major,
    unpack_mxfp4_rows,
)
from sglang.kernels.ops.embeddings.engram_hash import (
    MODE_DECODE,
    MODE_EXTEND,
    MODE_VERIFY,
    engram_commit_history,
    engram_hash_extend_and_commit,
    engram_hash_ids,
    engram_hash_ids_and_commit,
)
from sglang.kernels.ops.quantization.fp4_fake_quant import FP8_BLOCK_SIZE
from sglang.srt.arg_groups.engram_config import (
    EngramConfig,
    EngramLookup,
    EngramPlacement,
    EngramReplication,
    cols_per_rank,
)
from sglang.srt.configs.model_config import _quant_config_to_dict
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.distributed.device_communicators.cuda_wrapper import (
    find_loaded_library,
)
from sglang.srt.distributed.parallel_state import inplace_all_reduce
from sglang.srt.environ import envs
from sglang.srt.hf_transformers.tokenizer import get_tokenizer
from sglang.srt.layers.communication.cp_prefill_symm import (
    cp_group_is_tp_group,
    get_cp_owner_scatter,
)
from sglang.srt.layers.dp_attention import (
    attn_cp_all_gather_into_tensor,
    dp_gather_replicate,
    dp_reduce_scatter_tensor,
    dp_scatter,
    get_dp_global_num_tokens,
    get_global_dp_buffer_len,
    is_dp_gatherv_active,
    note_dp_exchange_in_prefill_graph,
    world_dp_gather_enabled,
)
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on, dsv41_sm90_role
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.managers.req_types import MM_PAD_SHIFT_VALUE
from sglang.srt.mem_cache.storage.mmap.mmap_allocator import (
    HUGEPAGE_BYTES_2MB,
    prefault_mmap_pages,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    get_tc_piecewise_forward_context,
)
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_model,
    get_parallel,
    get_serving,
)
from sglang.srt.utils import is_cuda, is_gfx95_supported, is_hip, is_npu

logger = logging.getLogger(__name__)


_MILLER_RABIN_WITNESSES = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)

_is_hip = is_hip()


def _cuda_kernels(t: torch.Tensor) -> bool:
    """True where the Triton kernels apply (CUDA and gfx950); other ROCm GPUs and CPU
    take the torch paths."""
    return t.is_cuda and (is_cuda() or is_gfx95_supported())


def _needs_fp8_byte_view() -> bool:
    """True on Ascend A5, whose index kernel implements no fp8 dtype: the engram
    tables there are gathered through a uint8 view; elsewhere they index directly."""
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    return is_npu_arch35()


# e8m0 has no zero: the exponent byte 0 encodes 2**-127.
_ENGRAM_E8M0_ZERO = 2.0**-127
_ENGRAM_PERSISTENT_DEFAULT_CTAS_PER_SM = 8


_engram_persistent_scatter_cache: Optional[bool] = None
_engram_persistent_ctas_per_sm_cache: Optional[int] = None


def _reset_engram_persistent_scatter_env_cache() -> None:
    """Clear cached Engram persistent scatter env flags (for unit tests)."""
    global _engram_persistent_scatter_cache, _engram_persistent_ctas_per_sm_cache
    _engram_persistent_scatter_cache = None
    _engram_persistent_ctas_per_sm_cache = None


def _engram_persistent_scatter_enabled() -> bool:
    global _engram_persistent_scatter_cache
    cached = _engram_persistent_scatter_cache
    if cached is not None:
        return cached
    raw = os.environ.get("SGLANG_OPT_DSV41_ENGRAM_PERSISTENT_SCATTER", "0")
    cached = raw.strip().lower() in ("1", "true", "yes", "on")
    _engram_persistent_scatter_cache = cached
    return cached


def _engram_persistent_scatter_ctas_per_sm() -> int:
    global _engram_persistent_ctas_per_sm_cache
    cached = _engram_persistent_ctas_per_sm_cache
    if cached is not None:
        return cached
    val = _ENGRAM_PERSISTENT_DEFAULT_CTAS_PER_SM
    raw = os.environ.get("SGLANG_OPT_DSV41_ENGRAM_PERSISTENT_CTAS_PER_SM")
    if raw is not None and raw.strip() != "":
        try:
            val = max(1, int(raw.strip()))
        except ValueError:
            pass
    _engram_persistent_ctas_per_sm_cache = val
    return val


@functools.cache
def _engram_device_sm_count(device_index: int) -> int:
    return int(torch.cuda.get_device_properties(device_index).multi_processor_count)


@triton.jit
def _engram_owner_scatter_persistent_kernel(
    w_ptr,
    s_ptr,
    sorted_ids_ptr,
    src_pos_ptr,
    dst_table_ptr,
    owned_pos_ptr,
    row_lo,
    ROWS,
    COLS: tl.constexpr,
    DIM: tl.constexpr,
    BLK: tl.constexpr,
    E8M0_ZERO: tl.constexpr,
):
    # Persistent SM-capped CTAs process disjoint contiguous slices of [lo, hi)
    # in sorted_ids order (maximal PCIe page locality) and cache the last-loaded
    # BF16 embedding row in registers so consecutive duplicate n-gram IDs reuse
    # it without re-reading pinned host memory over PCIe.
    w = w_ptr.to(tl.int64).to(tl.pointer_type(tl.float8e4nv))
    s = s_ptr.to(tl.int64).to(tl.pointer_type(tl.uint8))
    offs = tl.arange(0, DIM)
    lo = tl.load(owned_pos_ptr).to(tl.int64)
    hi = tl.load(owned_pos_ptr + 1).to(tl.int64)
    count = tl.maximum(hi - lo, tl.full((), 0, dtype=tl.int64))
    pid = tl.program_id(0).to(tl.int64)
    n_progs = tl.num_programs(0).to(tl.int64)
    base_chunk = count // n_progs
    rem = count % n_progs
    start = lo + pid * base_chunk + tl.minimum(pid, rem)
    end = start + base_chunk + (pid < rem).to(tl.int64)

    last_local = tl.full((), -1, dtype=tl.int64)
    cached_bf16 = tl.zeros([DIM], dtype=tl.bfloat16)
    for pos in range(start, end):
        local = (tl.load(sorted_ids_ptr + pos).to(tl.int64) - row_lo).to(tl.int64)
        src = tl.load(src_pos_ptr + pos).to(tl.int64)
        if local != last_local:
            vals = tl.load(w + local * DIM + offs).to(tl.float32)
            exps = tl.load(s + local * (DIM // BLK) + offs // BLK).to(tl.int32)
            # 2**(e - 127) from the exponent bits, as engram_gather computes it.
            scale = (exps << 23).to(tl.float32, bitcast=True)
            scale = tl.where(exps == 0, E8M0_ZERO, scale)
            out = vals * scale + 0.0
            cached_bf16 = out.to(tl.bfloat16)
            last_local = local
        g = src // COLS
        base = tl.load(dst_table_ptr + g // ROWS).to(tl.pointer_type(tl.bfloat16))
        dst = base + ((g % ROWS) * COLS + src % COLS) * DIM + offs
        tl.store(dst, cached_bf16)


def engram_owner_scatter_persistent(
    weight_ptr: int,
    scale_ptr: int,
    ids: torch.Tensor,
    dst_table: torch.Tensor,
    dim: int,
    block_size: int,
    row_lo: int,
    row_hi: int,
    *,
    rows: int,
    ids_fit_int32: bool,
    num_programs: Optional[int] = None,
) -> None:
    """Bitwise-exact persistent SM-capped variant of ``engram_owner_scatter``
    with per-CTA register caching for consecutive duplicate sorted IDs."""
    assert dim > 0 and dim & (dim - 1) == 0 and dim % block_size == 0
    assert ids.dim() == 2 and ids.shape[0] == dst_table.shape[0] * rows
    n = ids.numel()
    if n == 0:
        return
    keys = ids.reshape(-1)
    sorted_ids, src_pos = torch.sort(keys.int() if ids_fit_int32 else keys.long())
    # Filled on the device: an H2D copy here would sync the host.
    bounds = torch.full((2,), row_lo, dtype=sorted_ids.dtype, device=ids.device)
    bounds[1:].fill_(row_hi)
    owned_pos = torch.searchsorted(sorted_ids, bounds)
    if num_programs is None:
        dev_idx = (
            ids.device.index
            if ids.device.index is not None
            else torch.cuda.current_device()
        )
        target = (
            _engram_device_sm_count(dev_idx)
            * _engram_persistent_scatter_ctas_per_sm()
        )
        num_programs = max(1, min(n, target))
    else:
        num_programs = max(1, min(n, num_programs))
    num_warps = 2 if dim <= 256 else 4
    _engram_owner_scatter_persistent_kernel[(num_programs,)](
        weight_ptr,
        scale_ptr,
        sorted_ids,
        src_pos,
        dst_table,
        owned_pos,
        row_lo,
        rows,
        COLS=ids.shape[1],
        DIM=dim,
        BLK=block_size,
        E8M0_ZERO=_ENGRAM_E8M0_ZERO,
        num_warps=num_warps,
    )


def _e8m0_to_float(raw: torch.Tensor) -> torch.Tensor:
    """e8m0 bytes -> fp32 as 2**(e - 127), the arithmetic of torch's own cast.

    A5 implements no cast for this dtype either, so the float bits are assembled
    from the exponent byte -- the same shift the GPU gather kernel applies.
    """
    exps = raw.to(torch.int32)
    # E == 0 is 2**-127, a subnormal, not what zero exponent bits bitcast to.
    return (exps << 23).view(torch.float32).masked_fill(exps == 0, 2.0**-127)


def _is_prime(n: int) -> bool:
    """Deterministic Miller-Rabin; exact for n < 3.3e24 with these witnesses."""
    if n < 2:
        return False
    for p in _MILLER_RABIN_WITNESSES:
        if n % p == 0:
            return n == p
    d, r = n - 1, 0
    while d % 2 == 0:
        d, r = d // 2, r + 1
    for a in _MILLER_RABIN_WITNESSES:
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(r - 1):
            x = x * x % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _find_next_prime(start: int, seen_primes: set[int]) -> int:
    candidate = start + 1
    while not _is_prime(candidate) or candidate in seen_primes:
        candidate += 1
    return candidate


def build_compressed_token_map(tokenizer) -> tuple[list[int], int]:
    """Token id -> compressed id, plus the compressed vocab size. The size feeds every
    hash multiplier, so a mismatch rehashes the whole table."""
    from tokenizers import Regex, normalizers

    # A private-use sentinel keeps a lone-space token from collapsing to "" under Strip().
    sentinel = "\ue000"
    normalizer = normalizers.Sequence(
        [
            normalizers.NFKC(),
            normalizers.NFD(),
            normalizers.StripAccents(),
            normalizers.Lowercase(),
            normalizers.Replace(Regex(r"[ \t\r\n]+"), " "),
            normalizers.Replace(Regex(r"^ $"), sentinel),
            normalizers.Strip(),
            normalizers.Replace(sentinel, " "),
        ]
    )
    backend = tokenizer.backend_tokenizer
    key_to_new: dict[str, int] = {}
    lookup = [0] * len(tokenizer)
    for token_id in range(len(tokenizer)):
        text = backend.decode([token_id], skip_special_tokens=False)
        if "\ufffd" in text:
            # A partial UTF-8 byte token has nothing to normalize; key it by its raw form.
            key = backend.id_to_token(token_id)
        else:
            normalized = normalizer.normalize_str(text)
            key = normalized if normalized else text
        new_id = key_to_new.get(key)
        if new_id is None:
            new_id = len(key_to_new)
            key_to_new[key] = new_id
        lookup[token_id] = new_id
    return lookup, len(key_to_new)


def compute_hash_multipliers(
    layer_ids: tuple[int, ...], max_ngram_size: int, vocab_size: int
) -> torch.Tensor:
    """One odd multiplier per (layer, lookback) from a per-layer RNG, bounded so that
    token_id * multiplier fits in int64."""
    max_long = np.iinfo(np.int64).max
    multiplier_bound = max(1, (max_long // vocab_size) // 2)
    rows = []
    for layer_id in layer_ids:
        generator = np.random.default_rng(10007 * layer_id)
        values = generator.integers(
            low=0, high=multiplier_bound, size=(max_ngram_size,), dtype=np.int64
        )
        rows.append(torch.tensor(values * 2 + 1))
    return torch.stack(rows)


class EngramLayout(msgspec.Struct, frozen=True):
    max_ngram_size: int
    layer_ids: tuple[int, ...]
    num_embeddings: tuple[int, ...]
    primes: tuple[tuple[tuple[int, ...], ...], ...]  # [layer][n-gram size][head]
    n_heads: int
    head_dim: int

    @classmethod
    def from_config(cls, config) -> Optional[EngramLayout]:
        """Primes are drawn in (layer, n-gram size, head) order from one shared
        ascending sequence starting above engram_vocab_size - 1."""
        layer_ids = tuple(config.engram_layer_ids)
        if not layer_ids:
            return None
        max_ngram_size, n_heads = config.engram_max_ngram_size, config.engram_n_heads
        vocab_size = config.engram_vocab_size
        primes, seen = [], set()
        for _ in layer_ids:
            per_ngram = []
            for _ in range(max_ngram_size - 1):
                sizes, current = [], vocab_size - 1
                for _ in range(n_heads):
                    current = _find_next_prime(current, seen)
                    seen.add(current)
                    sizes.append(current)
                per_ngram.append(tuple(sizes))
            primes.append(tuple(per_ngram))
        return cls(
            max_ngram_size=max_ngram_size,
            layer_ids=layer_ids,
            num_embeddings=tuple(config.engram_num_embeddings),
            primes=tuple(primes),
            n_heads=n_heads,
            head_dim=config.engram_head_dim,
        )

    def column_bounds(self, hash_index: int) -> tuple[int, ...]:
        """Prefix sums of one layer's column segments, in the hash's (n-gram
        size, head) column order: hash column c owns rows [bounds[c], bounds[c + 1])."""
        bounds = [0]
        for per_ngram in self.primes[hash_index]:
            for prime in per_ngram:
                bounds.append(bounds[-1] + prime)
        return tuple(bounds)


def compute_engram_hash_ids(
    tokens: torch.Tensor,
    blocked: torch.Tensor,
    pad_id: int,
    token_map: torch.Tensor,
    multipliers: torch.Tensor,
    primes: torch.Tensor,
    offsets: torch.Tensor,
) -> torch.Tensor:
    """tokens [T, n]: column 0 is the token itself, column s its s-th predecessor;
    blocked [T, n] marks look-back that ran off the sequence start. Returns
    [T, n_engram_layers, (n - 1) * n_heads] row ids into each layer's table."""
    compressed = torch.where(blocked, pad_id, token_map[tokens])
    products = compressed.unsqueeze(1) * multipliers
    # After step i the running xor is the (i + 1)-gram hash, bucketed by that
    # n-gram size's primes.
    rolling, hashes = products[..., 0], []
    for i in range(1, tokens.shape[-1]):
        rolling = torch.bitwise_xor(rolling, products[..., i])
        hashes.append(rolling.unsqueeze(-1) % primes[:, i - 1])
    return torch.cat(hashes, dim=-1) + offsets


class EngramHasher(nn.Module):
    """Hash ids for every token of a forward batch, [T, n_engram_layers, n_hash_cols]."""

    def __init__(
        self,
        layout: EngramLayout,
        tokenizer,
        pad_id: int,
        compressed_vocab_size: int,
    ):
        super().__init__()
        self.max_ngram_size = layout.max_ngram_size
        token_map, vocab_size = build_compressed_token_map(tokenizer)
        assert vocab_size == compressed_vocab_size, (
            f"the tokenizer normalizes to {vocab_size} distinct tokens but the config "
            f"expects {compressed_vocab_size}; every hash multiplier depends on it"
        )
        self.pad_id = token_map[pad_id]
        flat = [
            [p for per_ngram in layer for p in per_ngram] for layer in layout.primes
        ]
        offsets = np.array([np.cumsum([0, *sizes[:-1]]) for sizes in flat])
        multipliers = compute_hash_multipliers(
            layout.layer_ids, layout.max_ngram_size, vocab_size
        )
        self.register_buffer("token_map", torch.tensor(token_map), persistent=False)
        self.register_buffer("multipliers", multipliers, persistent=False)
        self.register_buffer("primes", torch.tensor(layout.primes), persistent=False)
        self.register_buffer("offsets", torch.tensor(offsets), persistent=False)
        self.image_token_id: Optional[int] = None
        self.history: Optional[torch.Tensor] = None
        self.pad_row = 0
        # Host copies of the hash buffers, for windows built on the CPU.
        self._cpu_hash_params: Optional[tuple[torch.Tensor, ...]] = None
        # typing only
        self.token_map: torch.Tensor
        self.multipliers: torch.Tensor
        self.primes: torch.Tensor
        self.offsets: torch.Tensor

    def init_history(self, num_req_slots: int, device) -> None:
        """Allocate oldest-first history with a spare row for graph padding."""
        self.history = torch.zeros(
            num_req_slots + 1,
            self.max_ngram_size - 1,
            dtype=torch.int32,
            device=device,
        )
        self.pad_row = num_req_slots

    def history_row(self, ids: list[int]) -> list[int]:
        """Left-pad up to n - 1 predecessors into a history row. The hash reads every
        id at or above MM_PAD_SHIFT_VALUE as an image token, so multimodal pad ids
        clamp to it and fit the int32 history."""
        n1 = self.max_ngram_size - 1
        return [0] * (n1 - len(ids)) + [min(t, MM_PAD_SHIFT_VALUE) for t in ids]

    @classmethod
    def from_config(
        cls, config, layout: EngramLayout, *, image_token_id: Optional[int] = None
    ) -> EngramHasher:
        # The compressed token map is built with the HF normalizers, so the HF
        # tokenizer backend is used here whatever the serving backend is.
        tokenizer = get_tokenizer(
            get_serving().tokenizer_path,
            tokenizer_mode=get_serving().tokenizer_mode,
            trust_remote_code=get_model().trust_remote_code,
            revision=get_model().revision,
            tokenizer_backend="huggingface",
        )
        result = cls(
            layout,
            tokenizer,
            config.engram_pad_token_id,
            config.engram_compressed_vocab_size,
        )
        result.image_token_id = image_token_id
        return result

    def new_hash_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """An uninitialized output for ``input_ids``' hash ids."""
        return torch.empty(
            (input_ids.shape[0], self.primes.shape[0], self.offsets.shape[1]),
            dtype=torch.int64,
            device=input_ids.device,
        )

    def forward(
        self, input_ids: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        assert self.history is not None, "EngramHasher.init_history was not called"
        n = self.max_ngram_size
        num_tokens = input_ids.shape[0]
        mode = forward_batch.forward_mode
        if num_tokens == 0 or mode.is_idle():
            # A DP-attention idle batch carries pad rows; nothing reads its hashes.
            return self.new_hash_ids(input_ids).zero_()
        if (
            mode.is_extend()
            and not mode.is_target_verify()
            and envs.SGLANG_OPT_ENGRAM_EXTEND_HASH.get()
            and _cuda_kernels(input_ids)
            and forward_batch.extend_seq_lens_cpu is not None
        ):
            history = forward_batch.engram_history
            return engram_hash_extend_and_commit(
                input_ids,
                forward_batch.positions,
                history=self.history if history is None else history,
                commit_history=self.history,
                req_slots=forward_batch.req_pool_indices,
                starts=forward_batch.extend_start_loc,
                lengths=forward_batch.extend_seq_lens,
                num_real=sum(forward_batch.extend_seq_lens_cpu),
                history_via_slots=history is None,
                out_cache_loc=forward_batch.out_cache_loc,
                token_map=self.token_map,
                multipliers=self.multipliers,
                primes=self.primes,
                offsets=self.offsets,
                pad_id=self.pad_id,
                image_token_id=self.image_token_id,
                mm_pad_shift=MM_PAD_SHIFT_VALUE,
            )
        req_slots = forward_batch.req_pool_indices
        bs = req_slots.shape[0]
        device = input_ids.device
        # Tokens at or past num_real are graph padding. History comes from
        # self.history via req_slots unless the scheduler supplied this extend's rows.
        num_real, block, row, starts, extend_bs = num_tokens, 1, None, None, 0
        history, hist_via_slots = self.history, True
        if mode.is_decode():
            kmode = MODE_DECODE
            commit_rows, commit_last = req_slots, None
        elif mode.is_target_verify():
            layout = forward_batch.ragged_verify_layout
            if layout is None:
                block = int(forward_batch.spec_info.draft_token_num)
                assert num_tokens == bs * block, (
                    "engram target-verify expects one equal block per request, got "
                    f"{num_tokens} tokens for {bs} requests of {block}"
                )
                kmode = MODE_VERIFY
            else:
                # Packed (compact) verify: a token belongs to the last run starting
                # at or before it, so graph padding hashes with the row the layout
                # gives it (the tail with the last row) and is discarded; verify
                # commits no history.
                starts, extend_bs = layout.qo_indptr_device[:-1], layout.bs
                assert layout.bs == bs, f"{layout.bs} layout rows for {bs} requests"
                kmode = MODE_EXTEND
            commit_rows = commit_last = None
        else:
            assert mode.is_extend(), (
                f"engram serves extend, target-verify and decode, not {mode}"
            )
            lens = forward_batch.extend_seq_lens.to(torch.int64)
            starts = forward_batch.extend_start_loc.to(torch.int64)
            lens_cpu = forward_batch.extend_seq_lens_cpu
            row = torch.repeat_interleave(
                torch.arange(bs, device=device),
                lens,
                # The host total skips the device sum's sync.
                output_size=sum(lens_cpu) if lens_cpu is not None else None,
            )
            num_real = row.shape[0]
            kmode = MODE_EXTEND
            if forward_batch.engram_history is not None:
                history, hist_via_slots = forward_batch.engram_history, False
            commit_rows = torch.where(lens > 0, req_slots, self.pad_row)
            commit_last = (starts + lens - 1).clamp(0, num_tokens - 1)

        if _cuda_kernels(input_ids):
            if kmode == MODE_DECODE:
                # out_cache_loc 0 marks the CUDA-graph padded rows that must not commit.
                assert forward_batch.out_cache_loc is not None
                return engram_hash_ids_and_commit(
                    input_ids,
                    forward_batch.positions,
                    history=self.history,
                    req_slots=req_slots,
                    out_cache_loc=forward_batch.out_cache_loc,
                    token_map=self.token_map,
                    multipliers=self.multipliers,
                    primes=self.primes,
                    offsets=self.offsets,
                    pad_id=self.pad_id,
                    image_token_id=self.image_token_id,
                    mm_pad_shift=MM_PAD_SHIFT_VALUE,
                )
            hash_ids, tokens = engram_hash_ids(
                input_ids,
                forward_batch.positions,
                mode=kmode,
                history=history,
                token_map=self.token_map,
                multipliers=self.multipliers,
                primes=self.primes,
                offsets=self.offsets,
                pad_id=self.pad_id,
                num_real=num_real,
                req_slots=req_slots if hist_via_slots else None,
                block=block,
                row=row,
                starts=starts,
                extend_bs=extend_bs,
                image_token_id=self.image_token_id,
                mm_pad_shift=MM_PAD_SHIFT_VALUE,
            )
        else:
            hash_ids, tokens = self._torch_hash_ids(
                input_ids,
                forward_batch.positions,
                kmode,
                history[req_slots] if hist_via_slots else history,
                num_real,
                block,
                row,
                starts,
            )
        if commit_rows is not None:
            # Padded rows must not overwrite a live request's history.
            last_tokens = tokens if commit_last is None else tokens[commit_last]
            out_loc = forward_batch.out_cache_loc
            if out_loc is not None:
                if commit_last is not None:
                    out_loc = out_loc[commit_last]
                commit_rows = torch.where(out_loc == 0, self.pad_row, commit_rows)
            self.history[commit_rows] = (
                last_tokens[:, : n - 1].flip(-1).to(self.history.dtype)
            )
        return hash_ids

    def _torch_hash_ids(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        kmode: int,
        history: torch.Tensor,
        num_real: int,
        block: int,
        row: Optional[torch.Tensor],
        starts: Optional[torch.Tensor],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Non-CUDA fallback of the hash kernel: predecessor table [T, n] and hash ids.
        ``history`` is already the per-request [bs, n - 1] rows of this batch.
        EngramRowStager builds the same windows on the host from the requests'
        fill ids."""
        n = self.max_ngram_size
        num_tokens = input_ids.shape[0]
        device = input_ids.device
        input_ids = input_ids.to(torch.int64)
        shifts = torch.arange(n, device=device)
        if kmode == MODE_DECODE:
            tokens = torch.cat(
                [input_ids.unsqueeze(-1), history.to(torch.int64).flip(-1)], dim=-1
            )
        else:
            t = torch.arange(num_real, device=device)
            if kmode == MODE_VERIFY:
                row = t // block
                offset = t - row * block
            else:
                if row is None:
                    row = torch.searchsorted(starts, t.to(starts.dtype), right=True)
                    row = (row - 1).clamp_min(0)
                offset = t - starts[row]
            # Predecessor at shift s of token t: an earlier token of the same run
            # when s <= offset, else history[row, -(s - offset)].
            from_batch = shifts.unsqueeze(0) <= offset.unsqueeze(-1)
            in_batch = input_ids[(t.unsqueeze(-1) - shifts).clamp_min(0)]
            hist_col = (n - 2 - (shifts.unsqueeze(0) - offset.unsqueeze(-1) - 1)).clamp(
                0, n - 2
            )
            from_hist = history.to(torch.int64)[row].gather(1, hist_col)
            tokens = torch.where(from_batch, in_batch, from_hist)
        if num_real < num_tokens:
            tokens = torch.cat([tokens, tokens.new_zeros(num_tokens - num_real, n)])
        positions = positions.to(torch.int64)
        blocked = positions.unsqueeze(-1) < shifts
        if num_real < num_tokens:
            blocked[num_real:] = True
        return self.hash_windows(tokens, blocked)

    def hash_windows(
        self, tokens: torch.Tensor, blocked: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Hash ids [T, n_engram_layers, n_hash_cols] of predecessor windows on the
        device of ``tokens``: tokens [T, n] holds the s-th predecessor in column s,
        blocked [T, n] the look-back past the sequence start. Also returns tokens
        with multimodal pad ids read as the image token."""
        if self.image_token_id is not None:
            # Scheduler-provided history still carries the multimodal pad ids.
            tokens = tokens.masked_fill(
                tokens >= MM_PAD_SHIFT_VALUE, self.image_token_id
            )
            # Once a lookback hits an image, every older predecessor is PAD.
            blocked = (
                (blocked | (tokens == self.image_token_id))
                .to(torch.int32)
                .cummax(-1)
                .values.bool()
            )
        params = (self.token_map, self.multipliers, self.primes, self.offsets)
        if tokens.device != self.token_map.device:
            if self._cpu_hash_params is None:
                self._cpu_hash_params = tuple(t.cpu() for t in params)
            params = self._cpu_hash_params
        return compute_engram_hash_ids(tokens, blocked, self.pad_id, *params), tokens

    def commit_after_verify(
        self,
        verify_ids_2d: torch.Tensor,
        req_pool_indices: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """Commit anchor + accepted drafts; the bonus is the next block's anchor."""
        assert self.history is not None, "EngramHasher.init_history was not called"
        if _cuda_kernels(self.history):
            engram_commit_history(
                self.history, verify_ids_2d, req_pool_indices, commit_lens
            )
            return
        n1 = self.max_ngram_size - 1
        req = req_pool_indices.to(torch.int64)
        window = torch.cat(
            [self.history[req], verify_ids_2d.to(self.history.dtype)], dim=1
        )
        cols = commit_lens.to(torch.int64).unsqueeze(-1) + torch.arange(
            n1, device=window.device
        )
        self.history[req] = window.gather(1, cols)


_THP_DIR = "/sys/kernel/mm/transparent_hugepage"


def _thp_mode(knob: str) -> str:
    """Active mode of a transparent_hugepage sysfs knob ("" if unreadable)."""
    try:
        with open(f"{_THP_DIR}/{knob}") as f:
            m = re.search(r"\[(\w+)\]", f.read())
        return m.group(1) if m else ""
    except OSError:
        return ""


def _huge_pages_backing(addr: int) -> tuple[int, int]:
    """(mapped_kB, huge_kB) of the VMA holding addr, from /proc/self/smaps.
    The only evidence that the kernel really handed out huge pages."""
    mapped = huge = 0
    inside = False
    try:
        with open("/proc/self/smaps") as f:
            for line in f:
                m = re.match(r"^([0-9a-f]+)-([0-9a-f]+) ", line)
                if m:
                    if inside:
                        break
                    inside = int(m.group(1), 16) <= addr < int(m.group(2), 16)
                elif inside:
                    key, _, rest = line.partition(":")
                    if key == "Rss":
                        mapped = int(rest.split()[0])
                    elif key in ("AnonHugePages", "ShmemPmdMapped", "FilePmdMapped"):
                        huge += int(rest.split()[0])
    except OSError:
        pass
    return mapped, huge


# Arbitrary; bounds the checkpoint pages a rank keeps mapped while it copies.
_HOST_LOAD_CHUNK_BYTES = 256 << 20


@functools.cache
def _libc() -> ctypes.CDLL:
    libc = ctypes.CDLL(None, use_errno=True)
    libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
    return libc


@functools.lru_cache(maxsize=256)
def _is_safetensors_file(path: str, key: Tuple[int, int]) -> bool:
    """Whether this path is a safetensors file, by its header rather than its name.

    ``key`` is (st_dev, st_ino) and only memoizes per file identity: a Hugging Face
    cache reaches a checkpoint through ``snapshots/<rev>/model-0000N.safetensors``,
    a symlink whose target is ``blobs/<hash>``, and /proc/self/maps reports the
    resolved target. Matching on the ``.safetensors`` suffix therefore missed every
    checkpoint loaded from a Hub model ID -- the documented way to run this -- which
    silently skipped the chunked load below and left the copied source pages
    resident. The header is eight little-endian length bytes followed by that much
    JSON, so it identifies the format wherever the file is reached from.
    """
    try:
        with open(path, "rb") as f:
            head = f.read(9)
    except OSError:
        return False
    if len(head) < 9:
        return False
    length = int.from_bytes(head[:8], "little")
    return 0 < length <= (1 << 32) and head[8:9] == b"{"


def _in_checkpoint_mapping(t: torch.Tensor) -> bool:
    """Whether a contiguous CPU tensor lies inside one mapping of a safetensors file."""
    if t.device.type != "cpu" or not t.is_contiguous() or t.numel() == 0:
        return False
    start = t.data_ptr()
    end = start + t.numel() * t.element_size()
    try:
        with open("/proc/self/maps") as f:
            for line in f:
                fields = line.rstrip("\n").split(None, 5)
                lo, hi = (int(x, 16) for x in fields[0].split("-"))
                if not (lo <= start and end <= hi):
                    continue
                # address perms offset dev inode pathname
                if len(fields) < 6 or fields[4] == "0":
                    return False
                path = fields[5]
                if path.endswith(".safetensors"):
                    return True
                try:
                    st = os.stat(path)
                except OSError:
                    return False
                return _is_safetensors_file(path, (st.st_dev, st.st_ino))
    except OSError:
        pass
    return False


def _unmap_pages(t: torch.Tensor) -> None:
    """Drop this process's mapping of the whole pages inside a file-backed tensor;
    touching them again refaults them from the file."""
    page = mmap.PAGESIZE
    start = t.data_ptr()
    end = start + t.numel() * t.element_size()
    lo = -(-start // page) * page
    hi = end // page * page
    if hi > lo:
        _libc().madvise(
            ctypes.c_void_p(lo), ctypes.c_size_t(hi - lo), mmap.MADV_DONTNEED
        )


_page_cache_dropped = False


def drop_checkpoint_page_cache() -> tuple[int, int]:
    """posix_fadvise(DONTNEED) on the checkpoint files; returns (files, bytes)."""
    try:
        model_path = get_model().model_path
    except (ValueError, AttributeError):
        # No published runtime context (unit tests, offline tools): nothing to drop.
        return 0, 0
    files, nbytes = 0, 0
    for f in sorted(glob.glob(os.path.join(model_path, "*.safetensors"))):
        try:
            fd = os.open(f, os.O_RDONLY)
        except OSError:
            continue
        try:
            nbytes += os.fstat(fd).st_size
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            files += 1
        finally:
            os.close(fd)
    return files, nbytes


def _drop_page_cache_once(reason: str) -> None:
    global _page_cache_dropped
    if _page_cache_dropped:
        return
    _page_cache_dropped = True
    files, nbytes = drop_checkpoint_page_cache()
    logger.info(
        "engram host table: dropped the page cache of %d checkpoint files (%.0f GiB) %s",
        files,
        nbytes / 2**30,
        reason,
    )


@functools.cache
def _hip_runtime() -> ctypes.CDLL:
    """
    torch.cuda.cudart() does not expose hipHostGetDevicePointer, so call it
    through ctypes to map a registered host address to its device address.
    """
    path = find_loaded_library("libamdhip64")
    if path is None:
        raise RuntimeError("libamdhip64 is not loaded in the current process")
    lib = ctypes.CDLL(path)
    lib.hipHostGetDevicePointer.restype = ctypes.c_int
    lib.hipHostGetDevicePointer.argtypes = [
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_void_p,
        ctypes.c_uint,
    ]
    return lib


# A lookup with fewer ids reads them unsorted: a decode or verify step touches a few
# rows of a multi-GiB shard, about one huge page each, so address order shares no page
# and the single-block sort costs several times the gather. Arbitrary, between the
# decode-step and prefill-chunk lookup sizes.
_MIN_SORTED_HOST_READS = 4096

# DeepSeek-V4.1 SM90 decode: below this many ids a host-table lookup reads its rows
# unsorted. Measured on H20-3e with a per-rank shard of the V4.1 table (48M rows,
# 11.4 GiB pinned): the torch.sort costs 25-80 us up to 37K ids (decode and verify:
# 24 ids per token) and the address-order reads pay it back only from about 147K
# (147K ids 714 -> 692 us; a 16K-token prefill chunk, 393K ids: 1898 -> 1471 us).
_SORTED_READ_MIN_IDS = 1 << 17


@functools.cache
def _sorted_host_reads(device: int) -> bool:
    """Whether host-table rows are read in address order. Without ATS (no
    NVLink-C2C) the GPU maps pinned host memory in its own page tables, and
    random rows of a table far larger than its translation reach miss on nearly
    every row; with ATS the host page tables serve the reads and order costs."""
    if _is_hip:
        return False
    from cuda.bindings import driver

    attr = driver.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_PAGEABLE_MEMORY_ACCESS_USES_HOST_PAGE_TABLES
    err, uses_host_page_tables = driver.cuDeviceGetAttribute(attr, device)
    return err == driver.CUresult.CUDA_SUCCESS and uses_host_page_tables == 0


def _registered_device_ptr(host_ptr: int) -> int:
    """
    Address kernels must use for registered host memory.
    UVA makes it the host address on CUDA; HIP may map it elsewhere.
    """
    if not _is_hip:
        return host_ptr
    device_ptr = ctypes.c_void_p()
    err = _hip_runtime().hipHostGetDevicePointer(ctypes.byref(device_ptr), host_ptr, 0)
    if err != 0 or not device_ptr.value:
        raise RuntimeError(f"hipHostGetDevicePointer failed: {err}")
    return device_ptr.value


class _HostTable:
    """Host-memory backing for one engram table: one shard per rank, or with
    replication per_node one whole table shared by the TP group.

    Lives for the whole process: the mapping, the memfd and the cudaHostRegister
    pin are never released because the table is read by every forward.

    keep_checkpoint_cache (DeepSeek-V4.1 SM90 fast startup) leaves the checkpoint
    page cache and the THP backing alone: dropping it makes every later reader of
    the checkpoint (the speculative draft, the next restart) read it from disk,
    while on H20 hosts (x86, 2 MiB THP) the shards fault in 100% huge without it.
    """

    def __init__(
        self,
        replication: str,
        nbytes: int,
        name: str,
        group,
        *,
        keep_checkpoint_cache: bool = False,
    ):
        self.replication = replication
        self.nbytes = nbytes
        self.group = group
        self.dirty = False
        self.keep_checkpoint_cache = keep_checkpoint_cache
        per_node = replication == EngramReplication.PER_NODE
        if per_node:
            self.fd = self._open_shared_fd(nbytes, name)
            self.mm = mmap.mmap(
                self.fd,
                nbytes,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
        else:
            self.fd = None
            self.mm = mmap.mmap(
                -1,
                nbytes,
                flags=mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS,
                prot=mmap.PROT_READ | mmap.PROT_WRITE,
            )
        # Advisory before the first touch: pages are allocated huge at fault time.
        self.mm.madvise(mmap.MADV_HUGEPAGE)
        self.bytes = torch.frombuffer(self.mm, dtype=torch.uint8)
        if not per_node:
            # Cached checkpoint pages, left by a previous server or by the loader,
            # make the 512 MiB huge-page faults fall back, so empty them first.
            if not keep_checkpoint_cache:
                _drop_page_cache_once("before pre-faulting the per-rank shard")
            if keep_checkpoint_cache and nbytes >= (64 << 20):
                prefault_mmap_pages(
                    self.mm,
                    min(4, os.cpu_count() or 1),
                    align_bytes=HUGEPAGE_BYTES_2MB,
                )
            else:
                np.frombuffer(self.mm, dtype=np.uint8)[:: mmap.PAGESIZE] = 0
        if per_node:
            # Every rank holds the fd before rank 0 continues; the /proc path only
            # resolves while rank 0 keeps its descriptor.
            group.barrier()
        err = torch.cuda.cudart().cudaHostRegister(self.bytes.data_ptr(), nbytes, 0)
        if int(err) != 0:
            raise RuntimeError(f"cudaHostRegister({nbytes} bytes) failed: {err}")
        self.device_ptr = _registered_device_ptr(self.bytes.data_ptr())

    def _open_shared_fd(self, nbytes: int, name: str) -> int:
        owner = None
        if self.group.rank_in_group == 0:
            fd = os.memfd_create(name, 0)
            os.ftruncate(fd, nbytes)
            owner = (os.getpid(), fd)
        pid, owner_fd = self.group.broadcast_object(owner, src=0)
        if self.group.rank_in_group == 0:
            return fd
        try:
            return os.open(f"/proc/{pid}/fd/{owner_fd}", os.O_RDWR)
        except OSError as e:
            raise RuntimeError(
                "engram host table: cannot open rank 0's memfd through /proc; the "
                "TP ranks must share a PID namespace"
            ) from e

    def _collapse(self, tries: int = 3) -> None:
        """Synchronously fold whatever is still on base pages into huge pages.
        Anonymous memory only; shmem obeys shmem_enabled and refuses."""
        MADV_COLLAPSE = 25  # Linux >= 6.1; not in Python's mmap module
        libc = ctypes.CDLL(None, use_errno=True)
        libc.madvise.argtypes = (ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int)
        for attempt in range(tries):
            rc = libc.madvise(
                ctypes.c_void_p(self.bytes.data_ptr()),
                ctypes.c_size_t(self.nbytes),
                MADV_COLLAPSE,
            )
            if rc == 0:
                return
            err = ctypes.get_errno()
            if (
                err != errno.EAGAIN or attempt == tries - 1
            ):  # EAGAIN is the only one worth retrying
                logger.info("engram host table: MADV_COLLAPSE errno %d", err)
                return
            time.sleep(1.0)

    def finish_load(self, label: str):
        if not self.dirty:
            return
        self.dirty = False
        per_node = self.replication == EngramReplication.PER_NODE
        if per_node:
            self.group.barrier()
        mapped_kb, huge_kb = _huge_pages_backing(self.bytes.data_ptr())
        if (
            not per_node
            and not self.keep_checkpoint_cache
            and huge_kb < mapped_kb * 0.98
        ):
            # The loader's own reads refilled the page cache; empty it again so the
            # collapse can find contiguous memory.
            drop_checkpoint_page_cache()
            self._collapse()
            mapped_kb, huge_kb = _huge_pages_backing(self.bytes.data_ptr())
        pct = 100.0 * huge_kb / mapped_kb if mapped_kb else 0.0
        msg = (
            f"engram host table {label}: replication={self.replication}, "
            f"{mapped_kb / 2**10:.0f} MiB resident, {huge_kb / 2**10:.0f} MiB in huge pages "
            f"({pct:.0f}%)"
        )
        if huge_kb == 0:
            knob = "shmem_enabled" if per_node else "enabled"
            logger.warning(
                "%s. No huge pages: expect ~10x slower lookups (one TLB miss per row); "
                "transparent_hugepage/%s is '%s'",
                msg,
                knob,
                _thp_mode(knob) or "unreadable",
            )
        else:
            logger.info(msg)


class _PeerShards:
    """One rank's engram row shard in exportable device memory (CUDA VMM), with
    every TP peer's shard mapped into this process after `connect`.

    Inside one NVLink domain (MNNVL included, through FABRIC handles) a kernel
    reads any peer's rows in place, so a rank looks up only its own tokens: no
    id gather, no [DP x tokens] buffer, no reduce-scatter. The shard holds the
    fp8 (or MXFP4) rows followed by their e8m0 scales. Lives for the whole
    process.
    """

    def __init__(self, rows: int, dim: int, group, *, mxfp4: bool = False, prop=None):
        from sglang.srt.utils.cuda_vmm_utils import (
            VmmReservation,
            align_up,
            get_allocation_granularity,
            make_device_allocation_prop,
        )

        self.rows = rows
        self.dim = dim
        self.mxfp4 = mxfp4
        self.row_bytes = _table_row_bytes(dim, mxfp4)
        self.group = group
        self.device_id = torch.cuda.current_device()
        nbytes = rows * (self.row_bytes + dim // FP8_BLOCK_SIZE)
        if prop is None:
            prop = make_device_allocation_prop(self.device_id)
        gran = get_allocation_granularity(prop)
        self.size = align_up(max(1, nbytes), gran)
        self.local = VmmReservation(self.size, prop, self.device_id, alignment=gran)
        self.handle = self.local.map(0, self.size, retain_handle=True)
        self.base = self.local.base
        self.w_bias: Optional[torch.Tensor] = None
        self.s_bias: Optional[torch.Tensor] = None
        self.starts: Optional[torch.Tensor] = None

    def views(self) -> tuple[torch.Tensor, torch.Tensor]:
        from sglang.srt.utils.cuda_vmm_utils import tensor_from_pointer

        raw = tensor_from_pointer(self.base, self.size, device_id=self.device_id)
        return _table_views(raw, self.rows, self.dim, self.mxfp4)

    @property
    def ready(self) -> bool:
        return self.starts is not None

    def connect(self, row_start: int, label: str) -> None:
        """Collective over the TP group: export this shard, map every peer's."""
        if self.ready:
            return
        import torch.distributed as dist

        from sglang.srt.utils.cuda_vmm_utils import (
            exchange_shareable_handles,
            import_and_map_alloc,
        )

        t0 = time.perf_counter()
        torch.cuda.synchronize()
        cpu_group = self.group.cpu_group
        rank, world = self.group.rank_in_group, self.group.world_size
        use_fabric, peer_handles = exchange_shareable_handles(
            [self.handle], cpu_group, rank, world
        )
        meta = [None] * world
        dist.all_gather_object(meta, (row_start, self.rows, self.size), group=cpu_group)
        bases = []
        try:
            for r, (_, _, size) in enumerate(meta):
                if r == rank:
                    bases.append(self.base)
                    continue
                handle = peer_handles[(r, 0)]
                bases.append(
                    import_and_map_alloc(
                        handle if use_fabric else None,
                        None if use_fabric else handle,
                        size,
                        self.device_id,
                        use_fabric=use_fabric,
                        peer_rank=r,
                    )
                )
        finally:
            if not use_fabric:
                for fd in peer_handles.values():
                    try:
                        os.close(fd)
                    except OSError:
                        pass
        self._set_shards([(m[0], m[1]) for m in meta], bases)
        dist.barrier(group=cpu_group)
        logger.info(
            "engram peer shards %s: %d ranks over %s, %.2f GiB local, mapped in %.1f s",
            label,
            world,
            "FABRIC" if use_fabric else "POSIX fd",
            self.size / 2**30,
            time.perf_counter() - t0,
        )

    def _set_shards(self, shards: list[tuple[int, int]], bases: list[int]) -> None:
        """Lookup tables for the shards (row_start, rows), in row order, at bases."""
        world = len(shards)
        padded = 1 << max(0, (world - 1).bit_length())
        int64_max = torch.iinfo(torch.int64).max
        starts, w_bias, s_bias = [], [], []
        n_scales = self.dim // FP8_BLOCK_SIZE
        for r in range(padded):
            if r < world:
                start, rows = shards[r]
                starts.append(start)
                w_bias.append(bases[r] - start * self.row_bytes)
                s_bias.append(bases[r] + rows * self.row_bytes - start * n_scales)
            else:
                starts.append(int64_max)
                w_bias.append(0)
                s_bias.append(0)
        assert starts[0] == 0 and starts[:world] == sorted(starts[:world]), starts
        device = torch.device("cuda", self.device_id)
        self.w_bias = torch.tensor(w_bias, dtype=torch.int64, device=device)
        self.s_bias = torch.tensor(s_bias, dtype=torch.int64, device=device)
        self.starts = torch.tensor(starts, dtype=torch.int64, device=device)
        torch.cuda.synchronize()

    def lookup(self, indices: torch.Tensor) -> torch.Tensor:
        flat = indices.reshape(-1, indices.shape[-1])
        if flat.stride(-1) != 1:
            flat = flat.contiguous()
        out = torch.empty(
            *flat.shape, self.dim, dtype=torch.bfloat16, device=indices.device
        )
        engram_gather_peer(
            flat,
            out,
            self.w_bias,
            self.s_bias,
            self.starts,
            self.dim,
            FP8_BLOCK_SIZE,
            mxfp4=self.mxfp4,
        )
        return out.view(*indices.shape, self.dim)


_group_slot: Optional[int] = None


class _GroupShards(_PeerShards):
    """Replication group_shards: each table split by rows over the GPUs of every
    server in the group, each slice in its GPU's HBM or host-NUMA memory, shared
    through FABRIC handles published in the config's group_store."""

    def __init__(
        self,
        num_embeddings: int,
        dim: int,
        layer_id: int,
        *,
        mxfp4: bool,
        host: bool,
        group_size: int,
        group_store: str,
    ):
        global _group_slot
        from sglang.srt.utils.cuda_vmm_utils import (
            _get_cuda_driver,
            check_drv,
            make_device_allocation_prop,
        )

        drv = _get_cuda_driver()
        self.world = group_size
        self.layout = dict(num_embeddings=num_embeddings, dim=dim, mxfp4=mxfp4)
        store = group_store
        if _group_slot is None:
            _group_slot = _claim_group_slot(store, self.world)
        self.slot = _group_slot
        self.prefix = os.path.join(store, f"L{layer_id}")
        self.row_start = num_embeddings * self.slot // self.world
        rows = num_embeddings * (self.slot + 1) // self.world - self.row_start
        fabric = drv.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_FABRIC
        device_id = torch.cuda.current_device()
        prop = make_device_allocation_prop(device_id, handle_types=int(fabric))
        if host:
            prop.location.type = drv.CUmemLocationType.CU_MEM_LOCATION_TYPE_HOST_NUMA
            numa = int(
                check_drv(
                    drv.cuDeviceGetAttribute(
                        drv.CUdevice_attribute.CU_DEVICE_ATTRIBUTE_HOST_NUMA_ID,
                        device_id,
                    ),
                    "cuDeviceGetAttribute(HOST_NUMA_ID)",
                )
            )
            if numa < 0:
                raise RuntimeError(
                    "engram group shards with placement 'cpu' need a GPU with a "
                    "host NUMA node"
                )
            prop.location.id = numa
        super().__init__(rows, dim, get_parallel().tp_group, mxfp4=mxfp4, prop=prop)
        self.kind = "host" if host else "HBM"
        handle = check_drv(
            drv.cuMemExportToShareableHandle(self.handle, fabric, 0),
            "cuMemExportToShareableHandle(engram group shard)",
        )
        _publish(
            self._path(self.slot, "handle"),
            dict(
                fabric=bytes(handle.data).hex(),
                row_start=self.row_start,
                rows=rows,
                size=self.size,
                layout=self.layout,
            ),
        )

    def _path(self, slot: int, what: str) -> str:
        return f"{self.prefix}.s{slot}.{what}"

    def connect(self, row_start: int, label: str) -> None:
        if self.ready:
            return
        from sglang.srt.utils.cuda_vmm_utils import import_and_map_alloc

        t0 = time.perf_counter()
        torch.cuda.synchronize()
        _publish(self._path(self.slot, "ready"), True)
        shards, bases = [], []
        for s in range(self.world):
            info = _wait_json(self._path(s, "handle"))
            _check_group_layout(self.layout, info.get("layout"), s)
            _wait_json(self._path(s, "ready"))
            shards.append((info["row_start"], info["rows"]))
            bases.append(
                self.base
                if s == self.slot
                else import_and_map_alloc(
                    bytes.fromhex(info["fabric"]),
                    None,
                    info["size"],
                    self.device_id,
                    use_fabric=True,
                    peer_rank=s,
                )
            )
        self._set_shards(shards, bases)
        logger.info(
            "engram group shards %s: slot %d of %d, %.2f GiB %s here, mapped in %.1f s",
            label,
            self.slot,
            self.world,
            self.size / 2**30,
            self.kind,
            time.perf_counter() - t0,
        )


def _check_group_layout(mine: dict, peer: Optional[dict], slot: int) -> None:
    if peer != mine:
        raise RuntimeError(
            f"engram group slot {slot} has table layout {peer}, this server has "
            f"{mine}: every server of a group must load the same Engram table; "
            "use an empty group_store for each deployment"
        )


def _claim_group_slot(store: str, world: int) -> int:
    """Claim a free slot of the group in `store`, which must start empty. The
    first server stamps it with the group size; a store stamped otherwise, or
    with every slot taken, belongs to another deployment and fails."""
    os.makedirs(store, exist_ok=True)
    stamp = f"group_shards g{world}"
    marker = os.path.join(store, "deployment")
    if _create_exclusive(marker):
        if os.listdir(store) != ["deployment"]:
            os.remove(marker)
            raise RuntimeError(
                f"engram group store {store} is not empty: use an empty "
                "group_store for each deployment"
            )
        _publish(marker, stamp)
    elif _wait_json(marker, timeout_s=60.0) != stamp:
        raise RuntimeError(
            f"engram group store {store} is not for {stamp!r}: use an empty "
            "group_store for each deployment"
        )
    for slot in range(world):
        if _create_exclusive(os.path.join(store, f"slot{slot}")):
            return slot
    raise RuntimeError(
        f"engram group store {store}: all {world} slots are taken; use an empty "
        "group_store for each deployment and set group_size to the "
        "group's GPU count"
    )


def _create_exclusive(path: str) -> bool:
    try:
        os.close(os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644))
        return True
    except FileExistsError:
        return False


def _publish(path: str, value) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(value, f)
    os.replace(tmp, path)


def _wait_json(path: str, timeout_s: float = 3600.0):
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            with open(path) as f:
                return json.load(f)
        except (FileNotFoundError, json.JSONDecodeError):
            if time.monotonic() > deadline:
                raise TimeoutError(f"engram group shards: {path} never appeared")
            time.sleep(0.5)


def resolve_engram_config(columns: int) -> EngramConfig:
    """The engram_config the layers run. The one place `auto` becomes a lookup: once
    per process, at model construction, when the parallel layout and the GPUs are
    known; the result is recorded in the config so later layers read it."""
    config = get_exec().offload.engram_config or EngramConfig()
    if config.lookup != EngramLookup.AUTO:
        return config
    parallel = get_parallel()
    tp = parallel.tp_size
    lookup = EngramLookup.ALL_REDUCE
    # Measured on GB300, B300 and H200 at TP 2-8 and DP 8-32, reading the owner's
    # shard in place was faster than every collective, for prefill and decode.
    if (
        config.placement == EngramPlacement.GPU
        and is_cuda()
        and tp > 1
        and _tp_in_one_nvlink_domain()
    ):
        lookup = EngramLookup.PEER_READ
    # Measured on GB300, B300 and H200 at DP 2-8: fastest for prefill from 8K tokens
    # per rank and for decode from DP 4; elsewhere within tens of microseconds.
    elif (
        is_cuda()
        and tp > 1
        and parallel.attn_dp_size == tp
        and parallel.attn_cp_size == 1
        and cols_per_rank(columns, tp) is not None
    ):
        lookup = EngramLookup.ALL_TO_ALL
    config = dataclasses.replace(config, lookup=lookup)
    get_context().override("resolve_engram_config", engram_config=config)
    logger.info("Engram lookup auto -> %s", lookup)
    return config


def _tp_in_one_nvlink_domain() -> bool:
    """Collective over the TP group."""
    from sglang.srt.distributed.device_communicators.custom_all_reduce_utils import (
        in_one_nvlink_domain,
    )

    return in_one_nvlink_domain(
        get_parallel().tp_group.cpu_group,
        torch.device("cuda", torch.cuda.current_device()),
    )


def shard_range(
    num_embeddings: int,
    column_bounds: tuple[int, ...],
    tp_rank: int,
    tp_size: int,
) -> tuple[int, int]:
    """This rank's [start, end) rows: on the layer's hash-column boundaries when
    the column count divides evenly, so a rank owns whole per-head subtables,
    else the equal-row split. Exactly one rank owns each row either way, so the
    zero-fill + all-reduce lookup is bitwise independent of the choice."""
    assert column_bounds[-1] == num_embeddings, (
        "the config's table size disagrees with its primes"
    )
    k = cols_per_rank(len(column_bounds) - 1, tp_size)
    if k is not None:
        return column_bounds[tp_rank * k], column_bounds[(tp_rank + 1) * k]
    return (
        num_embeddings * tp_rank // tp_size,
        num_embeddings * (tp_rank + 1) // tp_size,
    )


def _table_dtype(mxfp4: bool) -> torch.dtype:
    # torch has no 4-bit dtype: MXFP4 rows are raw bytes.
    return torch.uint8 if mxfp4 else torch.float8_e4m3fn


def _table_row_bytes(dim: int, mxfp4: bool) -> int:
    return dim // 2 if mxfp4 else dim


def _table_views(
    raw: torch.Tensor, rows: int, dim: int, mxfp4: bool
) -> tuple[torch.Tensor, torch.Tensor]:
    """The [rows, row bytes] table and its [rows, dim // FP8_BLOCK_SIZE] e8m0
    scales, laid out back to back at the start of the byte buffer `raw`."""
    row_bytes = _table_row_bytes(dim, mxfp4)
    n_scales = dim // FP8_BLOCK_SIZE
    w_bytes = rows * row_bytes
    weight = raw[:w_bytes].view(_table_dtype(mxfp4)).view(rows, row_bytes)
    scale = (
        raw[w_bytes : w_bytes + rows * n_scales]
        .view(torch.float8_e8m0fnu)
        .view(rows, n_scales)
    )
    return weight, scale


def _engram_table_is_mxfp4(config) -> bool:
    """Whether the checkpoint stores the Engram tables as packed MXFP4, declared by
    quantization_config.engram_embed_quant; absent means the fp8 table."""
    quant_config = _quant_config_to_dict(getattr(config, "quantization_config", None))
    quant = (quant_config or {}).get("engram_embed_quant", "fp8")
    if quant not in ("fp8", "mxfp4"):
        raise ValueError(
            f"unsupported engram_embed_quant {quant!r}; expected 'fp8' or 'mxfp4'"
        )
    return quant == "mxfp4"


class EngramTableBackend(Protocol):
    """Full-table lookup without TP collectives, including unequal DP token counts."""

    def install_params(self, embed: EngramEmbedding) -> None:
        """Install parameters and checkpoint loaders before loading weights."""

    def finish_load(self, label: str) -> None:
        """Synchronize loaded rows and prepare graph metadata."""

    def gather(self, indices: torch.Tensor) -> torch.Tensor:
        """indices [..., n_hash_cols] -> bf16 [..., n_hash_cols, head_dim]."""


class EngramEmbedding(nn.Module):
    """One layer's hash table with e8m0 block scales, dequantized on lookup: fp8
    e4m3 rows, or with `mxfp4` E2M1 pairs [rows, dim // 2] as the checkpoint
    stores them, half the row bytes. ModelSlim int8 rows use byte-view scales.

    Rows are sharded over the TP group in device memory, aligned to the hash
    columns where they divide evenly (`shard_range`); --engram-config can read
    the peers' shards in place or keep the rows in host memory instead, as one
    shard per rank or one copy per node on CUDA/HIP (see _HostTable), or
    behind the node-shared acc_offload pool (EngramTableBackend) on NPU
    A3/A5. Loading is sharded in every layout: a rank writes only its own row
    range.
    """

    def __init__(
        self,
        num_embeddings: int,
        dim: int,
        layer_id: int,
        column_bounds: tuple[int, ...],
        *,
        mxfp4: bool = False,
        layout: Optional[EngramLayout] = None,
        storage: dict | None = None,
    ):
        super().__init__()
        self.dim = dim
        self.mxfp4 = mxfp4
        self.row_bytes = _table_row_bytes(dim, mxfp4)
        self.tp_size = get_parallel().tp_size
        self.host_table: Optional[_HostTable] = None
        self._offload_backend: Optional[EngramTableBackend] = None
        # Engram.forward reads it before every lookup; the offload route never
        # stages (enable_scheduler_staging asserts a host_table).
        self.staged_by_scheduler = False
        config = resolve_engram_config(len(column_bounds) - 1)
        npu_offload = config.placement == EngramPlacement.CPU and is_npu()
        int8_storage = storage is not None
        if int8_storage:
            if mxfp4:
                raise ValueError("INT8 Engram storage cannot also use MXFP4 tables")
            expected = {
                "format": "int8_sym",
                "weight_dtype": "I8",
                "layout": "row_major",
                "group_size": FP8_BLOCK_SIZE,
                "axis": 1,
                "scale_suffix": "scale",
                # Safetensors scale tag; the loader keeps the raw bytes as uint8.
                "scale_dtype": "F8_E8M0",
                "weight_shape": [num_embeddings, dim],
                "scale_shape": [num_embeddings, dim // FP8_BLOCK_SIZE],
            }
            if any(storage.get(k) != v for k, v in expected.items()):
                raise ValueError(f"Unsupported Engram embedding storage: {storage}")
            if npu_offload:
                from sglang.srt.hardware_backend.npu.utils import is_npu_arch22

            if (
                config.placement == EngramPlacement.CPU
                and not (npu_offload and is_npu_arch22())
            ) or config.lookup == EngramLookup.PEER_READ:
                raise ValueError("INT8 Engram requires device-local table shards")
        if npu_offload:
            self._init_offload_backend(config, layout, dim, layer_id, storage)
            return
        tp_rank = get_parallel().tp_rank
        self.row_start, row_end = shard_range(
            num_embeddings, column_bounds, tp_rank, self.tp_size
        )
        self.rows = row_end - self.row_start
        self._sort_host_reads = False
        # Fewer ids read faster unsorted than the sort costs (_SORTED_READ_MIN_IDS).
        self._sorted_read_min_ids = (
            _SORTED_READ_MIN_IDS
            if dsv41_sm90_on("decode")
            else _MIN_SORTED_HOST_READS
        )
        # The prefill CP lookup written by each row's owner (_cp_scatter_owned_rows).
        self._cp_owner_scatter = is_cuda() and dsv41_sm90_on("cp")
        self._ids_fit_int32 = num_embeddings < 2**31
        self.peer: Optional[_PeerShards] = None
        self.lookup = config.lookup
        self._cols_per_rank = cols_per_rank(len(column_bounds) - 1, self.tp_size)
        if config.replication == EngramReplication.GROUP_SHARDS:
            self.peer = _GroupShards(
                num_embeddings,
                dim,
                layer_id,
                mxfp4=mxfp4,
                host=config.placement == EngramPlacement.CPU,
                group_size=config.group_size,
                group_store=config.group_store,
            )
            self.row_start, self.rows = self.peer.row_start, self.peer.rows
            self._derived_weight_cache_error = (
                "Online weight updates are not supported with Engram group_shards: "
                "other servers of the group read this server's table rows."
            )
            weight, scale = self.peer.views()
            self.weight = nn.Parameter(weight, requires_grad=False)
            self.scale = nn.Parameter(scale, requires_grad=False)
        elif config.lookup == EngramLookup.PEER_READ and self.tp_size > 1:
            self.peer = _PeerShards(
                self.rows, dim, get_parallel().tp_group, mxfp4=mxfp4
            )
            weight, scale = self.peer.views()
            self.weight = nn.Parameter(weight, requires_grad=False)
            self.scale = nn.Parameter(scale, requires_grad=False)
        elif config.placement == EngramPlacement.CPU:
            self._init_host_table(num_embeddings, dim, layer_id, config.replication)
        else:
            self.weight = nn.Parameter(
                torch.empty(
                    self.rows,
                    self.row_bytes,
                    dtype=torch.int8 if int8_storage else _table_dtype(mxfp4),
                ),
                requires_grad=False,
            )
            self.scale = nn.Parameter(
                torch.empty(
                    self.rows,
                    dim // FP8_BLOCK_SIZE,
                    # A3 has no E8M0 arithmetic; retain the checkpoint bytes.
                    dtype=torch.uint8 if int8_storage else torch.float8_e8m0fnu,
                ),
                requires_grad=False,
            )
        self.weight.weight_loader = self._load_rows
        self.scale.weight_loader = self._load_rows

    def _apply(self, fn, recurse=True):
        # Host-table parameters alias the registered mapping that the gather
        # kernels read through _host_table_ptrs: a parent .to()/.half() must
        # neither copy them to the device nor convert their FP8 formats.
        if self.host_table is not None and dsv41_sm90_on("startup"):
            return self
        return super()._apply(fn, recurse=recurse)

    def _init_offload_backend(
        self,
        config: EngramConfig,
        layout: Optional[EngramLayout],
        dim: int,
        layer_id: int,
        storage: dict | None = None,
    ) -> None:
        if self.mxfp4:
            raise ValueError("NPU Engram offload supports INT8/FP8 tables, not MXFP4")
        assert layout is not None, (
            "the NPU engram host offload needs the layer's EngramLayout; "
            "Engram must pass layout= to EngramEmbedding"
        )
        from sglang.srt.hardware_backend.npu.modules.engram_offload import (
            NpuEngramOffloadBackend,
        )

        self._offload_backend = NpuEngramOffloadBackend(layout, dim, layer_id, storage)
        self._offload_backend.install_params(self)

    def _init_host_table(
        self, num_embeddings: int, dim: int, layer_id: int, replication: str
    ):
        per_node = replication == EngramReplication.PER_NODE
        fast_startup = dsv41_sm90_on("startup")
        n = num_embeddings if per_node else self.rows
        w_bytes = n * self.row_bytes
        s_bytes = n * (dim // FP8_BLOCK_SIZE)
        self.host_table = _HostTable(
            replication,
            max(1, w_bytes + s_bytes),  # mmap requires storage even for an empty shard.
            f"sglang_engram_{layer_id}",
            get_parallel().tp_group,
            keep_checkpoint_cache=fast_startup,
        )
        weight, scale = _table_views(self.host_table.bytes, n, dim, self.mxfp4)
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.scale = nn.Parameter(scale, requires_grad=False)
        device_ptr = self.host_table.device_ptr
        self._host_table_ptrs = (device_ptr, device_ptr + w_bytes)
        self._sort_host_reads = _sorted_host_reads(torch.cuda.current_device())

    @property
    def _shared(self) -> bool:
        return (
            self.host_table is not None
            and self.host_table.replication == EngramReplication.PER_NODE
        )

    @property
    def shared_host_table_without_ats(self) -> bool:
        """The shared host layout (every row mapped here) on a GPU without ATS. HIP
        maps registered host memory in the GPU's own page tables, where the forward's
        random host reads stall concurrent kernels."""
        return self._shared and (self._sort_host_reads or _is_hip)

    def enable_scheduler_staging(self) -> None:
        """Read the rows the scheduler stages (EngramRowStager) instead of
        gathering them in the forward."""
        assert self.shared_host_table_without_ats
        self.staged_by_scheduler = True

    def _table_ptrs(self) -> tuple[int, int]:
        if self.host_table is None:
            return self.weight.data_ptr(), self.scale.data_ptr()
        return self._host_table_ptrs

    def _load_rows(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        if self.weight.dtype == torch.int8:
            if param is self.scale:
                if loaded_weight.dtype not in (torch.float8_e8m0fnu, torch.uint8):
                    raise ValueError("INT8 Engram scales must contain E8M0 bytes")
                loaded_weight = loaded_weight.view(torch.uint8)
            elif loaded_weight.dtype != torch.int8:
                raise ValueError("INT8 Engram weights must have dtype torch.int8")
        rows = slice(self.row_start, self.row_start + self.rows)
        dst = param.data[rows] if self._shared else param.data
        src = loaded_weight[rows]
        # Outside ModelSlim INT8 scales, uint8 denotes a packed MXFP4 table.
        src_mxfp4, dst_mxfp4 = src.dtype == torch.uint8, dst.dtype == torch.uint8
        assert src.shape == dst.shape and src_mxfp4 == dst_mxfp4, (
            f"checkpoint engram tensor {src.dtype} {tuple(src.shape)} does not fit "
            f"{dst.dtype} {tuple(dst.shape)}; an MXFP4 table needs "
            "quantization_config.engram_embed_quant = 'mxfp4'"
        )
        if self.host_table is None or not _in_checkpoint_mapping(src):
            dst.copy_(src)
        else:
            # A rank reads a quarter of a ~100 GB checkpoint tensor; its pages would
            # stay mapped (resident) until the loader drops the whole file.
            step = max(1, _HOST_LOAD_CHUNK_BYTES // max(1, src[0].nbytes))
            for begin in range(0, src.shape[0], step):
                chunk = src[begin : begin + step]
                dst[begin : begin + step].copy_(chunk)
                _unmap_pages(chunk)
        if self.host_table is not None:
            self.host_table.dirty = True

    def finish_load(self, label: str):
        """Collective in the shared layout and with peer shards: every rank calls
        it after loading."""
        if self._offload_backend is not None:
            self._offload_backend.finish_load(label)
            return
        if self.peer is not None:
            self.peer.connect(self.row_start, label)
        if self.host_table is not None:
            self.host_table.finish_load(label)

    def forward(
        self,
        indices: torch.Tensor,
        forward_batch: Optional[ForwardBatch] = None,
        *,
        cp_all_tokens: bool = False,
    ) -> torch.Tensor:
        if self._offload_backend is not None:
            # Full-replica host offload: the lookup carries no collective, so
            # the CP/DP sharding below never applies.
            return self._offload_backend.gather(indices)
        if self.peer is not None:
            assert self.peer.ready, "engram peer shards are mapped in finish_load"
            # Every shard is mapped here: read this rank's own tokens only, which
            # also covers the prefill CP and DP paths below without a collective.
            return self.peer.lookup(indices)
        if self._shared:
            if indices.shape[0] == 0:
                return self.new_rows(indices)
            out = self.new_rows(indices)
            engram_gather(
                *self._table_ptrs(),
                indices.reshape(-1),
                out.view(-1, self.dim),
                self.dim,
                FP8_BLOCK_SIZE,
                sort_ids=self._sorts_host_reads(indices),
                mxfp4=self.mxfp4,
            )
            return out
        if cp_all_tokens and self.tp_size > 1:
            # Prefill CP: gather the hash ids over the CP group first so every
            # TP rank looks up the same indices, then keep this rank's slice.
            parallel = get_parallel()
            local_rows = indices.shape[0]
            all_indices = indices.new_empty(
                (parallel.attn_cp_size * local_rows, *indices.shape[1:])
            )
            attn_cp_all_gather_into_tensor(all_indices, indices.contiguous())
            if self._cp_owner_scatter:
                scattered = self._cp_scatter_owned_rows(all_indices, rows=local_rows)
                if scattered is not None:
                    return scattered
            start = parallel.attn_cp_rank * local_rows
            return self._lookup(all_indices)[start : start + local_rows]
        if self.tp_size > 1 and get_parallel().attn_dp_size > 1:
            return self._dp_sharded_lookup(indices, forward_batch)
        return self._lookup(indices)

    def _cp_scatter_owned_rows(
        self, all_indices: torch.Tensor, *, rows: int
    ) -> Optional[torch.Tensor]:
        """The CP lookup with each owned row written to its CP rank's symmetric
        buffer, in place of the zero-filled lookup of every row and its
        all-reduce: the same rows. None: take that path."""
        parallel = get_parallel()
        if (
            self.mxfp4
            or all_indices.dim() != 2
            or not cp_group_is_tp_group()
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        cols = all_indices.shape[1]
        comm = get_cp_owner_scatter(
            parallel.attn_cp_group, user="engram", width=cols * self.dim
        )
        if comm is None or rows > comm.max_rows:
            return None
        if _engram_persistent_scatter_enabled():
            engram_owner_scatter_persistent(
                *self._table_ptrs(),
                all_indices,
                comm.dst_table,
                self.dim,
                FP8_BLOCK_SIZE,
                self.row_start,
                self.row_start + self.rows,
                rows=rows,
                ids_fit_int32=self._ids_fit_int32,
            )
        else:
            engram_owner_scatter(
                *self._table_ptrs(),
                all_indices,
                comm.dst_table,
                self.dim,
                FP8_BLOCK_SIZE,
                self.row_start,
                self.row_start + self.rows,
                rows=rows,
                ids_fit_int32=self._ids_fit_int32,
                # Two programs per expected owned id.
                num_programs=2 * -(-all_indices.numel() // self.tp_size),
            )
        return comm.finish(rows).view(rows, cols, self.dim)

    def dequant_staged(
        self,
        rows: torch.Tensor,
        scales: torch.Tensor,
        copied: torch.cuda.Event,
        hash_shape: torch.Size,
    ) -> torch.Tensor:
        """Dequantize this layer's staged rows into [*hash_shape, dim]; rows past the
        staged ones (prefill graph padding) are zero."""
        stream = torch.cuda.current_stream()
        stream.wait_event(copied)
        rows.record_stream(stream)
        scales.record_stream(stream)
        out = torch.empty(
            *hash_shape, self.dim, dtype=torch.bfloat16, device=rows.device
        )
        flat = out.view(-1, self.dim)
        assert rows.shape[0] <= flat.shape[0], (rows.shape, flat.shape)
        engram_gather(
            rows.data_ptr(),
            scales.data_ptr(),
            torch.arange(flat.shape[0], dtype=torch.int32, device=rows.device),
            flat,
            self.dim,
            FP8_BLOCK_SIZE,
            row_hi=rows.shape[0],
            mxfp4=self.mxfp4,
        )
        return out

    def _lookup(self, indices: torch.Tensor) -> torch.Tensor:
        """Lookup when every TP rank holds the same indices: the device and
        per-rank host shards zero unowned rows and the all-reduce reassembles."""
        if indices.shape[0] == 0:
            return self.new_rows(indices)
        values = self._owned_rows(indices)
        if self.tp_size > 1:
            values = self._reduce_owned_rows(values)
        return values

    def lookup_row_slice(
        self, indices: torch.Tensor, *, chunk: int, start: int, world: int
    ) -> torch.Tensor:
        """Rows [start, start + chunk) of the lookup of ``indices`` [rows, cols], which
        every one of the ``world`` TP ranks holds whole; rows past ``rows`` come back
        unspecified. A collective over the TP group unless every row is mapped here."""
        indices = _pad_rows(indices, chunk * world)
        if self.peer is not None or self._shared:
            return self(indices[start : start + chunk])
        out = self.new_rows(indices[:chunk])
        # Every id has exactly one owning rank and the others add zeros, so the
        # reduce-scatter is exact like the all-reduce of _lookup.
        get_parallel().tp_group.reduce_scatter_tensor(out, self._owned_rows(indices))
        return out

    def _reduce_owned_rows(self, values: torch.Tensor) -> torch.Tensor:
        if _is_hip and values.is_cuda:
            # Integer addition preserves all BF16 bits because exactly one shard owns each row.
            inplace_all_reduce(
                values.view(torch.int32), group_name=get_parallel().tp_group.unique_name
            )
            return values
        return tensor_model_parallel_all_reduce(values)

    def new_rows(self, indices: torch.Tensor) -> torch.Tensor:
        """An uninitialized output for the rows of ``indices``."""
        return torch.empty(
            *indices.shape, self.dim, dtype=torch.bfloat16, device=indices.device
        )

    def _owned_rows(self, indices: torch.Tensor) -> torch.Tensor:
        """Rows of `indices` this rank's shard holds, zero for the rest."""
        if self.rows == 0:
            return self.new_rows(indices).zero_()
        if self.host_table is None and not _cuda_kernels(indices):
            local = indices - self.row_start
            owned = (local >= 0) & (local < self.rows)
            local = local.masked_fill(~owned, 0)
            weight, scale = self.weight, self.scale
            if weight.dtype == torch.int8:
                # Only the requested rows are dequantized, using graph-safe
                # INT8/UINT8 gathers and FP32 arithmetic (no FP8 casts on A3).
                weight = weight[local]
                scale = _e8m0_to_float(scale[local])
            elif _needs_fp8_byte_view():
                # A5 has neither an fp8 index nor an e8m0 cast, so both tables are
                # read as bytes and the scale's float bits are built directly.
                weight = weight.view(torch.uint8)[local].view(torch.float8_e4m3fn)
                scale = _e8m0_to_float(scale.view(torch.uint8)[local])
            else:
                weight, scale = weight[local], scale[local]
                if self.mxfp4:
                    weight = unpack_mxfp4_rows(weight)
            values = (
                weight.float().unflatten(-1, (-1, FP8_BLOCK_SIZE))
                * scale.float().unsqueeze(-1)
            ).flatten(-2)
            return values.to(torch.bfloat16).masked_fill(~owned.unsqueeze(-1), 0)
        out = self.new_rows(indices)
        engram_gather(
            *self._table_ptrs(),
            indices.reshape(-1),
            out.view(-1, self.dim),
            self.dim,
            FP8_BLOCK_SIZE,
            row_lo=self.row_start,
            row_hi=self.row_start + self.rows,
            sort_ids=self._sorts_host_reads(indices),
            mxfp4=self.mxfp4,
        )
        return out

    def _sorts_host_reads(self, indices: torch.Tensor) -> bool:
        return self._sort_host_reads and indices.numel() >= self._sorted_read_min_ids

    def _dp_sharded_lookup(
        self, indices: torch.Tensor, forward_batch: Optional[ForwardBatch]
    ) -> torch.Tensor:
        """Gather DP ranks' indices before looking up TP-sharded rows."""
        assert forward_batch is not None, "the DP engram lookup needs the batch"
        exchanges = (EngramLookup.REDUCE_SCATTER, EngramLookup.ALL_TO_ALL)
        sizes = (
            self._dp_sizes(indices, forward_batch) if self.lookup in exchanges else None
        )
        if sizes is None:
            return self._dp_global_buffer_lookup(indices, forward_batch)
        if sum(sizes) == 0:
            return self.new_rows(indices)
        # A graph that captures this exchange cannot replay next to an idle,
        # eager DP rank (prefill_graph_tolerates_sum_len).
        note_dp_exchange_in_prefill_graph()
        ids = indices.new_empty((sum(sizes), *indices.shape[1:]))
        get_parallel().tp_group.all_gatherv(
            indices.contiguous(), sizes=sizes, output=ids
        )
        if self.lookup == EngramLookup.REDUCE_SCATTER:
            out = self._dp_reduce_scatter_lookup(ids, sizes)
        else:
            out = self._dp_all_to_all_lookup(ids, sizes)
        return out.view(*indices.shape, self.dim)

    def _dp_reduce_scatter_lookup(
        self, ids: torch.Tensor, sizes: list[int]
    ) -> torch.Tensor:
        """Look up the owned rows of every rank's `ids`; a reduce-scatter hands each
        rank its own tokens' rows."""
        group = get_parallel().tp_group
        values = self._owned_rows(ids).view(ids.shape[0], -1)
        if len(set(sizes)) > 1:
            return group.reduce_scatterv(values, sizes=sizes)
        # Equal counts (MAX_LEN batches, CUDA graphs) take the fixed-size collective.
        local = values.new_empty((sizes[0], values.shape[1]))
        group.reduce_scatter_tensor(local, values)
        return local

    def _dp_all_to_all_lookup(
        self, ids: torch.Tensor, sizes: list[int]
    ) -> torch.Tensor:
        """Look up this rank's own hash columns for every token, then send each rank
        its part, 1/tp of the bytes a reduce-scatter moves. Hash ids are [token,
        n-gram size, head], so the columns are in that order."""
        parallel = get_parallel()
        group = parallel.tp_group
        k, n = self._cols_per_rank, sizes[parallel.attn_dp_rank]
        start = parallel.tp_rank * k
        own = ids.flatten(1)[:, start : start + k].contiguous()
        values = self._owned_rows(own).view(own.shape[0], -1)
        recv = values.new_empty((self.tp_size * n, values.shape[1]))
        if len(set(sizes)) > 1:
            torch.distributed.all_to_all_single(
                recv,
                values,
                output_split_sizes=[n] * self.tp_size,
                input_split_sizes=sizes,
                group=group.device_group,
            )
        else:
            # Equal counts (MAX_LEN batches, CUDA graphs) take the fixed-size collective.
            group.all_to_all_single(recv.view(-1), values.view(-1))
        # [source rank, token, its columns] -> [token, columns in rank order]
        return engram_rows_to_token_major(recv, self.tp_size)

    def _dp_sizes(
        self, indices: torch.Tensor, forward_batch: ForwardBatch
    ) -> Optional[list[int]]:
        """Per-rank row counts for an exchange, or None for the global-buffer path."""
        parallel = get_parallel()
        padding = forward_batch.dp_padding_mode
        if (
            _is_hip
            or padding is None
            or parallel.attn_cp_size > 1
            or self.tp_size != parallel.attn_dp_size
            or world_dp_gather_enabled()
        ):
            return None
        n = indices.shape[0]
        if padding.is_max_len():
            # Every rank holds n padded rows, so the counts survive a graph capture.
            full = get_global_dp_buffer_len() == self.tp_size * n
            return [n] * self.tp_size if full else None
        if torch.cuda.is_current_stream_capturing():
            return None
        sizes = get_dp_global_num_tokens()
        if (
            sizes is None
            or len(sizes) != self.tp_size
            or sizes[parallel.attn_dp_rank] != n
        ):
            return None
        return list(sizes)

    def _dp_global_buffer_lookup(
        self, indices: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:
        """Look up every DP rank's indices in the global DP buffer and reduce them."""
        rows = get_global_dp_buffer_len()
        ids_global = torch.empty(
            (rows, *indices.shape[1:]), dtype=indices.dtype, device=indices.device
        )
        # The MAX_LEN gather may zero its local input in place, hence the clone.
        dp_gather_replicate(ids_global, indices.clone(), forward_batch)
        if rows == 0:
            return self.new_rows(indices)
        values = self._owned_rows(ids_global).view(rows, -1)
        local = torch.empty(
            (indices.shape[0], values.shape[1]),
            dtype=values.dtype,
            device=values.device,
        )
        padding = forward_batch.dp_padding_mode
        if (
            padding is not None
            and padding.is_max_len()
            and self.tp_size == get_parallel().attn_dp_size
            and rows == self.tp_size * local.shape[0]
        ) or is_dp_gatherv_active():
            if _is_hip and values.is_cuda:
                dp_reduce_scatter_tensor(
                    local.view(torch.int32), values.view(torch.int32)
                )
            else:
                dp_reduce_scatter_tensor(local, values)
        else:
            dp_scatter(local, self._reduce_owned_rows(values), forward_batch)
        return local.view(*indices.shape, self.dim)


def engram_gate(
    x: torch.Tensor,
    kv: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    eps: float,
    clamp_value: float,
    input_ids: Optional[torch.Tensor] = None,
    image_token_id: Optional[int] = None,
    gate_basis: torch.Tensor | None = None,
) -> torch.Tensor:
    """x [T, hc_mult, dim]; kv [T, (hc_mult + 1) * dim] holds one key per hc copy
    followed by the shared value. Adds the gated value to every copy, except in rows
    whose ``input_ids`` entry is ``image_token_id``, which keep ``x``."""
    # ``kv`` is the wkv projection of the same tokens, so a shape mismatch is a
    # caller bug that ``fused_engram_gate`` asserts on, not a reason to fall back.
    if (
        gate_basis is None
        and _cuda_kernels(x)
        and x.ndim == 3
        and x.dtype == kv.dtype
        and x.dtype in (torch.bfloat16, torch.float32)
        and q_weight.dtype in (torch.bfloat16, torch.float32)
        and k_weight.dtype in (torch.bfloat16, torch.float32)
        and all(t.is_contiguous() for t in (x, kv, q_weight, k_weight))
    ):
        return fused_engram_gate(
            x, kv, q_weight, k_weight, eps, clamp_value, input_ids, image_token_id
        )
    hc_mult, dim = x.shape[-2:]
    key, value = kv.split([hc_mult * dim, dim], dim=-1)
    key = key.float().unflatten(-1, (hc_mult, dim))
    weight = q_weight.float() * k_weight.float()
    residual = x.float()
    # ModelSlim QuaRot exports keep key/gate in the original basis, but
    # already rotate value. Undo the rotation only for the gate's query.
    h = residual if gate_basis is None else residual @ gate_basis.T
    # Normalized per (token, hc copy) over dim, not jointly over the copies.
    rstd = torch.rsqrt(h.square().mean(-1) + eps) * torch.rsqrt(
        key.square().mean(-1) + eps
    )
    dot = (h * weight * key).sum(-1) * rstd * dim**-0.5
    # Signed square root before the sigmoid, matching the training kernel.
    magnitude = dot.abs().clamp_min(clamp_value).sqrt()
    if dot.device.type == "npu":
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

        # A3 reads the FP32 sign bit during graph capture, including for -0.
        negative = dot < 0 if is_npu_arch35() else dot.view(torch.int32) < 0
        signed_root = torch.where(negative, -magnitude, magnitude)
    else:
        signed_root = torch.copysign(magnitude, dot)
    gate = torch.sigmoid(signed_root)
    out = (residual + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(x.dtype)
    if input_ids is not None:
        out = torch.where((input_ids == image_token_id)[:, None, None], x, out)
    return out


class _EngramSplit(IntEnum):
    ROW = 0
    COL_GATHER = 1
    COL_A2A = 2


# Measured on H20-3e TP4 with CUDA graphs, one Engram call: the replicated wkv
# (N 25600, K 6144) costs ~105 us at any M <= 64, so the row split pays from 65 rows.
_ROW_SPLIT_MIN_ROWS = 65
# Same setup: the column modes beat the row split at 6-384 rows, and the all-to-all
# variant beats the all-gather one from 66 rows (not at 48).
_COL_SPLIT_A2A_MIN_ROWS = 64
# Largest row count measured: 384.
_COL_SPLIT_MAX_ROWS = 512


def _pad_rows(t: torch.Tensor, rows: int) -> torch.Tensor:
    if t.shape[0] == rows:
        return t
    return torch.cat([t, t.new_zeros(rows - t.shape[0], *t.shape[1:])])


@functools.cache
def _warn_split_off(reason: str) -> None:
    logger.warning("Engram TP split off: %s", reason)


def _tp_split_on(*, tp_size: int, attn_dp_size: int) -> bool:
    """DeepSeek-V4.1 SM90 mix decode: TP ranks that hold the same decode/verify rows
    split the Engram lookup, wkv and gate over rows or wkv columns."""
    if not (dsv41_sm90_on("mix_decode") and dsv41_sm90_role() == "mix"):
        return False
    if tp_size == 1 or attn_dp_size > 1:
        return False
    from sglang.srt.layers.deep_gemm_wrapper.compile_utils import (
        all_m_precompile_enabled,
    )

    if all_m_precompile_enabled():
        # The all-M precompile holds a cross-rank compile lock while a split rank
        # can already wait in a collective that the compiling rank never reaches.
        if get_parallel().tp_rank == 0:
            _warn_split_off("the all-M DeepGEMM precompile is on")
        return False
    return True


def _wkv_splits_bitwise(wkv: ReplicatedLinear, world: int) -> bool:
    """Whether every wkv output element depends only on its row and its column at
    every row count, for the full weight and for each N / world row slice of the
    weight and its scales: SM90 block32 DeepGEMM, or a route with its bits."""
    from sglang.srt.layers import deep_gemm_wrapper
    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
    from sglang.srt.layers.quantization.fp8_block32_sm90 import keeps_deepgemm_bits
    from sglang.srt.layers.quantization.fp8_utils import (
        deepgemm_w8a8_block_fp8_linear_with_fallback,
    )

    method = wkv.quant_method
    if not (
        isinstance(method, Fp8LinearMethod)
        and method.block_quant
        and method.weight_block_size == [32, 32]
        and not (method.use_marlin or method.use_mxfp8 or method.block_fp8_as_mxfp8)
        and wkv.bias is None
    ):
        return False
    linear = method.w8a8_block_fp8_linear
    if not (
        isinstance(linear, functools.partial)
        and linear.func is deepgemm_w8a8_block_fp8_linear_with_fallback
    ):
        return False
    weight, scale = wkv.weight, wkv.weight_scale_inv
    n, k = weight.shape
    if not (
        n % (32 * world) == 0
        and k % 32 == 0
        and weight.dtype == torch.float8_e4m3fn
        and weight.is_contiguous()
        # 32x32 blocks: row-major [N / 32, K / 32] fp32 scales.
        and scale.dtype == torch.float32
        and tuple(scale.shape) == (n // 32, k // 32)
        and scale.is_contiguous()
    ):
        return False
    routes = linear.keywords.get("block32_routes")
    if routes is None:
        # UE8M0 DeepGEMM moves non-power-of-two block32 scales to Triton.
        return not deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
    return all(
        keeps_deepgemm_bits(routes=routes, n=cols, k=k) for cols in {n, n // world}
    )


class Engram(nn.Module):
    def __init__(
        self,
        config,
        layer_id: int,
        layout: EngramLayout,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        *,
        image_token_id: Optional[int] = None,
    ):
        super().__init__()
        self.layer_hash_index = layout.layer_ids.index(layer_id)
        self.image_token_id = image_token_id
        self.eps = config.rms_norm_eps
        self.clamp_value = 1e-6
        dim, hc_mult = config.hidden_size, config.hc_mult
        storage = None
        # Select the INT8 layout only when the checkpoint declares it.
        if is_npu() and quant_config is not None:
            storage = (
                getattr(quant_config, "quant_description", {})
                .get("optional", {})
                .get("embedding_storage", {})
                .get("modules", {})
                .get(f"layers.{layer_id}.engram.embed")
            )
        self.embed = EngramEmbedding(
            layout.num_embeddings[self.layer_hash_index],
            layout.head_dim,
            layer_id,
            column_bounds=layout.column_bounds(self.layer_hash_index),
            mxfp4=_engram_table_is_mxfp4(config),
            layout=layout,
            storage=storage,
        )
        n_hash_cols = (layout.max_ngram_size - 1) * layout.n_heads
        self.wkv = ReplicatedLinear(
            n_hash_cols * layout.head_dim,
            dim * (hc_mult + 1),
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wkv", prefix),
        )
        self.q_weight = nn.Parameter(torch.ones(hc_mult, dim), requires_grad=False)
        self.k_weight = nn.Parameter(torch.ones(hc_mult, dim), requires_grad=False)
        self.tp_split = _tp_split_on(
            tp_size=get_parallel().tp_size, attn_dp_size=get_parallel().attn_dp_size
        )
        # Resolved on first use, once wkv is loaded and processed.
        self._row_split_ok: Optional[bool] = None
        self._col_split_ok: Optional[bool] = None

    def forward(
        self,
        x: torch.Tensor,
        hash_ids: torch.Tensor,
        forward_batch: Optional[ForwardBatch] = None,
        *,
        input_ids: torch.Tensor,
        cp_all_tokens: bool = False,
        gate_basis: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """x [T, hc_mult, dim]; hash_ids [T, n_hash_cols] and input_ids [T] for this
        layer."""
        if self.tp_split and not cp_all_tokens:
            mode = self._split_mode(x, forward_batch)
            if mode is not None:
                return self._forward_split(x, hash_ids, input_ids=input_ids, mode=mode)
        # The lookup runs first even for an idle DP-attention batch: under DP
        # attention it is a collective every rank has to join.
        if (
            self.embed.staged_by_scheduler
            and forward_batch is not None
            and forward_batch.forward_mode.is_extend_without_speculative()
            and is_in_breakable_cuda_graph()
        ):
            # Every replay stages new rows, so the lookup runs between segments.
            emb = self.embed.new_rows(hash_ids)
            _bcg_engram_embed(self, hash_ids, cp_all_tokens, emb)
        else:
            emb = self.embed_rows(hash_ids, forward_batch, cp_all_tokens)
        if x.shape[0] == 0:
            # Nothing to gate, and the MXFP8 quantize behind wkv rejects an
            # empty M.
            return x
        return self.gate(
            x,
            self.project(emb),
            input_ids=input_ids,
            gate_basis=gate_basis,
        )

    @functools.cached_property
    def can_hoist_decode_projection(self) -> bool:
        from sglang.srt.layers.deep_gemm_wrapper.compile_utils import (
            all_m_precompile_enabled,
        )

        # Only local lookups: DP ranks can have different forward modes or
        # empty batches. Keep every sharded lookup at its usual collective.
        return (
            not self.tp_split
            and not all_m_precompile_enabled()
            and self.embed._offload_backend is None
            and (
                self.embed.tp_size == 1
                or self.embed.peer is not None
                or self.embed._shared
            )
            and _wkv_splits_bitwise(self.wkv, 1)
        )

    def project(self, emb: torch.Tensor) -> torch.Tensor:
        """[T, (hc_mult + 1) * dim] keys and shared value of looked-up rows [T, cols, head_dim]."""
        kv, _ = self.wkv(emb.flatten(-2))
        return kv

    def gate(
        self,
        x: torch.Tensor,
        kv: torch.Tensor,
        *,
        input_ids: torch.Tensor,
        gate_basis: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        image_ids = input_ids if self.image_token_id is not None else None
        return engram_gate(
            x,
            kv,
            self.q_weight,
            self.k_weight,
            self.eps,
            self.clamp_value,
            image_ids,
            self.image_token_id,
            gate_basis,
        )

    def embed_rows(
        self,
        hash_ids: torch.Tensor,
        forward_batch: Optional[ForwardBatch],
        cp_all_tokens: bool,
    ) -> torch.Tensor:
        """The rows the scheduler staged for this batch, else the table lookup."""
        staged = None if forward_batch is None else forward_batch.engram_staged_rows
        staged_entry = None if staged is None else staged.get(self.layer_hash_index)
        if staged_entry is not None:
            rows = self.embed.dequant_staged(*staged_entry, hash_ids.shape)
            if envs.SGLANG_DEBUG_ENGRAM_STAGING.get():
                self._check_staged(rows, hash_ids, forward_batch, cp_all_tokens)
            return rows
        return self.embed(hash_ids, forward_batch, cp_all_tokens=cp_all_tokens)

    def forward_row_slice(
        self,
        x: torch.Tensor,
        hash_ids: torch.Tensor,
        *,
        start: int,
        chunk: int,
        world: int,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        """x [chunk, hc_mult, dim] is rows [start, start + chunk) of a TP decode/verify
        batch whose hash_ids [rows, cols] and input_ids [rows] every TP rank holds (no
        DP attention); rows past the batch are padding, returned unchanged. Bitwise
        forward() on those rows; a collective over the TP group."""
        rows = hash_ids.shape[0]
        local_rows = max(0, min(chunk, rows - start))
        if self._wkv_split_ok(columns=False):
            emb = self.embed.lookup_row_slice(
                hash_ids, chunk=chunk, start=start, world=world
            )
            kv = self.wkv(emb[:local_rows].flatten(-2))[0] if local_rows else None
        else:
            # wkv may round a row differently at another M: project every row.
            kv, _ = self.wkv(self.embed(hash_ids).flatten(-2))
            kv = kv[start : start + local_rows]
        if local_rows == 0:
            return x
        image_ids = None
        if self.image_token_id is not None:
            image_ids = input_ids[start : start + local_rows]
        gated = engram_gate(
            x[:local_rows],
            kv,
            self.q_weight,
            self.k_weight,
            self.eps,
            self.clamp_value,
            image_ids,
            self.image_token_id,
        )
        if local_rows == chunk:
            return gated
        return torch.cat([gated, x[local_rows:]])

    def _wkv_split_ok(self, *, columns: bool) -> bool:
        if self._row_split_ok is None:
            # Also the fused gate kernels' conditions, so both paths run them.
            gate_ok = all(
                w.dtype in (torch.bfloat16, torch.float32) and w.is_contiguous()
                for w in (self.q_weight, self.k_weight)
            )
            tp_size = self.embed.tp_size
            self._row_split_ok = gate_ok and _wkv_splits_bitwise(self.wkv, 1)
            self._col_split_ok = gate_ok and _wkv_splits_bitwise(self.wkv, tp_size)
            if not self._col_split_ok and get_parallel().tp_rank == 0:
                _warn_split_off(
                    f"wkv is not a column-splittable SM90 block32 linear over {tp_size} "
                    f"ranks (row split: {self._row_split_ok})"
                )
        return self._col_split_ok if columns else self._row_split_ok

    def _split_mode(
        self, x: torch.Tensor, forward_batch: Optional[ForwardBatch]
    ) -> Optional[_EngramSplit]:
        """Decode/verify rows (every TP rank holds them all) the fused gate kernels
        take; None keeps the replicated path."""
        rows = x.shape[0]
        if not (
            forward_batch is not None
            and (
                forward_batch.forward_mode.is_decode()
                or forward_batch.forward_mode.is_target_verify()
            )
            and rows > 0
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
        ):
            return None
        if rows <= _COL_SPLIT_MAX_ROWS and self._wkv_split_ok(columns=True):
            if rows < _COL_SPLIT_A2A_MIN_ROWS:
                return _EngramSplit.COL_GATHER
            return _EngramSplit.COL_A2A
        if rows >= _ROW_SPLIT_MIN_ROWS and self._wkv_split_ok(columns=False):
            return _EngramSplit.ROW
        return None

    def _forward_split(
        self,
        x: torch.Tensor,
        hash_ids: torch.Tensor,
        *,
        input_ids: torch.Tensor,
        mode: _EngramSplit,
    ) -> torch.Tensor:
        """Bitwise forward() with the lookup, wkv and gate split over the TP group.

        ROW: rank r looks up and projects rows [r * chunk, +chunk) with all wkv
        columns. COL_*: every rank looks up all rows and projects them with its
        N / tp wkv columns; COL_GATHER all-gathers those columns, COL_A2A trades
        them for this rank's rows. ROW and COL_A2A gate their rows and one
        all-gather of [value | fp32 gates] rows lets every rank gate all rows.
        """
        tp = get_parallel().tp_group
        rows = x.shape[0]
        world, rank = tp.world_size, tp.rank_in_group
        image_ids = input_ids if self.image_token_id is not None else None
        if mode == _EngramSplit.COL_GATHER:
            cols = self._wkv_columns(
                self.embed(hash_ids).flatten(-2), rank=rank, world=world
            )
            kv = cols.new_empty(world, rows, cols.shape[1])
            tp.all_gather_into_tensor(kv.view(world * rows, -1), cols)
            packed = self._pack(x, kv, start=0, rows=rows, chunk=rows)
        else:
            chunk = -(-rows // world)
            start = rank * chunk
            local_rows = max(0, min(chunk, rows - start))
            if mode == _EngramSplit.ROW:
                emb = self.embed.lookup_row_slice(
                    hash_ids, chunk=chunk, start=start, world=world
                )
                kv = self.wkv(emb[:local_rows].flatten(-2))[0] if local_rows else None
            else:
                emb = self.embed(_pad_rows(hash_ids, chunk * world))
                cols = self._wkv_columns(emb.flatten(-2), rank=rank, world=world)
                kv = cols.new_empty(world, chunk, cols.shape[1])
                tp.all_to_all_single(kv.view(-1), cols.view(-1))
            local = self._pack(x, kv, start=start, rows=local_rows, chunk=chunk)
            packed = x.new_empty(chunk * world, local.shape[1])
            tp.all_gather_into_tensor(packed, local)
            packed = packed[:rows]
        return fused_engram_gate_apply(
            x=x, packed=packed, input_ids=image_ids, image_token_id=self.image_token_id
        )

    def _pack(
        self,
        x: torch.Tensor,
        kv: Optional[torch.Tensor],
        *,
        start: int,
        rows: int,
        chunk: int,
    ) -> torch.Tensor:
        """Packed [value | fp32 gates] rows for x rows [start, start + rows) from kv's
        first ``rows`` rows, padded to ``chunk`` rows."""
        hc, dim = x.shape[1:]
        # The lookup and wkv are bf16 like x, so the fp32 gates ride in x's dtype.
        packed = x.new_empty(
            chunk, engram_gate_pack_width(hc=hc, dim=dim, dtype=x.dtype)
        )
        if rows:
            fused_engram_gate_pack(
                x=x[start : start + rows],
                kv=kv,
                q_weight=self.q_weight,
                k_weight=self.k_weight,
                eps=self.eps,
                clamp_value=self.clamp_value,
                out=packed[:rows],
            )
        return packed

    def _wkv_columns(
        self, emb_flat: torch.Tensor, *, rank: int, world: int
    ) -> torch.Tensor:
        """wkv output columns [rank * N / world, +N / world) for every row: the same
        block32 linear on the matching rows of the weight and its scales."""
        method = self.wkv.quant_method
        cols = self.wkv.weight.shape[0] // world
        block_n = method.weight_block_size[0]
        return method.w8a8_block_fp8_linear(
            input=emb_flat,
            weight=self.wkv.weight.narrow(0, rank * cols, cols),
            block_size=method.weight_block_size,
            weight_scale=self.wkv.weight_scale_inv.narrow(
                0, rank * cols // block_n, cols // block_n
            ),
            input_scale=None,
            bias=None,
        )

    def _check_staged(self, rows, hash_ids, forward_batch, cp_all_tokens) -> None:
        """Debug: the staged rows against the table lookup of the forward's hash ids."""
        ref = self.embed(hash_ids, forward_batch, cp_all_tokens=cp_all_tokens)
        bad = int(
            (rows.view(torch.int16) != ref.view(torch.int16)).any(-1).any(-1).sum()
        )
        log = logger.warning if bad else logger.info
        log(
            "engram staging check, layer %d: %d of %d rows differ",
            self.layer_hash_index,
            bad,
            hash_ids.shape[0],
        )


@eager_on_graph
def _bcg_engram_embed(
    engram: Engram, hash_ids: torch.Tensor, cp_all_tokens: bool, out: torch.Tensor
) -> None:
    # A replay builds a fresh batch; the capture-time one stages no rows.
    forward_batch = get_tc_piecewise_forward_context().forward_batch
    out.copy_(engram.embed_rows(hash_ids, forward_batch, cp_all_tokens))
