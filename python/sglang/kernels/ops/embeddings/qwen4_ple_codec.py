"""JIT entry points of the PLE pair-slot codec (``elementwise/qwen4_ple_codec.cuh``).

Used by ``srt/models/qwen4_exp_ple_codec.py``: ``hist`` / ``measure`` / ``encode`` build the compressed
table once at load time, ``gather`` replaces the host-table gather on the forward path.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _module() -> Module:
    return load_jit(
        "qwen4_ple_codec",
        cuda_files=["elementwise/qwen4_ple_codec.cuh"],
        cuda_wrappers=[
            ("gather", "&Qwen4PleCodec::gather"),
            ("hist", "&Qwen4PleCodec::hist"),
            ("measure", "&Qwen4PleCodec::measure"),
            ("encode", "&Qwen4PleCodec::encode"),
        ],
    )


def prebuild() -> None:
    _module()


def _stream(t: torch.Tensor) -> int:
    return torch.cuda.current_stream(t.device).cuda_stream


def gather(
    *,
    slots_ptr: int,
    spill_ptr: int,
    ids: torch.Tensor,
    out: torch.Tensor,
    lut: torch.Tensor,
    vocab_start: int,
    vocab_end: int,
    slot_words: int,
    lmax: int,
    ctas: int,
    warps: int,
    pdl: bool,
) -> None:
    """out[i] = bf16(table[ids[i] - vocab_start]), zero outside the shard; ids int64 [n], out bf16 [n, 160]."""
    _module().gather(
        slots_ptr, spill_ptr, ids, out, lut, vocab_start, vocab_end, slot_words, lmax, ctas, warps, pdl,
        _stream(ids),
    )


def hist(src: torch.Tensor, counts: torch.Tensor) -> None:
    """counts[b] += occurrences of byte b in src (uint8, CUDA, 16-byte multiple); counts int64 [256]."""
    _module().hist(src, counts, _stream(src))


def measure(rows: torch.Tensor, code_len: torch.Tensor, slot_bytes: int, fits: torch.Tensor, stats: torch.Tensor) -> None:
    """fits[p] = pair p of rows [R, 160] uint8 fits a slot_bytes slot; stats int64 [2] += (code bits, max row bits)."""
    _module().measure(rows, code_len, slot_bytes, fits, stats, _stream(rows))


def encode(rows: torch.Tensor, code_len: torch.Tensor, spill_idx: torch.Tensor, out: torch.Tensor) -> None:
    """out [P, slot_words] int32 = slots of rows [R, 160] uint8; spill_idx int32 [P] (-1: coded)."""
    _module().encode(rows, code_len, spill_idx, out, _stream(rows))
