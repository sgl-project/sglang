"""One target sample per EAGLE chain verify row from top-p(softmax(logits / T)).

A single cluster kernel (``sampling/verify_topp_chain.cuh``) replaces the softmax,
top-p renorm and tree-sampling kernels of the sampled verify. Its reductions have a
fixed order and its coins come from Philox keyed by a caller-supplied key and a
device step counter, so equal logits and keys give equal tokens on every rank,
eagerly and under CUDA-graph replay.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

# kCluster of the kernel; tokens per row = CLUSTER * threads * items.
CLUSTER = 8
THREADS = 1024
MAX_ITEMS = 32
MAX_VOCAB = CLUSTER * THREADS * MAX_ITEMS
# gridDim.y bound of the launch.
MAX_ROWS = 65535
# StateSlot of the kernel: step, arrive, rows with > 1 round, rows at the round cap.
STATE_SLOTS = 4
# kMaxRounds of the kernel: rows past it take the raw-logit argmax.
MAX_ROUNDS = 32
# The kernel takes the key as int64.
KEY_MASK = (1 << 63) - 1

# Per device: the persistent coin-stream state. Never replaced: captured graphs hold it.
_STATES: Dict[int, torch.Tensor] = {}


@cache_once
def _module(threads: int, items: int, argmax: bool, use_pdl: bool) -> Module:
    args = make_cpp_args(threads, items, argmax, use_pdl)
    return load_jit(
        "sampling_verify_topp_chain",
        *args,
        cuda_files=["sampling/verify_topp_chain.cuh"],
        cuda_wrappers=[("run", f"verify_topp_chain_sample<{args}>")],
    )


@cache_once
def platform_supported() -> bool:
    """Whether this process's GPU meets the kernel's registered capability (SM90+);
    a direct call does not check it."""
    from sglang.kernels.selector import select_kernel
    from sglang.kernels.spec import PlatformInfo

    spec = select_kernel("sampling.verify_topp_chain")
    return spec.is_available(PlatformInfo.detect())


def items_for(vocab: int, threads: int = THREADS) -> int:
    return -(-vocab // (CLUSTER * threads))


def new_state(device: torch.device) -> torch.Tensor:
    return torch.zeros((STATE_SLOTS,), dtype=torch.int64, device=device)


def state_for(device: torch.device) -> Optional[torch.Tensor]:
    """The device's persistent state, created on first use outside graph capture
    (None when the first use is under capture)."""
    index = device.index if device.index is not None else torch.cuda.current_device()
    state = _STATES.get(index)
    if state is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        state = _STATES[index] = new_state(torch.device("cuda", index))
    return state


def existing_state(device: torch.device) -> Optional[torch.Tensor]:
    index = device.index if device.index is not None else torch.cuda.current_device()
    return _STATES.get(index)


def verify_topp_chain_sample(
    logits: torch.Tensor,
    temperatures: torch.Tensor,
    top_ps: Optional[torch.Tensor],
    num_draft: int,
    key: int,
    *,
    want_argmax: bool,
    state: torch.Tensor,
    threads: int = THREADS,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    """Sample every verify row of ``logits`` [bs * num_draft, vocab] fp32.

    temperatures [bs, 1] fp32; top_ps [bs] fp32 or None (top_p = 1); key in
    [0, 2^63); state from ``new_state`` / ``state_for``, advanced once per call.
    Returns tokens [rows] int32 and, with want_argmax, the raw-logit argmax [rows].
    """
    rows, vocab = logits.shape
    items = items_for(vocab, threads)
    assert items <= MAX_ITEMS, f"vocab {vocab} exceeds {MAX_VOCAB}"
    assert 0 <= key <= KEY_MASK, f"key {key} is not in [0, 2^63)"
    module = _module(threads, items, want_argmax, is_arch_support_pdl())
    tokens = torch.empty((rows,), dtype=torch.int32, device=logits.device)
    argmax = (
        torch.empty((rows,), dtype=torch.int32, device=logits.device)
        if want_argmax
        else None
    )
    module.run(
        logits,
        temperatures,
        # Unread without top_p; any fp32 tensor on the device satisfies the binding.
        top_ps if top_ps is not None else temperatures,
        tokens,
        argmax if argmax is not None else tokens,
        state,
        num_draft,
        int(top_ps is not None),
        key,
    )
    return tokens, argmax
