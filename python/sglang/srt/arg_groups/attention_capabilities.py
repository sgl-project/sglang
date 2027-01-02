"""What a resolved attention backend *name* can run, for the resolution passes.

The backend objects are built on the model runner, after ``ServerArgs`` has
resolved, so a resolution pass only sees the name a backend will be built from.
The tables here are that name -> capability mapping, and each entry points at
the kernel code that decides it. Keep them in sync with the backends.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    use_mla_backend,
)

# Backends that can carry a speculative verify tree on a paged pool.
PAGED_TREE_VERIFY_BACKENDS: Sequence[str] = ("flashinfer", "fa3", "triton", "intel_xpu")

# The subset `_handle_ngram` is stable on.
NGRAM_PAGED_TREE_VERIFY_BACKENDS: Sequence[str] = ("flashinfer", "intel_xpu")

# Backends whose extend path cannot run TARGET_VERIFY. torch_native runs plain
# SDPA over `extend_prefix_lens` (torch_native_backend.py:_run_sdpa_forward_extend),
# which TARGET_VERIFY leaves unset.
TARGET_VERIFY_INCAPABLE_BACKENDS: Sequence[str] = ("torch_native",)


def target_verify_backend_of(view: Any) -> str:
    """The backend that runs TARGET_VERIFY: the decode backend when
    `speculative_attention_mode` is "decode", else the prefill backend."""
    prefill_backend, decode_backend = attention_backends_of(view)
    if getattr(view, "speculative_attention_mode", "prefill") == "decode":
        return decode_backend
    return prefill_backend


def supports_paged_tree_verify(view: Any, backend: str, allowed: Sequence[str]) -> bool:
    """Whether `backend` can carry a tree verify mask, given it is in `allowed`.

    FlashInfer's MHA paged wrapper materialises the tree's custom mask
    (flashinfer_backend.py: `custom_mask_buf`). Its MLA paged wrapper
    (`BatchMLAPagedAttentionWrapper.plan` in flashinfer_mla_backend.py) takes
    no mask at all, so the tree mask is dropped and a candidate can attend to
    an earlier sibling. "flashinfer" therefore only serves a tree on MHA
    models, at any page size.
    """
    if backend not in allowed:
        return False
    return not (backend == "flashinfer" and use_mla_backend(view))


def supports_target_verify(backend: str) -> bool:
    return backend not in TARGET_VERIFY_INCAPABLE_BACKENDS
