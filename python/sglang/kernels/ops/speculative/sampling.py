from __future__ import annotations

import math
from typing import TYPE_CHECKING

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.kernel_api_logging import debug_kernel_api

if TYPE_CHECKING:
    import torch
    from tvm_ffi.module import Module


@cache_once
def _jit_sampling_module(vec_size: int, deterministic: bool) -> Module:
    deterministic_cpp = "true" if deterministic else "false"
    return load_jit(
        "speculative_sampling",
        vec_size,
        deterministic,
        cuda_files=["speculative/sampling.cuh"],
        cuda_wrappers=[
            (
                "sample",
                f"tree_speculative_sampling_target_only<{vec_size}, {deterministic_cpp}>",
            ),
        ],
        extra_dependencies=["flashinfer"],
    )


@debug_kernel_api
def tree_speculative_sampling_target_only(
    predicts: torch.Tensor,  # mutable
    accept_index: torch.Tensor,  # mutable
    accept_token_num: torch.Tensor,  # mutable
    candidates: torch.Tensor,
    retrive_index: torch.Tensor,
    retrive_next_token: torch.Tensor,
    retrive_next_sibling: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_samples_for_final_sampling: torch.Tensor,
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
    threshold_single: float = 1.0,
    threshold_acc: float = 1.0,
    deterministic: bool = True,
) -> None:
    vec_size = math.gcd(4, target_probs.shape[-1])
    module = _jit_sampling_module(vec_size, deterministic)
    module.sample(
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        retrive_index,
        retrive_next_token,
        retrive_next_sibling,
        uniform_samples,
        uniform_samples_for_final_sampling,
        target_probs,
        draft_probs,
        threshold_single,
        threshold_acc,
    )


# Final-sample chunks (1024 * vec_size elements each) one CTA of the chunk-sum kernel reduces.
# Arbitrary first choice; tune.
_CHUNKS_PER_CTA = 2


@cache_once
def _jit_sampling_multi_cta_module(vec_size: int, deterministic: bool) -> Module:
    deterministic_cpp = "true" if deterministic else "false"
    return load_jit(
        "speculative_sampling_multi_cta",
        vec_size,
        deterministic,
        _CHUNKS_PER_CTA,
        cuda_files=["speculative/sampling_multi_cta.cuh"],
        cuda_wrappers=[
            (
                "sample",
                f"tree_speculative_sampling_target_only_multi_cta<{vec_size}, "
                f"{deterministic_cpp}, {_CHUNKS_PER_CTA}>",
            ),
        ],
        extra_dependencies=["flashinfer"],
    )


@debug_kernel_api
def tree_speculative_sampling_target_only_multi_cta(
    predicts: torch.Tensor,  # mutable
    accept_index: torch.Tensor,  # mutable
    accept_token_num: torch.Tensor,  # mutable
    candidates: torch.Tensor,
    retrive_index: torch.Tensor,
    retrive_next_token: torch.Tensor,
    retrive_next_sibling: torch.Tensor,
    uniform_samples: torch.Tensor,
    uniform_samples_for_final_sampling: torch.Tensor,
    target_probs: torch.Tensor,
    draft_probs: torch.Tensor,
    threshold_single: float = 1.0,
    threshold_acc: float = 1.0,
    deterministic: bool = True,
) -> None:
    """``tree_speculative_sampling_target_only``, bit for bit (same operands, outputs and
    draft_probs writes), with the final sample split into a chunk-sum kernel over
    (chunks, requests) CTAs and a per-request select instead of two passes over the row
    in one CTA. CUDA only; fp32 probs, int64 tree tensors, as the single-CTA op."""
    vec_size = math.gcd(4, target_probs.shape[-1])
    module = _jit_sampling_multi_cta_module(vec_size, deterministic)
    module.sample(
        predicts,
        accept_index,
        accept_token_num,
        candidates,
        retrive_index,
        retrive_next_token,
        retrive_next_sibling,
        uniform_samples,
        uniform_samples_for_final_sampling,
        target_probs,
        draft_probs,
        threshold_single,
        threshold_acc,
    )
