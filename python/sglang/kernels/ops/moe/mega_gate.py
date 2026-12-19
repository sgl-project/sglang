from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    device_guard,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.srt.environ import envs

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_LOW_M_MAX_TOKENS, _MAX_TOKENS, _HIDDEN_SIZE = 192, 1024, 5120
_SUPPORTED_EXPERTS = (128, 384)
_DEFAULT_WORKSPACE_ELEMS = 1024 * 6 * 384
_SCORE_BARRIER_ELEMS = 32 * 16
_LOGITS_CACHE: dict[int, torch.Tensor] = {}
_BARRIER_CACHE: dict[int, torch.Tensor] = {}


@cache_once
def _jit_sm103_fast_mega_gate() -> Module:
    args = make_cpp_args(is_arch_support_pdl())
    return load_jit(
        "fast_mega_gate_sm103",
        *args,
        cuda_files=["moe/fast_mega_gate_sm103.cuh"],
        cuda_wrappers=[("run", f"FastMegaGateSM103Kernel<{args}>::run")],
        extra_cuda_cflags=["--use_fast_math"],
        cuda_arch_policy="specific",
    )


def _umma_splits(num_experts: int, num_tokens: int) -> int:
    if num_experts == 384:
        if num_tokens <= 384:
            return 8
        if num_tokens <= 512:
            return 6
        if num_tokens <= 768:
            return 8
        if num_tokens <= 960:
            return 5
        return 6
    if num_tokens <= 512:
        return 10
    return 16


def _get_logits_workspace(
    device: torch.device, num_tokens: int, num_experts: int, is_low_m: bool
) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    need = (
        num_tokens * num_experts
        if is_low_m
        else num_tokens * _umma_splits(num_experts, num_tokens) * num_experts
    )
    buf = _LOGITS_CACHE.get(dev_idx)
    if buf is None or buf.numel() < need:
        capturing = torch.cuda.is_current_stream_capturing()
        elems = need if capturing else max(need, _DEFAULT_WORKSPACE_ELEMS)
        new_buf = torch.empty((elems,), dtype=torch.float32, device=device)
        if capturing:
            return new_buf.view(num_tokens, num_experts) if is_low_m else new_buf
        buf = _LOGITS_CACHE[dev_idx] = new_buf
    view = buf[:need]
    return view.view(num_tokens, num_experts) if is_low_m else view


def _get_score_barriers(device: torch.device) -> torch.Tensor:
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _BARRIER_CACHE.get(dev_idx)
    if buf is None:
        new_buf = torch.zeros(
            (_SCORE_BARRIER_ELEMS,), dtype=torch.int64, device=device
        )
        if torch.cuda.is_current_stream_capturing():
            return new_buf
        buf = _BARRIER_CACHE[dev_idx] = new_buf
    return buf


def _as_contig_fp32(t: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    if t is not None and (
        t.dtype != torch.float32 or not t.is_contiguous() or t.data_ptr() % 16 != 0
    ):
        return t.float().contiguous()
    return t


def _ok(
    t: Optional[torch.Tensor],
    dev: torch.device,
    shape: tuple[int, ...],
    dtypes: tuple[torch.dtype, ...],
    align: int = 1,
) -> bool:
    return t is None or (
        t.device == dev
        and t.dim() == len(shape)
        and all(d > 0 if s < 0 else d == s for d, s in zip(t.shape, shape))
        and t.dtype in dtypes
        and t.is_contiguous()
        and t.data_ptr() % align == 0
    )


def bf16_mega_gate(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    top_k: int,
    *,
    routed_scaling_factor: float,
    ep_rank: int,
    bias: Optional[torch.Tensor] = None,
    image_bias: Optional[torch.Tensor] = None,
    image_token_mask: Optional[torch.Tensor] = None,
    valid_token_mask: Optional[torch.Tensor] = None,
    hash_topk_ids: Optional[torch.Tensor] = None,
    to_physical_map: Optional[torch.Tensor] = None,
    logical_count: Optional[torch.Tensor] = None,
    out: Optional[tuple[torch.Tensor, torch.Tensor]] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if out is None:
        ids = torch.empty(
            (hidden_states.shape[0], top_k),
            dtype=torch.int64,
            device=hidden_states.device,
        )
        weights = torch.empty_like(ids, dtype=torch.float32)
    else:
        ids, weights = out

    dev, pm = hidden_states.device, to_physical_map
    e = weight.shape[0] if weight.dim() == 2 else 0
    if (
        envs.SGLANG_OPT_SM103_FAST_MEGA_GATE.get()
        and current_arch().is_sm(10, 3)
        and hash_topk_ids is None
        and ep_rank >= 0
        and e in _SUPPORTED_EXPERTS
        and top_k in ((6, 8) if e == 384 else (3, 6, 8))
        and hidden_states.is_cuda
        and hidden_states.dim() == 2
        and 0 < (m := hidden_states.shape[0]) <= _MAX_TOKENS
        and hidden_states.shape[1] == _HIDDEN_SIZE
        and hidden_states.dtype == torch.bfloat16
        and hidden_states.stride(1) == 1
        and hidden_states.data_ptr() % 32 == 0
        and (m == 1 or hidden_states.stride(0) % 16 == 0)
        and _ok(weight, dev, (e, _HIDDEN_SIZE), (torch.bfloat16,), 32)
        and _ok(ids, dev, (m, top_k), (torch.int64,))
        and _ok(weights, dev, (m, top_k), (torch.float32,))
        and _ok(image_token_mask, dev, (m,), (torch.bool,))
        and _ok(valid_token_mask, dev, (m,), (torch.bool,))
        and _ok(logical_count, dev, (e,), (torch.int32,))
        and all(
            t is None or (t.device == dev and t.shape == (e,) and t.is_floating_point())
            for t in (bias, image_bias)
        )
        and _ok(pm, dev, (e, -1), (torch.int32, torch.int64))
    ):
        is_low_m = e == 384 and m <= _LOW_M_MAX_TOKENS
        logits = _get_logits_workspace(dev, m, e, is_low_m)
        score_barriers = None if is_low_m else _get_score_barriers(dev)
        with device_guard(hidden_states):
            _jit_sm103_fast_mega_gate().run(
                hidden_states,
                weight,
                logits,
                score_barriers,
                _as_contig_fp32(bias),
                _as_contig_fp32(image_bias),
                image_token_mask,
                valid_token_mask,
                pm,
                logical_count,
                ids,
                weights,
                int(ep_rank),
                float(routed_scaling_factor),
            )
        return weights, ids

    import deep_gemm

    deep_gemm.bf16_mega_gate(
        hidden_states,
        weight,
        top_k,
        use_shared_as_routed=False,
        num_shared_experts=0,
        routed_scaling_factor=routed_scaling_factor,
        ep_rank=ep_rank,
        scoring_func="sqrtsoftplus",
        mask=valid_token_mask,
        bias=bias,
        image_bias=image_bias,
        image_token_mask=image_token_mask,
        fix_routing_mask=(
            torch.ones_like(ids[:, 0], dtype=torch.bool)
            if hash_topk_ids is not None
            else None
        ),
        unmapped_topk_idx=hash_topk_ids,
        to_physical_map=to_physical_map,
        logical_count=logical_count,
        out=(ids, weights),
    )
    return weights, ids
