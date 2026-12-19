"""Which top-p / top-k renorm variant runs.

The fast flashinfer kernels pool partial sums with float atomics, so TP ranks
can disagree in the last bits on identical logits; a shared sampling coin that
lands in that gap commits different tokens on different ranks and the ranks
later wedge in a collective. The deterministic variants (flashinfer
``is_deterministic=True``: integer-histogram AIR top-p, fixed-point sum radix
top-k) close that, at no measurable end-to-end cost. Policy: deterministic
whenever more than one rank samples the same batch, on every path (plain
sampler and speculative verify alike), and under
--enable-deterministic-inference; fast where each rank samples a batch of its
own (a single rank, or attention DP with one attention TP and CP rank per DP
group), since there is nobody to agree with.

The fast kernels come from the per-platform table in
``sglang.kernels.ops.sampling.renorm``; this module keeps that table's
contract (a name is ``None`` where the platform has no kernel).
"""

from __future__ import annotations

import inspect
from typing import Callable, Optional, Union

import torch

from sglang._lazy_import import LazyImport
from sglang.kernels.ops.sampling import renorm as _platform
from sglang.kernels.ops.sampling import softmax as _sampling_softmax
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.utils.device import is_cuda

try:
    import flashinfer.sampling as _flashinfer_sampling
except ImportError:  # pragma: no cover - non-CUDA builds
    _flashinfer_sampling = None

_split_vocab_top_p_min_p_renorm_probs = LazyImport(
    "sglang.kernels.ops.sampling.split_vocab_top_p",
    "top_p_min_p_renorm_probs",
)
_split_vocab_softmax_top_p_min_p_renorm = LazyImport(
    "sglang.kernels.ops.sampling.split_vocab_top_p",
    "softmax_top_p_min_p_renorm",
)
_split_vocab_softmax_top_p_min_p_sample = LazyImport(
    "sglang.kernels.ops.sampling.split_vocab_top_p",
    "softmax_top_p_min_p_sample",
)
_split_vocab_warmup = LazyImport(
    "sglang.kernels.ops.sampling.split_vocab_top_p",
    "warmup_split_vocab_top_p",
)

_SPLIT_VOCAB_MIN_VOCAB = 4096
_SPLIT_VOCAB_GRAPH_DET_MAX_ROWS = 128
_SPLIT_VOCAB_EAGER_TOP_P_MIN_ROWS = 64
_SPLIT_VOCAB_EAGER_TOP_P_DET_MAX_ROWS = 160
_SPLIT_VOCAB_EAGER_MIN_P_MIN_ROWS = 32
_SPLIT_VOCAB_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_WARMED_SPLIT_VOCAB_KEYS: set[tuple] = set()


def _flashinfer_has_deterministic(name: str) -> bool:
    # top-p has had is_deterministic since 0.6.7; top-k only since
    # flashinfer-ai/flashinfer#4831 (0.7.x). sglang pins 0.7.2, but a deployment
    # on an older flashinfer must not fail at the first sampled request.
    if _flashinfer_sampling is None:
        return False
    fn = getattr(_flashinfer_sampling, name, None)
    return fn is not None and "is_deterministic" in inspect.signature(fn).parameters


_FI_TOP_P_DETERMINISTIC = _flashinfer_has_deterministic("top_p_renorm_probs")
_FI_TOP_K_DETERMINISTIC = _flashinfer_has_deterministic("top_k_renorm_probs")


def renorm_deterministic() -> bool:
    if get_exec().deterministic.enable_deterministic_inference:
        return True
    parallel = get_parallel()
    # Attention DP with one attention TP rank and no context parallel: every DP
    # rank samples only its own requests, so no two ranks share a batch.
    if (
        parallel.attn_dp_enabled
        and parallel.attn_tp_size == 1
        and parallel.attn_cp_size == 1
    ):
        return False
    # tp_size, not attn_tp_size: context-parallel ranks sample the same batch
    # too, and attn_tp_size divides them out.
    return parallel.tp_size > 1


def _can_use_split_vocab_tensor(x: torch.Tensor) -> bool:
    return (
        envs.SGLANG_ENABLE_SPLIT_VOCAB_TOP_P.get()
        and is_cuda()
        and x.is_cuda
        and x.ndim == 2
        and x.shape[0] > 0
        and x.shape[1] >= _SPLIT_VOCAB_MIN_VOCAB
        and x.dtype in _SPLIT_VOCAB_DTYPES
        and x.stride(-1) == 1
    )


def _split_vocab_key(
    x: torch.Tensor,
    *,
    from_logits: bool,
    has_temp_tensor: bool,
    has_top_p: bool,
    has_top_p_tensor: bool,
    has_min_p: bool,
    has_min_p_tensor: bool,
    for_sample: bool = False,
) -> tuple:
    return (
        x.device.index,
        x.dtype,
        x.stride(0) % 16 == 0,
        from_logits,
        has_temp_tensor if from_logits else False,
        has_top_p,
        has_top_p_tensor if has_top_p else False,
        has_min_p,
        has_min_p_tensor if has_min_p else False,
        for_sample,
    )


def warmup_split_vocab_top_p(
    device: Union[torch.device, str, int],
    vocab_size: int,
    dtypes: tuple[torch.dtype, ...] = (torch.float32, torch.bfloat16),
) -> None:
    """Pre-compile split-vocab Triton kernels during engine init when enabled.

    Strictly gated on ``SGLANG_ENABLE_SPLIT_VOCAB_TOP_P`` so the default path
    adds zero startup overhead.
    """
    if not envs.SGLANG_ENABLE_SPLIT_VOCAB_TOP_P.get() or not is_cuda():
        return
    if vocab_size < _SPLIT_VOCAB_MIN_VOCAB:
        return
    dev = torch.device(device)
    if dev.type != "cuda":
        return
    dev_idx = dev.index if dev.index is not None else torch.cuda.current_device()
    _split_vocab_warmup(dev, vocab_size, dtypes=dtypes)
    stride_mod16 = vocab_size % 16 == 0
    for dt in dtypes:
        for for_sample in (False, True):
            for from_logits in (False, True):
                for has_top_p, has_min_p in (
                    (True, False),
                    (True, True),
                    (False, True),
                ):
                    _WARMED_SPLIT_VOCAB_KEYS.add(
                        (
                            dev_idx,
                            dt,
                            stride_mod16,
                            from_logits,
                            from_logits,
                            has_top_p,
                            has_top_p,
                            has_min_p,
                            has_min_p,
                            for_sample,
                        )
                    )


def _warmup_split_vocab(x: torch.Tensor, key: tuple) -> None:
    """Compile Triton specializations outside CUDA Graph capture."""
    (
        _,
        dtype,
        stride_mod16,
        from_logits,
        has_temp_tensor,
        has_top_p,
        has_top_p_tensor,
        has_min_p,
        has_min_p_tensor,
        for_sample,
    ) = key
    dummy_vocab = _SPLIT_VOCAB_MIN_VOCAB if stride_mod16 else _SPLIT_VOCAB_MIN_VOCAB + 1
    dummy = torch.zeros((1, dummy_vocab), dtype=dtype, device=x.device)
    temp_arg = (
        torch.ones((1,), dtype=torch.float32, device=x.device)
        if has_temp_tensor
        else (1.0 if from_logits else None)
    )
    top_p_arg = (
        torch.full((1,), 0.95, dtype=torch.float32, device=x.device)
        if (has_top_p and has_top_p_tensor)
        else (0.95 if has_top_p else None)
    )
    min_p_arg = (
        torch.full((1,), 0.05, dtype=torch.float32, device=x.device)
        if (has_min_p and has_min_p_tensor)
        else (0.05 if has_min_p else None)
    )
    if for_sample and from_logits:
        _split_vocab_softmax_top_p_min_p_sample(
            dummy,
            temperatures=temp_arg,
            top_p=top_p_arg,
            min_p=min_p_arg,
        )
    elif from_logits:
        _split_vocab_softmax_top_p_min_p_renorm(
            dummy,
            temperatures=temp_arg,
            top_p=top_p_arg,
            min_p=min_p_arg,
        )
    else:
        _split_vocab_top_p_min_p_renorm_probs(
            dummy,
            top_p=top_p_arg,
            min_p=min_p_arg,
        )
    _WARMED_SPLIT_VOCAB_KEYS.add(key)


def should_use_split_vocab_top_p(
    x: torch.Tensor,
    *,
    has_min_p: bool = False,
    deterministic: Optional[bool] = None,
    from_logits: bool = False,
    has_top_p: bool = True,
    has_temp_tensor: bool = True,
    has_top_p_tensor: bool = True,
    has_min_p_tensor: bool = True,
    for_sample: bool = False,
    sampling_info: object = None,
) -> bool:
    """Return True when the split-vocab Triton kernel beats the platform default."""
    if not _can_use_split_vocab_tensor(x):
        return False
    if not has_top_p and not has_min_p:
        return False
    if (
        has_top_p
        and isinstance(sampling_info, SamplingBatchInfo)
        and sampling_info.request_filtered_rows is not None
    ):
        return False

    key = _split_vocab_key(
        x,
        from_logits=from_logits,
        has_temp_tensor=has_temp_tensor,
        has_top_p=has_top_p,
        has_top_p_tensor=has_top_p_tensor,
        has_min_p=has_min_p,
        has_min_p_tensor=has_min_p_tensor,
        for_sample=for_sample,
    )
    num_rows = x.shape[0]
    is_capturing = torch.cuda.is_current_stream_capturing()

    if has_min_p:
        use_kernel = is_capturing or num_rows >= _SPLIT_VOCAB_EAGER_MIN_P_MIN_ROWS
    else:
        if deterministic is None:
            deterministic = renorm_deterministic()
        if is_capturing:
            use_kernel = (
                num_rows <= _SPLIT_VOCAB_GRAPH_DET_MAX_ROWS or not deterministic
            )
        else:
            use_kernel = (
                _SPLIT_VOCAB_EAGER_TOP_P_MIN_ROWS
                <= num_rows
                <= _SPLIT_VOCAB_EAGER_TOP_P_DET_MAX_ROWS
            ) or (not deterministic and num_rows >= _SPLIT_VOCAB_EAGER_TOP_P_MIN_ROWS)

    if is_capturing:
        return use_kernel and key in _WARMED_SPLIT_VOCAB_KEYS

    if not use_kernel and key not in _WARMED_SPLIT_VOCAB_KEYS:
        _warmup_split_vocab(x, key)
    return use_kernel


def _expand_per_request_param(
    param: Union[torch.Tensor, float],
    rows_per_request: int,
    num_rows: int,
    device: torch.device,
) -> Union[torch.Tensor, float]:
    if isinstance(param, torch.Tensor):
        flat = param.reshape(-1)
        if flat.numel() == 1:
            return flat.expand(num_rows).contiguous()
        if rows_per_request > 1:
            return torch.repeat_interleave(flat, rows_per_request, dim=0)
        return flat
    return torch.full((num_rows,), float(param), dtype=torch.float32, device=device)


def request_top_p_renorm(
    probs: torch.Tensor,
    top_ps: torch.Tensor,
    sampling_info: object,
    renorm: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    *,
    capture_indices: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    if not isinstance(sampling_info, SamplingBatchInfo):
        return renorm(probs, top_ps)
    rows = sampling_info.request_filtered_rows
    if rows is None:
        return renorm(probs, top_ps)
    mask = torch.zeros_like(sampling_info.top_ps, dtype=torch.bool)
    mask.index_fill_(0, rows, True)
    if capture_indices is not None:
        mask = mask.index_select(0, capture_indices)
    elif probs.shape[0] != mask.shape[0]:
        mask = mask.repeat_interleave(probs.shape[0] // mask.shape[0])
    return torch.where(mask.view(-1, 1), probs, renorm(probs, top_ps))


def _top_p_renorm_prob(
    probs: torch.Tensor,
    top_p: Union[torch.Tensor, float],
    deterministic: Optional[bool] = None,
) -> torch.Tensor:
    if deterministic is None:
        deterministic = renorm_deterministic()
    has_top_p_tensor = isinstance(top_p, torch.Tensor)
    if should_use_split_vocab_top_p(
        probs,
        has_min_p=False,
        deterministic=deterministic,
        from_logits=False,
        has_top_p=True,
        has_top_p_tensor=has_top_p_tensor,
        has_min_p_tensor=False,
    ):
        out = _split_vocab_top_p_min_p_renorm_probs(probs, top_p=top_p)
        _WARMED_SPLIT_VOCAB_KEYS.add(
            _split_vocab_key(
                probs,
                from_logits=False,
                has_temp_tensor=False,
                has_top_p=True,
                has_top_p_tensor=has_top_p_tensor,
                has_min_p=False,
                has_min_p_tensor=False,
            )
        )
        return out
    if deterministic and _FI_TOP_P_DETERMINISTIC and probs.is_cuda:
        return _flashinfer_sampling.top_p_renorm_probs(
            probs, top_p, is_deterministic=True
        )
    # The platform's fast kernel: flashinfer's default on CUDA, Triton on HIP,
    # sgl_kernel's single-CTA kernel on MUSA / XPU (fixed-order block
    # reductions, deterministic already).
    return _platform.top_p_renorm_prob(probs, top_p)


def _top_k_renorm_prob(
    probs: torch.Tensor,
    top_k: Union[torch.Tensor, int],
    deterministic: Optional[bool] = None,
) -> torch.Tensor:
    if deterministic is None:
        deterministic = renorm_deterministic()
    if deterministic and _FI_TOP_K_DETERMINISTIC and probs.is_cuda:
        return _flashinfer_sampling.top_k_renorm_probs(
            probs, top_k, is_deterministic=True
        )
    return _platform.top_k_renorm_prob(probs, top_k)


def min_p_renorm_prob(probs: torch.Tensor, min_ps: torch.Tensor) -> torch.Tensor:
    """Zero each row's probabilities below ``min_ps`` times its largest one and
    renormalize, in place: the sampler's min-p, applied after top-k and top-p."""
    probs.masked_fill_(probs < probs.amax(dim=-1, keepdim=True) * min_ps[:, None], 0.0)
    return probs.div_(probs.sum(dim=-1, keepdim=True))


def top_p_min_p_renorm_prob(
    probs: torch.Tensor,
    top_p: Union[torch.Tensor, float, None] = None,
    min_p: Union[torch.Tensor, float, None] = None,
    *,
    deterministic: Optional[bool] = None,
    out: Optional[torch.Tensor] = None,
    rows_per_request: int = 1,
) -> torch.Tensor:
    """Apply top-p and/or min-p renormalization, using the fused split-vocab
    Triton kernel when enabled and within its crossover regime."""
    has_top_p = top_p is not None
    has_min_p = min_p is not None
    has_top_p_tensor = isinstance(top_p, torch.Tensor)
    has_min_p_tensor = isinstance(min_p, torch.Tensor)
    if should_use_split_vocab_top_p(
        probs,
        has_min_p=has_min_p,
        deterministic=deterministic,
        from_logits=False,
        has_top_p=has_top_p,
        has_top_p_tensor=has_top_p_tensor,
        has_min_p_tensor=has_min_p_tensor,
    ):
        res = _split_vocab_top_p_min_p_renorm_probs(
            probs,
            top_p=top_p,
            min_p=min_p,
            out=out,
            rows_per_request=rows_per_request,
        )
        _WARMED_SPLIT_VOCAB_KEYS.add(
            _split_vocab_key(
                probs,
                from_logits=False,
                has_temp_tensor=False,
                has_top_p=has_top_p,
                has_top_p_tensor=has_top_p_tensor,
                has_min_p=has_min_p,
                has_min_p_tensor=has_min_p_tensor,
            )
        )
        return res

    result = probs
    if has_top_p:
        if isinstance(top_p, torch.Tensor):
            flat_top_p = top_p.reshape(-1)
            if flat_top_p.numel() == 1:
                top_p_expanded = flat_top_p.expand(result.shape[0]).contiguous()
            elif rows_per_request > 1:
                top_p_expanded = torch.repeat_interleave(
                    flat_top_p, rows_per_request, dim=0
                )
            else:
                top_p_expanded = flat_top_p
        else:
            top_p_expanded = top_p
        result = _top_p_renorm_prob(result, top_p_expanded, deterministic=deterministic)
    if has_min_p:
        if result is probs and out is not probs:
            result = probs.clone()
        min_p_expanded = _expand_per_request_param(
            min_p, rows_per_request, result.shape[0], result.device
        )
        result = min_p_renorm_prob(result, min_p_expanded)
    if out is not None and result is not out:
        out.copy_(result)
        return out
    return result


def softmax_top_p_min_p_renorm(
    logits: torch.Tensor,
    temperatures: Union[torch.Tensor, float, None] = None,
    top_p: Union[torch.Tensor, float, None] = None,
    min_p: Union[torch.Tensor, float, None] = None,
    *,
    deterministic: Optional[bool] = None,
    out: Optional[torch.Tensor] = None,
    rows_per_request: int = 1,
) -> torch.Tensor:
    """Compute temperature softmax followed by top-p and/or min-p renormalization,
    fusing into the split-vocab Triton kernel when enabled and profitable."""
    has_top_p = top_p is not None
    has_min_p = min_p is not None
    has_temp_tensor = isinstance(temperatures, torch.Tensor)
    has_top_p_tensor = isinstance(top_p, torch.Tensor)
    has_min_p_tensor = isinstance(min_p, torch.Tensor)
    if should_use_split_vocab_top_p(
        logits,
        has_min_p=has_min_p,
        deterministic=deterministic,
        from_logits=True,
        has_top_p=has_top_p,
        has_temp_tensor=has_temp_tensor,
        has_top_p_tensor=has_top_p_tensor,
        has_min_p_tensor=has_min_p_tensor,
    ):
        res = _split_vocab_softmax_top_p_min_p_renorm(
            logits,
            temperatures=temperatures,
            top_p=top_p,
            min_p=min_p,
            out=out,
            rows_per_request=rows_per_request,
        )
        _WARMED_SPLIT_VOCAB_KEYS.add(
            _split_vocab_key(
                logits,
                from_logits=True,
                has_temp_tensor=has_temp_tensor,
                has_top_p=has_top_p,
                has_top_p_tensor=has_top_p_tensor,
                has_min_p=has_min_p,
                has_min_p_tensor=has_min_p_tensor,
            )
        )
        return res

    temp_tensor = temperatures
    if temp_tensor is not None and not isinstance(temp_tensor, torch.Tensor):
        num_reqs = logits.shape[0] // rows_per_request
        temp_tensor = torch.full(
            (num_reqs, 1), float(temp_tensor), dtype=torch.float32, device=logits.device
        )
    probs = _sampling_softmax(
        logits,
        temperatures=temp_tensor,
        rows_per_request=rows_per_request,
        out=out,
    )
    if not has_top_p and not has_min_p:
        return probs
    return top_p_min_p_renorm_prob(
        probs,
        top_p=top_p,
        min_p=min_p,
        deterministic=deterministic,
        out=out,
        rows_per_request=rows_per_request,
    )


def softmax_top_p_min_p_sample(
    logits: torch.Tensor,
    temperatures: Union[torch.Tensor, float, None] = None,
    top_p: Union[torch.Tensor, float, None] = None,
    min_p: Union[torch.Tensor, float, None] = None,
    *,
    deterministic: Optional[bool] = None,
    out: Optional[torch.Tensor] = None,
    rows_per_request: int = 1,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    """Fused temperature softmax + top-p/min-p filtering + Gumbel-max sampling."""
    has_top_p = top_p is not None
    has_min_p = min_p is not None
    has_temp_tensor = isinstance(temperatures, torch.Tensor)
    has_top_p_tensor = isinstance(top_p, torch.Tensor)
    has_min_p_tensor = isinstance(min_p, torch.Tensor)
    if should_use_split_vocab_top_p(
        logits,
        has_min_p=has_min_p,
        deterministic=deterministic,
        from_logits=True,
        has_top_p=has_top_p,
        has_temp_tensor=has_temp_tensor,
        has_top_p_tensor=has_top_p_tensor,
        has_min_p_tensor=has_min_p_tensor,
        for_sample=True,
    ):
        res = _split_vocab_softmax_top_p_min_p_sample(
            logits,
            temperatures=temperatures,
            top_p=top_p,
            min_p=min_p,
            out=out,
            rows_per_request=rows_per_request,
            generator=generator,
        )
        _WARMED_SPLIT_VOCAB_KEYS.add(
            _split_vocab_key(
                logits,
                from_logits=True,
                has_temp_tensor=has_temp_tensor,
                has_top_p=has_top_p,
                has_top_p_tensor=has_top_p_tensor,
                has_min_p=has_min_p,
                has_min_p_tensor=has_min_p_tensor,
                for_sample=True,
            )
        )
        return res

    probs = softmax_top_p_min_p_renorm(
        logits,
        temperatures=temperatures,
        top_p=top_p,
        min_p=min_p,
        deterministic=deterministic,
        rows_per_request=rows_per_request,
    )
    sampled = torch.multinomial(probs, num_samples=1, generator=generator).view(-1)
    if out is not None:
        out.copy_(sampled)
        return out
    return sampled.to(torch.int32)


top_p_renorm_prob = (
    _top_p_renorm_prob if _platform.top_p_renorm_prob is not None else None
)
top_k_renorm_prob = (
    _top_k_renorm_prob if _platform.top_k_renorm_prob is not None else None
)

__all__ = [
    "min_p_renorm_prob",
    "renorm_deterministic",
    "request_top_p_renorm",
    "should_use_split_vocab_top_p",
    "softmax_top_p_min_p_renorm",
    "softmax_top_p_min_p_sample",
    "top_k_renorm_prob",
    "top_p_min_p_renorm_prob",
    "top_p_renorm_prob",
    "warmup_split_vocab_top_p",
]
