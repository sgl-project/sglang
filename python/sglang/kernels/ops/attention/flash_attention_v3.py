import logging
import os
from typing import Optional, Union

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once
from sglang.kernels.kernel_api_logging import debug_kernel_api
from sglang.srt.environ import envs
from sglang.srt.utils import get_device_capability, is_musa

logger = logging.getLogger(__name__)

SGL_FA3_KERNEL_REPO = "kernels-community/sgl-flash-attn3"
SGL_FA3_KERNEL_REVISION = "v1"
DEFAULT_FA3_KERNEL_LOCKFILE = "kernels.lock"

_SGL_FA3_FWD_ARG_NAMES = (
    "q",
    "k",
    "v",
    "k_new",
    "v_new",
    "q_v",
    "out",
    "cu_seqlens_q",
    "cu_seqlens_k",
    "cu_seqlens_k_new",
    "seqused_q",
    "seqused_k",
    "max_seqlen_q",
    "max_seqlen_k",
    "page_table",
    "kv_batch_idx",
    "leftpad_k",
    "rotary_cos",
    "rotary_sin",
    "seqlens_rotary",
    "q_descale",
    "k_descale",
    "v_descale",
    "softmax_scale",
    "is_causal",
    "window_size_left",
    "window_size_right",
    "attention_chunk",
    "softcap",
    "is_rotary_interleaved",
    "scheduler_metadata",
    "num_splits",
    "pack_gqa",
    "sm_margin",
    "sinks",
    "sparse_mask_fine",
    "only_qv",
)

_FA3_FWD_NOALIAS_SCHEMA = (
    "(Tensor q, Tensor k, Tensor v, Tensor? qv, "
    "Tensor? cu_seqlens_q, Tensor? cu_seqlens_k, Tensor? cu_seqlens_k_new, "
    "Tensor? seqused_q, Tensor? seqused_k, "
    "int? max_seqlen_q, int? max_seqlen_k, "
    "Tensor? page_table, Tensor? kv_batch_idx, Tensor? leftpad_k, "
    "Tensor? rotary_cos, Tensor? rotary_sin, Tensor? seqlens_rotary, "
    "Tensor? q_descale, Tensor? k_descale, Tensor? v_descale, "
    "float? softmax_scale, bool is_causal, "
    "int window_size_left, int window_size_right, int attention_chunk, "
    "float softcap, bool is_rotary_interleaved, Tensor? scheduler_metadata, "
    "int num_splits, bool? pack_gqa, int sm_margin, Tensor? sinks, "
    "bool only_qv) -> Tensor"
)


# sgl_fa3::fwd annotates out as `Tensor(a!)? -> Tensor(a!)`, which AOTAutograd
# rejects during functionalization even when out/k_new/v_new are None. Wrapping
# the non-mutating, non-LSE call in a no-alias custom op lets TorchDynamo trace
# FA3 decode and varlen attention without graph breaks.
@torch.library.custom_op(
    "sglang::fa3_fwd_noalias",
    mutates_args=(),
    schema=_FA3_FWD_NOALIAS_SCHEMA,
)
def _fa3_fwd_noalias(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qv: Optional[torch.Tensor],
    cu_seqlens_q: Optional[torch.Tensor],
    cu_seqlens_k: Optional[torch.Tensor],
    cu_seqlens_k_new: Optional[torch.Tensor],
    seqused_q: Optional[torch.Tensor],
    seqused_k: Optional[torch.Tensor],
    max_seqlen_q: Optional[int],
    max_seqlen_k: Optional[int],
    page_table: Optional[torch.Tensor],
    kv_batch_idx: Optional[torch.Tensor],
    leftpad_k: Optional[torch.Tensor],
    rotary_cos: Optional[torch.Tensor],
    rotary_sin: Optional[torch.Tensor],
    seqlens_rotary: Optional[torch.Tensor],
    q_descale: Optional[torch.Tensor],
    k_descale: Optional[torch.Tensor],
    v_descale: Optional[torch.Tensor],
    softmax_scale: Optional[float],
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    attention_chunk: int,
    softcap: float,
    is_rotary_interleaved: bool,
    scheduler_metadata: Optional[torch.Tensor],
    num_splits: int,
    pack_gqa: Optional[bool],
    sm_margin: int,
    sinks: Optional[torch.Tensor],
    only_qv: bool,
) -> torch.Tensor:
    out, *_ = torch.ops.sgl_fa3.fwd.default(
        q,
        k,
        v,
        None,
        None,
        qv,
        None,
        cu_seqlens_q,
        cu_seqlens_k,
        cu_seqlens_k_new,
        seqused_q,
        seqused_k,
        max_seqlen_q,
        max_seqlen_k,
        page_table,
        kv_batch_idx,
        leftpad_k,
        rotary_cos,
        rotary_sin,
        seqlens_rotary,
        q_descale,
        k_descale,
        v_descale,
        softmax_scale,
        is_causal,
        window_size_left,
        window_size_right,
        attention_chunk,
        softcap,
        is_rotary_interleaved,
        scheduler_metadata,
        num_splits,
        pack_gqa,
        sm_margin,
        sinks,
        None,
        only_qv,
    )
    return out


@_fa3_fwd_noalias.register_fake
def _fa3_fwd_noalias_fake(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    qv: Optional[torch.Tensor],
    cu_seqlens_q: Optional[torch.Tensor],
    cu_seqlens_k: Optional[torch.Tensor],
    cu_seqlens_k_new: Optional[torch.Tensor],
    seqused_q: Optional[torch.Tensor],
    seqused_k: Optional[torch.Tensor],
    max_seqlen_q: Optional[int],
    max_seqlen_k: Optional[int],
    page_table: Optional[torch.Tensor],
    kv_batch_idx: Optional[torch.Tensor],
    leftpad_k: Optional[torch.Tensor],
    rotary_cos: Optional[torch.Tensor],
    rotary_sin: Optional[torch.Tensor],
    seqlens_rotary: Optional[torch.Tensor],
    q_descale: Optional[torch.Tensor],
    k_descale: Optional[torch.Tensor],
    v_descale: Optional[torch.Tensor],
    softmax_scale: Optional[float],
    is_causal: bool,
    window_size_left: int,
    window_size_right: int,
    attention_chunk: int,
    softcap: float,
    is_rotary_interleaved: bool,
    scheduler_metadata: Optional[torch.Tensor],
    num_splits: int,
    pack_gqa: Optional[bool],
    sm_margin: int,
    sinks: Optional[torch.Tensor],
    only_qv: bool,
) -> torch.Tensor:
    out_dtype = torch.bfloat16 if q.dtype == torch.float8_e4m3fn else q.dtype
    return q.new_empty((*q.shape[:-1], v.shape[-1]), dtype=out_dtype)


def _maybe_contiguous(x: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    return x.contiguous() if x is not None and x.stride(-1) != 1 else x


def _has_compatible_sgl_fa3_fwd() -> bool:
    fa3_ns = getattr(torch.ops, "sgl_fa3", None)
    fwd_packet = getattr(fa3_ns, "fwd", None)
    fwd_op = getattr(fwd_packet, "default", None)
    if fwd_op is None:
        return False
    schema = fwd_op._schema
    arg_names = tuple(arg.name for arg in schema.arguments)
    return (
        arg_names == _SGL_FA3_FWD_ARG_NAMES
        and bool(schema.returns)
        and schema.returns[0].alias_info is not None
    )


def _call_fa3_kernel(kernel, *args, out=None, **kwargs):
    if out is None:
        return kernel(*args, **kwargs)
    try:
        return kernel(*args, **kwargs, out=out)
    except TypeError as exc:
        if "unexpected keyword argument 'out'" not in str(exc):
            raise
        return kernel(*args, **kwargs)


@cache_once
def _load_fa3_kernels():
    # By default, we use the implementation from the sgl-fa3 wheel,
    # which is expected to be more stable and compatible
    if envs.SGLANG_USE_SGL_FA3_KERNEL.get():
        logger.debug(
            f"SGLANG_USE_SGL_FA3_KERNEL=True, use the sgl-fa3 implementation for FlashAttention v3"
        )
        return _load_fa3_kernel_from_sgl_fa3()

    # Otherwise, we try to load the kernels from the kernels community cache directory or kernels community repo
    lockfile_path = os.path.join(
        envs.SGLANG_CACHE_DIR.get(), DEFAULT_FA3_KERNEL_LOCKFILE
    )

    try:
        from kernels import get_kernel, load_kernel

        # When the lock file provided, load from the kernel cache directory,
        # otherwise, load from the repo, which require download from huggingface hub
        # but always works as long as the repo is accessible.
        if os.path.exists(lockfile_path):
            ops = load_kernel(SGL_FA3_KERNEL_REPO, lockfile_path)
        else:
            ops = get_kernel(SGL_FA3_KERNEL_REPO, revision=SGL_FA3_KERNEL_REVISION)

        return {
            "flash_attn_with_kvcache": ops.flash_attn_with_kvcache,
            "flash_attn_varlen_func": ops.flash_attn_varlen_func,
            "use_noalias_op": False,
        }
    except Exception as e:
        # When the kernels from the repo or the cache directory cannot be loaded
        # we catch the exception and log a warning, and then fallback to the implementation
        # from the sgl-fa3 wheel, which is expected to be less efficient but more compatible.
        logger.warning(
            f"Rollback to implementation from sgl-fa3 since loading FlashAttention v3 "
            f"kernels from {SGL_FA3_KERNEL_REPO} with lockfile {lockfile_path} failed: {e}"
        )
        return _load_fa3_kernel_from_sgl_fa3()


def _load_fa3_kernel_from_sgl_fa3():
    from sgl_fa3 import (
        flash_attn_varlen_func,
        flash_attn_with_kvcache,
    )

    return {
        "flash_attn_with_kvcache": flash_attn_with_kvcache,
        "flash_attn_varlen_func": flash_attn_varlen_func,
        "use_noalias_op": (not is_musa()) and _has_compatible_sgl_fa3_fwd(),
    }


@cache_once
def _is_fa3_supported() -> bool:
    #  There some fa3 FYI
    #  FA3 can fail without a enough shared memory for a some shapes, such as higher
    #  hidden_dim or some special cases.
    #  Right now, fa3 is supported for sm80/sm87 and sm86/sm89. The main different
    #  Between sm80/sm87 and sm86/sm89 is the shared memory size. you can follow the link below for more information
    #  https://docs.nvidia.com/cuda/cuda-c-programming-guide/#shared-memory-8-x
    #  The sgl-fa3 wheel ships sm80/sm86/sm90a kernels (x86_64 only).
    #  That means if you use A100/A*0/L20/L40/L40s/4090 you can use fa3.
    if is_musa():
        major, _ = get_device_capability()
        return major >= 3
    if torch.version.cuda is not None and torch.version.cuda >= "12.3":
        arch = current_arch()
        return arch.is_sm(9) or arch.is_sm(8)
    return False


@debug_kernel_api
def flash_attn_with_kvcache(
    q,
    k_cache,
    v_cache,
    k=None,
    v=None,
    qv=None,
    rotary_cos=None,
    rotary_sin=None,
    cache_seqlens: Optional[Union[int, torch.Tensor]] = None,
    cache_batch_idx: Optional[torch.Tensor] = None,
    cache_leftpad: Optional[torch.Tensor] = None,
    page_table: Optional[torch.Tensor] = None,
    cu_seqlens_q: Optional[torch.Tensor] = None,
    cu_seqlens_k_new: Optional[torch.Tensor] = None,
    max_seqlen_q: Optional[int] = None,
    rotary_seqlens: Optional[torch.Tensor] = None,
    q_descale: Optional[torch.Tensor] = None,
    k_descale: Optional[torch.Tensor] = None,
    v_descale: Optional[torch.Tensor] = None,
    softmax_scale=None,
    causal=False,
    window_size=(-1, -1),  # -1 means infinite context window
    attention_chunk: Optional[int] = None,
    softcap=0.0,  # 0.0 means deactivated
    rotary_interleaved=True,
    scheduler_metadata=None,
    num_splits=0,  # Can be tuned for speed
    pack_gqa=None,  # Can be tuned for speed
    only_qv=False,  # Skip K matmul when qk rope dim is 0 (requires qv)
    sm_margin=0,  # Can be tuned if some SMs are used for communication
    return_softmax_lse=False,
    sinks=None,
    out=None,
):
    if not _is_fa3_supported():
        raise NotImplementedError(
            "FlashAttention v3 is only supported on SM8x / SM9x with CUDA >= 12.3, "
            "and on MUSA"
        )

    # When only_qv=True the caller may pass k_cache=None (synthetic K is
    # allocated inside the sgl-kernel wrapper). Skip the stride check in that
    # case so the rope=0 path doesn't trip the assertion.
    if k_cache is not None:
        assert k_cache.stride(-1) == 1, "k_cache must have contiguous last dimension"
    assert v_cache.stride(-1) == 1, "v_cache must have contiguous last dimension"

    kernels = _load_fa3_kernels()
    if (
        torch.compiler.is_dynamo_compiling()
        and kernels.get("use_noalias_op", False)
        and out is None
        and k is None
        and v is None
        and q is not None
        and k_cache is not None
        and v_cache is not None
        and not return_softmax_lse
        and not isinstance(cache_seqlens, int)
    ):
        if softmax_scale is None:
            if only_qv:
                if qv is None:
                    raise ValueError("only_qv=True requires qv to be provided")
                softmax_scale = (qv.shape[-1]) ** (-0.5)
            else:
                softmax_scale = (
                    q.shape[-1] + (qv.shape[-1] if qv is not None else 0)
                ) ** (-0.5)
        v_contig = (
            v_cache.contiguous()
            if v_cache.stride(-1) != 1 and v_cache.stride(-3) != 1
            else v_cache
        )
        return _fa3_fwd_noalias(
            _maybe_contiguous(q),
            _maybe_contiguous(k_cache),
            v_contig,
            qv,
            _maybe_contiguous(cu_seqlens_q),
            None,
            _maybe_contiguous(cu_seqlens_k_new),
            None,
            cache_seqlens,
            max_seqlen_q,
            None,
            _maybe_contiguous(page_table),
            _maybe_contiguous(cache_batch_idx),
            _maybe_contiguous(cache_leftpad),
            _maybe_contiguous(rotary_cos),
            _maybe_contiguous(rotary_sin),
            _maybe_contiguous(rotary_seqlens),
            q_descale,
            k_descale,
            v_descale,
            softmax_scale,
            bool(causal),
            int(window_size[0]),
            int(window_size[1]),
            0 if attention_chunk is None else int(attention_chunk),
            float(softcap),
            bool(rotary_interleaved),
            scheduler_metadata,
            int(num_splits),
            pack_gqa,
            int(sm_margin),
            sinks,
            bool(only_qv),
        )

    return _call_fa3_kernel(
        kernels["flash_attn_with_kvcache"],
        q,
        k_cache,
        v_cache,
        k,
        v,
        qv,
        rotary_cos,
        rotary_sin,
        cache_seqlens,
        cache_batch_idx,
        cache_leftpad,
        page_table,
        cu_seqlens_q,
        cu_seqlens_k_new,
        max_seqlen_q,
        rotary_seqlens,
        q_descale,
        k_descale,
        v_descale,
        softmax_scale,
        causal,
        window_size,
        attention_chunk,
        softcap,
        rotary_interleaved,
        scheduler_metadata,
        num_splits,
        pack_gqa,
        sm_margin=sm_margin,
        only_qv=only_qv,
        return_softmax_lse=return_softmax_lse,
        sinks=sinks,
        out=out,
    )


@debug_kernel_api
def flash_attn_varlen_func(
    q,
    k,
    v,
    cu_seqlens_q,
    cu_seqlens_k,
    max_seqlen_q=None,
    max_seqlen_k=None,
    seqused_q=None,
    seqused_k=None,
    page_table=None,
    softmax_scale=None,
    causal=False,
    qv=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    window_size=(-1, -1),
    attention_chunk=0,
    softcap=0.0,
    num_splits=1,
    pack_gqa=None,
    only_qv=False,
    sm_margin=0,
    return_softmax_lse=False,
    sinks=None,
    out=None,
):

    if not _is_fa3_supported():
        # Fall back to flash_attn package (FA2) on platforms without FA3
        # (e.g. ROCm, or CUDA outside SM8x / SM9x)
        if cu_seqlens_q is not None:
            from flash_attn import flash_attn_varlen_func as fa2_flash_attn_varlen_func

            return fa2_flash_attn_varlen_func(
                q,
                k,
                v,
                cu_seqlens_q,
                cu_seqlens_k,
                max_seqlen_q,
                max_seqlen_k,
                softmax_scale=softmax_scale,
                causal=causal,
                window_size=window_size,
                softcap=softcap,
                return_attn_probs=return_softmax_lse,
            )
        else:
            # 4D inputs (batch, seqlen, nheads, headdim) without cu_seqlens
            from flash_attn import flash_attn_func as fa2_flash_attn_func

            return fa2_flash_attn_func(
                q,
                k,
                v,
                softmax_scale=softmax_scale,
                causal=causal,
                window_size=window_size,
                softcap=softcap,
                return_attn_probs=return_softmax_lse,
            )

    if is_musa() and q.dtype == torch.float32:
        # TODO: Remove this cast boundary when MATE FA3 supports float32 inputs.
        from sglang.kernels.ops.attention.flash_attention_v3_musa import (
            flash_attn_varlen_func_musa_fp32,
        )

        return flash_attn_varlen_func_musa_fp32(
            q,
            k,
            v,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=cu_seqlens_k,
            seqused_q=seqused_q,
            seqused_k=seqused_k,
            page_table=page_table,
            softmax_scale=softmax_scale,
            causal=causal,
            qv=qv,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            window_size=window_size,
            attention_chunk=attention_chunk,
            softcap=softcap,
            pack_gqa=pack_gqa,
            only_qv=only_qv,
            return_softmax_lse=return_softmax_lse,
            sinks=sinks,
            out=out,
        )

    kernels = _load_fa3_kernels()
    if (
        torch.compiler.is_dynamo_compiling()
        and kernels.get("use_noalias_op", False)
        and out is None
        and q is not None
        and k is not None
        and v is not None
        and not return_softmax_lse
    ):
        if max_seqlen_q is None or max_seqlen_k is None:
            raise ValueError("max_seqlen_q and max_seqlen_k are required for FA3")
        if softmax_scale is None:
            softmax_scale = (q.shape[-1] + (qv.shape[-1] if qv is not None else 0)) ** (
                -0.5
            )
        return _fa3_fwd_noalias(
            q,
            k,
            v,
            qv,
            cu_seqlens_q,
            cu_seqlens_k,
            None,
            seqused_q,
            seqused_k,
            max_seqlen_q,
            max_seqlen_k,
            None,
            None,
            None,
            None,
            None,
            None,
            q_descale,
            k_descale,
            v_descale,
            softmax_scale,
            bool(causal),
            int(window_size[0]),
            int(window_size[1]),
            0 if attention_chunk is None else int(attention_chunk),
            float(softcap),
            False,
            None,
            int(num_splits),
            pack_gqa,
            int(sm_margin),
            sinks,
            bool(only_qv),
        )

    return _call_fa3_kernel(
        kernels["flash_attn_varlen_func"],
        q=q,
        k=k,
        v=v,
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=max_seqlen_q,
        max_seqlen_k=max_seqlen_k,
        seqused_q=seqused_q,
        seqused_k=seqused_k,
        page_table=page_table,
        softmax_scale=softmax_scale,
        causal=causal,
        qv=qv,
        q_descale=q_descale,
        k_descale=k_descale,
        v_descale=v_descale,
        window_size=window_size,
        attention_chunk=attention_chunk,
        softcap=softcap,
        num_splits=num_splits,
        pack_gqa=pack_gqa,
        only_qv=only_qv,
        sm_margin=sm_margin,
        return_softmax_lse=return_softmax_lse,
        sinks=sinks,
        out=out,
    )
