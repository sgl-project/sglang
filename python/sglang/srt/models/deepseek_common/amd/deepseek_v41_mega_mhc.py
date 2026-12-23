"""AITER's delayed post -> pre-mix -> RMSNorm seam on gfx1250."""

from __future__ import annotations

import logging
import math
from functools import cache
from inspect import signature
from typing import TYPE_CHECKING, Callable, NamedTuple, Optional

import torch

if TYPE_CHECKING:
    from sglang.srt.models.deepseek_v4_mhc import HcSubLayer

logger = logging.getLogger(__name__)
_HIDDEN = 5120
ENCODER_LAYERS = 20
_MAX_ROWS = 16384  # Bound AITER's per-stream scratch on packed prefill.


class MegaMHC(NamedTuple):
    launch: Callable
    shuffle: Callable


@cache
def load_aiter() -> Optional[MegaMHC]:
    try:
        from aiter.ops.mega_mhc import mega_mhc, mega_mhc_shuffle_fn
    except (ImportError, OSError):
        logger.info("gfx1250 Mega-mHC: AITER delayed API unavailable")
        return None

    required = {
        "sublayer_out",
        "post_layer_mix",
        "comb_res_mix",
        "norm_weight",
        "norm_eps",
        "w_preshuffle_bf16",
        "out_dtype",
    }
    try:
        compatible = callable(mega_mhc_shuffle_fn) and required.issubset(
            signature(mega_mhc).parameters
        )
    except (TypeError, ValueError):
        compatible = False
    if not compatible:
        logger.info("gfx1250 Mega-mHC: AITER delayed API is incompatible")
        return None
    return MegaMHC(mega_mhc, mega_mhc_shuffle_fn)


def model_supported(config) -> bool:
    from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_exec, get_flags, get_parallel, get_spec
    from sglang.srt.utils import is_gfx1250_supported

    if not (
        is_gfx1250_supported()
        and envs.SGLANG_OPT_DSV41_GFX1250_MEGA_MHC.get()
        and config.model_type == "deepseek_v41"
        and config.hc_pre_from_prev_sublayer
        and config.hidden_size == _HIDDEN
    ):
        return False
    parallel, execution = get_parallel(), get_exec()
    return (
        get_spec().speculative_algorithm == "DSPARK"
        and parallel.pp_size == parallel.attn_dp_size == parallel.attn_cp_size == 1
        and parallel.moe_ep_size == 1
        and not parallel.attn_dp_enabled
        and not parallel.dcp_enabled
        and not get_flags().capture.enable_torch_compile
        and not execution.deterministic.enable_deterministic_inference
        and not is_batch_invariant_mode_enabled()
    )


def target_prefill_supported(config, model) -> bool:
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        Phase,
        check_cuda_graph_backend,
    )
    from sglang.srt.runtime_context import get_parallel

    parallel = get_parallel()
    return (
        parallel.tp_size == parallel.attn_tp_size == 4
        and config.num_hidden_layers == 40
        and config.num_attention_heads == 64
        and config.head_dim == 512
        and config.q_lora_rank == 1280
        and (model.start_layer, model.end_layer) == (0, 40)
        and model.late_layer_start in (None, ENCODER_LAYERS)
        and check_cuda_graph_backend(Phase.PREFILL, Backend.DISABLED)
    )


def verify_graph_supported() -> bool:
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        Phase,
        check_cuda_graph_backend,
    )

    # DSpark uses full TARGET_VERIFY graphs on the target and proposal models.
    # Both warm up on the capture stream before capture; calls reuse AITER
    # scratch in stream order. Other graph backends are not opted in.
    return check_cuda_graph_backend(
        Phase.DECODE, Backend.FULL
    ) or check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED)


def _batch_layout_supported(batch, flags):
    return not (
        batch.attn_cp_metadata is not None
        or batch.attn_tp_sequence_sharded
        or flags.prefill_graph_replay
        or flags.sp_active
        or flags.attn_input_scattered
    )


def verify_batch_supported(batch, flags) -> bool:
    return batch.forward_mode.is_target_verify() and _batch_layout_supported(
        batch, flags
    )


def prefill_batch_supported(batch, rows, flags) -> bool:
    from sglang.srt.model_executor.forward_mode import ForwardMode

    if not (
        0 < rows <= _MAX_ROWS
        and batch.forward_mode == ForwardMode.EXTEND
        and _batch_layout_supported(batch, flags)
        and batch.extend_num_tokens == batch.global_num_token_non_padded_cpu == rows
    ):
        return False
    lengths = batch.extend_seq_lens_cpu
    prefixes = batch.extend_prefix_lens_cpu
    final = batch.extend_is_final_cpu
    return (
        lengths is not None
        and prefixes is not None
        and final is not None
        and len(lengths) == len(prefixes) == len(final) == batch.batch_size
        and all(n > 0 for n in lengths)
        and sum(lengths) == rows
        and not any(prefixes)
        and all(final)
    )


def _fits(tensor, device, dtype, shape) -> bool:
    return (
        tensor is not None
        and tensor.device == device
        and tensor.dtype == dtype
        and tensor.shape == shape
        and tensor.is_contiguous()
        and tensor.data_ptr() % 16 == 0
    )


class PackedMegaMHC(NamedTuple):
    launch: Callable
    fn: torch.Tensor


@torch.no_grad()
def pack(hc: HcSubLayer, api: MegaMHC, previous: Optional[PackedMegaMHC]) -> HcSubLayer:
    cfg, fn, norm = hc.cfg, hc.fn, hc.norm
    device = fn.device
    packed = None
    if (
        cfg.pre_from_prev
        and not cfg.cp_prefill
        and cfg.hidden == _HIDDEN
        and cfg.mult == 4
        and cfg.sinkhorn_iters == 20
        and all(
            math.isfinite(eps) and eps > 0
            for eps in (cfg.rms_eps, cfg.eps, norm.variance_epsilon)
        )
        and fn.is_cuda
        and _fits(fn, device, torch.float32, (24, 4 * _HIDDEN))
        and _fits(hc.scale, device, torch.float32, (3,))
        and _fits(hc.base, device, torch.float32, (24,))
        and _fits(norm.weight, device, torch.bfloat16, (_HIDDEN,))
        and not norm.cast_x_before_out_mul
        and norm.variance_size_override is None
    ):
        value = api.shuffle(fn)
        if _fits(value, device, torch.int32, (_HIDDEN // 32, 4, 3, 4, 16, 4)):
            packed = value
    if previous is not None:
        # Existing decode graphs hold this address across in-place weight refits.
        if packed is None or previous.fn.device != device:
            raise RuntimeError("Cannot change gfx1250 Mega-mHC pack layout on refit")
        previous.fn.copy_(packed)
        return hc._replace(gfx1250_mega_mhc=previous)
    if packed is None:
        return hc
    return hc._replace(gfx1250_mega_mhc=PackedMegaMHC(api.launch, packed))


class MegaMHCResult(NamedTuple):
    residual: torch.Tensor
    normalized: torch.Tensor
    stats: tuple[torch.Tensor, torch.Tensor, torch.Tensor]


def run(
    hc: HcSubLayer, residual, pre, output=None, post=None, comb=None, *, post_mult_value
) -> Optional[MegaMHCResult]:
    packed = hc.gfx1250_mega_mhc
    if packed is None or residual.ndim != 3:
        return None
    rows, device = residual.shape[0], packed.fn.device
    if not (
        0 < rows <= _MAX_ROWS
        and _fits(residual, device, torch.bfloat16, (rows, 4, _HIDDEN))
        and (pre is None or _fits(pre, device, torch.float32, (rows, 4)))
        and (
            (output is None and post is None and comb is None)
            or (
                pre is not None
                and _fits(output, device, torch.bfloat16, (rows, _HIDDEN))
                and _fits(post, device, torch.float32, (rows, 4))
                and _fits(comb, device, torch.float32, (rows, 4, 4))
            )
        )
    ):
        return None

    cfg = hc.cfg
    # `pre` is the preceding sublayer's collapse mix; `next_pre` is for
    # the sublayer whose weights we are using here, not this collapse.
    updated, next_post, next_comb, normalized, next_pre = packed.launch(
        residual,
        packed.fn,
        hc.scale,
        hc.base,
        cfg.rms_eps,
        cfg.eps,
        cfg.eps,
        post_mult_value,
        cfg.sinkhorn_iters,
        pre,
        sublayer_out=output,
        post_layer_mix=post,
        comb_res_mix=comb,
        norm_weight=hc.norm.weight,
        norm_eps=hc.norm.variance_epsilon,
        w_preshuffle_bf16=True,
        out_dtype="bf16",
    )
    return MegaMHCResult(
        updated, normalized, (next_pre, next_post.squeeze(-1), next_comb)
    )
