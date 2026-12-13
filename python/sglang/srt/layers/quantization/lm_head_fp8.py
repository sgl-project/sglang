"""Opt-in block-FP8 projection for a bf16 lm_head.

At decode the lm_head is often the largest single weight read of a step
(248320 x 2048 = 1.017 GB in bf16, and with speculative decoding it is read once
per draft step plus once per verify step). On memory-bound GPUs that read already
runs at ~90% of the bandwidth roof, so re-tiling cannot pay; halving the bytes can.

The weight is quantized block-wise [128, 128] (same block as an FP8 checkpoint),
activations per token group of the same K block, and the logits stay float32 so
the sampler sees the same dtype as the bf16 path.

Opt-in (``--quantize-lm-head-fp8`` or ``SGLANG_QUANTIZE_LM_HEAD_FP8=1``): it
changes the logits, so the checkpoint's own dtype stays the default.
"""

from __future__ import annotations

import gc
import logging
import weakref
from typing import Optional, Tuple

import torch

from sglang.srt.layers.quantization.base_config import QuantizeMethodBase
from sglang.srt.platforms import current_platform
from sglang.srt.utils import ceil_align

logger = logging.getLogger(__name__)

BLOCK_N = 128
BLOCK_K = 128
_FP8_MAX = torch.finfo(torch.float8_e4m3fn).max
_FP8_MIN = torch.finfo(torch.float8_e4m3fn).min
# Block-quant scale attribute name used across the tree (fp8.py:763).
_SCALE_ATTR = "weight_scale_inv"
# Parameter attributes a reload needs to shard the head correctly again.
_LOADER_ATTRS = ("input_dim", "output_dim", "weight_loader", "packed_dim", "packed_factor")


def per_block_cast(
    w: torch.Tensor,
    block_n: int = BLOCK_N,
    block_k: int = BLOCK_K,
    row_chunk: int = 8192,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Symmetric block-wise FP8 cast of a 2-D weight, in the layout the kernel wants.

    Rows are cast a chunk at a time: a float32 copy of a 248k x 2048 head is 2 GB,
    which the caching allocator would keep reserved for the rest of the process.

    N/K are ceil-aligned to the block so a non-128-divisible vocab shard
    (TP8 / --lm-head-vp-size) is quantized instead of silently skipped. Padding
    rows are zeros, so they never raise a block amax and the real rows keep the
    exact scale they would have had under floor division. For N%128==0 this is
    bit-identical to a plain floor-divided cast.
    """
    assert row_chunk % block_n == 0, "row_chunk must be a multiple of block_n"
    n, k = w.shape
    n_pad, k_pad = ceil_align(n, block_n), ceil_align(k, block_k)
    scale = torch.empty(n_pad // block_n, k_pad // block_k, dtype=torch.float32, device=w.device)
    q = torch.empty(n_pad, k_pad, dtype=torch.float8_e4m3fn, device=w.device)
    for r0 in range(0, n_pad, row_chunk):
        r1 = min(r0 + row_chunk, n_pad)
        wb = torch.zeros(r1 - r0, k_pad, dtype=w.dtype, device=w.device)
        src = w[r0 : min(r1, n)]
        wb[: src.shape[0], :k] = src
        wb = wb.view(-1, block_n, k_pad // block_k, block_k).float()
        amax = wb.abs().amax(dim=(1, 3), keepdim=True).clamp_min(1e-12)
        s = amax / _FP8_MAX
        scale[r0 // block_n : r1 // block_n] = s.view(-1, k_pad // block_k)
        q[r0:r1] = (wb / s).clamp(_FP8_MIN, _FP8_MAX).view(r1 - r0, k_pad).to(torch.float8_e4m3fn)
        del wb
    # Return the real (unpadded) weight rows; scale keeps ceil(N/128) rows, which
    # is exactly what prepare_block_fp8_matmul_inputs asserts (cdiv(N, block_n)).
    return q[:n, :k].contiguous(), scale


def per_token_group_cast(
    x: torch.Tensor, block_k: int = BLOCK_K
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Dynamic per-token-group FP8 cast of the activations."""
    x = x.reshape(-1, x.shape[-1])
    m, k = x.shape
    xg = x.view(m, k // block_k, block_k).float()
    amax = xg.abs().amax(dim=-1, keepdim=True).clamp_min(1e-12)
    scale = amax / _FP8_MAX
    q = (xg / scale).clamp(_FP8_MIN, _FP8_MAX)
    return q.view(m, k).to(torch.float8_e4m3fn), scale.view(m, k // block_k)


def _copy_loader_attrs(src: torch.Tensor, dst: torch.Tensor) -> None:
    for attr in _LOADER_ATTRS:
        if hasattr(src, attr):
            setattr(dst, attr, getattr(src, attr))


def _deref(ref):
    """Owner/borrower models are held weakly: assigning an nn.Module to a module
    attribute would register it as a *child* and create a cycle (model -> head ->
    model), which blows up every children() walk (e.g. the rope-cache reserve)."""
    return ref() if isinstance(ref, weakref.ReferenceType) else ref


def _fail_closed(layer: torch.nn.Module, reason: str) -> None:
    """Refuse to serve weights we cannot vouch for (tree convention: a string on
    ``model._weights_invalid_error`` makes ModelRunner.forward raise until the
    weights are reloaded). Never quantize or keep silent garbage."""
    logger.error("quantize-lm-head-fp8: %s", reason)
    models = [_deref(getattr(layer, "_lm_head_fp8_owner_model", None))]
    models += [m() for _, m, _ in getattr(layer, "_lm_head_fp8_borrowers", ()) if m is not None]
    marked = False
    for model in models:
        if model is not None:
            model._weights_invalid_error = f"quantize-lm-head-fp8: {reason}"
            marked = True
    if not marked:
        raise RuntimeError(f"quantize-lm-head-fp8: {reason}")


def _guard_head_weight_loader(module: torch.nn.Module, param: torch.Tensor) -> None:
    """Record that a checkpoint weight reached this head, and refuse a bf16 write
    into an FP8 parameter (that would keep a stale block scale).

    ``restore_weights_before_loading`` hands the loader an *uninitialized* bf16
    parameter; if no checkpoint weight ever arrives (a partial update, or a
    borrower pass whose checkpoint has no head), quantizing it would publish
    garbage. The write flag lets process_weights_after_loading tell those cases
    apart, and the dtype guard keeps a skipped restore from silently casting.
    """
    orig = getattr(param, "weight_loader", None)
    if orig is None or getattr(orig, "_lm_head_fp8_guard", False):
        return

    def guarded(p, loaded_weight, *args, **kwargs):
        if p.dtype == torch.float8_e4m3fn and getattr(
            loaded_weight, "dtype", None
        ) != torch.float8_e4m3fn:
            _fail_closed(
                module,
                "checkpoint weight arrived for an FP8 lm_head that was not restored; "
                "reload weights before serving",
            )
            return
        orig(p, loaded_weight, *args, **kwargs)
        module._lm_head_fp8_loaded = True

    guarded._lm_head_fp8_guard = True
    param.weight_loader = guarded


def _install_fp8_head(
    module: torch.nn.Module,
    q: torch.Tensor,
    scale: torch.Tensor,
    method: LmHeadFp8Method,
) -> None:
    """Replace the head weight with its FP8 copy, preserving loader attributes.

    The scale is a registered Parameter so offload / state_dict / memory
    accounting can see it. The quant state is also carried on the tensor so a
    draft that binds only the weight tensor (set_embed_and_head) can recover it.
    """
    new = torch.nn.Parameter(q, requires_grad=False)
    _copy_loader_attrs(module.weight, new)
    module.weight = new
    module.register_parameter(_SCALE_ATTR, torch.nn.Parameter(scale, requires_grad=False))
    module.quant_method = method
    module._lm_head_fp8_owner = True
    new._lm_head_fp8_scale = getattr(module, _SCALE_ATTR)
    new._lm_head_fp8_method = method
    new._lm_head_fp8_owner_module = module
    _guard_head_weight_loader(module, new)


def _quantize_head_in_place(module: torch.nn.Module, block_n: int, block_k: int) -> None:
    """Cast a bf16 head weight to block-FP8 (load-time rewrite and online update)."""
    q, scale = per_block_cast(module.weight.data, block_n, block_k)
    _install_fp8_head(module, q, scale, module.quant_method)
    module._lm_head_fp8_restored = False


def _register_borrower(
    src_head: torch.nn.Module,
    dst_head: torch.nn.Module,
    dst_model: Optional[torch.nn.Module],
    kind: str,
) -> None:
    """Remember who borrows this head so an update can refresh them (or fail closed)."""
    borrowers = getattr(src_head, "_lm_head_fp8_borrowers", None)
    if borrowers is None:
        borrowers = []
        src_head._lm_head_fp8_borrowers = borrowers
    for dst_ref, _, k in borrowers:
        if dst_ref() is dst_head and k == kind:
            return
    borrowers.append(
        (
            weakref.ref(dst_head),
            weakref.ref(dst_model) if dst_model is not None else None,
            kind,
        )
    )


def _bind_borrowed_state(
    dst_head: torch.nn.Module, scale: torch.nn.Parameter, method: LmHeadFp8Method
) -> None:
    if getattr(dst_head, _SCALE_ATTR, None) is None:
        dst_head.register_parameter(_SCALE_ATTR, scale)
    if not isinstance(getattr(dst_head, "quant_method", None), LmHeadFp8Method):
        dst_head.quant_method = method
    # A borrowed head must not run the restore -> load -> requantize cycle: its
    # checkpoint has no head weight, so restore would leave uninitialized memory.
    dst_head._lm_head_fp8_borrowed = True


def _is_borrowed_pass(layer: torch.nn.Module) -> bool:
    """True when this restore/process visit belongs to a model that only borrows
    the head, i.e. a speculative draft sharing the target's head.

    Two sharing shapes: the draft binds the target's weight *tensor* (its own
    module, marked ``_lm_head_fp8_borrowed``), or the draft binds the target's
    *module* (``set_lm_head_from_target``) so both models enumerate the very same
    object. For the latter the pass is identified by the model being loaded.
    """
    if getattr(layer, "_lm_head_fp8_borrowed", False):
        return True
    owner_model = _deref(getattr(layer, "_lm_head_fp8_owner_model", None))
    if owner_model is None or not getattr(layer, "_lm_head_fp8_borrowers", None):
        return False
    from sglang.srt.model_loader.loader import get_load_pass_model

    current = get_load_pass_model()
    return current is not None and current is not owner_model


def _refresh_borrowers(layer: torch.nn.Module) -> None:
    """After the owner re-quantized, rebind every tensor borrower to the new copy.

    A borrower that no longer is its model's head (e.g. the draft later shared the
    whole module) is dropped; one that cannot be rebound fails the update closed
    rather than serving a stale head.
    """
    borrowers = getattr(layer, "_lm_head_fp8_borrowers", None)
    if not borrowers:
        return
    kept = []
    for dst_ref, model_ref, kind in borrowers:
        dst, model = dst_ref(), model_ref() if model_ref is not None else None
        if dst is None or dst is layer or kind == "module":
            if dst is not None and (model is None or getattr(model, "lm_head", None) is dst):
                kept.append((dst_ref, model_ref, kind))
            continue
        if model is not None and getattr(model, "lm_head", None) is not dst:
            continue  # the draft replaced this head; nothing to refresh
        try:
            if getattr(dst, "weight", None) is not layer.weight:
                dst.weight = layer.weight
            scale = getattr(layer, _SCALE_ATTR, None)
            if getattr(dst, _SCALE_ATTR, None) is not scale:
                dst.register_parameter(_SCALE_ATTR, scale)
            if not isinstance(getattr(dst, "quant_method", None), LmHeadFp8Method):
                dst.quant_method = layer.quant_method
            dst._lm_head_fp8_borrowed = True
        except Exception as exc:  # noqa: BLE001 - fail closed, never serve stale
            _fail_closed(layer, f"could not refresh a borrowed lm_head after update: {exc}")
            continue
        kept.append((dst_ref, model_ref, kind))
    layer._lm_head_fp8_borrowers = kept


class LmHeadFp8Method(QuantizeMethodBase):
    """Quantization method the logits processor calls as ``apply(layer, x, bias)``.

    Inherits QuantizeMethodBase so postprocess_weights finds a (no-op-safe)
    process_weights_after_loading instead of raising AttributeError, and so
    restore_weights_before_loading is actually invoked (loader.py gates on
    isinstance(QuantizeMethodBase)). Both hooks implement the online weight-update
    cycle: restore -> bf16 shape, reload, re-quantize. A head borrowed by a
    speculative draft sits that cycle out (see _is_borrowed_pass).
    """

    def __init__(self, block_n: int = BLOCK_N, block_k: int = BLOCK_K) -> None:
        self.block_n = block_n
        self.block_k = block_k

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        from sglang.kernels.ops.gemm import fp8_kernel

        in_shape = x.shape
        x = x.reshape(-1, in_shape[-1]).contiguous()
        if x.dtype != torch.bfloat16:
            x = x.to(torch.bfloat16)
        xq, xs = per_token_group_cast(x, self.block_k)
        out = fp8_kernel.w8a8_block_fp8_matmul_triton(
            xq,
            layer.weight,
            xs,
            getattr(layer, _SCALE_ATTR),
            [self.block_n, self.block_k],
            output_dtype=torch.float32,
        )
        if bias is not None:
            out = out + bias
        return out.view(*in_shape[:-1], out.shape[-1])

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        # Called on online weight update after fresh bf16 weights are loaded.
        if _is_borrowed_pass(layer):
            return
        if layer.weight.dtype == torch.float8_e4m3fn:
            _refresh_borrowers(layer)  # idempotent
            return
        if getattr(layer, "_lm_head_fp8_restored", False) and not getattr(
            layer, "_lm_head_fp8_loaded", False
        ):
            # Restored, but no checkpoint weight arrived for this head (a partial
            # update). Put the previous FP8 copy back verbatim instead of
            # quantizing uninitialized memory; fail closed if it is gone.
            prev = getattr(layer, "_lm_head_fp8_pre_update", None)
            if prev is None:
                _fail_closed(
                    layer,
                    "lm_head was restored for a weight update but no checkpoint weight "
                    "was loaded into it; reload weights before serving",
                )
                return
            layer.weight, scale = prev
            layer.register_parameter(_SCALE_ATTR, scale)
            layer._lm_head_fp8_restored = False
            layer._lm_head_fp8_pre_update = None
            logger.warning(
                "quantize-lm-head-fp8: no checkpoint weight arrived for lm_head in this "
                "update; kept the previous FP8 copy unchanged"
            )
            _refresh_borrowers(layer)
            return
        _quantize_head_in_place(layer, self.block_n, self.block_k)
        layer._lm_head_fp8_pre_update = None
        _refresh_borrowers(layer)

    def restore_weights_before_loading(self, layer: torch.nn.Module) -> None:
        # Undo the in-place FP8 repack so checkpoint bf16 weights can load again.
        if _is_borrowed_pass(layer):
            return
        if layer.weight.dtype != torch.float8_e4m3fn:
            return
        old = layer.weight
        n, k = old.shape
        bf16 = torch.nn.Parameter(
            torch.empty(n, k, dtype=torch.bfloat16, device=old.device),
            requires_grad=False,
        )
        _copy_loader_attrs(old, bf16)
        layer._lm_head_fp8_pre_update = (old, getattr(layer, _SCALE_ATTR, None))
        layer.weight = bf16
        layer.register_parameter(_SCALE_ATTR, None)
        layer._lm_head_fp8_restored = True
        layer._lm_head_fp8_loaded = False


def lm_head_fp8_enabled() -> bool:
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_exec

    if envs.SGLANG_QUANTIZE_LM_HEAD_FP8.get():
        return True
    return bool(getattr(get_exec().features, "quantize_lm_head_fp8", False))


def _spec_head_quant_compatible() -> bool:
    """Block-FP8 is incompatible with speculative token-map / EAGLE3 hot-token
    slicing: ``head.data[hot_token_id]`` selects scattered rows, but a block scale
    covers a contiguous 128-row block, so the sliced weight can neither reuse nor
    row-slice the block scale. Fail safe: leave the head bf16 for these configs
    instead of crashing at the first draft step. Full-tensor draft sharing (no hot
    tokens) is handled by propagate_lm_head_fp8_state below.
    """
    from sglang.srt.runtime_context import get_context, get_spec
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    # No speculative namespace published (plain decode) -> nothing slices the head.
    if not get_context().is_config_namespace_published("spec"):
        return True
    spec = get_spec()
    if getattr(spec, "speculative_token_map", None):
        return False
    algo = SpeculativeAlgorithm.from_string(getattr(spec, "speculative_algorithm", None))
    if algo.is_eagle3():
        return False
    return True


def propagate_lm_head_fp8_state(
    dst_head: torch.nn.Module,
    src_head: torch.nn.Module,
    dst_model: Optional[torch.nn.Module] = None,
) -> None:
    """When a draft binds the target's FP8 head, also bind the block scale + quant
    method, else the draft runs bf16 activations x fp8 weight (RuntimeError) or
    scale-less garbage logits.

    Covers both sharing shapes: the draft's own module holding the target's weight
    tensor, and the draft holding the target's module itself. No-op when the head
    is not FP8 or when src has no scale (e.g. the token-map path, gated off above).
    Call after set_embed_and_head / maybe_share_target_lm_head.
    """
    src_w = getattr(src_head, "weight", None)
    dst_w = getattr(dst_head, "weight", None)
    if src_w is None or dst_w is None or src_w.dtype != torch.float8_e4m3fn:
        return
    if dst_head is src_head:
        # Module sharing: both models visit this module on an online update, so
        # record the borrower to keep the closed loop on the owner's pass only.
        _register_borrower(src_head, dst_head, dst_model, "module")
        return
    if dst_w.data_ptr() != src_w.data_ptr():
        return  # only propagate when the draft actually shares the target tensor
    scale = getattr(src_head, _SCALE_ATTR, None)
    method = getattr(src_head, "quant_method", None)
    if scale is None or not isinstance(method, LmHeadFp8Method):
        return
    _bind_borrowed_state(dst_head, scale, method)
    _register_borrower(src_head, dst_head, dst_model, "tensor")


def install_lm_head_fp8_from_tensor(
    dst_head: torch.nn.Module,
    head: torch.Tensor,
    dst_model: Optional[torch.nn.Module] = None,
) -> None:
    """Tensor-only variant of propagate_lm_head_fp8_state for set_embed_and_head,
    which receives the weight tensor (not the source module). Reads the quant
    state attached at rewrite time. No-op for a bf16 head or a token-map slice
    (clone drops the attrs, and that combo is gated off by _spec_head_quant_compatible).
    """
    if head is None or getattr(head, "dtype", None) != torch.float8_e4m3fn:
        return
    scale = getattr(head, "_lm_head_fp8_scale", None)
    method = getattr(head, "_lm_head_fp8_method", None)
    owner = getattr(head, "_lm_head_fp8_owner_module", None)
    if scale is None or owner is None or not isinstance(method, LmHeadFp8Method):
        return
    dst_w = getattr(dst_head, "weight", None)
    if dst_w is None or dst_w.data_ptr() != head.data_ptr():
        return
    if dst_head is owner:
        return
    _bind_borrowed_state(dst_head, scale, method)
    _register_borrower(owner, dst_head, dst_model, "tensor")


def _device_supports_fp8_head(weight: torch.Tensor) -> bool:
    """The replacement apply always launches a Triton GPU block-FP8 matmul, so only
    convert on a CUDA device with FP8 capability. CPU bf16 heads (offload /
    device_map), ROCm (needs e4m3fnuz + a different matmul), XPU/NPU/MPS are skipped
    with a warning instead of crashing."""
    if not weight.is_cuda or not current_platform.is_cuda():
        return False
    major, minor = torch.cuda.get_device_capability(weight.device)
    return (major, minor) >= (8, 9)


def maybe_quantize_lm_head_fp8(model: torch.nn.Module, is_draft_worker: bool = False) -> int:
    """Quantize every eligible bf16 ``ParallelLMHead`` of ``model`` in place.

    Draft workers are skipped: a draft head that shares the target module inherits
    the target's quantization (propagate_lm_head_fp8_state covers tensor sharing).
    Modules that share one weight tensor share one FP8 copy. Returns the number of
    modules rewritten (0 when the flag is off or nothing is eligible).
    """
    from sglang.srt.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )

    if is_draft_worker or not lm_head_fp8_enabled():
        return 0
    if not _spec_head_quant_compatible():
        logger.warning(
            "quantize-lm-head-fp8: skipping — incompatible with speculative-token-map / "
            "EAGLE3 hot-token head slicing. The head stays bf16."
        )
        return 0

    # Tied heads: quantizing unties them and frees nothing (the bf16 tensor is still
    # referenced by the embedding), and net-adds 0.5x head bytes. Exclude
    # ParallelLMHead itself (it subclasses VocabParallelEmbedding) so a normal head
    # is not mistaken for a tied one.
    embed_ptrs = {
        m.weight.data_ptr()
        for m in model.modules()
        if isinstance(m, VocabParallelEmbedding)
        and not isinstance(m, ParallelLMHead)
        and getattr(m, "weight", None) is not None
    }

    cache = {}
    done = 0
    skipped = 0
    for _, module in model.named_modules():
        if not isinstance(module, ParallelLMHead):
            continue
        # LoRA-wrapped heads cache a bf16 reference (same gate as the logits
        # processor's LoRA dispatch).
        if hasattr(module, "set_lora") and hasattr(module, "apply_lora"):
            logger.warning("quantize-lm-head-fp8: skipping LoRA-wrapped lm_head")
            skipped += 1
            continue
        weight = getattr(module, "weight", None)
        if weight is None or weight.dtype == torch.float8_e4m3fn:
            skipped += 1
            continue
        if weight.dtype != torch.bfloat16 or weight.dim() != 2:
            logger.warning(
                "quantize-lm-head-fp8: skipping lm_head with dtype %s shape %s",
                weight.dtype,
                tuple(weight.shape),
            )
            skipped += 1
            continue
        if not _device_supports_fp8_head(weight):
            logger.warning(
                "quantize-lm-head-fp8: skipping lm_head on unsupported device %s "
                "(CUDA + sm>=89 required); head stays bf16",
                weight.device,
            )
            skipped += 1
            continue
        if weight.data_ptr() in embed_ptrs:
            logger.warning(
                "quantize-lm-head-fp8: skipping tied lm_head (no memory freed, would untie)"
            )
            skipped += 1
            continue
        n, k = weight.shape
        if k % BLOCK_K:
            logger.warning(
                "quantize-lm-head-fp8: skipping lm_head shape %s (K must be a multiple of %d)",
                (n, k),
                BLOCK_K,
            )
            skipped += 1
            continue
        key = weight.data_ptr()
        if key not in cache:
            cache[key] = per_block_cast(weight.data, BLOCK_N, BLOCK_K)
        q, scale = cache[key]
        _install_fp8_head(module, q, scale, LmHeadFp8Method(BLOCK_N, BLOCK_K))
        module._lm_head_fp8_owner_model = weakref.ref(model)
        done += 1

    if done:
        gc.collect()
        current_platform.empty_cache()
        logger.info(
            "quantize-lm-head-fp8: rewrote %d lm_head module(s) as block-FP8 [%d, %d]",
            done,
            BLOCK_N,
            BLOCK_K,
        )
    elif lm_head_fp8_enabled():
        # Enabled but nothing rewritten -> say why, instead of silence.
        logger.warning(
            "quantize-lm-head-fp8: enabled but 0 lm_head modules rewritten "
            "(%d skipped: device/dtype/tied/shape). No speedup will be observed.",
            skipped,
        )
    return done
