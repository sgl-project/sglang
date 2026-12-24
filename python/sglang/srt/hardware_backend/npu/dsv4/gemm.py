"""DSV4.1-Flash projection selection and load-time DeepGEMM weight preparation."""

import logging
import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Literal

import torch

from sglang.kernels.ops.gemm.npu_deep_gemm import npu_fp8_gemm
from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

# Marker consumed by weight_updater.py: online weight updates cannot refresh
# derived caches created from post-processed weights, so reject them loudly.
DEEPGEMM_CACHE_ERROR = (
    "DeepGEMM derived weight caches are not updated by online weight updates; "
    "reload the model instead."
)

_WARNED_KEYS: set[str] = set()


def _warn_once(key: str, message: str, *args) -> None:
    if key not in _WARNED_KEYS:
        _WARNED_KEYS.add(key)
        logger.warning(message, *args)


def mark_derived_weight_cache(module, active: bool) -> None:
    """Declare that ``module`` has a derived DeepGEMM cache weight_updater
    cannot refresh. Clear only our own marker so unrelated caches survive."""
    if active:
        module._derived_weight_cache_error = DEEPGEMM_CACHE_ERROR
    elif getattr(module, "_derived_weight_cache_error", None) == DEEPGEMM_CACHE_ERROR:
        del module._derived_weight_cache_error


def projection_enabled(
    config, *, projection: Literal["lm_head", "wq_b", "engram", "dspark_main"]
) -> bool:
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    flag = {
        "lm_head": envs.SGLANG_NPU_DSV41_BF16_LM_HEAD,
        "wq_b": envs.SGLANG_NPU_DSV41_FP8_WQ_B,
        "engram": envs.SGLANG_NPU_DSV41_FP8_ENGRAM,
        "dspark_main": envs.SGLANG_NPU_DSV41_FP8_DSPARK_MAIN_PROJ,
    }[projection]
    if not (
        flag.get()
        and getattr(config, "model_type", None) == "deepseek_v41"
        and getattr(config, "hidden_size", None) == 5120
        and is_npu_arch35()
    ):
        return False
    try:
        import deep_gemm
    except ImportError:
        _warn_once(
            "missing:deep_gemm",
            "DeepGEMM-Ascend is unavailable; keeping existing DSV4.1 projections",
        )
        return False
    entry = "bf16_gemm_nt" if projection == "lm_head" else "fp8_gemm_nt"
    if not callable(getattr(deep_gemm, entry, None)):
        _warn_once(
            f"missing_entry:{entry}",
            "DeepGEMM-Ascend has no %s; keeping existing projection",
            entry,
        )
        return False
    if projection != "lm_head" and not callable(
        getattr(deep_gemm, "transform_sf_into_required_layout", None)
    ):
        _warn_once(
            "missing_transform_sf",
            "DeepGEMM-Ascend has no transform_sf_into_required_layout; "
            "keeping existing FP8 projection",
        )
        return False
    return True


def prepare_fp8_projection(layer, *, input_size: int, output_size: int):
    """Keep FP8 bytes and decode scales; never requantize checkpoint weights.

    Accept checkpoint [N,K]/[N,K/32], paired [N,K]/[N,K/64,2],
    and processed CANN [K,N]/[K/64,N,2].
    Unsupported quantization formats keep their existing linear implementation.
    """
    if getattr(layer, "bias", None) is not None or getattr(
        layer, "gather_output", False
    ):
        return None
    weight = getattr(layer, "weight", None)
    if weight is None or not torch.is_tensor(weight):
        return None
    weight = weight.detach()
    scale = getattr(layer, "weight_scale_inv", None)
    if scale is None:
        scale = getattr(layer, "weight_scale", None)
    if (
        weight.dtype != torch.float8_e4m3fn
        or not torch.is_tensor(scale)
        or input_size % 64
    ):
        return None
    ue8m0 = scale.dtype in (torch.uint8, torch.float8_e8m0fnu) or getattr(
        scale, "format_ue8m0", False
    )
    scale = scale.detach()
    if weight.shape == (input_size, output_size) and scale.shape == (
        input_size // 64,
        output_size,
        2,
    ):
        weight = weight.T
        scale = scale.transpose(0, 1).reshape(output_size, -1)
    if weight.shape != (output_size, input_size):
        return None
    if scale.shape == (output_size, input_size // 64, 2):
        scale = scale.reshape(output_size, input_size // 32)
    if scale.shape != (output_size, input_size // 32):
        # UE8M0 block checkpoints can be expanded to group-32 without changing
        # the FP8 payload. Arbitrary FP32 block scales keep the original path.
        method = getattr(layer, "quant_method", None)
        config = getattr(method, "quant_config", None)
        block = getattr(config, "weight_block_size", None)
        ue8m0 = ue8m0 or getattr(config, "scale_fmt", None) == "ue8m0"
        if not ue8m0 or block is None or block[1] % 32 or input_size % block[1]:
            return None
        bn, bk = block
        if scale.shape != ((output_size + bn - 1) // bn, input_size // bk):
            return None
        scale = scale.repeat_interleave(bn, 0)[:output_size].repeat_interleave(
            bk // 32, 1
        )
    if scale.dtype == torch.float8_e8m0fnu:
        scale = scale.view(torch.uint8)
    if scale.dtype == torch.uint8:
        scale = (scale.to(torch.int32) << 23).view(torch.float32)
    elif scale.dtype != torch.float32:
        return None
    # DeepGEMM's scale packer only consumes UE8M0 (sign-free, mantissa-free)
    # values. Validate every accepted layout, including [N, K/32] and
    # [N, K/64, 2], so arbitrary FP32 scales never reach the UE8M0 packer.
    bits = scale.contiguous().view(torch.int32)
    if (bits & 0x807FFFFF).any().item():
        return None
    try:
        import deep_gemm
    except ImportError:
        return None
    transform = getattr(deep_gemm, "transform_sf_into_required_layout", None)
    if not callable(transform):
        return None

    # Scale is already [N, K/32], including after block-scale expansion above.
    # B's row granularity is 1; 32 would require only ceil(N/32) input rows.
    packed = transform(
        scale.contiguous(), output_size, input_size, recipe=(1, 1, 32), is_sfa=False
    )
    return weight.contiguous(), packed


def _fallback_projection(layer, x):
    # LoRA wrappers and sharded layers (e.g. CP decode attn-TP) invalidate the
    # cached preparation. Fall back to the original linear implementation.
    if isinstance(x, tuple) and (
        hasattr(layer, "base_layer") or getattr(layer, "lora_active", False)
    ):
        # LoRA wrappers take the raw hidden states, not a prequantized pair.
        return layer(x[0])
    return layer(x)


def _cached_weight_matches_layer(layer, weight) -> bool:
    if not isinstance(weight, (tuple, list)) or len(weight) != 2:
        return False
    prepared = weight[0]
    if not torch.is_tensor(prepared) or prepared.ndim != 2:
        return False
    layer_weight = getattr(layer, "weight", None)
    if torch.is_tensor(layer_weight) and layer_weight.ndim == 2:
        out_features, in_features = prepared.shape
        if layer_weight.shape not in (
            (out_features, in_features),
            (in_features, out_features),
        ):
            return False
    return True


def _ensure_mn_major_scale_2d(scale: torch.Tensor) -> torch.Tensor:
    """Ensure a 2D [M, K/64] int16 scale has strict MN-major stride (1, M).

    PyTorch ignores size-1 dims in ``is_contiguous()``, so
    ``scale.T.contiguous().T`` is a no-op when ``M == 1`` and leaves
    ``stride(0) != 1``, triggering DeepGEMM's fallback ``transform_sf``
    kernel. Sliced MN-major scales with ``stride(1) != M`` fail the same check.
    """
    m = scale.shape[0]
    if scale.stride(0) == 1 and scale.stride(1) == m:
        return scale
    if m == 1:
        if scale.stride(1) != 1:
            scale = scale.contiguous()
        return scale.as_strided(scale.shape, (1, 1))
    return scale.T.contiguous().T


def _normalize_activation_scale(scale, qx_shape, qx2, input_size):
    """Normalize a pre-quantized MXFP8 activation scale to [M, K/64] int16.

    The caller may pass raw UE8M0 bytes (uint8/e8m0) or already packed int16
    words, with either the same leading dims as qx or flattened to [M, ...].
    Anything else is rejected so an FP32 scale is never reinterpreted as
    exponent bytes.
    """
    if not torch.is_tensor(scale) or scale.dtype not in (
        torch.uint8,
        torch.float8_e8m0fnu,
        torch.int16,
    ):
        return None
    m = qx2.shape[0]
    expected_k = input_size // 64
    if (
        scale.dtype == torch.int16
        and scale.ndim == 2
        and scale.shape == (m, expected_k)
    ):
        return scale
    if scale.dtype == torch.float8_e8m0fnu:
        scale = scale.view(torch.uint8)
    if scale.dtype == torch.uint8:
        if scale.ndim < 1 or scale.shape[-1] % 2:
            return None
        if not scale.is_contiguous():
            scale = scale.contiguous()
        scale = scale.view(torch.int16)
    if scale.ndim < 1:
        return None
    if scale.ndim >= 2 and scale.shape[0] == m:
        scale = scale.reshape(m, -1)
    elif len(qx_shape) >= 2 and tuple(scale.shape[: len(qx_shape) - 1]) == tuple(
        qx_shape[:-1]
    ):
        scale = scale.reshape(m, -1)
    else:
        return None
    if scale.shape[1] != expected_k:
        return None
    return scale


def can_use_fp8_projection(layer) -> bool:
    """Whether ``layer`` can execute via its prepared DeepGEMM FP8 weight."""
    weight = getattr(layer, "_npu_deepgemm_weight", None)
    return (
        weight is not None
        and not hasattr(layer, "base_layer")
        and not getattr(layer, "lora_active", False)
        and _cached_weight_matches_layer(layer, weight)
    )


def quantize_fp8_activation(x: torch.Tensor):
    """Quantize 2D BF16 hidden states to MXFP8 + MN-major int16 scales once so
    multiple projections (e.g. attention wq_b and indexer wq_b) can share."""
    if (
        not torch.is_tensor(x)
        or x.dtype != torch.bfloat16
        or x.ndim != 2
        or not x.numel()
        or x.shape[1] % 64
    ):
        return None
    x_2d = x if x.is_contiguous() else x.contiguous()
    qx, scale = torch.ops.npu.npu_dynamic_mx_quant(x_2d, dst_type=torch.float8_e4m3fn)
    if not torch.is_tensor(qx) or qx.ndim != 2 or qx.shape != x.shape:
        return None
    if not qx.is_contiguous():
        qx = qx.contiguous()
    scale = _normalize_activation_scale(scale, x.shape, qx, x.shape[1])
    if scale is None:
        return None
    return qx, _ensure_mn_major_scale_2d(scale)


def apply_fp8_projection(layer, x):
    """Use prepared FP8 weights; preserve the ordinary linear API otherwise."""
    weight = getattr(layer, "_npu_deepgemm_weight", None)
    if (
        weight is None
        or hasattr(layer, "base_layer")
        or getattr(layer, "lora_active", False)
    ):
        return _fallback_projection(layer, x)
    if not _cached_weight_matches_layer(layer, weight):
        return _fallback_projection(layer, x)

    input_size = weight[0].shape[1]
    if isinstance(x, tuple):
        qx, scale = x
        shape = qx.shape
        if qx.ndim < 2 or qx.shape[-1] != input_size:
            return _fallback_projection(layer, x)
        if not qx.numel():
            return (
                qx.new_empty((*shape[:-1], weight[0].shape[0]), dtype=torch.bfloat16),
                None,
            )
        qx2 = (
            qx
            if (qx.ndim == 2 and qx.is_contiguous())
            else qx.reshape(-1, qx.shape[-1]).contiguous()
        )
        scale = _normalize_activation_scale(scale, shape, qx2, input_size)
        if scale is None:
            return _fallback_projection(layer, x)
        qx = qx2
    else:
        if x.dtype != torch.bfloat16 or x.ndim < 2 or x.shape[-1] != input_size:
            return _fallback_projection(layer, x)
        shape = x.shape
        if not x.numel():
            return x.new_empty((*shape[:-1], weight[0].shape[0])), None
        x_2d = (
            x
            if (x.ndim == 2 and x.is_contiguous())
            else x.reshape(-1, shape[-1]).contiguous()
        )
        # Retain CANN's existing dynamic quantization algorithm. Only GEMM and
        # its scale layout change; no extra rounding of the activation is added.
        qx, scale = torch.ops.npu.npu_dynamic_mx_quant(
            x_2d, dst_type=torch.float8_e4m3fn
        )
        if not torch.is_tensor(qx) or qx.ndim != 2:
            return _fallback_projection(layer, x)
        if not qx.is_contiguous():
            qx = qx.contiguous()
        scale = _normalize_activation_scale(scale, shape, qx, input_size)
        if scale is None:
            return _fallback_projection(layer, x)
    # DeepGEMM consumes paired exponent words in MN-major layout.
    scale = _ensure_mn_major_scale_2d(scale)
    result = npu_fp8_gemm((qx, scale), weight)
    out = result if len(shape) == 2 else result.reshape(*shape[:-1], result.shape[-1])
    return out, None


def can_use_bf16_head(x, weight) -> bool:
    return (
        x.dtype == weight.dtype == torch.bfloat16
        and x.ndim == weight.ndim == 2
        and weight.is_contiguous()
        and weight.shape[1] % 64 == 0
        and weight.shape[0] % 16 == 0
    )


_V41F_DECODE_MS = tuple(range(16, 273, 16))
_FP8_GEMM_MS = (
    1,
    16,
    32,
    48,
    64,
    80,
    96,
    112,
    128,
    160,
    192,
    224,
    256,
    320,
    384,
    448,
    512,
    768,
    1024,
    1536,
    2048,
    3072,
    4096,
)
_LM_HEAD_MS = (1, 16, 32, 48, 64, 96, 128, 192, 256, 512)


def _configured_graph_bs() -> set[int]:
    bs: set[int] = set()
    try:
        from sglang.srt.runtime_context import get_exec

        cfg = get_exec().graph.cuda_graph_config
    except Exception:
        return bs
    if cfg is None:
        return bs
    for phase in (getattr(cfg, "decode", None), getattr(cfg, "prefill", None)):
        values = getattr(phase, "bs", None)
        if values:
            for m in values:
                if isinstance(m, int) and m > 0:
                    bs.add(m)
    return bs


def _resolve_precompile_sharding() -> tuple[int, int, Any]:
    local_world: int | None = None
    world_str = os.environ.get("LOCAL_WORLD_SIZE")
    if world_str is not None:
        try:
            parsed = int(world_str)
            if parsed > 0:
                local_world = parsed
        except ValueError:
            pass
    if local_world is None:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            dev_count = (
                torch.npu.device_count()
                if hasattr(torch, "npu") and torch.npu.is_available()
                else 1
            )
            world_size = torch.distributed.get_world_size()
            local_world = max(1, min(world_size, max(1, dev_count)))
        else:
            local_world = 1

    if torch.distributed.is_available() and torch.distributed.is_initialized():
        tp_group = None
        try:
            from sglang.srt.runtime_context import get_parallel

            tp_group = get_parallel().tp_group
        except Exception:
            tp_group = None
        if tp_group is not None and int(getattr(tp_group, "world_size", 0)) >= 1:
            tp_size = int(tp_group.world_size)
            tp_rank = int(tp_group.rank_in_group)
            shard_world = max(1, min(tp_size, local_world))
            return tp_rank % shard_world, shard_world, tp_group

    rank_str = os.environ.get("LOCAL_RANK")
    if rank_str is not None and world_str is not None:
        try:
            local_rank = int(rank_str)
            env_world = int(world_str)
            if 0 <= local_rank < env_world:
                return local_rank, env_world, None
        except ValueError:
            pass
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank() % local_world, local_world, None
    return 0, 1, None


def _collect_bf16_precompile_shapes(model) -> set[tuple[int, int, torch.dtype]]:
    shapes: set[tuple[int, int, torch.dtype]] = set()
    lm_head = getattr(model, "lm_head", None)
    lm_weight = getattr(lm_head, "weight", None)
    if (
        torch.is_tensor(lm_weight)
        and lm_weight.dtype == torch.bfloat16
        and lm_weight.ndim == 2
        and lm_weight.shape[1] % 64 == 0
        and lm_weight.shape[0] % 16 == 0
    ):
        lp = getattr(model, "logits_processor", None)
        if lp is not None and getattr(lp, "use_npu_bf16_lm_head", False):
            gather_in_weight_dtype = getattr(
                lp, "do_tensor_parallel_all_gather", False
            ) and not (
                getattr(lp, "use_fp32_lm_head", False)
                or getattr(lp, "use_fp32_lm_head_output", False)
            )
            out_dtype = lm_weight.dtype if gather_in_weight_dtype else torch.float32
            shapes.add((int(lm_weight.shape[0]), int(lm_weight.shape[1]), out_dtype))
        elif getattr(model, "_use_npu_bf16_lm_head", False):
            shapes.add(
                (int(lm_weight.shape[0]), int(lm_weight.shape[1]), torch.bfloat16)
            )

    markov = getattr(model, "markov_head", None)
    if (
        markov is not None
        and getattr(model, "lm_head", None) is not None
        and getattr(markov, "_use_npu_bf16_lm_head", False)
        and getattr(markov, "_opt_markov_w2_bf16", False)
    ):
        # A shared-vocab DSpark draft configures its lm_head and TP shard in
        # attach_shared_modules(); skipping until then avoids compiling the
        # unsharded shape.
        shard = getattr(markov, "_tp_shard", None)
        w2 = getattr(getattr(markov, "markov_w2", None), "weight", None)
        if torch.is_tensor(w2) and w2.dtype == torch.bfloat16 and w2.ndim == 2:
            n_rows = (
                int(shard.org_vocab_end - shard.org_vocab_start)
                if shard is not None
                else int(w2.shape[0])
            )
            k_cols = int(w2.shape[1])
            out_dtype = torch.bfloat16 if shard is not None else torch.float32
            if n_rows > 0 and n_rows % 16 == 0 and k_cols % 64 == 0:
                shapes.add((n_rows, k_cols, out_dtype))
    return shapes


def precompile_dsv41_projections(model, *, barrier: bool = True) -> int:
    """Dry-run compile DSV4.1 DeepGEMM kernels across local ranks at load time.

    Uses ``device="meta"`` operands under ``deep_gemm._C.set_dry_run(True)``
    so bisheng/ld.lld caches are populated in parallel before serving starts.
    """
    if not envs.SGLANG_NPU_DSV41_DEEPGEMM_PRECOMPILE.get():
        return 0
    try:
        import deep_gemm
    except ImportError:
        return 0
    set_dry_run = getattr(getattr(deep_gemm, "_C", None), "set_dry_run", None)
    if not callable(set_dry_run):
        set_dry_run = getattr(deep_gemm, "set_dry_run", None)
    if not callable(set_dry_run):
        return 0

    fp8_shapes: set[tuple[int, int]] = set()
    has_v41f_decode = False
    has_v41f_einsum = False
    has_v41f_o = False
    for module in model.modules():
        prepared = getattr(module, "_npu_deepgemm_weight", None)
        if (
            isinstance(prepared, (tuple, list))
            and len(prepared) == 2
            and torch.is_tensor(prepared[0])
            and prepared[0].ndim == 2
        ):
            fp8_shapes.add((int(prepared[0].shape[0]), int(prepared[0].shape[1])))
        if getattr(module, "use_v41f_wv_o_proj", False):
            has_v41f_decode = True
        if getattr(module, "use_v41f_fp8_einsum", False):
            has_v41f_einsum = True
        if getattr(module, "_v41f_o", None) is not None:
            has_v41f_o = True

    fp8_gemm_nt = getattr(deep_gemm, "fp8_gemm_nt", None)
    bf16_gemm_nt = getattr(deep_gemm, "bf16_gemm_nt", None)
    fp8_einsum = getattr(deep_gemm, "fp8_einsum", None)
    v41f_op = getattr(getattr(deep_gemm, "experimental", None), "v41f_wv_o_proj", None)

    if has_v41f_einsum and has_v41f_o and callable(fp8_gemm_nt):
        fp8_shapes.add((5120, 8192))
    bf16_shapes = _collect_bf16_precompile_shapes(model)

    graph_bs = _configured_graph_bs()
    fp8_ms = sorted(set(_FP8_GEMM_MS) | graph_bs)
    lm_head_ms = sorted(set(_LM_HEAD_MS) | graph_bs)

    jobs = []
    if callable(fp8_gemm_nt):
        for n, k in sorted(fp8_shapes):
            for m in fp8_ms:

                def _job_fp8(m=m, n=n, k=k):
                    a = (
                        torch.empty((m, k), dtype=torch.float8_e4m3fn, device="meta"),
                        torch.empty_strided(
                            (m, k // 64), (1, m), dtype=torch.int16, device="meta"
                        ),
                    )
                    b = (
                        torch.empty((n, k), dtype=torch.float8_e4m3fn, device="meta"),
                        torch.empty_strided(
                            (n, k // 64), (1, n), dtype=torch.int16, device="meta"
                        ),
                    )
                    d = torch.empty((m, n), dtype=torch.bfloat16, device="meta")
                    fp8_gemm_nt(a, b, d, recipe=(1, 1, 32))

                jobs.append(_job_fp8)

    if callable(bf16_gemm_nt):
        for n, k, out_dtype in sorted(
            bf16_shapes, key=lambda item: (item[0], item[1], str(item[2]))
        ):
            for m in lm_head_ms:

                def _job_bf16(m=m, n=n, k=k, out_dtype=out_dtype):
                    a = torch.empty((m, k), dtype=torch.bfloat16, device="meta")
                    b = torch.empty((n, k), dtype=torch.bfloat16, device="meta")
                    d = torch.empty((m, n), dtype=out_dtype, device="meta")
                    bf16_gemm_nt(a, b, d)

                jobs.append(_job_bf16)

    if has_v41f_decode and callable(v41f_op):
        for m in _V41F_DECODE_MS:

            def _job_v41f(m=m):
                x = (
                    torch.empty((m, 8, 4096), dtype=torch.float8_e4m3fn, device="meta"),
                    torch.empty_strided(
                        (m, 8, 64), (1, 64 * m, m), dtype=torch.int16, device="meta"
                    ),
                )
                wv = (
                    torch.empty(
                        (8, 1024, 4096), dtype=torch.float8_e4m3fn, device="meta"
                    ),
                    torch.empty_strided(
                        (8, 1024, 64),
                        (64 * 1024, 1, 1024),
                        dtype=torch.int16,
                        device="meta",
                    ),
                )
                o_w = (
                    torch.empty((5120, 8192), dtype=torch.float8_e4m3fn, device="meta"),
                    torch.empty_strided(
                        (5120, 128), (1, 5120), dtype=torch.int16, device="meta"
                    ),
                )
                y = torch.empty((m, 5120), dtype=torch.bfloat16, device="meta")
                v41f_op(x, wv, o_w, y)

            jobs.append(_job_v41f)

    if has_v41f_einsum and callable(fp8_einsum):
        for m in fp8_ms:

            def _job_einsum(m=m):
                x = (
                    torch.empty((m, 8, 4096), dtype=torch.float8_e4m3fn, device="meta"),
                    torch.empty_strided(
                        (m, 8, 64), (1, 64 * m, m), dtype=torch.int16, device="meta"
                    ),
                )
                wv = (
                    torch.empty(
                        (8, 1024, 4096), dtype=torch.float8_e4m3fn, device="meta"
                    ),
                    torch.empty_strided(
                        (8, 1024, 64),
                        (64 * 1024, 1, 1024),
                        dtype=torch.int16,
                        device="meta",
                    ),
                )
                mid_fp8 = torch.empty(
                    (m, 8, 1024), dtype=torch.float8_e4m3fn, device="meta"
                )
                mid_sf = torch.empty_strided(
                    (m, 128), (1, m), dtype=torch.int16, device="meta"
                )
                fp8_einsum(
                    "bhr,hdr->bhd",
                    x,
                    wv,
                    (mid_fp8, mid_sf),
                    recipe=(1, 1, 32),
                )

            jobs.append(_job_einsum)

    shard_rank, shard_world, barrier_group = _resolve_precompile_sharding()
    my_jobs = jobs[shard_rank::shard_world]
    has_npu_stream = hasattr(torch, "npu") and torch.npu.is_available()

    tic = time.perf_counter()
    if my_jobs:
        if has_npu_stream:
            torch.npu.current_stream()
        default_workers = max(1, (os.cpu_count() or 1) // shard_world)
        try:
            env_workers = int(os.environ.get("DG_PRECOMPILE_WORKERS", default_workers))
        except ValueError:
            env_workers = default_workers
        max_workers = max(1, min(len(my_jobs), env_workers))

        def _run_job(fn):
            if has_npu_stream:
                torch.npu.current_stream()
            try:
                fn()
            except Exception as exc:
                _warn_once(
                    f"precompile_failed:{type(exc).__name__}",
                    "DSV4.1 DeepGEMM precompile job failed (%s); "
                    "continuing with lazy JIT compilation",
                    exc,
                )

        set_dry_run(True)
        try:
            with ThreadPoolExecutor(
                max_workers=max_workers, thread_name_prefix="dsv41-dg-precompile"
            ) as pool:
                list(pool.map(_run_job, my_jobs))
        finally:
            set_dry_run(False)

        logger.info(
            "DSV4.1 DeepGEMM precompile: rank_slice=%d/%d jobs=%d/%d in %.2fs",
            shard_rank,
            shard_world,
            len(my_jobs),
            len(jobs),
            time.perf_counter() - tic,
        )

    if barrier:
        if barrier_group is not None:
            if int(getattr(barrier_group, "world_size", 1)) > 1:
                barrier_group.barrier()
        elif torch.distributed.is_available() and torch.distributed.is_initialized():
            if torch.distributed.get_world_size() > 1:
                torch.distributed.barrier()
    return len(my_jobs)
