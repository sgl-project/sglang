"""AOT kernel selection and decode-context helpers for the MLX backend."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import mlx.core as mx
import numpy as np

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

SUPPORTED_PAGED_DECODE_HEAD_DIMS = frozenset({64, 128, 256})


def _load_metal_module(feature_flag: str):
    try:
        from sgl_kernel import metal
    except ImportError as exc:
        raise ImportError(
            "sgl_kernel.metal is not importable. Install sgl-kernel in the "
            f"active environment before enabling {feature_flag}."
        ) from exc

    import_error = getattr(metal, "_IMPORT_ERROR", None)
    if getattr(metal, "_metal", None) is None or import_error is not None:
        reason = f" Reason: {import_error}." if import_error is not None else ""
        raise ImportError(
            "sgl_kernel.metal is importable, but the native Metal extension "
            f"or metallib is not available.{reason} Install the Metal kernels "
            "with `python python/sglang/kernels/aot/setup_metal.py install` "
            "from the SGLang repo root in the active environment."
        ) from import_error
    return metal


def _load_metal_rope_pool_fused():
    return _load_metal_module("SGLANG_MLX_USE_CUSTOM_ROPE").rope_pool_fused


def _load_metal_paged_decode_attn():
    metal = _load_metal_module("SGLANG_MLX_USE_PAGED_DECODE_ATTN")
    return metal.paged_decode_attn, metal.paged_decode_attn_write_kv


def _load_metal_paged_decode_attn_quant():
    metal = _load_metal_module("SGLANG_MLX_USE_PAGED_DECODE_ATTN")
    native = getattr(metal, "_metal", None)
    if (
        getattr(native, "paged_decode_attn_quant", None) is None
        or getattr(native, "paged_decode_attn_quant_write_kv", None) is None
    ):
        return None, None
    return (
        getattr(metal, "paged_decode_attn_quant", None),
        getattr(metal, "paged_decode_attn_quant_write_kv", None),
    )


@dataclass
class MlxAOTRoPEKernel:
    base: float = 0.0
    config: dict[str, Any] = field(default_factory=dict)
    rope_pool_fused: Optional[Any] = None

    @property
    def enabled(self) -> bool:
        return (
            self.base > 0.0 and bool(self.config) and self.rope_pool_fused is not None
        )


@dataclass
class MlxAOTPagedDecodeKernel:
    head_dim: int = 0
    num_qo_heads: int = 0
    num_kv_heads: int = 0
    paged_decode_attn: Optional[Any] = None
    paged_decode_attn_write_kv: Optional[Any] = None
    paged_decode_attn_quant: Optional[Any] = None
    paged_decode_attn_quant_write_kv: Optional[Any] = None

    @property
    def enabled(self) -> bool:
        return (
            self.head_dim in SUPPORTED_PAGED_DECODE_HEAD_DIMS
            and self.num_qo_heads > 0
            and self.num_kv_heads > 0
            and self.num_qo_heads % self.num_kv_heads == 0
            and self.paged_decode_attn is not None
            and self.paged_decode_attn_write_kv is not None
        )

    @property
    def supports_quantized(self) -> bool:
        return (
            self.enabled
            and self.paged_decode_attn_quant is not None
            and self.paged_decode_attn_quant_write_kv is not None
        )


@dataclass
class MlxAOTKernelBuildInputs:
    sample_attn: Any
    n_kv_heads: int
    head_dim: int


@dataclass(frozen=True)
class MlxAOTKernelSpec:
    name: str
    kernel_attr: str
    is_enabled: Callable[[], bool]
    build: Callable[[MlxAOTKernelBuildInputs], Any]


@dataclass
class MlxAOTKernelSet:
    rope: MlxAOTRoPEKernel = field(default_factory=MlxAOTRoPEKernel)
    paged_decode_attn: MlxAOTPagedDecodeKernel = field(
        default_factory=MlxAOTPagedDecodeKernel
    )
    selected_kernel_names: tuple[str, ...] = ()


class MlxAOTKernelRegistry:
    """Registry for optional MLX AOT kernels.

    Each spec owns one kernel field on ``MlxAOTKernelSet``. The registry is the
    only place that checks kernel enablement policy and model support.
    """

    def __init__(self, specs: tuple[MlxAOTKernelSpec, ...]):
        self._specs = specs

    def build_kernel_set(
        self,
        *,
        sample_attn: Any,
        n_kv_heads: int,
        head_dim: int,
    ) -> MlxAOTKernelSet:
        inputs = MlxAOTKernelBuildInputs(
            sample_attn=sample_attn,
            n_kv_heads=n_kv_heads,
            head_dim=head_dim,
        )
        kernel_set = MlxAOTKernelSet()
        selected_kernel_names = []
        for spec in self._specs:
            if not spec.is_enabled():
                continue
            kernel = spec.build(inputs)
            if getattr(kernel, "enabled", False):
                if not hasattr(kernel_set, spec.kernel_attr):
                    raise ValueError(
                        f"AOT kernel {spec.name} targets unknown kernel-set "
                        f"attribute {spec.kernel_attr}"
                    )
                setattr(kernel_set, spec.kernel_attr, kernel)
                selected_kernel_names.append(spec.name)
        kernel_set.selected_kernel_names = tuple(selected_kernel_names)
        if kernel_set.selected_kernel_names:
            logger.info(
                "MLX AOT kernels selected: %s",
                ", ".join(kernel_set.selected_kernel_names),
            )
        return kernel_set


def _build_rope_kernel(inputs: MlxAOTKernelBuildInputs) -> MlxAOTRoPEKernel:
    from sglang.srt.hardware_backend.mlx.kv_cache.attention_contract import (
        get_num_heads,
    )

    sample_attn = getattr(inputs.sample_attn, "_inner", inputs.sample_attn)
    rope = getattr(sample_attn, "rope", None)
    if rope is None or getattr(rope, "traditional", False):
        return MlxAOTRoPEKernel()

    rope_dim = int(getattr(rope, "dims", 0))
    if rope_dim == 0:
        return MlxAOTRoPEKernel()
    if rope_dim != inputs.head_dim:
        # AOT kernel currently requires rope_dim == head_dim.
        return MlxAOTRoPEKernel()

    # The kernel computes vanilla RoPE from a scalar base. Scaled variants
    # such as YarnRoPE/Llama3RoPE/SuScaledRoPE expose no ``base`` and bake
    # their scaling into precomputed ``_freqs`` (plus an ``mscale`` factor
    # applied outside mx.fast.rope), while linear scaling keeps ``base`` but
    # sets ``scale != 1`` on nn.RoPE. The kernel has inputs for none of
    # these, so they must fall back to mx.fast.rope.
    base = getattr(rope, "base", None)
    if base is None:
        return MlxAOTRoPEKernel()
    if getattr(rope, "_freqs", None) is not None:
        return MlxAOTRoPEKernel()
    if float(getattr(rope, "mscale", 1.0)) != 1.0:
        return MlxAOTRoPEKernel()
    if float(getattr(rope, "scale", 1.0)) != 1.0:
        return MlxAOTRoPEKernel()
    base = float(base)

    num_qo_heads = get_num_heads(sample_attn)
    if num_qo_heads is None:
        return MlxAOTRoPEKernel()
    config = {
        "head_dim": int(inputs.head_dim),
        "rope_dim": rope_dim,
        "num_qo_heads": int(num_qo_heads),
        "num_kv_heads": int(inputs.n_kv_heads),
    }
    try:
        rope_pool_fused = _load_metal_rope_pool_fused()
    except Exception as exc:  # noqa: BLE001
        logger.info(
            "AOT Metal RoPE kernel not available (%s) - falling back to mx.fast.rope.",
            exc,
        )
        return MlxAOTRoPEKernel()

    logger.info(
        f"AOT Metal RoPE kernel ENABLED: head_dim={inputs.head_dim}, "
        f"n_heads={config['num_qo_heads']}, n_kv={config['num_kv_heads']}, "
        f"base={base}"
    )
    return MlxAOTRoPEKernel(
        base=base,
        config=config,
        rope_pool_fused=rope_pool_fused,
    )


def _build_paged_decode_attn_kernel(
    inputs: MlxAOTKernelBuildInputs,
) -> MlxAOTPagedDecodeKernel:
    from sglang.srt.hardware_backend.mlx.kv_cache.attention_contract import (
        get_num_heads,
    )

    head_dim = int(inputs.head_dim)
    num_kv_heads = int(inputs.n_kv_heads)
    if head_dim not in SUPPORTED_PAGED_DECODE_HEAD_DIMS or num_kv_heads <= 0:
        return MlxAOTPagedDecodeKernel()

    sample_attn = getattr(inputs.sample_attn, "_inner", inputs.sample_attn)
    num_qo_heads = get_num_heads(sample_attn)
    if (
        num_qo_heads is None
        or int(num_qo_heads) <= 0
        or int(num_qo_heads) % num_kv_heads != 0
    ):
        return MlxAOTPagedDecodeKernel()
    num_qo_heads = int(num_qo_heads)

    try:
        paged_decode_attn_fn, paged_decode_attn_write_kv_fn = (
            _load_metal_paged_decode_attn()
        )
    except Exception as exc:  # noqa: BLE001
        logger.info(
            "AOT Metal paged decode attention not available (%s) - "
            "falling back to mx.fast.scaled_dot_product_attention.",
            exc,
        )
        return MlxAOTPagedDecodeKernel()

    try:
        paged_decode_attn_quant_fn, paged_decode_attn_quant_write_kv_fn = (
            _load_metal_paged_decode_attn_quant()
        )
    except Exception:  # noqa: BLE001
        paged_decode_attn_quant_fn = None
        paged_decode_attn_quant_write_kv_fn = None

    logger.info(
        "AOT Metal paged decode attention ENABLED: head_dim=%d, n_heads=%d, n_kv=%d, quant=%s",
        head_dim,
        num_qo_heads,
        num_kv_heads,
        paged_decode_attn_quant_fn is not None
        and paged_decode_attn_quant_write_kv_fn is not None,
    )
    return MlxAOTPagedDecodeKernel(
        head_dim=head_dim,
        num_qo_heads=num_qo_heads,
        num_kv_heads=num_kv_heads,
        paged_decode_attn=paged_decode_attn_fn,
        paged_decode_attn_write_kv=paged_decode_attn_write_kv_fn,
        paged_decode_attn_quant=paged_decode_attn_quant_fn,
        paged_decode_attn_quant_write_kv=paged_decode_attn_quant_write_kv_fn,
    )


MLX_AOT_KERNEL_REGISTRY = MlxAOTKernelRegistry(
    specs=(
        MlxAOTKernelSpec(
            name="metal_rope_pool_fused",
            kernel_attr="rope",
            is_enabled=lambda: envs.SGLANG_MLX_USE_CUSTOM_ROPE.get(),
            build=_build_rope_kernel,
        ),
        MlxAOTKernelSpec(
            name="metal_paged_decode_attn",
            kernel_attr="paged_decode_attn",
            is_enabled=lambda: envs.SGLANG_MLX_USE_PAGED_DECODE_ATTN.get(),
            build=_build_paged_decode_attn_kernel,
        ),
    )
)


@dataclass
class MlxAOTRoPEContext:
    kernel: MlxAOTRoPEKernel
    kv_pool: Any
    new_token_slots: Optional[mx.array] = None


@dataclass
class MlxAOTPagedDecodeContext:
    kernel: MlxAOTPagedDecodeKernel
    kv_pool: Any
    page_table: mx.array
    new_token_slots: mx.array
    new_token_slots_list: list[int]


@dataclass
class MlxAOTKernelContext:
    rope: Optional[MlxAOTRoPEContext] = None
    paged_decode: Optional[MlxAOTPagedDecodeContext] = None

    @classmethod
    def from_decode(
        cls,
        *,
        aot_kernels: MlxAOTKernelSet,
        kv_pool: Any | None,
        req_ids: list[str],
        req_pool_idx: dict[str, int],
        req_to_token_pool: Any | None,
        # Only .offset is read (absolute on every cache kind) and the slot
        # lookup is layer-agnostic; the wrapper gates pool access to
        # full-attention layers.
        layer_caches: list[list[Any]],
        req_owned_lens: dict[str, int] | None = None,
        req_synced_offset: dict[str, int] | None = None,
    ) -> MlxAOTKernelContext:
        """Build optional AOT context for one batched decode step."""
        if kv_pool is None:
            return cls()
        is_quant_pool = bool(getattr(kv_pool, "is_quantized", False))
        # rope_pool_fused supports float pools only; gate it off for quantized KV.
        rope_enabled = aot_kernels.rope.enabled and not is_quant_pool
        if is_quant_pool:
            paged_enabled = (
                aot_kernels.paged_decode_attn.supports_quantized
                and getattr(kv_pool, "quant_bits", None) in (4, 8)
                and getattr(kv_pool, "quant_group_size", 64) == 64
            )
        else:
            paged_enabled = aot_kernels.paged_decode_attn.enabled
        if not rope_enabled and not paged_enabled:
            return cls()

        new_token_slots: Optional[mx.array] = None
        paged_ctx: Optional[MlxAOTPagedDecodeContext] = None

        if req_to_token_pool is not None and req_ids:
            try:
                r2t_tensor = req_to_token_pool.req_to_token
                row_width = int(r2t_tensor.shape[1])
                r2t_np = r2t_tensor.numpy()
                slot_ids: list[int] = []
                row_indices: list[int] = []
                valid_lens: list[int] = []

                for req_idx, req_id in enumerate(req_ids):
                    pool_idx = req_pool_idx.get(req_id)
                    if pool_idx is None:
                        raise KeyError(req_id)
                    cache_offset = int(layer_caches[0][req_idx].offset)
                    if paged_enabled:
                        if req_synced_offset is not None and (
                            int(req_synced_offset.get(req_id, 0)) < cache_offset
                        ):
                            paged_enabled = False
                        elif any(
                            getattr(
                                layer_caches[li][req_idx], "_has_unpooled_writes", False
                            )
                            for li in range(len(layer_caches))
                        ):
                            paged_enabled = False
                    valid_len = cache_offset + 1
                    if valid_len > row_width:
                        raise IndexError(
                            f"req {req_id} valid_len={valid_len} exceeds row_width={row_width}"
                        )
                    if req_owned_lens is not None:
                        owned = int(req_owned_lens.get(req_id, 0))
                        if owned < valid_len:
                            raise PermissionError(
                                f"req {req_id} owns {owned} pool slots, needs {valid_len}"
                            )
                    slot = int(r2t_np[pool_idx, valid_len - 1])
                    if slot <= 0:
                        raise ValueError(
                            f"req {req_id} has invalid slot={slot} at pos={valid_len - 1}"
                        )
                    slot_ids.append(slot)
                    row_indices.append(pool_idx)
                    valid_lens.append(valid_len)

                new_token_slots = mx.array(slot_ids, dtype=mx.int32)
                if paged_enabled:
                    max_valid_len = max(valid_lens)
                    table_np = np.zeros((len(req_ids), max_valid_len), dtype=np.int32)
                    for i, (pool_idx, valid_len) in enumerate(
                        zip(row_indices, valid_lens)
                    ):
                        table_np[i, :valid_len] = r2t_np[pool_idx, :valid_len]
                    paged_ctx = MlxAOTPagedDecodeContext(
                        kernel=aot_kernels.paged_decode_attn,
                        kv_pool=kv_pool,
                        page_table=mx.array(table_np, dtype=mx.int32),
                        new_token_slots=new_token_slots,
                        new_token_slots_list=slot_ids,
                    )
            except Exception as exc:  # noqa: BLE001
                logger.debug(
                    "AOT pool slot resolution skipped (%s); using fallback decode path",
                    exc,
                )

        rope_ctx = (
            MlxAOTRoPEContext(
                kernel=aot_kernels.rope,
                kv_pool=kv_pool,
                new_token_slots=new_token_slots,
            )
            if rope_enabled
            else None
        )
        return cls(rope=rope_ctx, paged_decode=paged_ctx)
