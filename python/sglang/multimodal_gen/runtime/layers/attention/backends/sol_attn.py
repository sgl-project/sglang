# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import inspect
import re

import torch

from sglang.kernels.ops.attention.flash_attention import flash_attn_varlen_func
from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionBackend,
    AttentionImpl,
    AttentionMetadata,
)
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context_or_none,
)
from sglang.multimodal_gen.runtime.platforms import (
    AttentionBackendEnum,
    current_platform,
)
from sglang.multimodal_gen.runtime.server_args import get_global_server_args
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

_SOL_ATTN_HEAD_DIM = 128
_DENSE_BACKENDS = {"fa", "sage_attn"}
_ROCM_DENSE_BACKENDS = _DENSE_BACKENDS | {"aiter"}
_ROCM_SOL_RECIPES = frozenset(
    {"bf16", "bf16fp8", "i8fp8", "fp8", "mxfp8", "mxfp6", "mxfp6_all", "f6f4", "mxfp4"}
)


def parse_sol_block_tile(spec) -> tuple[int, int] | None:
    """Parse an optional Sol-Attn ``(BLOCK_M, BLOCK_N)`` tile specification."""
    if spec is None:
        return None
    if isinstance(spec, str):
        token = spec.strip().lower()
        if not token or token == "auto":
            return None
        parts = token.replace(",", "x").split("x")
        if len(parts) != 2:
            raise ValueError(
                f"Unsupported sol_attn block_tile={spec!r}; expected 'MxN' or [M, N]"
            )
        tile = (int(parts[0]), int(parts[1]))
    elif isinstance(spec, (tuple, list)) and len(spec) == 2:
        tile = (int(spec[0]), int(spec[1]))
    else:
        raise ValueError(
            f"Unsupported sol_attn block_tile={spec!r}; expected 'MxN' or [M, N]"
        )
    if tile[0] <= 0 or tile[1] <= 0:
        raise ValueError(f"sol_attn block_tile entries must be positive, got {tile}")
    return tile


def resolve_rocm_sol_recipe(recipe: str | None, version: int = 2) -> str:
    """Resolve ROCm gfx950 AITER Sol-Attn recipe for ``sol_attn`` version 1 or 2."""
    token = "auto" if recipe is None else str(recipe).strip().lower()
    if token in ("", "auto"):
        # CDNA4 gfx950 runs FP6xFP4 at the same MFMA rate as FP4xFP4 while
        # preserving MXFP6 Q/K score fidelity for online-softmax merging.
        return "f6f4" if version == 2 else "mxfp8"
    if token not in _ROCM_SOL_RECIPES:
        raise ValueError(
            f"Unsupported ROCm sol_attn recipe={recipe!r}; expected 'auto' or one of "
            f"{sorted(_ROCM_SOL_RECIPES)}"
        )
    return token


def _parse_layer_ranges(spec: str | int | None) -> frozenset[int]:
    if spec is None:
        return frozenset()
    if isinstance(spec, int):
        return frozenset({spec})
    layers: set[int] = set()
    for item in str(spec).split(","):
        item = item.strip()
        if not item:
            continue
        if "-" in item:
            start, end = item.split("-", 1)
            layers.update(range(int(start), int(end) + 1))
        else:
            layers.add(int(item))
    return frozenset(layers)


def _resolve_kv_splits(q: torch.Tensor, kv_splits: int | str | None) -> int:
    if kv_splits not in (None, "auto"):
        return int(kv_splits)
    arch = tuple(torch.cuda.get_device_capability(q.device))
    if arch == (9, 0) and q.shape[1] >= 65536:
        try:
            import cuda.bindings.driver  # noqa: F401
            import cutlass.cute  # noqa: F401

            return 4
        except ImportError:
            pass
    return 1


def _get_sol_attn_runtime_config() -> dict:
    server_args = get_global_server_args()
    cfg = getattr(server_args, "attention_backend_config", None) or {}
    dense_backend = (
        str(cfg.get("dense_backend", "fa")).strip().lower().replace("-", "_")
    )
    if dense_backend in {"sage", "sageattention"}:
        dense_backend = "sage_attn"
    allowed_dense = (
        _ROCM_DENSE_BACKENDS if current_platform.is_rocm() else _DENSE_BACKENDS
    )
    if dense_backend not in allowed_dense:
        raise ValueError(
            f"Unsupported sol_attn dense_backend={dense_backend!r}; "
            f"expected one of {sorted(allowed_dense)}"
        )
    sink_start = cfg.get("sink_start", 0)
    version = int(cfg.get("version", 1))
    if version not in (1, 2):
        raise ValueError(f"Unsupported sol_attn version={version!r}; expected 1 or 2")
    return {
        "version": version,
        "beta": float(cfg.get("beta", 1.35)),
        "recipe": str(cfg.get("recipe", "auto")).strip().lower(),
        "block_tile": parse_sol_block_tile(cfg.get("block_tile")),
        "tau": float(cfg.get("tau", 1.0)),
        "thresh_type": str(cfg.get("thresh_type", "diag")),
        "kv_splits": cfg.get("kv_splits", "auto"),
        "sink_tokens": int(cfg.get("sink_tokens", 0)),
        "sink_start": None if sink_start is None else int(sink_start),
        "dense_steps": int(cfg.get("dense_steps", 10)),
        "dense_layers": _parse_layer_ranges(cfg.get("dense_layers", "0,1")),
        "dense_backend": dense_backend,
    }


class SolAttn2Metadata(AttentionMetadata):
    """The H3 packed sequence ends with target video followed by alignment rows."""

    def __init__(self, prefix_tokens: int, used: int, total: int, beta: float):
        super().__init__(current_timestep=0)
        self.bounds = (0, used, total)
        self.prefix_tokens = prefix_tokens
        self.beta = beta


class SolAttnBackend(AttentionBackend):
    @staticmethod
    def get_supported_head_sizes() -> list[int]:
        return [_SOL_ATTN_HEAD_DIM]

    @staticmethod
    def get_enum() -> AttentionBackendEnum:
        return AttentionBackendEnum.SOL_ATTN

    @staticmethod
    def get_impl_cls() -> type[SolAttnImpl]:
        return SolAttnImpl


class SolAttnImpl(AttentionImpl):
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        causal: bool,
        softmax_scale: float,
        num_kv_heads: int | None = None,
        prefix: str = "",
        **extra_impl_args,
    ) -> None:
        self.packed_trailing_padding = bool(
            extra_impl_args.get("packed_trailing_padding", False)
        )
        if head_size != _SOL_ATTN_HEAD_DIM:
            raise ValueError(
                f"Sol-Attn requires head_size={_SOL_ATTN_HEAD_DIM}, got {head_size}"
            )
        self.num_heads = num_heads
        self.num_kv_heads = num_heads if num_kv_heads is None else num_kv_heads
        self.causal = causal
        self.softmax_scale = softmax_scale
        self.prefix = prefix
        self.layer_idx = self._parse_layer_idx(prefix)
        self._sol_params: frozenset[str] | None = None
        self._rocm_dense_impl = None

    def _get_rocm_dense_impl(self):
        if self._rocm_dense_impl is None:
            from sglang.multimodal_gen.runtime.layers.attention.backends.aiter import (
                AITerImpl,
            )

            self._rocm_dense_impl = AITerImpl(
                num_heads=self.num_heads,
                head_size=_SOL_ATTN_HEAD_DIM,
                causal=self.causal,
                softmax_scale=self.softmax_scale,
                num_kv_heads=self.num_kv_heads,
                prefix=self.prefix,
                packed_trailing_padding=self.packed_trailing_padding,
            )
        return self._rocm_dense_impl

    def _dense_rocm_varlen(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cu_seqlens_host: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        from sglang.multimodal_gen.runtime.layers.attention.backends.aiter_mha_v4 import (
            _MHA_V4_MAX_TENSOR_BYTES,
            _mha_v4_tensor_byte_span,
        )

        # Compact packed/strided views whose span exceeds AITER's 32-bit byte
        # offset range before dispatching into AITerImpl's batch MHA v4 path.
        if _mha_v4_tensor_byte_span(query) > _MHA_V4_MAX_TENSOR_BYTES:
            query = query.contiguous()
        if _mha_v4_tensor_byte_span(key) > _MHA_V4_MAX_TENSOR_BYTES:
            key = key.contiguous()
        if _mha_v4_tensor_byte_span(value) > _MHA_V4_MAX_TENSOR_BYTES:
            value = value.contiguous()
        return self._get_rocm_dense_impl().forward_varlen(
            query,
            key,
            value,
            cu_seqlens=cu_seqlens,
            max_seqlen=max_seqlen,
            cu_seqlens_host=cu_seqlens_host,
        )

    def _run_sol_attn_rocm_bshd(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        if self.causal or query.dtype != torch.bfloat16:
            return self._get_rocm_dense_impl().forward(query, key, value, None)
        from sglang.multimodal_gen.runtime.layers.attention.backends.aiter_mha_v4 import (
            mha_v4_sol_attend,
        )

        cfg = _get_sol_attn_runtime_config()
        recipe = resolve_rocm_sol_recipe(cfg["recipe"], cfg["version"])
        q = query if query.stride(-1) == 1 else query.contiguous()
        k = key if key.stride(-1) == 1 else key.contiguous()
        v = value if value.stride(-1) == 1 else value.contiguous()
        res = mha_v4_sol_attend(
            q,
            k,
            v,
            self.softmax_scale,
            fmt=recipe,
            beta=cfg["beta"],
            block_tile=cfg["block_tile"],
        )
        if res is None:
            logger.warning_once(
                "ROCm Sol-Attn fell back to dense AITER (recipe=%s, seqlen=%d, "
                "block_tile=%s)",
                recipe,
                key.shape[1],
                cfg["block_tile"] or "auto",
            )
            return self._get_rocm_dense_impl().forward(query, key, value, None)
        logger.info_once(
            "ROCm Sol-Attn (AITER MHA v4) active: recipe=%s, beta=%s, block_tile=%s",
            recipe,
            cfg["beta"],
            cfg["block_tile"] or "auto",
        )
        return res[0]

    def _run_sol_attn2_rocm(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        used: int,
        metadata: SolAttn2Metadata,
    ) -> torch.Tensor | None:
        from sglang.multimodal_gen.runtime.layers.attention.backends.aiter_mha_v4 import (
            _MHA_V4_MAX_TENSOR_BYTES,
            _mha_v4_tensor_byte_span,
            mha_v4_forward_with_lse,
            mha_v4_gqa_lse_supported,
            mha_v4_sol_attend,
        )

        cfg = _get_sol_attn_runtime_config()
        recipe = resolve_rocm_sol_recipe(cfg["recipe"], version=2)
        block_tile = cfg["block_tile"]
        prefix = metadata.prefix_tokens
        total = query.size(0)
        q_live = query[:used].unsqueeze(0)
        k_live = key[:used].unsqueeze(0)
        v_live = value[:used].unsqueeze(0)
        # Compact packed/strided views only when last-dim stride != 1 or the
        # strided byte span would exceed AITER's 32-bit byte offset range.
        if (
            q_live.stride(-1) != 1
            or _mha_v4_tensor_byte_span(q_live) > _MHA_V4_MAX_TENSOR_BYTES
        ):
            q_live = q_live.contiguous()
        if (
            k_live.stride(-1) != 1
            or _mha_v4_tensor_byte_span(k_live) > _MHA_V4_MAX_TENSOR_BYTES
        ):
            k_live = k_live.contiguous()
        if (
            v_live.stride(-1) != 1
            or _mha_v4_tensor_byte_span(v_live) > _MHA_V4_MAX_TENSOR_BYTES
        ):
            v_live = v_live.contiguous()

        if prefix == 0:
            res = mha_v4_sol_attend(
                q_live,
                k_live,
                v_live,
                self.softmax_scale,
                fmt=recipe,
                beta=metadata.beta,
                block_tile=block_tile,
            )
            if res is None:
                logger.warning_once(
                    "MiniMax-H3 ROCm Sol-Attn fell back to dense AITER "
                    "(recipe=%s, used=%d, block_tile=%s)",
                    recipe,
                    used,
                    block_tile or "auto",
                )
                return None
            logger.info_once(
                "MiniMax-H3 ROCm Sol-Attn (AITER MHA v4) active: "
                "recipe=%s, beta=%s, block_tile=%s",
                recipe,
                metadata.beta,
                block_tile or "auto",
            )
            out_2d = res[0].squeeze(0)
            if used == total:
                return out_2d
            out = query.new_empty(query.shape)
            out[:used].copy_(out_2d)
            out[used:].zero_()
            return out

        qv = q_live[:, prefix:]
        kv = k_live[:, prefix:]
        vv = v_live[:, prefix:]
        k_prefix = k_live[:, :prefix]
        v_prefix = v_live[:, :prefix]
        q_prefix = q_live[:, :prefix]
        if (
            not mha_v4_gqa_lse_supported(qv, k_prefix, v_prefix, fmt="bf16")
            or not mha_v4_gqa_lse_supported(q_prefix, k_live, v_live, fmt="bf16")
            or _mha_v4_tensor_byte_span(k_live) > _MHA_V4_MAX_TENSOR_BYTES
            or _mha_v4_tensor_byte_span(v_live) > _MHA_V4_MAX_TENSOR_BYTES
            or _mha_v4_tensor_byte_span(qv) > _MHA_V4_MAX_TENSOR_BYTES
        ):
            return None
        res = mha_v4_sol_attend(
            qv,
            kv,
            vv,
            self.softmax_scale,
            fmt=recipe,
            beta=metadata.beta,
            block_tile=block_tile,
        )
        if res is None:
            logger.warning_once(
                "MiniMax-H3 ROCm Sol-Attn fell back to dense AITER "
                "(recipe=%s, video_tokens=%d, block_tile=%s)",
                recipe,
                used - prefix,
                block_tile or "auto",
            )
            return None

        o_vv, lse_vv = res
        # Keep text, reference, and audio prefix interactions in exact BF16
        # and merge with the sparse video leg in FP32 via online softmax LSE.
        o_vp, lse_vp = mha_v4_forward_with_lse(
            qv,
            k_prefix,
            v_prefix,
            self.softmax_scale,
            fmt="bf16",
        )
        weight = (lse_vp - lse_vv).sigmoid().transpose(1, 2).unsqueeze(-1)
        merged_v = torch.lerp(o_vv.float(), o_vp.float(), weight).to(o_vv.dtype)
        o_p, _ = mha_v4_forward_with_lse(
            q_prefix,
            k_live,
            v_live,
            self.softmax_scale,
            fmt="bf16",
        )
        logger.info_once(
            "MiniMax-H3 ROCm Sol-Attn (AITER MHA v4) active: "
            "recipe=%s, beta=%s, block_tile=%s, bf16_prefix=%d",
            recipe,
            metadata.beta,
            block_tile or "auto",
            prefix,
        )
        out = query.new_empty(query.shape)
        out[:prefix].copy_(o_p.squeeze(0))
        out[prefix:used].copy_(merged_v.squeeze(0))
        if used < total:
            out[used:].zero_()
        return out

    @staticmethod
    def _parse_layer_idx(prefix: str) -> int | None:
        match = re.search(r"blocks\.(\d+)", prefix)
        return int(match.group(1)) if match else None

    def _should_use_dense(self) -> bool:
        cfg = _get_sol_attn_runtime_config()
        try:
            from sglang.multimodal_gen.runtime.managers.forward_context import (
                get_forward_context,
            )

            step = int(get_forward_context().current_timestep)
        except AssertionError:
            step = 0
        return step < cfg["dense_steps"] or (
            self.layer_idx is not None and self.layer_idx in cfg["dense_layers"]
        )

    def _dense_fa(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
    ) -> torch.Tensor:
        output = flash_attn_varlen_func(
            query,
            key,
            value,
            cu_seqlens_q=cu_seqlens,
            cu_seqlens_k=cu_seqlens,
            max_seqlen_q=max_seqlen,
            max_seqlen_k=max_seqlen,
            softmax_scale=self.softmax_scale,
            causal=self.causal,
            ver=4
            if current_platform.is_blackwell() or current_platform.is_sm120()
            else 3,
        )
        return output[0] if isinstance(output, tuple) else output

    def _dense_sage(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """SageAttention dense path.

        - batched NHD ``[B, T, H, D]`` when ``cu_seqlens is None``
        - packed ``[total, H, D]`` when ``cu_seqlens`` is provided
        """
        from sageattention import sageattn

        if cu_seqlens is None:
            return sageattn(
                query.contiguous(),
                key.contiguous(),
                value.contiguous(),
                tensor_layout="NHD",
                is_causal=self.causal,
                sm_scale=self.softmax_scale,
            )

        bounds = [int(x) for x in cu_seqlens.tolist()]
        output = torch.empty_like(query)
        for start, stop in zip(bounds[:-1], bounds[1:]):
            if start == stop:
                continue
            output[start:stop] = sageattn(
                query[start:stop].unsqueeze(0).contiguous(),
                key[start:stop].unsqueeze(0).contiguous(),
                value[start:stop].unsqueeze(0).contiguous(),
                tensor_layout="NHD",
                is_causal=self.causal,
                sm_scale=self.softmax_scale,
            )[0]
        return output

    def _run_sol_attn_thd(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        from sol_attn import sol_attn

        cfg = _get_sol_attn_runtime_config()
        q = query.unsqueeze(0).contiguous()
        k = key.unsqueeze(0).contiguous()
        v = value.unsqueeze(0).contiguous()
        if q.dtype != torch.bfloat16:
            raise TypeError(f"Sol-Attn requires bfloat16 activations, got {q.dtype}")

        if self._sol_params is None:
            self._sol_params = frozenset(inspect.signature(sol_attn).parameters)

        kwargs = {
            "tau": cfg["tau"],
            "thresh_type": cfg["thresh_type"],
            "kv_splits": _resolve_kv_splits(q, cfg["kv_splits"]),
            "sink_start": cfg["sink_start"],
            "sink_tokens": cfg["sink_tokens"],
        }
        # Wan2GP Ada port: INT8-QK Triton; official NVlabs API has no int8_qk.
        if "int8_qk" in self._sol_params and tuple(
            torch.cuda.get_device_capability(q.device)
        ) >= (8, 9):
            kwargs["int8_qk"] = True
        kwargs = {k: v for k, v in kwargs.items() if k in self._sol_params}
        return sol_attn(q, k, v, **kwargs).squeeze(0)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata,
    ) -> torch.Tensor:
        del attn_metadata
        # ``query`` is NHD: [B, T, H, D]
        if current_platform.is_rocm():
            if self._should_use_dense():
                return self._get_rocm_dense_impl().forward(query, key, value, None)
            return self._run_sol_attn_rocm_bshd(query, key, value)
        if self._should_use_dense():
            if _get_sol_attn_runtime_config()["dense_backend"] == "sage_attn":
                return self._dense_sage(query, key, value)
            # NHD [B, T, H, D] → packed THD [B*T, H, D] (plain reshape; do not
            # transpose — that would scramble token order for flash_attn_varlen).
            q = query.reshape(
                query.shape[0] * query.shape[1], query.shape[2], query.shape[3]
            )
            k = key.reshape(key.shape[0] * key.shape[1], key.shape[2], key.shape[3])
            v = value.reshape(
                value.shape[0] * value.shape[1], value.shape[2], value.shape[3]
            )
            cu_seqlens = torch.arange(
                0,
                (query.shape[0] + 1) * query.shape[1],
                query.shape[1],
                device=query.device,
                dtype=torch.int32,
            )
            out = self._dense_fa(
                q, k, v, cu_seqlens=cu_seqlens, max_seqlen=query.shape[1]
            )
            return out.reshape(query.shape[0], query.shape[1], query.shape[2], -1)

        q = query.reshape(query.shape[0] * query.shape[1], query.shape[2], -1)
        k = key.reshape(key.shape[0] * key.shape[1], key.shape[2], -1)
        v = value.reshape(value.shape[0] * value.shape[1], value.shape[2], -1)
        out = self._run_sol_attn_thd(q, k, v)
        return out.reshape(query.shape[0], query.shape[1], query.shape[2], -1)

    def _run_sol_attn2(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        used: int,
        metadata: SolAttn2Metadata,
    ) -> torch.Tensor:
        from sol_attn2 import attention

        q, k, v = (x[:used].unsqueeze(0).contiguous() for x in (query, key, value))
        prefix = metadata.prefix_tokens
        out = attention(q, k, v, beta=metadata.beta, prefix=prefix)
        # SM103 keeps prefix queries dense in-core. On SM120 only prefix
        # keys are protected, so recompute prefix queries against all keys.
        if prefix and current_platform.is_sm120():
            dense = flash_attn_varlen_func(
                q[:, :prefix],
                k,
                v,
                None,
                None,
                max_seqlen_q=prefix,
                max_seqlen_k=used,
                softmax_scale=self.softmax_scale,
                ver=4,
            )
            out[:, :prefix] = dense[0] if isinstance(dense, tuple) else dense
        logger.info_once("MiniMax-H3 Sol-Attn2 active, beta=%s", metadata.beta)
        if used == query.size(0):
            return out.squeeze(0)
        return torch.nn.functional.pad(
            out.squeeze(0), (0, 0, 0, 0, 0, query.size(0) - used)
        )

    def forward_varlen(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cu_seqlens_host: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        context = get_forward_context_or_none()
        metadata = context.attn_metadata if context is not None else None
        dense = self._should_use_dense()
        if current_platform.is_rocm():
            if isinstance(metadata, SolAttn2Metadata):
                from sglang.multimodal_gen.runtime.platforms.aiter import (
                    USE_AITER_GFX95,
                )

                if (
                    "token_refiner" in self.prefix
                    or cu_seqlens_host != metadata.bounds
                    or metadata.bounds != (0, max_seqlen, query.size(0))
                    or not 0 <= metadata.prefix_tokens < max_seqlen
                    or not USE_AITER_GFX95
                    or self.causal
                    or query.dtype != torch.bfloat16
                ):
                    return self._dense_rocm_varlen(
                        query,
                        key,
                        value,
                        cu_seqlens=cu_seqlens,
                        max_seqlen=max_seqlen,
                        cu_seqlens_host=cu_seqlens_host,
                    )
                if not dense:
                    out = self._run_sol_attn2_rocm(
                        query, key, value, max_seqlen, metadata
                    )
                    if out is not None:
                        return out
                    return self._dense_rocm_varlen(
                        query,
                        key,
                        value,
                        cu_seqlens=cu_seqlens,
                        max_seqlen=max_seqlen,
                        cu_seqlens_host=cu_seqlens_host,
                    )
            if dense:
                return self._dense_rocm_varlen(
                    query,
                    key,
                    value,
                    cu_seqlens=cu_seqlens,
                    max_seqlen=max_seqlen,
                    cu_seqlens_host=cu_seqlens_host,
                )
            if cu_seqlens_host is not None and tuple(cu_seqlens_host) == (
                0,
                query.size(0),
            ):
                return self._run_sol_attn_rocm_bshd(
                    query.unsqueeze(0), key.unsqueeze(0), value.unsqueeze(0)
                ).squeeze(0)
            return self._dense_rocm_varlen(
                query,
                key,
                value,
                cu_seqlens=cu_seqlens,
                max_seqlen=max_seqlen,
                cu_seqlens_host=cu_seqlens_host,
            )
        if isinstance(metadata, SolAttn2Metadata):
            # Keep unrelated packed sequences and the text refiner isolated.
            if (
                "token_refiner" in self.prefix
                or cu_seqlens_host != metadata.bounds
                or metadata.bounds != (0, max_seqlen, query.size(0))
                or not 0 <= metadata.prefix_tokens < max_seqlen
                or torch.cuda.get_device_capability(query.device)
                not in ((10, 3), (12, 0))
            ):
                return self._dense_fa(
                    query, key, value, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen
                )
            if not dense:
                return self._run_sol_attn2(query, key, value, max_seqlen, metadata)
        if dense:
            if _get_sol_attn_runtime_config()["dense_backend"] == "sage_attn":
                return self._dense_sage(query, key, value, cu_seqlens=cu_seqlens)
            return self._dense_fa(
                query, key, value, cu_seqlens=cu_seqlens, max_seqlen=max_seqlen
            )
        return self._run_sol_attn_thd(query, key, value)
