"""RotaryEmbedding base class + LinearScalingRotaryEmbedding."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple, Union

import torch

from sglang.kernels.fused_op import BaseFusedOp
from sglang.srt.environ import envs
from sglang.srt.layers.rotary_embedding.utils import (
    apply_rotary_emb,
    rotary_embedding_cpu,
)
from sglang.srt.layers.utils.int_exact_mode import is_int_exact
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_exec, publish_role
from sglang.srt.utils import (
    cpu_has_amx_support,
    is_cpu,
    is_cuda,
    is_hip,
    is_mlu,
    is_mps,
    is_musa,
    is_npu,
    is_xpu,
)

if TYPE_CHECKING:
    from sglang.kernels.ops.attention.rope import (
        FusedSetKVBufferArg,  # For type check-only
    )

logger = logging.getLogger(__name__)

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_mlu = is_mlu()
_is_npu = is_npu()
_is_cpu_amx_available = cpu_has_amx_support()
_is_cpu = is_cpu()
_is_xpu = is_xpu()
_is_musa = is_musa()
_is_mps = is_mps()

if _is_cuda:
    from sglang.kernels.ops.attention.rope import apply_rope_with_cos_sin_cache_inplace

if _is_npu:
    from sgl_kernel_npu.operators import rope as npu_rope_ops

    # `fused_rope_qk_mqa` is an optional fast-path kernel shipped with
    # `sgl_kernel_npu`. Older NPU CANN / sgl_kernel_npu builds may not include
    # it. If we let the ImportError propagate, importing this module fails,
    # which in turn causes `ModelRegistry` to silently skip every model that
    # depends on it (and fall back to HF Transformers without quantisation
    # awareness — see PR #22352). We tolerate the missing kernel so model
    # loading still works; call sites must check for `None` and use the
    # generic rope path. A warning is emitted so the missing kernel is
    # visible in logs instead of being silently swallowed.
    try:
        from sgl_kernel_npu.operators.rope import fused_rope_qk_mqa
    except ImportError:
        fused_rope_qk_mqa = None
        logger.warning(
            "sgl_kernel_npu.operators.rope.fused_rope_qk_mqa is unavailable; "
            "falling back to the generic rope implementation. Upgrade "
            "sgl_kernel_npu to enable the fused kernel."
        )

if _is_hip:
    from sglang.kernels.ops.attention.fused_qk_rope_reshape_and_cache import (
        fused_qk_rope_reshape_and_cache,
    )

if _is_xpu:
    try:
        from sgl_kernel import fused_qk_rope_with_cos_sin_cache_inplace
    except ImportError:
        fused_qk_rope_with_cos_sin_cache_inplace = None
        logger.warning(
            "sgl_kernel.fused_qk_rope_with_cos_sin_cache_inplace is unavailable; "
            "XPU rotary embedding will use the generic rotary_embedding kernel. "
            "Upgrade sgl_kernel to enable the fused XPU kernel."
        )
# Head sizes sgl_kernel.rotary_embedding accepts on XPU; it raises on any other.
_XPU_ROTARY_EMBEDDING_HEAD_SIZES = (32, 64, 96, 128, 256)


class RotaryEmbedding(BaseFusedOp):
    """Original rotary positional embedding."""

    # (source cos_sin_cache, cast copy) memo for cos_sin_cache_as().
    _cos_sin_cache_cast: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
    # quantization="int_exact": forward is the exact RoPE over this CPU-built fp32 table.
    int_exact: bool = False
    int_exact_cos_sin: Optional[torch.Tensor] = None
    # Tables replaced by a longer one, kept alive: captured CUDA graphs may still read them.
    int_exact_retired_tables: Tuple[torch.Tensor, ...] = ()

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: int,
        is_neox_style: bool,
        dtype: torch.dtype,
        position_start: int = 0,
    ) -> None:
        super().__init__()
        self.head_size = head_size
        self.rotary_dim = rotary_dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        self.is_neox_style = is_neox_style
        self.dtype = dtype
        self.position_start = position_start
        self._force_native = (
            publish_role() is not None
            and get_exec().deterministic.rl_on_policy_target is not None
        )

        cache = self._compute_cos_sin_cache()
        # NOTE(ByronHsu): cache needs to be in FP32 for numerical stability.
        # HIP: the fused QSA indexer JIT kernel (qsa_indexer.cuh) requires
        # fp32 cos_sin_cache. Keep fp32 on HIP, matching CUDA behavior.
        if not (_is_cuda or _is_hip or _is_xpu or envs.SGLANG_ROPE_CACHE_FP32.get()):
            cache = cache.to(dtype)

        if (
            (not (_is_cuda) or self.head_size not in [64, 128, 256, 512])
            and not (_is_cpu)
            and not (_is_xpu)
            and not (_is_npu)
            and not (_is_musa)
            and not (_is_mps)
            and not (_is_mlu)
            and not (current_platform.is_out_of_tree())
        ):
            # rotary_embedding from sglang.kernels.ops.attention.rope and vllm._custom_ops has the same implementation.
            # TODO: Test on different devices and remove this conditional.
            if _is_cuda:
                from sglang.kernels.ops.attention.rope import rotary_embedding
            elif _is_hip:
                from sgl_kernel import rotary_embedding
            else:
                from vllm._custom_ops import rotary_embedding

            self.use_fallback_kernel = True
            self.fallback_rotary_embedding = rotary_embedding
        else:
            self.use_fallback_kernel = False

        self._supports_bf16_rope_store = (
            _is_cuda
            and type(self) is RotaryEmbedding
            and self.use_fallback_kernel
            and self.is_neox_style
            and not self._force_native
        )

        self.cos_sin_cache: torch.Tensor
        self.register_buffer("cos_sin_cache", cache, persistent=False)

        self._apply_rotary_emb_wrapped = apply_rotary_emb

        # XXX (MUSA): Implement sgl_kernel.rotary_embedding support for MUSA backend
        if self._force_native or _is_musa:
            self._forward_method = self.forward_native
            self._apply_rotary_emb_wrapped = torch.compile(
                dynamic=True,
                disable=_is_npu,
            )(apply_rotary_emb)
        self.position_cos, self.position_sin = None, None

        if is_int_exact():
            from sglang.srt.layers.quantization import int_exact

            int_exact.pin_exact_forward(self, int_exact.rope_forward)
            self._supports_bf16_rope_store = False

    def can_fuse_kv_store(self, head_dim: int) -> bool:
        """Whether forward() can also write K/V for heads of this size (fused_set_kv_buffer_arg)."""
        # The fused store covers only the rotated part of each head; the exact RoPE
        # leaves the store to the int_exact attention backend.
        return self.rotary_dim == head_dim and not self.int_exact

    def try_bf16_rope_store(
        self,
        qkv: torch.Tensor,
        positions: torch.Tensor,
        kv_target: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None,
        value_scale: float,
    ) -> torch.Tensor | None:
        """Return contiguous rotated Q and write K/V; leave packed QKV unchanged."""
        if (
            not self._supports_bf16_rope_store
            or kv_target is None
            or qkv.dtype != torch.bfloat16
            or qkv.shape[0] == 0
        ):
            return None
        from sglang.kernels.ops.attention.rope import bf16_rope_scale_store

        key_cache, value_cache, locations = kv_target
        query_size = qkv.shape[-1] - (
            key_cache.shape[1] * key_cache.shape[2]
            + value_cache.shape[1] * value_cache.shape[2]
        )
        query = qkv.new_empty((qkv.shape[0], query_size))
        self._match_cos_sin_cache_dtype(qkv)
        bf16_rope_scale_store(
            qkv,
            query,
            key_cache,
            value_cache,
            self.cos_sin_cache,
            positions,
            locations,
            value_scale,
        )
        return query

    def _match_cos_sin_cache_dtype(self, query: torch.Tensor) -> None:
        # __setattr__ in nn.Module (called by `self.cos_sin_cache = ...`)
        # is expensive, so avoid calling it if possible
        if _is_hip:
            # On HIP, keep fp32 for the fused QSA indexer JIT kernel
            # (qsa_indexer.cuh requires const float* cos_sin_cache).
            if self.cos_sin_cache.device != query.device:
                self.cos_sin_cache = self.cos_sin_cache.to(query.device)
        else:
            if (
                self.cos_sin_cache.device != query.device
                or self.cos_sin_cache.dtype != query.dtype
            ):
                self.cos_sin_cache = self.cos_sin_cache.to(
                    query.device, dtype=query.dtype
                )

    def cos_sin_cache_as(self, dtype: torch.dtype) -> torch.Tensor:
        """cos_sin_cache in ``dtype``, for kernels that read it in the activation
        dtype. The cast copy is reused until cos_sin_cache is replaced (growth or
        device move), so steady-state calls launch no cast kernel."""
        cache = self.cos_sin_cache
        if cache.dtype == dtype:
            return cache
        memo = self._cos_sin_cache_cast
        if memo is None or memo[0] is not cache or memo[1].dtype != dtype:
            memo = (cache, cache.to(dtype))
            self._cos_sin_cache_cast = memo
        return memo[1]

    def _compute_inv_freq(self, base: Union[int, float]) -> torch.Tensor:
        """Compute the inverse frequency."""
        # NOTE(woosuk): To exactly match the HF implementation, we need to
        # use CPU to compute the cache and then move it to GPU. However, we
        # create the cache on GPU for faster initialization. This may cause
        # a slight numerical difference between the HF implementation and ours.
        init_device = "cpu" if self._force_native else None
        inv_freq = 1.0 / (
            base
            ** (
                torch.arange(
                    0, self.rotary_dim, 2, dtype=torch.float, device=init_device
                )
                / self.rotary_dim
            )
        )
        if self._force_native:
            inv_freq = inv_freq.cuda()
        return inv_freq

    def _compute_cos_sin_cache(self) -> torch.Tensor:
        """Compute the cos and sin cache."""
        inv_freq = self._compute_inv_freq(self.base)
        t = torch.arange(
            self.position_start,
            self.position_start + self.max_position_embeddings,
            dtype=torch.float,
        )

        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        cos = freqs.cos()
        sin = freqs.sin()
        cache = torch.cat((cos, sin), dim=-1)
        return cache

    def _ensure_cos_sin_cache_length(self, needed_max_pos: int):
        """Ensure cos_sin_cache length > needed_max_pos."""
        cur_len = int(self.cos_sin_cache.shape[0])
        if needed_max_pos < cur_len:
            return

        # Align to reduce realloc frequency
        align = envs.SGLANG_ROPE_CACHE_ALIGN.get()
        new_len = ((needed_max_pos + align) // align) * align
        device = self.cos_sin_cache.device
        dtype = self.cos_sin_cache.dtype

        # Compute inv_freq on same device
        with torch.device(device):
            inv_freq = self._compute_inv_freq(self.base).to(device=device)

        # Incremental computation for new positions only
        start = self.position_start + cur_len
        end = self.position_start + new_len
        t_new = torch.arange(start, end, dtype=inv_freq.dtype, device=device)
        if t_new.numel() == 0:
            return

        freqs_new = torch.einsum("i,j->ij", t_new, inv_freq)
        cos_new = freqs_new.cos()
        sin_new = freqs_new.sin()
        new_rows = torch.cat((cos_new, sin_new), dim=-1).to(dtype=dtype)

        # Update cache with new rows
        self.cos_sin_cache = torch.cat((self.cos_sin_cache, new_rows), dim=0).to(
            device=device, dtype=dtype
        )

    def get_cos_sin_with_position(self, positions):
        assert positions.ndim == 1, (
            "2D positions (multimodal RoPE) are not supported by the base "
            "RotaryEmbedding. Override this method in a subclass (e.g. MRotaryEmbedding)."
        )
        cos_sin = self.cos_sin_cache.index_select(0, positions.flatten())
        last_dim = cos_sin.size()[-1]
        cos, sin = (
            cos_sin.reshape(-1, 2, last_dim // 2).repeat(1, 1, 2).chunk(2, dim=-2)
        )
        # BSNH
        self.position_cos, self.position_sin = (
            cos.view(-1, 1, 1, last_dim).contiguous(),
            sin.view(-1, 1, 1, last_dim).contiguous(),
        )

    def get_cos_sin(self, seqlen: int) -> tuple[torch.Tensor, torch.Tensor]:
        cos_sin = self.cos_sin_cache[:seqlen]
        cos, sin = cos_sin.chunk(2, dim=-1)
        return cos, sin

    def forward_native(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        offsets: Optional[torch.Tensor] = None,
        fused_set_kv_buffer_arg: Optional[FusedSetKVBufferArg] = None,
        q_out: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """A PyTorch-native implementation of forward()."""
        assert fused_set_kv_buffer_arg is None, (
            "fused_set_kv_buffer_arg is not supported for native implementation"
        )

        if offsets is not None:
            positions = positions + offsets

        positions = positions.flatten()
        num_tokens = positions.shape[0]

        if hasattr(self, "sin_cos_cache"):
            cos_sin = self.sin_cos_cache
        else:
            cos_sin = self.cos_sin_cache.index_select(0, positions)
        cos, sin = cos_sin.chunk(2, dim=-1)

        query_shape = query.shape
        query = query.view(num_tokens, -1, self.head_size)
        query_rot = query[..., : self.rotary_dim]
        query_pass = query[..., self.rotary_dim :]
        query_rot = self._apply_rotary_emb_wrapped(
            query_rot, cos, sin, self.is_neox_style
        )
        query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)

        key_shape = key.shape
        key = key.view(num_tokens, -1, self.head_size)
        key_rot = key[..., : self.rotary_dim]
        key_pass = key[..., self.rotary_dim :]
        key_rot = self._apply_rotary_emb_wrapped(key_rot, cos, sin, self.is_neox_style)
        key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
        if q_out is not None:
            q_out.copy_(query)
        return query, key

    def forward_npu(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        offsets: Optional[torch.Tensor] = None,
        fused_set_kv_buffer_arg: Optional[FusedSetKVBufferArg] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """A PyTorch-npu implementation of forward()."""
        assert fused_set_kv_buffer_arg is None, (
            "fused_set_kv_buffer_arg is not supported for npu implementation"
        )
        if (
            query.dtype == torch.bfloat16
            and self.cos_sin_cache.dtype == torch.float
            or key.ndim == 3
        ):
            if hasattr(self, "sin_cos_cache"):
                cos_sin = self.sin_cos_cache
            else:
                cos_sin = self.cos_sin_cache.index_select(0, positions)

            if fused_rope_qk_mqa is not None and query.shape[0] < 65535:
                return fused_rope_qk_mqa(
                    query,
                    key,
                    cos_sin,
                    self.rotary_dim,
                    self.is_neox_style,
                )
            else:
                return self.forward_native(positions, query, key, offsets)
        if self.is_neox_style:
            rotary_mode = "half"
        else:
            rotary_mode = "interleave"

        mrope_section = [0, 0, 0]
        # The npu_mrope kernel only supports 1D or 2D tensors for query and key.
        # Therefore, when their dimensions exceed 2D, we flatten query and key to 2D tensors before computation
        # and reshape their original shapes afterward.
        query_shape = query.shape
        key_shape = key.shape
        query = query.reshape(query.shape[0], -1)
        key = key.reshape(key.shape[0], -1)

        query_out, key_out = npu_rope_ops.mrope(
            positions,
            query,
            key,
            self.cos_sin_cache,
            self.head_size,
            mrope_section=mrope_section,
            rotary_mode=rotary_mode,
        )

        query_out = query_out.reshape(query_shape)
        key_out = key_out.reshape(key_shape)
        return query_out, key_out

    def forward_cpu(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        offsets: Optional[torch.Tensor] = None,
        fused_set_kv_buffer_arg: Optional[FusedSetKVBufferArg] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert fused_set_kv_buffer_arg is None, (
            "fused_set_kv_buffer_arg is not supported for cpu implementation"
        )

        positions = torch.add(positions, offsets) if offsets is not None else positions
        if _is_cpu_amx_available:
            # rotary_embedding_cpu requires query and the cache to share a dtype;
            # forward_cuda/forward_xpu already align them, forward_cpu did not.
            self._match_cos_sin_cache_dtype(query)
            return rotary_embedding_cpu(
                positions,
                query,
                key,
                self.head_size,
                self.cos_sin_cache,
                self.is_neox_style,
            )
        else:
            return self.forward_native(
                positions, query, key, offsets, fused_set_kv_buffer_arg
            )

    def forward_cuda(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        offsets: Optional[torch.Tensor] = None,
        fused_set_kv_buffer_arg: Optional[Union[FusedSetKVBufferArg, dict]] = None,
        q_out: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``q_out``: a buffer shaped like ``query`` in another dtype (e.g. fp8)
        that receives the rotated query, cast to its dtype; the caller uses it
        as the query. The JIT kernel writes it directly for full-head rotary
        and leaves ``query`` untouched; every other path rotates ``query`` and
        casts it into ``q_out``."""
        if offsets is not None:
            positions = positions + offsets

        # q_out the JIT kernel writes itself
        jit_q_out = None
        if not self.use_fallback_kernel:
            batch_size = positions.size(0)
            q_rope = query.view(batch_size, -1, self.head_size)
            k_rope = key.view(batch_size, -1, self.head_size)
            if self.head_size != self.rotary_dim:
                q_rope = q_rope[..., : self.rotary_dim]
                k_rope = k_rope[..., : self.rotary_dim]
            elif q_out is not None and fused_set_kv_buffer_arg is None:
                jit_q_out = q_out.view(batch_size, -1, self.head_size)
            apply_rope_with_cos_sin_cache_inplace(
                positions=positions,
                q=q_rope,
                k=k_rope,
                cos_sin_cache=self.cos_sin_cache,
                is_neox=self.is_neox_style,
                fused_args=fused_set_kv_buffer_arg,
                q_out=jit_q_out,
            )
        else:
            if fused_set_kv_buffer_arg is not None and _is_hip:
                extra_args = fused_set_kv_buffer_arg
                k_cache = fused_set_kv_buffer_arg["key_cache"]
                # 5D SHUFFLE pool feeds raw (N, H, D/x, page, x) K cache;
                # NHD 3D pool feeds the legacy 4D paged view. Auto-detect.
                is_shuffle_5d = k_cache.ndim == 5
                if is_shuffle_5d:
                    # K shape (num_blocks, H_kv, D//x, page, x): D = D//x * x
                    qk_head_dim = k_cache.shape[2] * k_cache.shape[4]
                    tp_k_head_num = k_cache.shape[1]
                else:
                    qk_head_dim = k_cache.shape[-1]
                    tp_k_head_num = k_cache.shape[-2]

                key = key.view(-1, tp_k_head_num, qk_head_dim)
                tokens = key.shape[0]
                query = query.view(tokens, -1, qk_head_dim)

                query, key, k_cache, v_cache = fused_qk_rope_reshape_and_cache(
                    q=query,
                    k=key,
                    pos=positions,
                    cos_sin=self.cos_sin_cache,
                    is_neox=self.is_neox_style,
                    flash_layout=not is_shuffle_5d,
                    offs=None,
                    q_out=query,
                    k_out=key,
                    output_zeros=False,
                    **extra_args,
                )
            else:
                assert fused_set_kv_buffer_arg is None, (
                    "save kv cache is not supported for fallback_rotary_embedding."
                )
                if _is_hip:
                    # HIP keeps the buffer fp32 for the fused QSA indexer, but
                    # this kernel reads it in the query dtype.
                    if self.cos_sin_cache.device != query.device:
                        self.cos_sin_cache = self.cos_sin_cache.to(query.device)
                    cos_sin_cache = self.cos_sin_cache_as(query.dtype)
                else:
                    self.cos_sin_cache = self.cos_sin_cache.to(
                        query.device, dtype=query.dtype
                    )
                    cos_sin_cache = self.cos_sin_cache
                self.fallback_rotary_embedding(
                    positions,
                    query,
                    key,
                    self.head_size,
                    cos_sin_cache,
                    self.is_neox_style,
                )
        if q_out is not None and jit_q_out is None:
            q_out.copy_(query)
        return query, key

    def extra_repr(self) -> str:
        s = f"head_size={self.head_size}, rotary_dim={self.rotary_dim}"
        s += f", max_position_embeddings={self.max_position_embeddings}"
        s += f", base={self.base}, is_neox_style={self.is_neox_style}"
        return s

    def forward_xpu(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        offsets: Optional[torch.Tensor] = None,
        fused_set_kv_buffer_arg: Optional[FusedSetKVBufferArg] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert fused_set_kv_buffer_arg is None, (
            "fused_set_kv_buffer_arg is not supported for xpu implementation"
        )
        positions = torch.add(positions, offsets) if offsets is not None else positions

        # Fused_qk_rope only supports aligned head_size
        if fused_qk_rope_with_cos_sin_cache_inplace is not None and self.head_size in [
            128,
            256,
            512,
        ]:
            num_tokens = positions.size(0)
            q_rope = query.view(num_tokens, -1, self.head_size)
            k_rope = key.view(num_tokens, -1, self.head_size)
            if self.head_size != self.rotary_dim:
                q_rope = q_rope[..., : self.rotary_dim]
                k_rope = k_rope[..., : self.rotary_dim]
            fused_qk_rope_with_cos_sin_cache_inplace(
                q_rope,
                k_rope,
                self.cos_sin_cache,
                positions,
                self.rotary_dim,
                self.is_neox_style,
            )
            return query, key
        elif (
            self.head_size != self.rotary_dim
            or self.head_size not in _XPU_ROTARY_EMBEDDING_HEAD_SIZES
        ):
            return self.forward_native(positions, query, key)
        else:
            self._match_cos_sin_cache_dtype(query)
            # Use fallback kernel of 'rotary_embedding'.
            # The kernel requires 3D tensors (batch, num_heads, head_size);
            # add a num_heads=1 dim for 2D tensors (e.g. DSA indexer k_rope).
            q_2d = query.dim() == 2
            k_2d = key.dim() == 2
            if q_2d:
                query = query.view(query.shape[0], -1, self.head_size)
            if k_2d:
                key = key.view(key.shape[0], -1, self.head_size)
            q_out, k_out = torch.ops.sgl_kernel.rotary_embedding(
                positions,
                query,
                key,
                self.head_size,
                self.cos_sin_cache,
                self.is_neox_style,
            )
            if q_2d:
                q_out = q_out.view(q_out.shape[0], -1)
            if k_2d:
                k_out = k_out.view(k_out.shape[0], -1)
            return q_out, k_out

    def forward_mlu(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        offsets: Optional[torch.Tensor] = None,
        fused_set_kv_buffer_arg: Optional[FusedSetKVBufferArg] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply MLU RoPE directly from the shared compact cache."""
        import torch_mlu_ops

        if fused_set_kv_buffer_arg is not None:
            raise NotImplementedError(
                "fused_set_kv_buffer_arg is not supported for mlu implementation"
            )

        if query.numel() == 0:
            return query, key

        if self.cos_sin_cache.dtype != query.dtype or (
            self.cos_sin_cache.dtype != key.dtype
        ):
            # Native DeepSeek YaRN broadcasts over heads, even for single-head DSA keys.
            q = query.unflatten(-1, (-1, self.head_size)) if query.ndim == 2 else query
            k = key.unflatten(-1, (-1, self.head_size)) if key.ndim == 2 else key
            q, k = self.forward_native(positions, q, k, offsets)
            return q.reshape_as(query), k.reshape_as(key)

        if offsets is not None:
            positions = positions + offsets
        positions = positions.to(torch.int32)

        cos, sin = self.cos_sin_cache.chunk(2, dim=-1)
        num_tokens = positions.shape[-1]
        for x in (query, key):
            # Vendor interface uses [batch, tokens, heads, head_size].
            # These views write through to the original query/key tensors.
            x = x.view(num_tokens, -1, self.head_size).unsqueeze(0)
            x_rot = x[..., : self.rotary_dim]

            torch_mlu_ops.apply_rotary(
                input=x_rot,
                sin_cache=sin,
                cos_cache=cos,
                position_ids=positions,
                cu_seqlens=None,
                interleaved=not self.is_neox_style,
                discrete=True,
                dynamic_ntk=False,
                max_seqlen=x_rot.shape[1],
                output=x_rot,
                compressed_cache=True,
            )

        return query, key


class LinearScalingRotaryEmbedding(RotaryEmbedding):
    """RotaryEmbedding extended with linear scaling.

    It supports multiple scaling factors. Since multiple LoRA adapters may have
    different scaling factors, we need multiple cos/sin caches. In this way,
    instead of running rotary embedding kernel per lora, we can run multiple
    lora in a batched way.

    In addition to that, we also keep the cos/sin cache for the scaling factor
    of 1 (default) at all times.

    Exemplary for two scaling factors x=1, y and z with embeddings
    [[x11, x12, ... x1m], ..., [xn1, xn2, ..., xnm]] and
    [[y11, y12, ... y1o], ..., [yn1, yn2, ..., yno]], and
    [[z11, z12, ... z1p], ..., [zn1, zn2, ..., znp]],

    we construct the cos/sin cache as follows:
    [[x11, x12, ... x1m, y11, y12, ... y1o, z11, z12, ... z1p],
        ...
     [xn1, xn2, ... xnm, yn1, yn2, ... yno, zn1, zn2, ... znp]]

    We then use offsets to index into the cos/sin cache for
    the respective scaling factors.

    The offset to cache can be accessed via `scaling_factor_to_offset` API.

    Credits to the Reddit user /u/kaiokendev
    """

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: int,
        is_neox_style: bool,
        scaling_factors: Union[List[float], float],
        dtype: torch.dtype,
    ) -> None:
        if isinstance(scaling_factors, float):
            scaling_factors = [scaling_factors]
        self.scaling_factors: List[float] = scaling_factors  # noqa
        super().__init__(
            head_size, rotary_dim, max_position_embeddings, base, is_neox_style, dtype
        )
        # Lazy initialized.
        self._scaling_factor_to_offset: Dict[float, int]

    def _compute_cos_sin_cache(self) -> torch.Tensor:
        inv_freq = self._compute_inv_freq(self.base)
        cache_list: List[torch.Tensor] = []
        # offsets to the next cache in a tensor.
        # Each offset corresponds to the same index in scaling_factors.
        offsets: List[int] = []
        for scaling_factor in self.scaling_factors:
            # NOTE(woosuk): self.max_position_embeddings is the original
            # maximum length before applying the rope scaling.
            # Thus, the maximum length after applying the rope scaling is
            # self.max_position_embeddings * self.scaling_factor.
            max_len = self.max_position_embeddings * scaling_factor
            t = torch.arange(max_len, dtype=torch.float)
            t = t / scaling_factor

            freqs = torch.einsum("i,j -> ij", t, inv_freq)
            cos = freqs.cos()
            sin = freqs.sin()
            cache = torch.cat((cos, sin), dim=-1)
            if not cache_list:
                offset = 0
            else:
                last_offset = offsets[-1]
                next_max_len = cache_list[-1].shape[0]
                offset = last_offset + next_max_len
            offsets.append(offset)
            cache_list.append(cache)
        self._scaling_factor_to_offset = {
            float(scaling_factor): offsets[i]
            for i, scaling_factor in enumerate(self.scaling_factors)
        }
        assert len(self.scaling_factors) == len(offsets)
        return torch.cat(cache_list, dim=0)

    @property
    def scaling_factor_to_offset(self) -> Dict[float, int]:
        return self._scaling_factor_to_offset
