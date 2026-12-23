"""MRotaryEmbedding, YaRNScalingMRotaryEmbedding, Ernie4_5_VLRotaryEmbedding,
apply_interleaved_rope for multimodal RoPE."""

from __future__ import annotations

from typing import List, Optional, Tuple

import torch

from sglang.kernels.ops.attention.rotary_triton import (
    triton_ernie45_rope_fused_inplace,
    triton_mrope_fused,
    triton_mrope_fused_into,
)
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.layers.rotary_embedding.utils import apply_rotary_emb
from sglang.srt.layers.rotary_embedding.yarn import (
    _extend_yarn_cache,
    _yarn_inv_freq,
    yarn_get_mscale_simple,
)
from sglang.srt.runtime_context import attention_backends
from sglang.srt.utils import (
    cpu_has_amx_support,
    is_cuda,
    is_hip,
    is_mlu,
    is_npu,
    is_xpu,
    support_triton,
)

_is_cuda = is_cuda()
_is_hip = is_hip()
_is_mlu = is_mlu()
_is_npu = is_npu()
_is_xpu = is_xpu()
_is_cpu_amx_available = cpu_has_amx_support()

if _is_npu:
    from sgl_kernel_npu.operators import rope as npu_rope_ops

if _is_xpu:
    try:
        from sgl_kernel import multimodal_rotary_embedding
    except ImportError:
        multimodal_rotary_embedding = None

from sglang.kernels.ops.attention.mrope import apply_interleaved_rope_triton


def apply_interleaved_rope(x: torch.Tensor, mrope_section: list) -> torch.Tensor:
    x_t = x[0].clone()
    x_t[..., 1 : mrope_section[1] * 3 : 3] = x[1, ..., 1 : mrope_section[1] * 3 : 3]
    x_t[..., 2 : mrope_section[2] * 3 : 3] = x[2, ..., 2 : mrope_section[2] * 3 : 3]
    return x_t


class MRotaryEmbedding(RotaryEmbedding):
    """Rotary Embedding with Multimodal Sections."""

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: int,
        is_neox_style: bool,
        dtype: torch.dtype,
        mrope_section: Optional[List[int]] = None,
        mrope_interleaved: bool = False,
        mrope_interleaved_glm: bool = False,
    ) -> None:
        super().__init__(
            head_size, rotary_dim, max_position_embeddings, base, is_neox_style, dtype
        )
        self.mrope_section = mrope_section
        self.mrope_interleaved = mrope_interleaved
        self.mrope_interleaved_glm = mrope_interleaved_glm
        if self.mrope_section:
            expected_sum = rotary_dim // 2
            actual_sum = sum(self.mrope_section)
            if actual_sum != expected_sum:
                print(
                    f"MRoPE section sum mismatch: expected {expected_sum}, got {actual_sum}. "
                    f"Adjusting mrope_section to match rotary_dim // 2 = {expected_sum}"
                )
                if actual_sum > 0:
                    scale_factor = expected_sum / actual_sum
                    self.mrope_section = [
                        max(1, int(section * scale_factor))
                        for section in self.mrope_section
                    ]
                    current_sum = sum(self.mrope_section)
                    if current_sum != expected_sum:
                        self.mrope_section[-1] += expected_sum - current_sum
                else:
                    self.mrope_section = [
                        expected_sum // len(self.mrope_section)
                    ] * len(self.mrope_section)
                    remainder = expected_sum % len(self.mrope_section)
                    for i in range(remainder):
                        self.mrope_section[i] += 1
                print(
                    f"Corrected mrope_section: {self.mrope_section} (sum={sum(self.mrope_section)})"
                )

        self.register_buffer("axis_map", self._build_axis_map(), persistent=False)
        if self.axis_map is not None:
            # A lane-to-axis lookup derived from mrope_section, not a weight: the RL
            # weight checker must neither poison nor compare it.
            self.axis_map._skip_weight_check = True
            self.register_buffer("_row_axes", self.axis_map.repeat(2), persistent=False)
            self.register_buffer(
                "_row_lanes",
                torch.arange(self.rotary_dim, device=self.axis_map.device),
                persistent=False,
            )
            # Derived from axis_map, so equally not weights.
            self._row_axes._skip_weight_check = True
            self._row_lanes._skip_weight_check = True
        if self._force_native:
            self._forward_method = self.forward_native

    def _build_axis_map(self) -> Optional[torch.Tensor]:
        """Which of the temporal, height and width axes owns each rotary lane."""
        if not self.mrope_section:
            return None
        section = self.mrope_section
        num_pairs = self.rotary_dim // 2
        assert len(section) == 3 and sum(section) == num_pairs, (
            f"mrope_section {section} must be three axes summing to {num_pairs}"
        )
        if self.mrope_interleaved_glm:
            axes = []
            spent = [0, 0, 0]
            for lane in range(num_pairs):
                axis = lane % 3
                while spent[axis] >= section[axis]:
                    axis = (axis + 1) % 3
                spent[axis] += 1
                axes.append(axis)
        elif self.mrope_interleaved:
            axes = [0] * num_pairs
            for axis in (1, 2):
                for lane in range(axis, min(3 * section[axis], num_pairs), 3):
                    axes[lane] = axis
        else:
            axes = [axis for axis, size in enumerate(section) for _ in range(size)]
        return torch.tensor(axes, dtype=torch.long, device=self.cos_sin_cache.device)

    def cos_sin_rows(self, positions: torch.Tensor) -> torch.Tensor:
        """``[tokens, rotary_dim]`` fp32 ``[cos..., sin...]`` at each token's axis
        positions, for rotary kernels that read one cache row per token: index it
        with ``arange(tokens)``."""
        if _is_cuda:
            from sglang.kernels.ops.attention.mrope_cos_sin_rows import (
                can_use_mrope_cos_sin_rows,
                mrope_cos_sin_rows,
            )

            row_axes = getattr(self, "_row_axes", None)
            if can_use_mrope_cos_sin_rows(self.cos_sin_cache, positions, row_axes):
                return mrope_cos_sin_rows(
                    self.cos_sin_cache, positions, row_axes, return_indices=False
                )
        return self.cos_sin_cache[
            positions[self._row_axes].t(), self._row_lanes
        ].float()

    def cos_sin_rows_and_indices(
        self, positions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """``(cos_sin_rows, arange(tokens))`` in a single PDL launch on CUDA."""
        if _is_cuda:
            from sglang.kernels.ops.attention.mrope_cos_sin_rows import (
                can_use_mrope_cos_sin_rows,
                mrope_cos_sin_rows,
            )

            row_axes = getattr(self, "_row_axes", None)
            if can_use_mrope_cos_sin_rows(self.cos_sin_cache, positions, row_axes):
                return mrope_cos_sin_rows(
                    self.cos_sin_cache, positions, row_axes, return_indices=True
                )
        return (
            self.cos_sin_rows(positions),
            torch.arange(positions.shape[-1], device=positions.device),
        )

    @property
    def _legacy_axis_map(self) -> Optional[torch.Tensor]:
        """The map only where the older rope kernels read it; one is out of tree."""
        return self.axis_map if self.mrope_interleaved_glm else None

    def can_fuse_kv_store(self, head_dim: int) -> bool:
        return False

    def get_cos_sin_with_position(self, positions):
        if positions.ndim == 1:
            return super().get_cos_sin_with_position(positions)
        assert positions.ndim == 2
        assert self.mrope_section
        cos_sin = self.cos_sin_cache[positions]
        last_dim = cos_sin.size()[-1]
        cos, sin = cos_sin.chunk(2, dim=-1)
        if self.mrope_interleaved_glm:
            axes = self.axis_map.view(1, 1, -1).expand(1, positions.shape[-1], -1)
            cos = cos.gather(0, axes).squeeze(0)
            sin = sin.gather(0, axes).squeeze(0)
        elif self.mrope_interleaved:
            # Runs in prefill and decode: both halves must support triton.
            prefill_backend, decode_backend = attention_backends()
            if support_triton(prefill_backend) and support_triton(decode_backend):
                cos = apply_interleaved_rope_triton(cos, self.mrope_section)
                sin = apply_interleaved_rope_triton(sin, self.mrope_section)
            else:
                cos = apply_interleaved_rope(cos, self.mrope_section)
                sin = apply_interleaved_rope(sin, self.mrope_section)
        else:
            cos = torch.cat(
                [m[i] for i, m in enumerate(cos.split(self.mrope_section, dim=-1))],
                dim=-1,
            )
            sin = torch.cat(
                [m[i] for i, m in enumerate(sin.split(self.mrope_section, dim=-1))],
                dim=-1,
            )
        self.position_cos = cos.repeat(1, 2).view(-1, 1, 1, last_dim).contiguous()
        self.position_sin = sin.repeat(1, 2).view(-1, 1, 1, last_dim).contiguous()

    def _match_cos_sin_cache_dtype(self, query: torch.Tensor) -> None:
        if _is_hip:
            # On HIP, keep fp32 for the fused QSA indexer JIT kernel.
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

    def forward_native(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        fused_set_kv_buffer_arg=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert fused_set_kv_buffer_arg is None, (
            "save kv cache is not supported for MRotaryEmbedding."
        )
        assert positions.ndim == 1 or positions.ndim == 2

        cos_sin = self.cos_sin_cache[positions]
        cos, sin = cos_sin.chunk(2, dim=-1)
        if positions.ndim == 2:
            assert self.mrope_section
            if self.mrope_interleaved_glm:
                axes = self.axis_map.view(1, 1, -1).expand(1, positions.shape[-1], -1)
                cos = cos.gather(0, axes).squeeze(0)
                sin = sin.gather(0, axes).squeeze(0)
            elif self.mrope_interleaved:
                cos = apply_interleaved_rope(cos, self.mrope_section)
                sin = apply_interleaved_rope(sin, self.mrope_section)
            else:
                cos = torch.cat(
                    [m[i] for i, m in enumerate(cos.split(self.mrope_section, dim=-1))],
                    dim=-1,
                )
                sin = torch.cat(
                    [m[i] for i, m in enumerate(sin.split(self.mrope_section, dim=-1))],
                    dim=-1,
                )

        seq_len_q = query.shape[0]
        query_shape = query.shape
        query = query.view(seq_len_q, -1, self.head_size)
        query_rot = query[..., : self.rotary_dim]
        query_pass = query[..., self.rotary_dim :]
        query_rot = apply_rotary_emb(query_rot, cos, sin, self.is_neox_style)
        query = torch.cat((query_rot, query_pass), dim=-1).reshape(query_shape)

        seq_len_k = key.shape[0]
        key_shape = key.shape
        key = key.view(seq_len_k, -1, self.head_size)
        key_rot = key[..., : self.rotary_dim]
        key_pass = key[..., self.rotary_dim :]
        key_rot = apply_rotary_emb(key_rot, cos, sin, self.is_neox_style)
        key = torch.cat((key_rot, key_pass), dim=-1).reshape(key_shape)
        return query, key

    def forward_cpu(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        fused_set_kv_buffer_arg=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if _is_cpu_amx_available:
            torch.ops.sgl_kernel.multimodal_rotary_embedding_cpu(
                positions,
                query,
                key,
                self.head_size,
                self.cos_sin_cache,
                self.mrope_section if self.mrope_section else None,
                self.mrope_interleaved,
                self.is_neox_style,
            )
            return query, key
        return self.forward_native(positions, query, key, fused_set_kv_buffer_arg)

    def _can_use_1d_triton(self, positions: torch.Tensor, num_tokens: int) -> bool:
        return (
            bool(self.mrope_section)
            and len(self.mrope_section) == 3
            and self.rotary_dim == self.head_size
            and self.head_size > 0
            and (self.head_size & (self.head_size - 1)) == 0
            and positions.ndim == 1
            and positions.is_contiguous()
            and positions.shape[0] == num_tokens
        )

    def forward_cuda(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        fused_set_kv_buffer_arg=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert positions.ndim == 1 or positions.ndim == 2
        if query.shape[0] == 0:
            return query, key
        self._match_cos_sin_cache_dtype(query)
        if positions.ndim == 2 and self.mrope_section:
            return self.forward_triton(positions, query, key)
        if (
            (_is_hip or _is_cuda)
            and fused_set_kv_buffer_arg is None
            and self._can_use_1d_triton(positions, query.shape[0])
            and query.ndim == key.ndim
            and key.shape[0] == query.shape[0]
            and query.stride(-1) == 1
            and key.stride(-1) == 1
            and (
                (query.ndim == 2 and query.is_contiguous() and key.is_contiguous())
                or (
                    _is_cuda
                    and query.ndim == 3
                    and query.shape[-1] == self.head_size
                    and key.shape[-1] == self.head_size
                )
            )
        ):
            # Text positions are M-RoPE positions with equal rows: the fused kernel
            # then rotates every frequency by the token's position, as the native
            # path does, in one launch instead of ~10.
            return self.forward_triton(positions.unsqueeze(0).expand(3, -1), query, key)
        return self.forward_native(positions, query, key, fused_set_kv_buffer_arg)

    def forward_triton(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self.mrope_section
        self._match_cos_sin_cache_dtype(query)
        if query.ndim == key.ndim == 3 and query.stride(-1) == key.stride(-1) == 1:
            # MLA passes q_pe and k_pe as strided slices; rotating them into
            # fresh tensors gives the bits of rotating contiguous copies.
            query_out, key_out = (
                t
                if t.is_contiguous()
                else torch.empty(t.shape, dtype=t.dtype, device=t.device)
                for t in (query, key)
            )
            triton_mrope_fused_into(
                query,
                key,
                query_out,
                key_out,
                self.cos_sin_cache,
                positions,
                self.mrope_section,
                self.rotary_dim,
                self.mrope_interleaved,
                self.mrope_interleaved_glm,
                self.is_neox_style,
                self._legacy_axis_map,
            )
            return query_out, key_out
        # The kernel indexes rows of [num_tokens, num_heads * head_size].
        query_shape, key_shape = query.shape, key.shape
        if query.ndim > 2:
            query = query.contiguous().view(query_shape[0], -1)
        if key.ndim > 2:
            key = key.contiguous().view(key_shape[0], -1)
        triton_mrope_fused(
            query,
            key,
            self.cos_sin_cache,
            positions,
            self.mrope_section,
            self.head_size,
            self.rotary_dim,
            self.mrope_interleaved,
            self.mrope_interleaved_glm,
            self.is_neox_style,
            self._legacy_axis_map,
        )
        return query.view(query_shape), key.view(key_shape)

    def forward_into(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        query_out: torch.Tensor,
    ) -> torch.Tensor:
        """Rotate ``[tokens, heads, head_size]`` q into ``query_out`` and return k.

        q and k may be strided slices, as MLA's q_pe and k_pe are; the rotated
        key comes back contiguous, as from :meth:`forward`. Where ``forward``
        would run the Triton kernel this rotates without its contiguous copies,
        bit for bit; elsewhere it runs ``forward`` and copies.
        """
        use_triton_2d = (
            _is_cuda and positions.ndim == 2 and self.mrope_section and query.numel()
        )
        use_triton_1d = (
            _is_cuda
            and query.numel()
            and self._can_use_1d_triton(positions, query.shape[0])
            and key.shape[0] == query.shape[0]
            and query.ndim == key.ndim == query_out.ndim == 3
            and query.shape[-1] == self.head_size
            and key.shape[-1] == self.head_size
            and query_out.shape == query.shape
            and {t.stride(-1) for t in (query, key, query_out)} == {1}
        )
        if use_triton_2d or use_triton_1d:
            pos_2d = (
                positions.unsqueeze(0).expand(3, -1) if use_triton_1d else positions
            )
            self._match_cos_sin_cache_dtype(query)
            key_out = torch.empty(key.shape, dtype=key.dtype, device=key.device)
            triton_mrope_fused_into(
                query,
                key,
                query_out,
                key_out,
                self.cos_sin_cache,
                pos_2d,
                self.mrope_section,
                self.rotary_dim,
                self.mrope_interleaved,
                self.mrope_interleaved_glm,
                self.is_neox_style,
                self._legacy_axis_map,
            )
            return key_out
        query, key = self(positions, query, key)
        query_out.copy_(query)
        return key

    def forward_single_triton(
        self,
        positions: torch.Tensor,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """Rotate a single ``[tokens, heads, head_size]`` tensor (q_pe or k_pe alone)
        via ``triton_mrope_fused_into`` with bit-exact parity to joint ``forward``."""
        assert self.mrope_section
        if x.shape[0] == 0:
            return torch.empty(x.shape, dtype=x.dtype, device=x.device)
        self._match_cos_sin_cache_dtype(x)
        empty = torch.empty(
            (x.shape[0], 0, self.head_size), dtype=x.dtype, device=x.device
        )
        if (
            self.rotary_dim != self.head_size
            or x.ndim != 3
            or x.shape[-1] != self.head_size
            or x.stride(-1) != 1
            or (
                positions.ndim == 1
                and not self._can_use_1d_triton(positions, x.shape[0])
            )
        ):
            return self.forward_native(positions, x, empty)[0]
        if positions.ndim == 1:
            positions = positions.unsqueeze(0).expand(3, -1)
        x_out = torch.empty(x.shape, dtype=x.dtype, device=x.device)
        triton_mrope_fused_into(
            x,
            empty,
            x_out,
            empty,
            self.cos_sin_cache,
            positions,
            self.mrope_section,
            self.rotary_dim,
            self.mrope_interleaved,
            self.mrope_interleaved_glm,
            self.is_neox_style,
            self._legacy_axis_map,
        )
        return x_out

    def forward_npu(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        fused_set_kv_buffer_arg=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert fused_set_kv_buffer_arg is None, (
            "fused_set_kv_buffer_arg is not supported for npu implementation"
        )
        assert positions.ndim == 1 or positions.ndim == 2
        if query.shape[0] == 0:
            return query, key
        self._match_cos_sin_cache_dtype(query)
        if positions.ndim == 2 and self.mrope_section:
            return self.forward_triton(positions, query, key)
        # 1-D text: the fused CANN op; an all-zero section means plain RoPE.
        if query.shape[1] > 4096:
            return self.forward_native(positions, query, key, fused_set_kv_buffer_arg)
        rotary_mode = "half" if self.is_neox_style else "interleave"
        mrope_section = [0, 0, 0]
        query_out, key_out = npu_rope_ops.mrope(
            positions,
            query,
            key,
            self.cos_sin_cache,
            self.head_size,
            mrope_section=mrope_section,
            rotary_mode=rotary_mode,
        )
        return query_out, key_out

    def forward_xpu(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        fused_set_kv_buffer_arg=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert positions.ndim in (1, 2)
        self._match_cos_sin_cache_dtype(query)
        if (
            multimodal_rotary_embedding is not None
            and positions.ndim == 2
            and self.mrope_section
        ):
            multimodal_rotary_embedding(
                query,
                key,
                self.cos_sin_cache,
                positions,
                self.mrope_section,
                self.head_size,
                self.rotary_dim,
                self.mrope_interleaved,
                self.mrope_interleaved_glm,
                self.is_neox_style,
                self._legacy_axis_map,
            )
            return query, key
        return self.forward_native(positions, query, key, fused_set_kv_buffer_arg)

    def forward_mlu(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        fused_set_kv_buffer_arg=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if positions.ndim == 1 or query.numel() == 0:
            return RotaryEmbedding.forward_mlu(
                self,
                positions,
                query,
                key,
                fused_set_kv_buffer_arg=fused_set_kv_buffer_arg,
            )
        return self.forward_native(positions, query, key, fused_set_kv_buffer_arg)

    @staticmethod
    def get_rope_index(
        spatial_merge_size,
        image_token_id,
        video_token_id,
        vision_start_token_id,
        model_type,
        tokens_per_second=None,
        input_ids=None,
        image_grid_thw=None,
        video_grid_thw=None,
        second_per_grid_ts=None,
        **kwargs,
    ):
        from sglang.srt.multimodal.mrope_rope_index import get_rope_index

        return get_rope_index(
            spatial_merge_size,
            image_token_id,
            video_token_id,
            vision_start_token_id,
            model_type,
            tokens_per_second,
            input_ids,
            image_grid_thw,
            video_grid_thw,
            second_per_grid_ts,
            **kwargs,
        )

    @staticmethod
    def get_rope_index_qwen3_omni(
        spatial_merge_size,
        image_token_id,
        video_token_id,
        vision_start_token_id,
        tokens_per_second=None,
        input_ids=None,
        image_grid_thw=None,
        video_grid_thw=None,
        second_per_grid_ts=None,
        **kwargs,
    ):
        from sglang.srt.multimodal.mrope_rope_index import (
            get_rope_index_qwen3_omni,
        )

        return get_rope_index_qwen3_omni(
            spatial_merge_size,
            image_token_id,
            video_token_id,
            vision_start_token_id,
            tokens_per_second,
            input_ids,
            image_grid_thw,
            video_grid_thw,
            second_per_grid_ts,
            **kwargs,
        )

    @staticmethod
    def get_rope_index_glm4v(
        input_ids, hf_config, image_grid_thw, video_grid_thw, attention_mask, **kwargs
    ):
        from sglang.srt.multimodal.mrope_rope_index import (
            get_rope_index_glm4v,
        )

        return get_rope_index_glm4v(
            input_ids,
            hf_config,
            image_grid_thw,
            video_grid_thw,
            attention_mask,
            **kwargs,
        )

    @staticmethod
    def get_rope_index_ernie45(
        input_ids, hf_config, image_grid_thw, video_grid_thw, **kwargs
    ):
        from sglang.srt.multimodal.mrope_rope_index import (
            get_rope_index_ernie45,
        )

        return get_rope_index_ernie45(
            input_ids, hf_config, image_grid_thw, video_grid_thw, **kwargs
        )


class YaRNScalingMRotaryEmbedding(MRotaryEmbedding):
    """MRoPE-enabled rotary embedding with YaRN context scaling."""

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: int,
        is_neox_style: bool,
        scaling_factor: float,
        dtype: torch.dtype,
        *,
        mrope_section: Optional[List[int]] = None,
        mrope_interleaved: bool = False,
        extrapolation_factor: float = 1,
        attn_factor: float = 1,
        beta_fast: int = 32,
        beta_slow: int = 1,
        truncate: bool = True,
    ) -> None:
        self.scaling_factor = scaling_factor
        self.extrapolation_factor = extrapolation_factor
        self.attn_factor = attn_factor
        self.beta_fast = beta_fast
        self.beta_slow = beta_slow
        self.truncate = truncate
        self.mscale = float(yarn_get_mscale_simple(self.scaling_factor) * attn_factor)
        super().__init__(
            head_size,
            rotary_dim,
            max_position_embeddings,
            base,
            is_neox_style,
            dtype,
            mrope_section=mrope_section,
            mrope_interleaved=mrope_interleaved,
        )

    def _compute_inv_freq(self, scaling_factor: float) -> torch.Tensor:
        return _yarn_inv_freq(self, scaling_factor)

    def _ensure_cos_sin_cache_length(self, needed_max_pos: int):
        self.cos_sin_cache, _ = _extend_yarn_cache(
            cache=self.cos_sin_cache,
            compute_inv_freq=lambda: self._compute_inv_freq(self.scaling_factor),
            mscale=self.mscale,
            needed_max_pos=needed_max_pos,
        )

    def _compute_cos_sin_cache(self) -> torch.Tensor:
        inv_freq = self._compute_inv_freq(self.scaling_factor)
        t = torch.arange(
            self.max_position_embeddings * self.scaling_factor, dtype=torch.float32
        )
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        cos = freqs.cos() * self.mscale
        sin = freqs.sin() * self.mscale
        cache = torch.cat((cos, sin), dim=-1)
        return cache


class Ernie4_5_VLRotaryEmbedding(MRotaryEmbedding):
    """3D rotary positional embedding. [h w h w h w h w... t t t...]"""

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: int,
        is_neox_style: bool,
        dtype: torch.dtype,
        mrope_section: Optional[List[int]] = None,
        mrope_interleaved: bool = False,
    ) -> None:
        super().__init__(
            head_size,
            rotary_dim,
            max_position_embeddings,
            base,
            is_neox_style,
            dtype,
            mrope_section=mrope_section,
            mrope_interleaved=mrope_interleaved,
        )
        self._apply_rotary_emb_wrapped = torch.compile(dynamic=True)(apply_rotary_emb)

    def _build_axis_map(self) -> Optional[torch.Tensor]:
        """No map: the shared builder reads mrope_section as t, h, w, Ernie as h, w, t."""
        return None

    def forward_native(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor = None,
    ):
        assert positions.ndim == 1 or positions.ndim == 2
        assert key is not None

        num_tokens = positions.shape[-1]
        cos_sin = self.cos_sin_cache[positions]
        cos, sin = cos_sin.chunk(2, dim=-1)
        if positions.ndim == 2:
            assert self.mrope_section
            section_h = self.mrope_section[0]
            section_w = self.mrope_section[1]
            section_t = self.mrope_section[2]
            assert section_h == section_w
            section_cos_t = cos[..., -section_t:]
            section_cos_h = cos[..., : section_h + section_w : 2]
            section_cos_w = cos[..., 1 : section_h + section_w : 2]
            cos_t, cos_h, cos_w = section_cos_t[0], section_cos_h[1], section_cos_w[2]
            cos_hw = torch.stack([cos_h, cos_w], dim=-1).reshape(
                cos_h.shape[:-1] + (cos_h.shape[-1] * 2,)
            )
            cos = torch.cat([cos_hw, cos_t], dim=-1)
            section_sin_t = sin[..., -section_t:]
            section_sin_h = sin[..., : section_h + section_w : 2]
            section_sin_w = sin[..., 1 : section_h + section_w : 2]
            sin_t, sin_h, sin_w = section_sin_t[0], section_sin_h[1], section_sin_w[2]
            sin_hw = torch.stack([sin_h, sin_w], dim=-1).reshape(
                sin_h.shape[:-1] + (sin_h.shape[-1] * 2,)
            )
            sin = torch.cat([sin_hw, sin_t], dim=-1)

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
        return query, key

    def forward_cuda(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor = None,
    ):
        assert key is not None
        assert positions.ndim in (1, 2)
        self._match_cos_sin_cache_dtype(query)

        if positions.ndim == 2:
            assert self.mrope_section is not None
            triton_ernie45_rope_fused_inplace(
                q=query,
                k=key,
                cos_sin_cache=self.cos_sin_cache,
                positions=positions,
                mrope_section=self.mrope_section,
                head_size=self.head_size,
                rotary_dim=self.rotary_dim,
                is_neox_style=self.is_neox_style,
            )
            return query, key

        return self.forward_native(positions, query, key)

    def forward_xpu(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor = None,
    ):
        assert key is not None
        assert positions.ndim in (1, 2)
        self._match_cos_sin_cache_dtype(query)

        if positions.ndim == 2:
            assert self.mrope_section is not None
            triton_ernie45_rope_fused_inplace(
                q=query,
                k=key,
                cos_sin_cache=self.cos_sin_cache,
                positions=positions,
                mrope_section=self.mrope_section,
                head_size=self.head_size,
                rotary_dim=self.rotary_dim,
                is_neox_style=self.is_neox_style,
            )
            return query, key

        return self.forward_native(positions, query, key)

    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        fused_set_kv_buffer_arg=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        assert positions.ndim == 1 or positions.ndim == 2
        if _is_xpu:
            return self.forward_xpu(positions, query, key)
        if _is_mlu:
            if fused_set_kv_buffer_arg is not None:
                raise NotImplementedError(
                    "fused_set_kv_buffer_arg is not supported for Ernie MRoPE"
                )
            if query.numel() == 0:
                return query, key
            return self.forward_native(positions, query, key)
        return self.forward_cuda(positions, query, key)
