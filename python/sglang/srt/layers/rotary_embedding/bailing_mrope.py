import math
from typing import List, Optional, Tuple, Union

import torch
from transformers.configuration_utils import PretrainedConfig

from sglang.kernels.ops.attention.rotary_triton import (
    triton_ernie45_rope_fused_inplace,
)
from sglang.srt.configs.bailing_hybrid import BailingMoeV3VLConfig
from sglang.srt.environ import envs
from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
from sglang.srt.layers.rotary_embedding.yarn import (
    deepseek_yarn_inv_freq,
    deepseek_yarn_mscale,
    yarn_find_correction_range,
    yarn_get_mscale_simple,
    yarn_linear_ramp_mask,
)
from sglang.srt.utils import get_device


def _find_token(tokens: List[int], token_id: int, start: int) -> int:
    """First index of token_id from start, or len(tokens) + 1 if absent."""
    try:
        return tokens.index(token_id, start)
    except ValueError:
        return len(tokens) + 1


class BailingMRotaryEmbedding(RotaryEmbedding):
    """Bailing multimodal RoPE with centered height and width positions."""

    _match_cuda_rope = False

    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: int,
        is_neox_style: bool,
        dtype: torch.dtype,
        mrope_section: Optional[List[int]] = None,
        video_rope: bool = False,
        scaling_factor: float = 1.0,
        original_max_position_embeddings: Optional[int] = None,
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
        self.original_max_position_embeddings = (
            original_max_position_embeddings or max_position_embeddings
        )
        self.mscale = self._compute_mscale()
        # Bailing positions are bounded by the checkpoint context on both sides:
        # text/time grow positive while centered height/width can be negative.
        # Keep the negative side at the configured context bound, independently
        # of YaRN's original window, to cover centered media coordinates.
        position_start = -max_position_embeddings if video_rope else 0
        cache_length = -position_start + max(
            max_position_embeddings,
            math.ceil(self.original_max_position_embeddings * scaling_factor),
        )
        super().__init__(
            head_size,
            rotary_dim,
            cache_length,
            base,
            is_neox_style,
            dtype,
            position_start=position_start,
        )

        if mrope_section is not None:
            if sum(mrope_section) != rotary_dim // 2:
                raise ValueError(
                    "mrope_section must sum to rotary_dim // 2; "
                    f"got {mrope_section=} and {rotary_dim=}"
                )
            # The checkpoint stores [time, height, width], while the shared
            # Ernie4.5 kernel consumes [height, width, time].
            mrope_section = [mrope_section[1], mrope_section[2], mrope_section[0]]
        self.mrope_section = mrope_section

    def _compute_mscale(self) -> float:
        return (
            float(yarn_get_mscale_simple(self.scaling_factor) * self.attn_factor)
            if self.scaling_factor > 1
            else 1.0
        )

    def _compute_inv_freq(self, base: Union[int, float]) -> torch.Tensor:
        if self.scaling_factor <= 1:
            return super()._compute_inv_freq(base)
        # YaRN blend, same construction as YaRNScalingMRotaryEmbedding.
        pos_freqs = self.base ** (
            torch.arange(0, self.rotary_dim, 2, dtype=torch.float) / self.rotary_dim
        )
        inv_freq_extrapolation = 1.0 / pos_freqs
        inv_freq_interpolation = 1.0 / (self.scaling_factor * pos_freqs)
        low, high = yarn_find_correction_range(
            self.beta_fast,
            self.beta_slow,
            self.rotary_dim,
            self.base,
            self.original_max_position_embeddings,
            self.truncate,
        )
        inv_freq_mask = (
            1
            - yarn_linear_ramp_mask(low, high, self.rotary_dim // 2, dtype=torch.float)
        ) * self.extrapolation_factor
        return (
            inv_freq_interpolation * (1 - inv_freq_mask)
            + inv_freq_extrapolation * inv_freq_mask
        )

    def _compute_cos_sin_cache(self) -> torch.Tensor:
        cache = super()._compute_cos_sin_cache()
        if self.mscale != 1.0:
            cache = cache * self.mscale
        return cache

    def _ensure_cos_sin_cache_length(self, needed_max_pos: int):
        if self.mscale == 1.0:
            return super()._ensure_cos_sin_cache_length(needed_max_pos)
        cur_len = int(self.cos_sin_cache.shape[0])
        if needed_max_pos < cur_len:
            return
        # The base incremental path skips mscale, so rebuild the cache in one
        # shot to keep every row on the same scale.
        align = envs.SGLANG_ROPE_CACHE_ALIGN.get()
        self.max_position_embeddings = ((needed_max_pos + align) // align) * align
        self.cos_sin_cache = self._compute_cos_sin_cache().to(
            device=self.cos_sin_cache.device, dtype=self.cos_sin_cache.dtype
        )

    def can_fuse_kv_store(self, head_dim: int) -> bool:
        # The 1D path drops fused_set_kv_buffer_arg; the 2D path rejects it.
        return False

    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
        fused_set_kv_buffer_arg=None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if positions.ndim not in (1, 2):
            raise ValueError(
                f"Bailing mRoPE expects 1D or 2D positions, got {positions.shape=}"
            )
        positions = positions - self.position_start
        if positions.ndim == 2:
            if fused_set_kv_buffer_arg is not None:
                raise ValueError(
                    "fused_set_kv_buffer_arg is not supported for Bailing mRoPE"
                )
            if self.mrope_section is None:
                raise ValueError("mrope_section is required for 2D Bailing positions")

            query_shape = query.shape
            key_shape = key.shape
            if query.ndim == 3:
                query = query.reshape(query_shape[0], -1)
                key = key.reshape(key_shape[0], -1)
            triton_ernie45_rope_fused_inplace(
                query,
                key,
                self.cos_sin_cache,
                positions,
                self.mrope_section,
                self.head_size,
                self.rotary_dim,
                self.is_neox_style,
                match_cuda_rope=self._match_cuda_rope,
            )
            if query_shape != query.shape:
                query = query.view(query_shape)
                key = key.view(key_shape)
            return query, key
        return RotaryEmbedding.forward(self, positions, query, key)

    @staticmethod
    def _text_config(hf_config: PretrainedConfig) -> PretrainedConfig:
        text_config = getattr(hf_config, "text_config", None)
        if text_config is None:
            text_config = getattr(hf_config, "llm_config", None)
        if text_config is None:
            raise ValueError("Bailing VL config must define text_config or llm_config")
        return text_config

    @staticmethod
    def _validate_position_bounds(
        positions: torch.Tensor, text_config: PretrainedConfig
    ) -> None:
        if positions.numel() == 0:
            return
        bound = text_config.max_position_embeddings
        positive_bound = bound
        rope_parameters = getattr(text_config, "rope_parameters", None) or {}
        rope_type = rope_parameters.get("rope_type") or rope_parameters.get("type")
        if rope_type in ("yarn", "deepseek_yarn"):
            factor = float(rope_parameters.get("factor", 1.0))
            original = rope_parameters.get("original_max_position_embeddings", bound)
            positive_bound = max(bound, int(original * factor))
        min_position = int(positions.min().item())
        max_position = int(positions.max().item())
        if min_position < -bound or max_position >= positive_bound:
            raise ValueError(
                "Bailing mRoPE position exceeds the checkpoint bounds: "
                f"min={min_position}, max={max_position}, "
                f"allowed=[{-bound}, {positive_bound})"
            )

    @classmethod
    def bailing_3drope_get_input_positions_tensor(
        cls,
        input_ids: torch.Tensor,
        hf_config: PretrainedConfig,
        image_grid_thw: Union[List[List[int]], torch.Tensor, None],
        video_grid_thw: Union[List[List[int]], torch.Tensor, None],
        second_per_grid_ts: Optional[List[float]] = None,
        context_len: int = 0,
        seq_len: Optional[int] = None,
        audio_feature_lengths: Optional[torch.Tensor] = None,
        use_audio_in_video: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        del context_len, seq_len, audio_feature_lengths, use_audio_in_video
        scale_factor = 2.0
        second_per_grid_ts = None
        spatial_merge_size = hf_config.vision_config.spatial_merge_size
        text_config = cls._text_config(hf_config)
        if isinstance(hf_config, BailingMoeV3VLConfig):
            image_patch_id = hf_config.image_token_id
            video_patch_id = hf_config.video_token_id
            image_start_token_id = hf_config.vision_start_token_id
            video_start_token_id = hf_config.video_start_token_id
        else:
            image_patch_id = text_config.image_patch_token
            video_patch_id = text_config.video_patch_token
            image_start_token_id = text_config.image_start_token
            video_start_token_id = text_config.video_start_token
        use_interleaved_frame_timestamp = getattr(
            text_config, "use_interleaved_frame_timestamp", False
        )

        if image_grid_thw is None and video_grid_thw is None:
            position_ids = (
                torch.arange(input_ids.numel(), device=input_ids.device)
                .view(1, 1, -1)
                .expand(3, 1, -1)
            )
            cls._validate_position_bounds(position_ids, text_config)
            position_delta = torch.zeros(
                [1, 1], device=input_ids.device, dtype=input_ids.dtype
            )
            return position_ids, position_delta

        if video_grid_thw is not None and use_interleaved_frame_timestamp:
            video_grid_thw = torch.as_tensor(video_grid_thw).clone()
            video_grid_thw = torch.repeat_interleave(
                video_grid_thw, video_grid_thw[:, 0], dim=0
            )
            video_grid_thw[:, 0] = 1

        image_count = 0
        video_count = 0
        if image_grid_thw is not None:
            starts = torch.argwhere(input_ids == image_start_token_id).squeeze(1)
            starts = starts[starts + 1 < input_ids.numel()]
            if starts.numel() > 0:
                image_count = int((input_ids[starts + 1] == image_patch_id).sum())
        if video_grid_thw is not None:
            start_token = (
                image_start_token_id
                if use_interleaved_frame_timestamp
                else video_start_token_id
            )
            starts = torch.argwhere(input_ids == start_token).squeeze(1)
            starts = starts[starts + 1 < input_ids.numel()]
            if starts.numel() > 0:
                video_count = int((input_ids[starts + 1] == video_patch_id).sum())

        input_tokens = input_ids.tolist()
        position_chunks = []
        start = 0
        image_index = video_index = 0
        remaining_images = image_count
        remaining_videos = video_count
        device = input_ids.device

        for _ in range(image_count + video_count):
            image_start = (
                _find_token(input_tokens, image_patch_id, start)
                if remaining_images > 0
                else len(input_tokens) + 1
            )
            video_start = (
                _find_token(input_tokens, video_patch_id, start)
                if remaining_videos > 0
                else len(input_tokens) + 1
            )
            if image_start < video_start:
                t, h, w = torch.as_tensor(image_grid_thw[image_index]).tolist()
                seconds_per_grid = 0.0
                image_index += 1
                remaining_images -= 1
                media_start = image_start
            else:
                t, h, w = torch.as_tensor(video_grid_thw[video_index]).tolist()
                seconds_per_grid = (
                    second_per_grid_ts[video_index]
                    if second_per_grid_ts is not None
                    else 1.0
                )
                video_index += 1
                remaining_videos -= 1
                media_start = video_start

            grid_t = int(t)
            grid_h = int(h) // spatial_merge_size
            grid_w = int(w) // spatial_merge_size
            text_len = media_start - start
            position_start = (
                int(position_chunks[-1][0].max().item()) + 1 if position_chunks else 0
            )
            position_chunks.append(
                torch.arange(text_len, device=device).view(1, -1).expand(3, -1)
                + position_start
            )

            time_index = (
                torch.arange(grid_t, device=device)
                .view(-1, 1)
                .expand(-1, grid_h * grid_w)
                .flatten()
            )
            height_index = (
                torch.arange(grid_h, device=device)
                .view(1, -1, 1)
                .expand(grid_t, -1, grid_w)
                .flatten()
                - (grid_h - 1) // 2
            )
            width_index = (
                torch.arange(grid_w, device=device)
                .view(1, 1, -1)
                .expand(grid_t, grid_h, -1)
                .flatten()
                - (grid_w - 1) // 2
            )
            if second_per_grid_ts is not None:
                time_index = time_index * seconds_per_grid * scale_factor
            else:
                time_index = time_index * scale_factor
            time_index = time_index + text_len + position_start
            position_chunks.append(
                torch.stack(
                    [time_index, height_index + time_index, width_index + time_index]
                )
            )
            start = media_start + grid_t * grid_h * grid_w

        if start < len(input_tokens):
            position_start = (
                int(position_chunks[-1][0].max().item()) + 1 if position_chunks else 0
            )
            text_len = len(input_tokens) - start
            position_chunks.append(
                torch.arange(text_len, device=device).view(1, -1).expand(3, -1)
                + position_start
            )

        positions = torch.cat(position_chunks, dim=1).reshape(3, -1)
        if positions.shape[1] != input_ids.numel():
            raise ValueError(
                "Bailing mRoPE media grids do not match the prompt token spans: "
                f"positions={positions.shape[1]}, tokens={input_ids.numel()}"
            )
        cls._validate_position_bounds(positions, text_config)
        position_delta = (
            (positions[0].max() + 1 - input_ids.numel())
            .reshape(1, 1)
            .to(dtype=input_ids.dtype)
        )
        return positions.unsqueeze(1).to(dtype=input_ids.dtype), position_delta


class YaRNScalingBailingMRotaryEmbedding(BailingMRotaryEmbedding):
    """Bailing MRoPE with the frequencies and magnitude of MLA deepseek_yarn."""

    _match_cuda_rope = True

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
        video_rope: bool = False,
        extrapolation_factor: float = 1,
        attn_factor: float = 1,
        beta_fast: int = 32,
        beta_slow: int = 1,
        mscale: float = 1,
        mscale_all_dim: float = 0,
        cache_max_position_embeddings: Optional[int] = None,
    ) -> None:
        self.yarn_mscale = mscale
        self.mscale_all_dim = mscale_all_dim
        self.device = get_device()
        # The ramp uses the original window; cache bounds must also cover the
        # serving context, which can exceed original_max_position * factor.
        cache_bound = max(
            cache_max_position_embeddings or 0,
            math.ceil(max_position_embeddings * scaling_factor),
            1,
        )
        super().__init__(
            head_size,
            rotary_dim,
            cache_bound,
            base,
            is_neox_style,
            dtype,
            mrope_section=mrope_section,
            video_rope=video_rope,
            scaling_factor=scaling_factor,
            original_max_position_embeddings=max_position_embeddings,
            extrapolation_factor=extrapolation_factor,
            attn_factor=attn_factor,
            beta_fast=beta_fast,
            beta_slow=beta_slow,
        )

    def _ensure_cos_sin_cache_length(self, needed_max_pos: int):
        # The caller bounds token positions. Video time advances by two per
        # frame group, and cache indices include the negative-origin offset.
        cur_len = int(self.cos_sin_cache.shape[0])
        needed_len = 2 * needed_max_pos - self.position_start + 1
        if needed_len <= cur_len:
            return
        align = envs.SGLANG_ROPE_CACHE_ALIGN.get()
        new_len = (needed_len + align - 1) // align * align
        positions = torch.arange(
            cur_len + self.position_start,
            new_len + self.position_start,
            dtype=torch.float32,
            device=self.cos_sin_cache.device,
        )
        rows = self._compute_cos_sin_rows(positions).to(self.cos_sin_cache.dtype)
        self.cos_sin_cache = torch.cat((self.cos_sin_cache, rows), dim=0)

    def _compute_cos_sin_rows(self, positions: torch.Tensor) -> torch.Tensor:
        inv_freq = self._compute_inv_freq(self.base).to(positions.device)
        freqs = torch.einsum("i,j -> ij", positions, inv_freq)
        return torch.cat((freqs.cos(), freqs.sin()), dim=-1) * self.mscale

    def _compute_mscale(self) -> float:
        return deepseek_yarn_mscale(
            self.scaling_factor,
            self.yarn_mscale,
            self.mscale_all_dim,
            self.attn_factor,
        )

    def _compute_inv_freq(self, base: Union[int, float]) -> torch.Tensor:
        return deepseek_yarn_inv_freq(
            base=base,
            rotary_dim=self.rotary_dim,
            max_position_embeddings=self.original_max_position_embeddings,
            scaling_factor=self.scaling_factor,
            beta_fast=self.beta_fast,
            beta_slow=self.beta_slow,
            extrapolation_factor=self.extrapolation_factor,
            device=self.device,
        )

    def _compute_cos_sin_cache(self) -> torch.Tensor:
        positions = torch.arange(
            self.position_start,
            self.position_start + self.max_position_embeddings,
            dtype=torch.float32,
            device=self.device,
        )
        return self._compute_cos_sin_rows(positions)
