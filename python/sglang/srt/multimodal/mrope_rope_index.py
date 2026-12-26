"""get_rope_index implementations for Qwen2-VL/Qwen3-VL, Qwen3-Omni, GLM4V, Ernie4.5."""

from __future__ import annotations

import itertools
from typing import Any, List, Optional, Tuple, Union

import numpy as np
import torch


def _get_feat_extract_output_lengths(input_lengths):
    """
    Computes the output length of the convolutional layers and the output length of the audio encoder
    """
    input_lengths_leave = input_lengths % 100
    feat_lengths = (input_lengths_leave - 1) // 2 + 1
    output_lengths = (
        ((feat_lengths - 1) // 2 + 1 - 1) // 2 + 1 + (input_lengths // 100) * 13
    )
    return output_lengths


def _get_llm_pos_ids_for_vision(
    st_idx, vision_idx, spatial_merge_size, t_index, grid_hs, grid_ws, device
):
    grid_h = grid_hs[vision_idx] // spatial_merge_size
    grid_w = grid_ws[vision_idx] // spatial_merge_size

    h_index = (
        torch.arange(grid_h, device=device)
        .view(1, -1, 1)
        .expand(len(t_index), -1, grid_w)
        .flatten()
    )
    w_index = (
        torch.arange(grid_w, device=device)
        .view(1, 1, -1)
        .expand(len(t_index), grid_h, -1)
        .flatten()
    )
    t_index = t_index.view(-1, 1).expand(-1, grid_h * grid_w).flatten()

    llm_pos_ids = torch.stack([t_index, h_index, w_index], dim=0) + st_idx
    return llm_pos_ids


def get_image_mrope_positions(
    input_len: int,
    spans: list[tuple[int, int]],
    grids: list[list[int]],
    spatial_merge_size: int,
    dtype: torch.dtype,
    device: torch.device,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """Qwen image positions from ordered [start, end) spans, or None for fallback."""
    if not spans or len(spans) != len(grids):
        return None

    # A large torch operation here would enter the intra-op thread pool on
    # the tokenizer event loop. Fill the three axes directly in NumPy.
    positions = np.empty((3, input_len), dtype=np.int64)
    st = next_pos = 0
    for (start, end), grid in zip(spans, grids):
        if not st <= start < end <= input_len:
            return None
        t, h, w = (int(x) for x in grid)
        h //= spatial_merge_size
        w //= spatial_merge_size
        if min(t, h, w) <= 0 or t * h * w != end - start:
            return None

        if start > st:
            positions[:, st:start] = np.arange(next_pos, next_pos + start - st)
            next_pos += start - st
        image = positions[:, start:end].reshape(3, t, h, w)
        image[0] = np.arange(next_pos, next_pos + t)[:, None, None]
        image[1] = np.arange(next_pos, next_pos + h)[None, :, None]
        image[2] = np.arange(next_pos, next_pos + w)
        next_pos += max(t, h, w)
        st = end

    if st < input_len:
        positions[:, st:] = np.arange(next_pos, next_pos + input_len - st)
    mrope_positions = (
        torch.from_numpy(positions).to(dtype=dtype, device=device).unsqueeze(1)
    )
    # Trailing text advances the position and token index equally.
    delta = torch.tensor([[next_pos - st]], dtype=dtype, device=device)
    return mrope_positions, delta


_SCALED_TIME_MROPE_MODEL_TYPES = frozenset(("qwen2_5_vl", "paddleocr_vl"))
_UNIT_TIME_MROPE_MODEL_TYPES = frozenset(
    (
        "qwen2_vl",
        "qwen3_vl",
        "qwen3_vl_moe",
        "qwen3_5",
        "qwen3_5_moe",
        "qwen4_exp",
        "intern_s2_preview",
        "interns2_mobius",
        "cosmos3_omni",
        "cosmos3_edge",
    )
)
_PER_FRAME_VIDEO_GRID_EXCLUDED_MODEL_TYPES = frozenset(
    ("qwen2_vl", "qwen2_5_vl", "paddleocr_vl")
)


def _to_int64_grid(grid: Optional[torch.Tensor]) -> Optional[np.ndarray]:
    if grid is None:
        return None
    if isinstance(grid, torch.Tensor):
        return np.asarray(grid.detach().cpu().numpy(), dtype=np.int64)
    return np.asarray(grid, dtype=np.int64)


def _compute_scaled_t_offsets(
    llm_grid_t: int,
    second_per_grid_t: Any,
    tokens_per_second: Any,
) -> np.ndarray:
    if tokens_per_second is None:
        raise TypeError("tokens_per_second cannot be None for scaled-time M-RoPE")
    if isinstance(second_per_grid_t, torch.Tensor):
        if second_per_grid_t.dtype == torch.bfloat16:
            return (
                (torch.arange(llm_grid_t) * second_per_grid_t * tokens_per_second)
                .long()
                .numpy()
            )
        second_per_grid_t = second_per_grid_t.numpy()

    if isinstance(second_per_grid_t, (np.generic, np.ndarray)) and np.issubdtype(
        second_per_grid_t.dtype, np.floating
    ):
        dt = second_per_grid_t.dtype
        tps = np.array(tokens_per_second, dtype=dt)
        return ((np.arange(llm_grid_t, dtype=dt) * second_per_grid_t) * tps).astype(
            np.int64
        )

    if isinstance(second_per_grid_t, float) or isinstance(tokens_per_second, float):
        dt = np.float32
        return (
            (np.arange(llm_grid_t, dtype=dt) * np.array(second_per_grid_t, dtype=dt))
            * np.array(tokens_per_second, dtype=dt)
        ).astype(np.int64)

    return (
        np.arange(llm_grid_t, dtype=np.int64)
        * int(second_per_grid_t)
        * int(tokens_per_second)
    )


def get_rope_index(
    spatial_merge_size: int,
    image_token_id: int,
    video_token_id: int,
    vision_start_token_id: int,
    model_type: str,
    tokens_per_second: Optional[int] = None,
    input_ids: Optional[torch.LongTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    second_per_grid_ts: Optional[torch.Tensor] = None,
    **kwargs,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if model_type == "qwen3_omni_moe":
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

    if input_ids is not None and (
        image_grid_thw is not None or video_grid_thw is not None
    ):
        is_scaled_time = model_type in _SCALED_TIME_MROPE_MODEL_TYPES
        is_unit_time = model_type in _UNIT_TIME_MROPE_MODEL_TYPES

        image_grid_np = _to_int64_grid(image_grid_thw)
        video_grid_np = _to_int64_grid(video_grid_thw)
        if (
            model_type not in _PER_FRAME_VIDEO_GRID_EXCLUDED_MODEL_TYPES
            and video_grid_np is not None
        ):
            video_grid_np = np.repeat(video_grid_np, video_grid_np[:, 0], axis=0)
            video_grid_np[:, 0] = 1

        second_per_grid_src: Any = second_per_grid_ts
        if is_scaled_time and isinstance(second_per_grid_ts, torch.Tensor):
            spg_cpu = second_per_grid_ts.detach().cpu()
            second_per_grid_src = (
                spg_cpu if spg_cpu.dtype == torch.bfloat16 else spg_cpu.numpy()
            )

        batch_size, seq_len = input_ids.shape
        input_ids_np = input_ids.detach().cpu().numpy()

        # Avoid per-block PyTorch allocations and intra-op thread-pool dispatch
        # on the tokenizer event loop by filling all three axes directly in NumPy.
        positions_np = np.empty((3, batch_size, seq_len), dtype=np.int64)
        mrope_position_deltas: list[int] = []
        image_index, video_index = 0, 0

        for i in range(batch_size):
            row = input_ids_np[i]
            row_pos = positions_np[:, i, :]

            vision_start_indices = np.flatnonzero(row == vision_start_token_id)
            if vision_start_indices.size > 0:
                vision_tokens = row[vision_start_indices + 1]
                image_nums = int(np.count_nonzero(vision_tokens == image_token_id))
                video_nums = int(np.count_nonzero(vision_tokens == video_token_id))
            else:
                image_nums = 0
                video_nums = 0

            image_positions = (
                np.flatnonzero(row == image_token_id) if image_nums > 0 else None
            )
            video_positions = (
                np.flatnonzero(row == video_token_id) if video_nums > 0 else None
            )
            img_ptr = 0
            vid_ptr = 0
            remain_images, remain_videos = image_nums, video_nums
            st = 0
            next_pos = 0

            for _ in range(image_nums + video_nums):
                if (
                    remain_images > 0
                    and image_positions is not None
                    and image_positions.size > 0
                ):
                    img_ptr += int(
                        np.searchsorted(image_positions[img_ptr:], st, side="left")
                    )
                    if img_ptr >= image_positions.size:
                        raise ValueError(f"{image_token_id} is not in list")
                    ed_image = int(image_positions[img_ptr])
                else:
                    ed_image = seq_len + 1

                if (
                    remain_videos > 0
                    and video_positions is not None
                    and video_positions.size > 0
                ):
                    vid_ptr += int(
                        np.searchsorted(video_positions[vid_ptr:], st, side="left")
                    )
                    if vid_ptr >= video_positions.size:
                        raise ValueError(f"{video_token_id} is not in list")
                    ed_video = int(video_positions[vid_ptr])
                else:
                    ed_video = seq_len + 1

                if ed_image < ed_video:
                    t_int = int(image_grid_np[image_index, 0])
                    h_int = int(image_grid_np[image_index, 1])
                    w_int = int(image_grid_np[image_index, 2])
                    second_per_grid_t: Any = 0
                    image_index += 1
                    remain_images -= 1
                    ed = ed_image
                else:
                    t_int = int(video_grid_np[video_index, 0])
                    h_int = int(video_grid_np[video_index, 1])
                    w_int = int(video_grid_np[video_index, 2])
                    if is_scaled_time:
                        if second_per_grid_src is not None:
                            second_per_grid_t = second_per_grid_src[video_index]
                        else:
                            second_per_grid_t = 1.0
                    video_index += 1
                    remain_videos -= 1
                    ed = ed_video

                llm_grid_t = t_int
                llm_grid_h = h_int // spatial_merge_size
                llm_grid_w = w_int // spatial_merge_size
                text_len = ed - st
                if text_len > 0:
                    row_pos[:, st:ed] = np.arange(
                        next_pos, next_pos + text_len, dtype=np.int64
                    )
                    next_pos += text_len

                vision_pos = next_pos
                end = ed + llm_grid_t * llm_grid_h * llm_grid_w
                if is_scaled_time:
                    t_offsets = _compute_scaled_t_offsets(
                        llm_grid_t, second_per_grid_t, tokens_per_second
                    )
                    row_pos[0, ed:end].reshape(llm_grid_t, llm_grid_h, llm_grid_w)[
                        :
                    ] = (t_offsets + vision_pos)[:, None, None]
                    max_t_offset = int(t_offsets.max())
                elif is_unit_time:
                    if llm_grid_t == 1:
                        row_pos[0, ed:end] = vision_pos
                    else:
                        row_pos[0, ed:end].reshape(llm_grid_t, llm_grid_h, llm_grid_w)[
                            :
                        ] = np.arange(
                            vision_pos, vision_pos + llm_grid_t, dtype=np.int64
                        )[:, None, None]
                    max_t_offset = llm_grid_t - 1
                else:
                    raise RuntimeError(f"Unimplemented model type: {model_type}")

                row_pos[1, ed:end].reshape(llm_grid_t, llm_grid_h, llm_grid_w)[:] = (
                    np.arange(vision_pos, vision_pos + llm_grid_h, dtype=np.int64)[
                        None, :, None
                    ]
                )
                row_pos[2, ed:end].reshape(llm_grid_t, llm_grid_h, llm_grid_w)[:] = (
                    np.arange(vision_pos, vision_pos + llm_grid_w, dtype=np.int64)
                )
                next_pos = (
                    vision_pos + max(max_t_offset, llm_grid_h - 1, llm_grid_w - 1) + 1
                )
                st = end

            if st < seq_len:
                text_len = seq_len - st
                row_pos[:, st:] = np.arange(
                    next_pos, next_pos + text_len, dtype=np.int64
                )
                next_pos += text_len

            mrope_position_deltas.append(next_pos - seq_len)

        position_ids = torch.from_numpy(positions_np).to(
            dtype=input_ids.dtype, device=input_ids.device
        )
        mrope_position_deltas_tensor = torch.tensor(
            mrope_position_deltas, dtype=torch.long, device=input_ids.device
        ).unsqueeze(1)
        return position_ids, mrope_position_deltas_tensor
    else:
        s = input_ids.shape[1]
        position_ids = torch.arange(s)
        position_ids = position_ids.unsqueeze(0).expand(3, -1, -1).to(input_ids.device)
        max_position_ids = position_ids.amax(dim=0, keepdim=False)
        mrope_position_deltas = max_position_ids.amax(-1, keepdim=True) + 1 - s
        return position_ids, mrope_position_deltas


def get_rope_index_qwen3_omni(
    spatial_merge_size: int,
    image_token_id: int,
    video_token_id: int,
    vision_start_token_id: int,
    tokens_per_second: Optional[int] = None,
    input_ids: Optional[torch.LongTensor] = None,
    image_grid_thw: Optional[torch.LongTensor] = None,
    video_grid_thw: Optional[torch.LongTensor] = None,
    second_per_grid_ts: Optional[torch.Tensor] = None,
    **kwargs,
) -> Tuple[torch.Tensor, torch.Tensor]:
    audio_token_id = kwargs["audio_token_id"]
    audio_start_token_id = kwargs["audio_start_token_id"]
    position_id_per_seconds = kwargs["position_id_per_seconds"]
    use_audio_in_video = kwargs.get("use_audio_in_video", False)
    audio_seqlens = kwargs.get("audio_seqlens", None)
    second_per_grids = second_per_grid_ts

    mrope_position_deltas = []
    if input_ids is not None and (
        image_grid_thw is not None or video_grid_thw is not None
    ):
        total_input_ids = input_ids
        position_ids = torch.zeros(
            3,
            input_ids.shape[0],
            input_ids.shape[1],
            dtype=torch.float,
            device=input_ids.device,
        )
        image_idx, video_idx, audio_idx = 0, 0, 0
        for i, current_input_ids in enumerate(total_input_ids):
            image_nums, video_nums, audio_nums = 0, 0, 0
            vision_start_indices = torch.argwhere(
                current_input_ids == vision_start_token_id
            ).squeeze(1)
            if vision_start_indices.numel() > 0:
                vision_tokens = current_input_ids[vision_start_indices + 1]
                image_nums = (vision_tokens == image_token_id).sum()
                video_nums = (
                    (vision_tokens == audio_start_token_id).sum()
                    if use_audio_in_video
                    else (vision_tokens == video_token_id).sum()
                )
            audio_nums = torch.sum(current_input_ids == audio_start_token_id)
            input_tokens = current_input_ids.tolist()
            llm_pos_ids_list: list = []
            st = 0
            remain_images, remain_videos, remain_audios = (
                image_nums,
                video_nums,
                audio_nums,
            )
            multimodal_nums = (
                image_nums + audio_nums
                if use_audio_in_video
                else image_nums + video_nums + audio_nums
            )
            for _ in range(multimodal_nums):
                st_idx = (
                    llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                )
                ed_vision_start = (
                    input_tokens.index(vision_start_token_id, st)
                    if (
                        (
                            image_token_id in input_tokens
                            or video_token_id in input_tokens
                        )
                        and (remain_videos > 0 or remain_images > 0)
                    )
                    else len(input_tokens) + 1
                )
                ed_audio_start = (
                    input_tokens.index(audio_start_token_id, st)
                    if (audio_token_id in input_tokens and remain_audios > 0)
                    else len(input_tokens) + 1
                )
                min_ed = min(ed_vision_start, ed_audio_start)
                text_len = min_ed - st
                if text_len != 0:
                    llm_pos_ids_list.append(
                        torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx
                    )
                    st_idx += text_len
                if min_ed == ed_vision_start and ed_vision_start + 1 == ed_audio_start:
                    bos_len, eos_len = 2, 2
                else:
                    bos_len, eos_len = 1, 1
                llm_pos_ids_list.append(
                    torch.arange(bos_len).view(1, -1).expand(3, -1) + st_idx
                )
                st_idx += bos_len
                # Audio Only
                if min_ed == ed_audio_start:
                    audio_len = _get_feat_extract_output_lengths(
                        audio_seqlens[audio_idx]
                    )
                    llm_pos_ids = (
                        torch.arange(audio_len).view(1, -1).expand(3, -1) + st_idx
                    )
                    llm_pos_ids_list.append(llm_pos_ids)
                    st += int(text_len + bos_len + audio_len + eos_len)
                    audio_idx += 1
                    remain_audios -= 1
                # Image Only
                elif (
                    min_ed == ed_vision_start
                    and current_input_ids[ed_vision_start + 1] == image_token_id
                ):
                    grid_t = image_grid_thw[image_idx][0]
                    grid_hs = image_grid_thw[:, 1]
                    grid_ws = image_grid_thw[:, 2]
                    t_index = (
                        torch.arange(grid_t) * 1 * position_id_per_seconds
                    ).float()
                    llm_pos_ids = _get_llm_pos_ids_for_vision(
                        st_idx,
                        image_idx,
                        spatial_merge_size,
                        t_index,
                        grid_hs,
                        grid_ws,
                        input_ids.device,
                    )
                    image_len = image_grid_thw[image_idx].prod() // (
                        spatial_merge_size**2
                    )
                    llm_pos_ids_list.append(llm_pos_ids)
                    st += int(text_len + bos_len + image_len + eos_len)
                    image_idx += 1
                    remain_images -= 1
                # Video Only
                elif (
                    min_ed == ed_vision_start
                    and current_input_ids[ed_vision_start + 1] == video_token_id
                ):
                    grid_t = video_grid_thw[video_idx][0]
                    grid_hs = video_grid_thw[:, 1]
                    grid_ws = video_grid_thw[:, 2]
                    t_index = (
                        torch.arange(grid_t)
                        * second_per_grids[video_idx].cpu().float()
                        * position_id_per_seconds
                    ).float()
                    llm_pos_ids = _get_llm_pos_ids_for_vision(
                        st_idx,
                        video_idx,
                        spatial_merge_size,
                        t_index,
                        grid_hs,
                        grid_ws,
                        input_ids.device,
                    )
                    video_len = video_grid_thw[video_idx].prod() // (
                        spatial_merge_size**2
                    )
                    llm_pos_ids_list.append(llm_pos_ids)
                    st += int(text_len + bos_len + video_len + eos_len)
                    video_idx += 1
                    remain_videos -= 1
                # Audio in Video
                elif (
                    min_ed == ed_vision_start and ed_vision_start + 1 == ed_audio_start
                ):
                    audio_len = _get_feat_extract_output_lengths(
                        audio_seqlens[audio_idx]
                    )
                    audio_llm_pos_ids = (
                        torch.arange(audio_len).view(1, -1).expand(3, -1) + st_idx
                    )
                    grid_t = video_grid_thw[video_idx][0]
                    grid_hs = video_grid_thw[:, 1]
                    grid_ws = video_grid_thw[:, 2]
                    t_index = (
                        torch.arange(grid_t)
                        * second_per_grids[video_idx].cpu().float()
                        * position_id_per_seconds
                    ).float()
                    video_llm_pos_ids = _get_llm_pos_ids_for_vision(
                        st_idx,
                        video_idx,
                        spatial_merge_size,
                        t_index,
                        grid_hs,
                        grid_ws,
                        input_ids.device,
                    )
                    video_data_index, audio_data_index = 0, 0
                    while (
                        video_data_index < video_llm_pos_ids.shape[-1]
                        and audio_data_index < audio_llm_pos_ids.shape[-1]
                    ):
                        if (
                            video_llm_pos_ids[0][video_data_index]
                            <= audio_llm_pos_ids[0][audio_data_index]
                        ):
                            llm_pos_ids_list.append(
                                video_llm_pos_ids[
                                    :, video_data_index : video_data_index + 1
                                ]
                            )
                            video_data_index += 1
                        else:
                            llm_pos_ids_list.append(
                                audio_llm_pos_ids[
                                    :, audio_data_index : audio_data_index + 1
                                ]
                            )
                            audio_data_index += 1
                    if video_data_index < video_llm_pos_ids.shape[-1]:
                        llm_pos_ids_list.append(
                            video_llm_pos_ids[
                                :, video_data_index : video_llm_pos_ids.shape[-1]
                            ]
                        )
                    if audio_data_index < audio_llm_pos_ids.shape[-1]:
                        llm_pos_ids_list.append(
                            audio_llm_pos_ids[
                                :, audio_data_index : audio_llm_pos_ids.shape[-1]
                            ]
                        )
                    video_len = video_grid_thw[video_idx].prod() // (
                        spatial_merge_size**2
                    )
                    st += int(text_len + bos_len + audio_len + video_len + eos_len)
                    audio_idx += 1
                    video_idx += 1
                    remain_videos -= 1
                    remain_audios -= 1
                st_idx = (
                    llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                )
                llm_pos_ids_list.append(
                    torch.arange(eos_len).view(1, -1).expand(3, -1) + st_idx
                )
            if st < len(input_tokens):
                st_idx = (
                    llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                )
                text_len = len(input_tokens) - st
                llm_pos_ids_list.append(
                    torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx
                )
            llm_positions = torch.cat(
                [item.float() for item in llm_pos_ids_list], dim=1
            ).reshape(3, -1)
            position_ids[..., i, :] = llm_positions.to(position_ids.device)
            mrope_position_deltas.append(
                llm_positions.max() + 1 - len(current_input_ids)
            )
        mrope_position_deltas = torch.tensor(
            mrope_position_deltas, device=input_ids.device
        ).unsqueeze(1)
        return position_ids, mrope_position_deltas
    else:
        s = input_ids.shape[1]
        position_ids = torch.arange(s)
        position_ids = position_ids.unsqueeze(0).expand(3, -1, -1).to(input_ids.device)
        max_position_ids = position_ids.max(0, keepdim=False)[0].max(-1, keepdim=True)[
            0
        ]
        mrope_position_deltas = max_position_ids + 1 - s
        return position_ids, mrope_position_deltas


def _glm4v_uses_mrope(hf_config) -> bool:
    """Match ``ModelConfig.model_is_mrope`` so processor and runner stay aligned."""
    text_config = getattr(hf_config, "text_config", None) or hf_config
    rope_cfg = getattr(text_config, "rope_parameters", None) or getattr(
        text_config, "rope_scaling", None
    )
    return isinstance(rope_cfg, dict) and "mrope_section" in rope_cfg


def get_rope_index_glm4v(
    input_ids: torch.Tensor,
    hf_config: Any,
    image_grid_thw: Union[List[List[int]], torch.Tensor],
    video_grid_thw: Union[List[List[int]], torch.Tensor],
    attention_mask: torch.Tensor,
    **kwargs,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Get mrope input positions and delta value for GLM4V."""
    image_token_id = hf_config.image_token_id
    video_start_token_id = hf_config.video_start_token_id
    video_end_token_id = hf_config.video_end_token_id
    spatial_merge_size = hf_config.vision_config.spatial_merge_size

    mrope_position_deltas = []

    if input_ids is not None and (
        image_grid_thw is not None or video_grid_thw is not None
    ):
        total_input_ids = input_ids

        if attention_mask is None:
            attention_mask = torch.ones_like(total_input_ids)

        position_ids = torch.ones(
            3,
            input_ids.shape[0],
            input_ids.shape[1],
            dtype=input_ids.dtype,
            device=input_ids.device,
        )

        image_index, video_index = 0, 0
        video_group_index = 0
        attention_mask = attention_mask.to(total_input_ids.device)

        for i, ids in enumerate(total_input_ids):
            curr_mask = attention_mask[i]
            ids_masked = ids[curr_mask == 1]

            input_tokens = ids_masked.tolist()
            input_token_type = [""] * len(input_tokens)

            video_check_flg = False
            for j, token in enumerate(input_tokens):
                if token == video_start_token_id:
                    video_check_flg = True
                elif token == video_end_token_id:
                    video_check_flg = False

                if token == image_token_id and not video_check_flg:
                    input_token_type[j] = "image"
                elif token == image_token_id and video_check_flg:
                    input_token_type[j] = "video"
                else:
                    input_token_type[j] = "text"

            input_type_group = []
            for key, group in itertools.groupby(
                enumerate(input_token_type), lambda x: x[1]
            ):
                group = list(group)
                start_index = group[0][0]
                end_index = group[-1][0] + 1
                input_type_group.append((key, start_index, end_index))

            llm_pos_ids_list = []
            video_frame_num = 1

            for modality_type, start_idx, end_idx in input_type_group:
                if llm_pos_ids_list:
                    st_idx = llm_pos_ids_list[-1].max().item() + 1
                else:
                    st_idx = 0

                if modality_type == "image":
                    t, h, w = (
                        image_grid_thw[image_index][0],
                        image_grid_thw[image_index][1],
                        image_grid_thw[image_index][2],
                    )
                    t_int, h_int, w_int = int(t), int(h), int(w)
                    llm_grid_t = t_int
                    llm_grid_h = h_int // spatial_merge_size
                    llm_grid_w = w_int // spatial_merge_size

                    t_index = (
                        torch.arange(llm_grid_t, device=position_ids.device)
                        .view(-1, 1)
                        .expand(llm_grid_t, llm_grid_h * llm_grid_w)
                        .reshape(-1)
                    )
                    h_index = (
                        torch.arange(llm_grid_h, device=position_ids.device)
                        .view(1, -1, 1)
                        .expand(llm_grid_t, llm_grid_h, llm_grid_w)
                        .reshape(-1)
                    )
                    w_index = (
                        torch.arange(llm_grid_w, device=position_ids.device)
                        .view(1, 1, -1)
                        .expand(llm_grid_t, llm_grid_h, llm_grid_w)
                        .reshape(-1)
                    )
                    llm_pos_ids_list.append(
                        torch.stack([t_index, h_index, w_index]) + st_idx
                    )
                    image_index += 1
                    video_frame_num = 1

                elif modality_type == "video":
                    t = video_frame_num
                    h = video_grid_thw[video_index][1]
                    w = video_grid_thw[video_index][2]
                    h_int, w_int = int(h), int(w)
                    llm_grid_h = h_int // spatial_merge_size
                    llm_grid_w = w_int // spatial_merge_size

                    for t_idx in range(t):
                        t_index = (
                            torch.tensor(t_idx, device=position_ids.device)
                            .view(-1, 1)
                            .expand(1, llm_grid_h * llm_grid_w)
                            .reshape(-1)
                        )
                        h_index = (
                            torch.arange(llm_grid_h, device=position_ids.device)
                            .view(1, -1, 1)
                            .expand(1, llm_grid_h, llm_grid_w)
                            .reshape(-1)
                        )
                        w_index = (
                            torch.arange(llm_grid_w, device=position_ids.device)
                            .view(1, 1, -1)
                            .expand(1, llm_grid_h, llm_grid_w)
                            .reshape(-1)
                        )
                        llm_pos_ids_list.append(
                            torch.stack([t_index, h_index, w_index]) + st_idx
                        )

                    video_group_index += 1
                    if video_group_index >= video_grid_thw[video_index][0]:
                        video_index += 1
                        video_group_index = 0
                    video_frame_num += 1

                else:  # text
                    text_len = end_idx - start_idx
                    text_range = torch.arange(text_len, device=position_ids.device)
                    text_pos = text_range.view(1, -1).expand(3, text_len) + st_idx
                    llm_pos_ids_list.append(text_pos)
                    video_frame_num = 1

            llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
            idx_mask = curr_mask == 1
            position_ids[..., i, idx_mask] = llm_positions.to(position_ids.device)
            mrope_position_deltas.append(
                llm_positions.max() + 1 - len(total_input_ids[i])
            )
        mrope_position_deltas = torch.tensor(
            mrope_position_deltas, device=input_ids.device
        ).unsqueeze(1)
        return position_ids, mrope_position_deltas
    else:
        if attention_mask is not None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            position_ids = (
                position_ids.unsqueeze(0).expand(3, -1, -1).to(attention_mask.device)
            )
            max_position_ids = position_ids.amax(dim=0, keepdim=False)
            mrope_position_deltas = (
                max_position_ids.amax(-1, keepdim=True) + 1 - attention_mask.shape[-1]
            )
        else:
            length = input_ids.shape[1]
            batch_size = input_ids.shape[0]
            arange_ids = torch.arange(length, device=input_ids.device).view(1, 1, -1)
            position_ids = arange_ids.expand(3, batch_size, length)
            mrope_position_deltas = torch.zeros(
                [batch_size, 1],
                device=input_ids.device,
                dtype=input_ids.dtype,
            )
        return position_ids, mrope_position_deltas


def get_rope_index_ernie45(
    input_ids: torch.Tensor,
    hf_config: Any,
    image_grid_thw: Union[List[List[int]], torch.Tensor],
    video_grid_thw: Union[List[List[int]], torch.Tensor],
    **kwargs,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Get mrope input positions and delta value for Ernie VL."""
    image_token_id = hf_config.im_patch_id
    video_start_token_id = hf_config.video_start_token_id
    video_end_token_id = hf_config.video_end_token_id
    spatial_conv_size = hf_config.spatial_conv_size
    temporal_conv_size = hf_config.temporal_conv_size

    mrope_position_deltas = []
    if input_ids is not None and (
        image_grid_thw is not None or video_grid_thw is not None
    ):
        total_input_ids = input_ids
        position_ids = torch.ones(
            3,
            input_ids.shape[0],
            input_ids.shape[1],
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        image_index, video_index = 0, 0
        for i, input_ids in enumerate(total_input_ids):
            input_tokens = input_ids.tolist()

            input_token_type = []
            video_check_flg = False
            for token in input_tokens:
                if token == video_start_token_id:
                    video_check_flg = True
                elif token == video_end_token_id:
                    video_check_flg = False

                if token == image_token_id and not video_check_flg:
                    input_token_type.append("image")
                elif token == image_token_id and video_check_flg:
                    input_token_type.append("video")
                else:
                    input_token_type.append("text")

            input_type_group = []
            for key, group in itertools.groupby(
                enumerate(input_token_type), lambda x: x[1]
            ):
                group = list(group)
                start_index = group[0][0]
                end_index = group[-1][0] + 1
                input_type_group.append((key, start_index, end_index))

            llm_pos_ids_list = []
            video_frame_num = 1
            for modality_type, start_idx, end_idx in input_type_group:
                st_idx = (
                    llm_pos_ids_list[-1].max() + 1 if len(llm_pos_ids_list) > 0 else 0
                )

                if modality_type == "image":
                    t, h, w = (
                        image_grid_thw[image_index][0],
                        image_grid_thw[image_index][1],
                        image_grid_thw[image_index][2],
                    )
                    llm_grid_t, llm_grid_h, llm_grid_w = (
                        t.item(),
                        h.item() // spatial_conv_size,
                        w.item() // spatial_conv_size,
                    )

                    t_index = (
                        torch.arange(llm_grid_t)
                        .view(-1, 1)
                        .expand(-1, llm_grid_h * llm_grid_w)
                        .flatten()
                    )
                    h_index = (
                        torch.arange(llm_grid_h)
                        .view(1, -1, 1)
                        .expand(llm_grid_t, -1, llm_grid_w)
                        .flatten()
                    )
                    w_index = (
                        torch.arange(llm_grid_w)
                        .view(1, 1, -1)
                        .expand(llm_grid_t, llm_grid_h, -1)
                        .flatten()
                    )
                    llm_pos_ids_list.append(
                        torch.stack([t_index, h_index, w_index]) + st_idx
                    )
                    image_index += 1
                    video_frame_num = 1

                elif modality_type == "video":
                    t, h, w = (
                        video_grid_thw[video_index][0],
                        video_grid_thw[video_index][1],
                        video_grid_thw[video_index][2],
                    )
                    llm_grid_t, llm_grid_h, llm_grid_w = (
                        t.item() // temporal_conv_size,
                        h.item() // spatial_conv_size,
                        w.item() // spatial_conv_size,
                    )

                    for t_idx in range(llm_grid_t):
                        t_index = (
                            torch.tensor(t_idx)
                            .view(-1, 1)
                            .expand(-1, llm_grid_h * llm_grid_w)
                            .flatten()
                        )
                        h_index = (
                            torch.arange(llm_grid_h)
                            .view(1, -1, 1)
                            .expand(1, -1, llm_grid_w)
                            .flatten()
                        )
                        w_index = (
                            torch.arange(llm_grid_w)
                            .view(1, 1, -1)
                            .expand(1, llm_grid_h, -1)
                            .flatten()
                        )
                        llm_pos_ids_list.append(
                            torch.stack([t_index, h_index, w_index]) + st_idx
                        )
                    video_index += 1
                    video_frame_num += 1

                else:
                    text_len = end_idx - start_idx
                    llm_pos_ids_list.append(
                        torch.arange(text_len).view(1, -1).expand(3, -1) + st_idx
                    )
                    video_frame_num = 1

            llm_positions = torch.cat(llm_pos_ids_list, dim=1).reshape(3, -1)
            position_ids[..., i, :] = llm_positions.to(position_ids.device)
            mrope_position_deltas.append(
                llm_positions.max() + 1 - len(total_input_ids[i])
            )
        mrope_position_deltas = torch.tensor(
            mrope_position_deltas, device=input_ids.device
        ).unsqueeze(1)
        return position_ids, mrope_position_deltas
    else:
        s = input_ids.shape[1]
        position_ids = torch.arange(s)
        position_ids = position_ids.unsqueeze(0).expand(3, -1, -1).to(input_ids.device)
        max_position_ids = position_ids.max(0, keepdim=False)[0].max(-1, keepdim=True)[
            0
        ]
        mrope_position_deltas = max_position_ids + 1 - s
        return position_ids, mrope_position_deltas
