# SPDX-License-Identifier: Apache-2.0
"""Joint prompt and reference conditioning for MAGI-2 Base."""

import math
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any
from weakref import WeakKeyDictionary

import torch
import torch.distributed as dist
from PIL import Image
from torch import nn

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.configs.sample.magi2 import MAGI2_NEGATIVE_PROMPT
from sglang.multimodal_gen.configs.sample.sampling_params import quality_allows
from sglang.multimodal_gen.runtime.cache.conditioning import (
    cached_encoder_call,
    conditioning_weights_epoch,
)
from sglang.multimodal_gen.runtime.cache.qwen_prefix import (
    QwenPrefixCache,
    run_qwen_lm_with_prefix_cache,
)
from sglang.multimodal_gen.runtime.distributed import (
    get_local_torch_device,
    get_tp_sp_group,
)
from sglang.multimodal_gen.runtime.distributed.group_coordinator import (
    GroupCoordinator,
)
from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_base_text import (
    _Magi2BaseTextEncoder,
    _Magi2BaseVisionPeer,
    use_text_encoder_quality,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    ComponentUse,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.base import PipelineStage
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2 import (
    base_media,
    base_vision_cache,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_references import (
    _is_single_node_group,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.encoding import (
    make_rank_error_payload,
    raise_rank_error_payload,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.device_errors import (
    UnsynchronizedDistributedForwardError,
    is_out_of_memory_error,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)
_LOGGED_TP_ACTIVE = False

# The training template retains the reference instructions even for plain T2V.
_RULES = (
    "以下是本次请求的参考素材。ref_N 是全局槽位编号；figure_N、video_N、\n"
    "audio_N 是各模态内的槽位编号。同一行两个编号指同一个参考槽位。\n"
    "请结合参考素材理解后面的 User Prompt。\n\n"
)
_LABEL = "User Prompt:"
_MAX_TOKENS = 16384
_VIDEO_FPS = 2.0
_TOKENIZER_CONSTANTS_CACHE: WeakKeyDictionary = WeakKeyDictionary()


def _move_payload(payload, device):
    return {
        key: value.to(device=device, memory_format=torch.contiguous_format)
        if isinstance(value, torch.Tensor)
        else value
        for key, value in payload.items()
    }


def _tokenizer_constants(tokenizer) -> tuple[list[int], int, list[int]]:
    cached = _TOKENIZER_CONSTANTS_CACHE.get(tokenizer)
    if cached is not None:
        return cached
    label = tokenizer.encode(_LABEL, add_special_tokens=False)
    stop = tokenizer.convert_tokens_to_ids("<|im_end|>")
    delimiter = tokenizer.encode("\n", add_special_tokens=False)
    constants = (label, stop, delimiter)
    try:
        _TOKENIZER_CONSTANTS_CACHE[tokenizer] = constants
    except TypeError:
        pass
    return constants


def _qwen_video_frames(path, processor):
    """Pre-sample with Qwen's video grid and retain timestamps for its template."""
    from transformers.models.qwen3_vl.video_processing_qwen3_vl import smart_resize
    from transformers.video_utils import VideoMetadata

    seconds = base_media.media_seconds(path)
    if not seconds or not math.isfinite(seconds):
        raise ValueError(f"Missing duration for MAGI-2 reference video {path}")
    seconds = min(seconds, base_media.MAX_REFERENCE_SECONDS)
    width, height = base_media.video_size(path)
    video = processor.video_processor
    limit = min(768, video.max_frames)
    fps = min(_VIDEO_FPS, (limit - 1) / seconds)
    size = video.size
    height, width = smart_resize(
        num_frames=max(2, min(limit, math.ceil(seconds * fps))),
        height=height,
        width=width,
        temporal_factor=video.temporal_patch_size,
        factor=video.patch_size * video.merge_size,
        min_pixels=int(size["shortest_edge"]),
        max_pixels=int(size["longest_edge"]),
    )
    raw = base_media.decode_frames(
        path, width, height, f"{fps:.10f}", max_frames=limit, copy=False
    )
    frames = [Image.fromarray(frame) for frame in raw]
    if len(frames) == 1:
        frames.append(frames[0].copy())
    metadata = VideoMetadata(
        total_num_frames=len(frames),
        fps=fps,
        width=width,
        height=height,
        duration=len(frames) / fps,
        frames_indices=list(range(len(frames))),
    )
    return frames, metadata


def _chat_content(processor, prompt, groups, *, image_cache=None):
    content = [{"type": "text", "text": _RULES}]
    metadata = []
    counts = {"figure": 0, "video": 0, "audio": 0}

    # Deduplicate image loads in insertion order. Videos retain per-slot metadata.
    media = dict(image_cache or {})
    jobs = {}
    for ordinal, group in enumerate(groups, 1):
        if "image_path" in group:
            path = group["image_path"]
            if path not in media:
                jobs[path] = partial(base_media.load_image, path)
        elif "video_path" in group:
            jobs[ordinal] = partial(_qwen_video_frames, group["video_path"], processor)
    if len(jobs) > 1:
        with ThreadPoolExecutor(max_workers=min(8, len(jobs))) as pool:
            futures = {key: pool.submit(fn) for key, fn in jobs.items()}
            media.update((key, fut.result()) for key, fut in futures.items())
    elif jobs:
        key, fn = next(iter(jobs.items()))
        media[key] = fn()

    for ordinal, group in enumerate(groups, 1):
        # A video with a paired audio track occupies a single Qwen slot.
        if "image_path" in group:
            name = "figure"
            item = {"type": "image", "image": media[group["image_path"]]}
        elif "video_path" in group:
            name = "video"
            frames, info = media[ordinal]
            metadata.append(info)
            item = {"type": "video", "video": frames}
        else:
            name = "audio"
            item = {"type": "text", "text": "[音频素材]"}
        counts[name] += 1
        label = f"ref_{ordinal} / {name}_{counts[name]}: "
        content.extend(
            ({"type": "text", "text": label}, item, {"type": "text", "text": "\n"})
        )
    content.append({"type": "text", "text": f"{_LABEL}\n{prompt}"})
    options = {"cap_pixels_per_frame": False}
    if metadata:
        options.update(video_metadata=metadata, fps=_VIDEO_FPS)
    return content, options


def _prompt_inputs(
    processor, prompt: str, groups=(), *, image_cache=None
) -> tuple[dict[str, torch.Tensor], int]:
    if not isinstance(prompt, str) or not prompt.strip():
        raise ValueError("MAGI-2 Base expects one nonempty text prompt")
    tokenizer = processor.tokenizer
    tokens = tokenizer.encode(prompt, add_special_tokens=False)
    if len(tokens) > _MAX_TOKENS:
        raise ValueError(f"MAGI-2 Base supports at most {_MAX_TOKENS} prompt tokens")
    content, options = _chat_content(processor, prompt, groups, image_cache=image_cache)
    chat = processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=False,
        return_dict=True,
        return_tensors="pt",
        processor_kwargs=options,
    )
    # The template can trim text or merge the newline with the prompt. Preserve
    # its header and closing tokens, rebuilding the body as two BPE segments.
    ids = chat["input_ids"][0].tolist()
    label, stop, delimiter = _tokenizer_constants(tokenizer)
    for end in range(len(label), len(ids) + 1):
        if ids[end - len(label) : end] == label:
            break
    else:
        raise ValueError("Missing MAGI-2 Base prompt label in Qwen chat template")
    tail = max((i for i in range(end, len(ids)) if ids[i] == stop), default=len(ids))
    suffix = delimiter + tokens
    inputs = {key: value for key, value in chat.items() if torch.is_tensor(value)}
    for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
        if key not in inputs:
            continue
        old = inputs[key]
        replacement = (
            old.new_tensor([suffix])
            if key == "input_ids"
            else old.new_full((1, len(suffix)), int(key == "attention_mask"))
        )
        inputs[key] = torch.cat((old[:, :end], replacement, old[:, tail:]), dim=1)
    return inputs, end + len(delimiter)


_TP_LM_EMBED_DTYPES = (torch.bfloat16, torch.float16, torch.float32)
_TP_LM_MASK_DTYPES = (torch.int64, torch.int32, torch.bool)


class _AlreadySyncedRankError(RuntimeError):
    """Wraps an error already propagated across SP ranks by a collective."""

    def __init__(self, original: BaseException) -> None:
        super().__init__(str(original))
        self.original = original


def _wrap_unsynced_tp_error(exc: Exception, *, rank: int) -> Exception:
    if is_out_of_memory_error(exc) or UnsynchronizedDistributedForwardError.caused(exc):
        return exc
    wrapped = UnsynchronizedDistributedForwardError(
        f"MAGI-2 Qwen TP rank {rank} failed after dispatch: {exc}"
    )
    wrapped.__cause__ = exc
    return wrapped


class Magi2BaseTextEncodingStage(PipelineStage):
    def __init__(self, text_encoder, tokenizer):
        super().__init__()
        self.text_encoder = text_encoder
        self.tokenizer = tokenizer
        self._vit_cache = base_vision_cache.Magi2VisionFeatureCache()
        self._prefix_cache = QwenPrefixCache()
        self._vision_capable_ranks: tuple[int, ...] | None = None

    def component_uses(self, server_args, stage_name=None):
        return [
            ComponentUse(
                stage_name=self._component_stage_name(stage_name),
                component_name="text_encoder",
                start_at_stage_entry=False,
                # Release Ascend text weights before the DiT needs its workspace.
                release_after_use=current_platform.is_npu(),
                allow_prefetch=not current_platform.is_npu(),
            )
        ]

    def create_media_prefetcher(self) -> base_vision_cache.Stage2MediaPrefetcher | None:
        if self.tokenizer is None:
            return None
        return base_vision_cache.Stage2MediaPrefetcher(
            self.tokenizer,
            video_frames_fn=_qwen_video_frames,
            video_fps=_VIDEO_FPS,
        )

    def _has_local_visual(self) -> bool:
        if isinstance(self.text_encoder, _Magi2BaseTextEncoder):
            return (
                self.text_encoder.model.visual is not None
                or self.text_encoder.vision_peer is not None
            )
        if isinstance(self.text_encoder, _Magi2BaseVisionPeer):
            return self.text_encoder.vision_peer is not None
        return False

    def _is_tp_active(self, group) -> bool:
        if not (
            isinstance(self.text_encoder, _Magi2BaseTextEncoder)
            and self.text_encoder.tp_size > 1
            and group is not None
        ):
            return False
        ring_ws = getattr(group, "ring_world_size", 1)
        expected_tp = group.ulysses_world_size if ring_ws > 1 else group.world_size
        return expected_tp == self.text_encoder.tp_size

    @staticmethod
    def _broadcast_tp_lm_tensors(
        pg: dist.ProcessGroup,
        device: torch.device,
        *,
        attention_mask: torch.Tensor | None = None,
        inputs_embeds: torch.Tensor | None = None,
        position_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """Broadcast Qwen3.5 TP LM inputs strictly intra-node over ``ulysses_group``."""
        src = dist.get_global_rank(pg, 0)
        is_src = dist.get_rank(pg) == 0
        bcast_dev = torch.device("cpu") if dist.get_backend(pg) == "gloo" else device
        header = torch.zeros(7, dtype=torch.int64, device=bcast_dev)
        if is_src:
            assert attention_mask is not None and inputs_embeds is not None
            b, s, h = inputs_embeds.shape
            header[0] = b
            header[1] = s
            header[2] = h
            header[3] = _TP_LM_EMBED_DTYPES.index(inputs_embeds.dtype)
            header[4] = 0 if position_ids is None else position_ids.ndim
            header[5] = (
                position_ids.shape[0]
                if position_ids is not None and position_ids.ndim == 3
                else 0
            )
            header[6] = _TP_LM_MASK_DTYPES.index(attention_mask.dtype)
        dist.broadcast(header, src=src, group=pg)
        b, s, h, emb_dt_i, pos_ndim, pos_d0, mask_dt_i = [
            int(v) for v in header.tolist()
        ]
        emb_dt = _TP_LM_EMBED_DTYPES[emb_dt_i]
        mask_dt = _TP_LM_MASK_DTYPES[mask_dt_i]
        if is_src:
            assert attention_mask is not None and inputs_embeds is not None
            emb_buf = inputs_embeds.to(device=bcast_dev, copy=False).contiguous()
            mask_buf = attention_mask.to(device=bcast_dev, copy=False).contiguous()
            pos_buf = (
                position_ids.to(device=bcast_dev, copy=False).contiguous()
                if position_ids is not None
                else None
            )
        else:
            emb_buf = torch.empty((b, s, h), dtype=emb_dt, device=bcast_dev)
            mask_buf = torch.empty((b, s), dtype=mask_dt, device=bcast_dev)
            if pos_ndim == 3:
                pos_buf = torch.empty(
                    (pos_d0, b, s), dtype=torch.int64, device=bcast_dev
                )
            elif pos_ndim == 2:
                pos_buf = torch.empty((b, s), dtype=torch.int64, device=bcast_dev)
            else:
                pos_buf = None
        dist.broadcast(emb_buf, src=src, group=pg)
        dist.broadcast(mask_buf, src=src, group=pg)
        if pos_buf is not None:
            dist.broadcast(pos_buf, src=src, group=pg)
        if is_src:
            assert attention_mask is not None and inputs_embeds is not None
            return attention_mask, inputs_embeds, position_ids
        return (
            mask_buf.to(device=device, non_blocking=True)
            if bcast_dev != device
            else mask_buf,
            emb_buf.to(device=device, non_blocking=True)
            if bcast_dev != device
            else emb_buf,
            (
                pos_buf.to(device=device, non_blocking=True)
                if bcast_dev != device
                else pos_buf
            )
            if pos_buf is not None
            else None,
        )

    def _resolve_vision_capable_ranks(self, group) -> tuple[int, ...]:
        if self._vision_capable_ranks is not None:
            return self._vision_capable_ranks
        local_has = self._has_local_visual()
        if group.world_size <= 1:
            self._vision_capable_ranks = (0,) if local_has else ()
            return self._vision_capable_ranks
        if dist.is_available() and dist.is_initialized():
            pg = (
                group.cpu_group
                if isinstance(group, GroupCoordinator) and group.cpu_group is not None
                else group.device_group
                if isinstance(group, GroupCoordinator)
                else None
            )
            gathered: list[bool] = [False] * group.world_size
            dist.all_gather_object(gathered, local_has, group=pg)
            self._vision_capable_ranks = tuple(r for r, ok in enumerate(gathered) if ok)
        else:
            self._vision_capable_ranks = (0,) if local_has else ()
        return self._vision_capable_ranks

    def _can_use_vision_cache(self, groups) -> bool:
        return (
            bool(groups)
            and isinstance(self.text_encoder, _Magi2BaseTextEncoder)
            and self.tokenizer is not None
            and any("image_path" in g or "video_path" in g for g in groups)
        )

    def _run_local_visual_batch(
        self,
        *,
        items: list[tuple[int, str, str]],
        device: torch.device,
        image_cache: dict[str, Image.Image] | None,
        prefetcher: base_vision_cache.Stage2MediaPrefetcher | None,
    ) -> dict[str, Any]:
        """Preprocess and ViT-encode assigned B=1 items on this rank (100% bit-exact)."""
        if not items:
            return {"feats": {}, "grids": {}, "v_ids": {}, "v_mm": {}}
        prepared: list[tuple[int, base_vision_cache.PreparedMediaItem]] = []
        for miss_idx, kind, path in items:
            hit = prefetcher.pop(kind, path) if prefetcher is not None else None
            if hit is None:
                if kind == "image":
                    hit = base_vision_cache.preprocess_image_item(
                        path, self.tokenizer, image_cache=image_cache
                    )
                else:
                    hit = base_vision_cache.preprocess_video_item(
                        path,
                        self.tokenizer,
                        video_frames_fn=_qwen_video_frames,
                        video_fps=_VIDEO_FPS,
                    )
            prepared.append((miss_idx, hit))

        feats: dict[str, torch.Tensor] = {}
        grids: dict[str, list[list[int]]] = {}
        v_ids: dict[str, list[int]] = {}
        v_mm: dict[str, list[int]] = {}

        if (
            isinstance(self.text_encoder, _Magi2BaseTextEncoder)
            and self.text_encoder.model.visual is not None
        ):
            visual = self.text_encoder.model.visual
            visual_dtype = visual.dtype
            offloaded = self.text_encoder._visual_offloaded and device.type != "cpu"
            if offloaded:
                self.text_encoder._materialize_visual(device)
            try:
                for miss_idx, item in prepared:
                    key = str(miss_idx)
                    feats[key] = base_vision_cache.run_single_visual(
                        visual,
                        item.pixel_values,
                        item.grid_thw,
                        device,
                        visual_dtype=visual_dtype,
                    )
                    grids[key] = item.grid_thw.tolist()
                    if item.video_token_ids is not None:
                        v_ids[key] = list(item.video_token_ids)
                        v_mm[key] = list(item.video_mm_type_ids)
            finally:
                if offloaded:
                    self.text_encoder._release_visual(device)
        else:
            peer = self.text_encoder.vision_peer
            assert peer is not None
            with peer.on_device(device) as visual:
                visual_dtype = visual.dtype
                for miss_idx, item in prepared:
                    key = str(miss_idx)
                    feats[key] = base_vision_cache.run_single_visual(
                        visual,
                        item.pixel_values,
                        item.grid_thw,
                        device,
                        visual_dtype=visual_dtype,
                    )
                    grids[key] = item.grid_thw.tolist()
                    if item.video_token_ids is not None:
                        v_ids[key] = list(item.video_token_ids)
                        v_mm[key] = list(item.video_mm_type_ids)

        return {"feats": feats, "grids": grids, "v_ids": v_ids, "v_mm": v_mm}

    @staticmethod
    def _unpack_visual_piece(
        piece: dict[str, Any],
    ) -> dict[
        int,
        tuple[
            torch.Tensor,
            torch.Tensor,
            tuple[int, ...] | None,
            tuple[int, ...] | None,
        ],
    ]:
        out = {}
        for key_str, feat in piece["feats"].items():
            idx = int(key_str)
            grid = torch.tensor(piece["grids"][key_str], dtype=torch.long)
            vid_t = (
                tuple(piece["v_ids"][key_str]) if key_str in piece["v_ids"] else None
            )
            vid_m = tuple(piece["v_mm"][key_str]) if key_str in piece["v_mm"] else None
            out[idx] = (feat, grid, vid_t, vid_m)
        return out

    def _gather_dp_vit(
        self,
        *,
        group,
        misses: list[tuple[str, str]],
        assignments: list[list[int]],
        device: torch.device,
        image_cache: dict[str, Image.Image] | None,
        prefetcher: base_vision_cache.Stage2MediaPrefetcher | None,
    ) -> dict[
        int,
        tuple[
            torch.Tensor, torch.Tensor, tuple[int, ...] | None, tuple[int, ...] | None
        ],
    ]:
        """Run assigned ViT items across SP ranks with 2-phase error/OOM sync."""
        rank = group.rank_in_group
        my_indices = assignments[rank]
        my_items = [(idx, misses[idx][0], misses[idx][1]) for idx in my_indices]
        local_exc: BaseException | None = None
        local_piece: dict[str, Any] = {
            "feats": {},
            "grids": {},
            "v_ids": {},
            "v_mm": {},
        }
        try:
            local_piece = self._run_local_visual_batch(
                items=my_items,
                device=device,
                image_cache=image_cache if rank == 0 else None,
                prefetcher=prefetcher,
            )
        except Exception as exc:
            local_exc = exc

        active_owners = [r for r, idxs in enumerate(assignments) if idxs]
        local_status = (
            make_rank_error_payload(local_exc, rank=rank)
            if local_exc is not None
            else {"ok": True}
        )
        failures = []
        for owner in active_owners:
            status = group.broadcast_tensor_dict(
                local_status if rank == owner else None, src=owner
            )
            if "error" in status:
                failures.append(status)
        if failures:
            failure = next((s for s in failures if s.get("oom")), failures[0])
            if local_exc is not None and (
                not failure.get("oom") or is_out_of_memory_error(local_exc)
            ):
                raise _AlreadySyncedRankError(local_exc) from local_exc
            try:
                raise_rank_error_payload(
                    failure, context="MAGI-2 Base ViT encoding failed"
                )
            except BaseException as exc:
                raise _AlreadySyncedRankError(exc) from exc

        gathered: dict[
            int,
            tuple[
                torch.Tensor,
                torch.Tensor,
                tuple[int, ...] | None,
                tuple[int, ...] | None,
            ],
        ] = {}
        for owner in active_owners:
            piece = group.broadcast_tensor_dict(
                local_piece if rank == owner else None, src=owner
            )
            if rank == 0:
                gathered.update(self._unpack_visual_piece(piece))
        return gathered

    def _encode_vision_misses(
        self,
        *,
        group,
        miss_keys: list[tuple],
        miss_specs: list[tuple[str, str]],
        device: torch.device,
        server_args: ServerArgs,
        quality: str,
        cache_enabled: bool,
        image_cache: dict[str, Image.Image] | None,
        prefetcher: base_vision_cache.Stage2MediaPrefetcher | None,
        vision_capable_ranks: tuple[int, ...],
    ) -> dict[
        tuple,
        tuple[
            torch.Tensor, torch.Tensor, tuple[int, ...] | None, tuple[int, ...] | None
        ],
    ]:
        can_dp = (
            group.world_size > 1
            and len(miss_specs) > 1
            and len(vision_capable_ranks) > 1
            and _is_single_node_group(group, server_args)
            and quality_allows(quality, "lossless")
        )
        if can_dp:
            assignments = base_vision_cache.assign_vision_misses(
                miss_specs,
                world=group.world_size,
                eligible_ranks=vision_capable_ranks,
            )
            group.broadcast_tensor_dict(
                {
                    "mode": "dp_vit",
                    "misses": miss_specs,
                    "assignments": assignments,
                },
                src=0,
            )
            encoded = self._gather_dp_vit(
                group=group,
                misses=miss_specs,
                assignments=assignments,
                device=device,
                image_cache=image_cache,
                prefetcher=prefetcher,
            )
        else:
            local_items = [
                (idx, kind, path) for idx, (kind, path) in enumerate(miss_specs)
            ]
            piece = self._run_local_visual_batch(
                items=local_items,
                device=device,
                image_cache=image_cache,
                prefetcher=prefetcher,
            )
            encoded = self._unpack_visual_piece(piece)

        computed_by_key = {}
        for idx, vkey in enumerate(miss_keys):
            feat, grid, v_ids, v_mm = encoded[idx]
            computed_by_key[vkey] = (feat, grid, v_ids, v_mm)
            if cache_enabled:
                self._vit_cache.put(
                    vkey,
                    feat,
                    grid,
                    video_token_ids=v_ids,
                    video_mm_type_ids=v_mm,
                )
        return computed_by_key

    @torch.no_grad()
    def _encode_with_vision_cache(
        self,
        *,
        group,
        prompt: str,
        device: torch.device,
        groups,
        server_args: ServerArgs,
        quality: str,
        image_cache: dict[str, Image.Image] | None,
        media_digests: dict[str, str] | None,
        prefetcher: base_vision_cache.Stage2MediaPrefetcher | None,
        vision_capable_ranks: tuple[int, ...],
    ) -> torch.Tensor:
        is_exact = quality == "exact"
        encoder = self.text_encoder
        assert isinstance(encoder, _Magi2BaseTextEncoder)
        model = encoder.model
        visual_dtype = model.visual.dtype
        img_sig, vid_sig = base_vision_cache.processor_signatures(
            self.tokenizer, video_fps=_VIDEO_FPS
        )
        epoch = conditioning_weights_epoch()

        slot_specs: list[tuple[str, str, str]] = []
        for g in groups:
            if "image_path" in g:
                p = g["image_path"]
                d = base_vision_cache.media_content_digest(
                    p, media_digests=media_digests
                )
                slot_specs.append(("image", p, d))
            elif "video_path" in g:
                p = g["video_path"]
                d = base_vision_cache.media_content_digest(
                    p, media_digests=media_digests
                )
                slot_specs.append(("video", p, d))
            else:
                slot_specs.append(("audio", "", ""))

        req_key = (
            "magi2_base_v2",
            prompt,
            tuple((kind, digest) for kind, _, digest in slot_specs),
            img_sig,
            vid_sig,
            str(visual_dtype),
            device,
            is_exact,
        )

        def compute() -> torch.Tensor:
            cache_enabled = self._vit_cache.resolve_policy(server_args)
            media_keys: list[tuple[str, tuple]] = []
            cached_by_key: dict[tuple, base_vision_cache.VisionCacheEntry] = {}
            miss_keys: list[tuple] = []
            miss_specs: list[tuple[str, str]] = []
            seen_miss: set[tuple] = set()

            for kind, path, digest in slot_specs:
                if kind == "audio":
                    continue
                sig = img_sig if kind == "image" else vid_sig
                vkey = (kind, digest, sig, str(visual_dtype), epoch, is_exact)
                media_keys.append((kind, vkey))
                if vkey in cached_by_key or vkey in seen_miss:
                    continue
                hit = self._vit_cache.get(vkey) if cache_enabled else None
                if hit is not None:
                    cached_by_key[vkey] = hit
                else:
                    if cache_enabled:
                        self._vit_cache.misses += 1
                    seen_miss.add(vkey)
                    miss_keys.append(vkey)
                    miss_specs.append((kind, path))

            with self._vit_cache.pin_keys(list(cached_by_key.keys())):
                computed_by_key = (
                    self._encode_vision_misses(
                        group=group,
                        miss_keys=miss_keys,
                        miss_specs=miss_specs,
                        device=device,
                        server_args=server_args,
                        quality=quality,
                        cache_enabled=cache_enabled,
                        image_cache=image_cache,
                        prefetcher=prefetcher,
                        vision_capable_ranks=vision_capable_ranks,
                    )
                    if miss_specs
                    else {}
                )

                image_feats: list[torch.Tensor] = []
                image_grids: list[torch.Tensor] = []
                video_feats: list[torch.Tensor] = []
                video_grids: list[torch.Tensor] = []
                video_slots: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
                can_zero_pixel = True

                for kind, vkey in media_keys:
                    if vkey in computed_by_key:
                        feat, grid, v_ids, v_mm = computed_by_key[vkey]
                    else:
                        entry = cached_by_key[vkey]
                        feat = entry.feature.to(device, non_blocking=True)
                        grid = entry.grid_thw
                        v_ids = entry.video_token_ids
                        v_mm = entry.video_mm_type_ids
                    if kind == "image":
                        image_feats.append(feat)
                        image_grids.append(grid)
                    else:
                        if v_ids is None or v_mm is None:
                            can_zero_pixel = False
                            break
                        video_feats.append(feat)
                        video_grids.append(grid)
                        video_slots.append((v_ids, v_mm))

                if not can_zero_pixel:
                    del image_feats, video_feats, computed_by_key
                    inputs, start = _prompt_inputs(
                        self.tokenizer, prompt, groups, image_cache=image_cache
                    )
                    return self._encode_inputs(inputs, start, device, group=group)

                image_token_id = int(model.config.image_token_id)
                video_token_id = int(model.config.video_token_id)
                inputs, start = base_vision_cache.build_prompt_inputs_from_media_meta(
                    processor=self.tokenizer,
                    prompt=prompt,
                    groups=groups,
                    image_grids=image_grids,
                    video_grids=video_grids,
                    video_slots=video_slots,
                    image_token_id=image_token_id,
                    rules_text=_RULES,
                    label_text=_LABEL,
                    max_tokens=_MAX_TOKENS,
                    tokenizer_constants_fn=_tokenizer_constants,
                )
                input_ids = inputs["input_ids"].to(device, non_blocking=True)
                attention_mask = inputs["attention_mask"].to(device, non_blocking=True)
                mm_token_type_ids = inputs["mm_token_type_ids"].to(
                    device, non_blocking=True
                )
                img_grid_dev = (
                    inputs["image_grid_thw"].to(device, non_blocking=True)
                    if "image_grid_thw" in inputs
                    else None
                )
                vid_grid_dev = (
                    inputs["video_grid_thw"].to(device, non_blocking=True)
                    if "video_grid_thw" in inputs
                    else None
                )

                img_slots = (
                    (input_ids[0] == image_token_id).nonzero(as_tuple=True)[0]
                    if image_feats
                    else input_ids.new_empty((0,), dtype=torch.long)
                )
                vid_slots = (
                    (input_ids[0] == video_token_id).nonzero(as_tuple=True)[0]
                    if video_feats
                    else input_ids.new_empty((0,), dtype=torch.long)
                )
                media_slots = (
                    torch.cat((img_slots, vid_slots), dim=0)
                    if (img_slots.numel() and vid_slots.numel())
                    else (img_slots if img_slots.numel() else vid_slots)
                )
                embeds = base_vision_cache.embed_text_tokens_only(
                    model, input_ids, media_slots
                )
                if image_feats:
                    embeds[0, img_slots] = torch.cat(image_feats, dim=0).to(
                        embeds.dtype
                    )
                if video_feats:
                    embeds[0, vid_slots] = torch.cat(video_feats, dim=0).to(
                        embeds.dtype
                    )
                del image_feats, video_feats, computed_by_key
                positions, _ = model.get_rope_index(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    mm_token_type_ids=mm_token_type_ids,
                    image_grid_thw=img_grid_dev,
                    video_grid_thw=vid_grid_dev,
                )
                cpu_input_ids = inputs["input_ids"]
                del input_ids, mm_token_type_ids, img_grid_dev, vid_grid_dev

            if (
                not is_exact
                and not self._is_tp_active(group)
                and envs.SGLANG_MAGI2_QWEN_PREFIX_CACHE
                and isinstance(self.text_encoder, _Magi2BaseTextEncoder)
            ):
                with self.use_declared_component(
                    component_name="text_encoder", module=self.text_encoder
                ) as enc:
                    result = run_qwen_lm_with_prefix_cache(
                        encoder=enc,
                        processor=self.tokenizer,
                        prefix_cache=self._prefix_cache,
                        embeds=embeds,
                        positions=positions,
                        attention_mask=attention_mask,
                        input_ids=cpu_input_ids,
                        slot_specs=slot_specs,
                        image_grids=image_grids,
                        video_grids=video_grids,
                        start=start,
                        device=device,
                        server_args=server_args,
                        img_sig=img_sig,
                        vid_sig=vid_sig,
                        is_exact=is_exact,
                    )
                del attention_mask, embeds, positions, cpu_input_ids
                if device.type == "cuda" and torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if not torch.isfinite(result).all():
                    raise ValueError("MAGI-2 Base received nonfinite Qwen features")
                return result
            del cpu_input_ids
            result = self._run_lm_forward(
                group=group,
                device=device,
                attention_mask=attention_mask,
                inputs_embeds=embeds,
                position_ids=positions,
                start=start,
                empty_cache=True,
            )
            del attention_mask, embeds, positions
            return result

        return cached_encoder_call(
            self.text_encoder,
            req_key,
            {},
            compute,
            namespace=self,
            nested=False,
        )

    def _run_lm_forward(
        self,
        *,
        group,
        device: torch.device,
        attention_mask: torch.Tensor,
        inputs_embeds: torch.Tensor,
        position_ids: torch.Tensor | None,
        start: int,
        empty_cache: bool,
        encoder: nn.Module | None = None,
    ) -> torch.Tensor:
        global _LOGGED_TP_ACTIVE
        use_tp = self._is_tp_active(group)
        tp_dispatched = False
        ring_tp = use_tp and getattr(group, "ring_world_size", 1) > 1
        if use_tp:
            if not _LOGGED_TP_ACTIVE:
                _LOGGED_TP_ACTIVE = True
                logger.info(
                    "--encoder-parallel fold active (tp_size=%d): running tensor-parallel "
                    "Qwen3.5 62L LM with ViT cache and multi-rank DP ViT preserved",
                    self.text_encoder.tp_size,
                )
            if ring_tp:
                if inputs_embeds.dtype not in _TP_LM_EMBED_DTYPES:
                    raise ValueError(
                        f"Unsupported Qwen TP inputs_embeds dtype {inputs_embeds.dtype}"
                    )
                if attention_mask.dtype not in _TP_LM_MASK_DTYPES:
                    raise ValueError(
                        f"Unsupported Qwen TP attention_mask dtype {attention_mask.dtype}"
                    )
                # Signal SP peers with a tiny control message, then broadcast
                # LM activations strictly intra-node on ring_rank 0's ulysses_group.
                group.broadcast_tensor_dict({"mode": "tp_lm_ulysses"}, src=0)
                tp_dispatched = True
            else:
                payload: dict[str, Any] = {
                    "mode": "tp_lm",
                    "inputs_embeds": inputs_embeds.contiguous(),
                    "attention_mask": attention_mask.contiguous(),
                }
                if position_ids is not None:
                    payload["position_ids"] = position_ids.contiguous()
                group.broadcast_tensor_dict(payload, src=0)
                tp_dispatched = True
        kwargs: dict[str, Any] = {
            "attention_mask": attention_mask,
            "inputs_embeds": inputs_embeds,
        }
        if position_ids is not None:
            kwargs["position_ids"] = position_ids
        try:
            if ring_tp:
                self._broadcast_tp_lm_tensors(
                    group.ulysses_group,
                    device,
                    attention_mask=attention_mask,
                    inputs_embeds=inputs_embeds,
                    position_ids=position_ids,
                )
            if encoder is not None:
                hidden = encoder(**kwargs)
            else:
                with self.use_declared_component(
                    component_name="text_encoder", module=self.text_encoder
                ) as enc:
                    hidden = enc(**kwargs)
        except Exception as exc:
            if tp_dispatched:
                # Peers may already be inside ulysses_group or sp_group collectives;
                # abort the replica via GPUWorker instead of attempting another broadcast.
                raise _AlreadySyncedRankError(
                    _wrap_unsynced_tp_error(exc, rank=0)
                ) from exc
            raise
        result = hidden[0, start:].to(torch.bfloat16).contiguous()
        del hidden
        if empty_cache and device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        if not torch.isfinite(result).all():
            raise ValueError("MAGI-2 Base received nonfinite Qwen features")
        return result

    @torch.no_grad()
    def _encode(
        self,
        prompt: str,
        device: torch.device,
        groups=(),
        *,
        image_cache=None,
        is_exact: bool = False,
        group=None,
    ) -> torch.Tensor:
        inputs, start = (
            _prompt_inputs(self.tokenizer, prompt, groups, image_cache=image_cache)
            if image_cache
            else _prompt_inputs(self.tokenizer, prompt, groups)
        )
        # Only SP rank zero encodes. Key on processed pixels as well as tokens,
        # and look up the consumed suffix before bringing Qwen onto the device.
        return cached_encoder_call(
            self.text_encoder,
            (inputs, start, device, is_exact),
            {},
            lambda: self._encode_inputs(inputs, start, device, group=group),
            namespace=self,
            nested=False,
        )

    def _encode_inputs(self, inputs, start, device, *, group=None) -> torch.Tensor:
        has_visual = "pixel_values" in inputs or "pixel_values_videos" in inputs
        call_inputs = {
            k: (v if k.startswith("pixel_values") else v.to(device, non_blocking=True))
            for k, v in inputs.items()
        }
        if self._is_tp_active(group):
            input_ids = call_inputs["input_ids"]
            attention_mask = call_inputs["attention_mask"]
            with self.use_declared_component(
                component_name="text_encoder", module=self.text_encoder
            ) as encoder:
                if has_visual:
                    embeds = encoder._embed_media(input_ids, call_inputs)
                    positions, _ = encoder.model.get_rope_index(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        mm_token_type_ids=call_inputs["mm_token_type_ids"],
                        image_grid_thw=call_inputs.get("image_grid_thw"),
                        video_grid_thw=call_inputs.get("video_grid_thw"),
                    )
                else:
                    embeds = encoder.model.get_input_embeddings()(input_ids)
                    positions = None
                del call_inputs, input_ids
                result = self._run_lm_forward(
                    group=group,
                    device=device,
                    attention_mask=attention_mask,
                    inputs_embeds=embeds,
                    position_ids=positions,
                    start=start,
                    empty_cache=has_visual,
                    encoder=encoder,
                )
            del attention_mask, embeds, positions
            return result
        with self.use_declared_component(
            component_name="text_encoder", module=self.text_encoder
        ) as encoder:
            hidden = encoder(**call_inputs)
            del call_inputs
        result = hidden[0, start:].to(torch.bfloat16).contiguous()
        del hidden
        if has_visual and device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.empty_cache()
        if not torch.isfinite(result).all():
            raise ValueError("MAGI-2 Base received nonfinite Qwen features")
        return result

    @torch.no_grad()
    def _encode_shards(self, batch, group):
        # A rank-local cache hit must never skip a collective.
        device = get_local_torch_device()
        image_cache = batch.extra.pop("_magi2_ref_pil_cache", None)
        # CPU tensors use the SP Gloo group, avoiding HCCL broadcast initialization.
        use_host = device.type == "npu" and group.world_size > 1
        payload = None
        for owner in range(group.world_size):
            if group.rank_in_group == owner:
                try:
                    if owner == 0:
                        inputs, start = _prompt_inputs(
                            self.tokenizer,
                            batch.prompt,
                            batch.extra.get("magi2_groups", ()),
                            image_cache=image_cache,
                        )
                        inputs = {
                            k: v if k.startswith("pixel_values") else v.to(device)
                            for k, v in inputs.items()
                        }
                    else:
                        start = payload.pop("start")
                        inputs = _move_payload(payload, device) if use_host else payload
                    with self.use_declared_component(
                        component_name="text_encoder", module=self.text_encoder
                    ) as encoder:
                        hidden, positions = encoder(**inputs)
                    if owner + 1 == group.world_size:
                        features = hidden[0, start:].to(torch.bfloat16).contiguous()
                        if not torch.isfinite(features).all():
                            raise ValueError("Nonfinite Qwen features")
                        payload = {"features": features}
                    else:
                        payload = {
                            "hidden": hidden,
                            "start": start,
                            "attention_mask": inputs["attention_mask"].contiguous(),
                            "positions": positions.contiguous()
                            if positions is not None
                            else None,
                        }
                    if use_host:
                        payload = _move_payload(payload, "cpu")
                    del inputs, hidden
                except Exception as exc:
                    logger.exception("MAGI-2 Qwen shard failed on rank %d", owner)
                    payload = {"error": str(exc)}
            else:
                payload = None
            payload = group.broadcast_tensor_dict(payload, src=owner)
            if "error" in payload:
                raise RuntimeError(
                    f"MAGI-2 Qwen rank {owner} failed: {payload['error']}"
                )
        return payload["features"].to(device) if use_host else payload["features"]

    def _refiner_text(self, prompt, config, device, group):
        # Preview conditions on raw text without Base's media template.
        kwargs = config.text_encoder_configs[0].arch_config.tokenizer_kwargs
        return {
            key: self._encode_inputs(
                self.tokenizer.tokenizer([text], **kwargs), 0, device, group=group
            )
            for key, text in (
                ("magi2_refiner_prompt", prompt),
                ("magi2_refiner_negative", MAGI2_NEGATIVE_PROMPT),
            )
        }

    def _run_peer_tp_lm(
        self, *, group, msg: dict[str, Any], device: torch.device, rank: int
    ) -> None:
        try:
            if msg.get("mode") == "tp_lm_ulysses":
                attention_mask, inputs_embeds, position_ids = (
                    self._broadcast_tp_lm_tensors(group.ulysses_group, device)
                )
                kwargs: dict[str, Any] = {
                    "attention_mask": attention_mask,
                    "inputs_embeds": inputs_embeds,
                }
                if position_ids is not None:
                    kwargs["position_ids"] = position_ids
            else:
                kwargs = {
                    "attention_mask": msg["attention_mask"],
                    "inputs_embeds": msg["inputs_embeds"],
                }
                if "position_ids" in msg:
                    kwargs["position_ids"] = msg["position_ids"]
            with self.use_declared_component(
                component_name="text_encoder",
                module=self.text_encoder,
            ) as enc:
                hidden = enc(**kwargs)
            del hidden
            if device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception as exc:
            wrapped = _wrap_unsynced_tp_error(exc, rank=rank)
            if wrapped is exc:
                raise
            raise wrapped from exc

    def forward(self, batch: Req, server_args: ServerArgs) -> Req:
        group = get_tp_sp_group()
        rank = group.rank_in_group
        device = get_local_torch_device()
        sp = batch.sampling_params
        quality = (sp.quality if sp is not None and sp.quality else None) or "lossless"
        prefetcher = batch.extra.pop("_magi2_stage2_prefetch", None)
        vision_capable_ranks = self._resolve_vision_capable_ranks(group)

        try:
            with use_text_encoder_quality(quality):
                if device.type == "npu" and self.text_encoder.sharded:
                    batch.prompt_embeds = [self._encode_shards(batch, group)]
                    batch.do_classifier_free_guidance = False
                    return batch
                if rank == 0:
                    groups = batch.extra.get("magi2_groups", ())
                    image_cache = batch.extra.pop("_magi2_ref_pil_cache", None)
                    media_digests = batch.extra.pop("_magi2_ref_media_digests", None)
                    try:
                        if self._can_use_vision_cache(groups):
                            features = self._encode_with_vision_cache(
                                group=group,
                                prompt=batch.prompt,
                                device=device,
                                groups=groups,
                                server_args=server_args,
                                quality=quality,
                                image_cache=image_cache,
                                media_digests=media_digests,
                                prefetcher=prefetcher,
                                vision_capable_ranks=vision_capable_ranks,
                            )
                        else:
                            features = self._encode(
                                batch.prompt,
                                device,
                                groups,
                                image_cache=image_cache,
                                is_exact=(quality == "exact"),
                                group=group,
                            )
                        payload = {"mode": "done", "features": features}
                        if batch.extra.get("magi2_enable_refiner"):
                            config = server_args.pipeline_config
                            payload.update(
                                self._refiner_text(batch.prompt, config, device, group)
                            )
                    except _AlreadySyncedRankError as synced:
                        raise synced.original from synced.original.__cause__
                    except Exception as exc:
                        if group.world_size > 1:
                            group.broadcast_tensor_dict(
                                make_rank_error_payload(exc), src=0
                            )
                        raise
                    if group.world_size > 1:
                        group.broadcast_tensor_dict(payload, src=0)
                else:
                    while True:
                        msg = group.broadcast_tensor_dict(None, src=0)
                        if "error" in msg:
                            raise_rank_error_payload(
                                msg, context="MAGI-2 Base text encoding failed"
                            )
                        if msg.get("mode") == "dp_vit":
                            try:
                                self._gather_dp_vit(
                                    group=group,
                                    misses=msg["misses"],
                                    assignments=msg["assignments"],
                                    device=device,
                                    image_cache=None,
                                    prefetcher=prefetcher,
                                )
                            except _AlreadySyncedRankError as synced:
                                raise synced.original from None
                            continue
                        if msg.get("mode") in ("tp_lm", "tp_lm_ulysses"):
                            if msg.get("mode") == "tp_lm_ulysses" and (
                                not self._is_tp_active(group)
                            ):
                                continue
                            self._run_peer_tp_lm(
                                group=group, msg=msg, device=device, rank=rank
                            )
                            continue
                        payload = msg
                        break
        finally:
            if prefetcher is not None:
                prefetcher.close()

        if batch.extra.get("magi2_enable_refiner"):
            for key in ("magi2_refiner_prompt", "magi2_refiner_negative"):
                batch.extra[key] = payload[key]
        batch.prompt_embeds = [payload["features"]]
        batch.do_classifier_free_guidance = False
        return batch
