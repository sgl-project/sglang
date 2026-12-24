# Copyright 2026 The SGLang team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""SGLang multimodal processor for MiniCPM-o 5.5 hybrid checkpoints.

Reuses the sglang-side MiniCPM-V 4.7 image pipeline and canvas M-RoPE, and
expands the checkpoint's image marker to the layout its reference
``processing_minicpmo.py`` emits::

    <image_id>i</image_id><image><unk>*n</image><slice><unk>*m</slice>...

The chat template renders an image part as
``<|vision_start|><|image_pad|><|vision_end|>``; a raw prompt may also carry
the legacy ``(<image>./</image>)`` marker. Both are normalized here.
"""

from __future__ import annotations

from typing import List, Sequence, Tuple

from sglang.srt.configs.minicpmo import is_minicpm_o_hybrid_config
from sglang.srt.models.minicpmo import MiniCPMO
from sglang.srt.multimodal.processors.minicpm import MiniCPMMultimodalProcessor
from sglang.srt.multimodal.processors.minicpmv4_7 import (
    MiniCPMV4_7MultimodalProcessor,
)


class MiniCPMOMultimodalProcessor(MiniCPMV4_7MultimodalProcessor):
    models = [MiniCPMO]

    _IMAGE_MARKER = "<|vision_start|><|image_pad|><|vision_end|>"
    _LEGACY_IMAGE_MARKERS = ("(<image>./</image>)", "<image>./</image>")
    _PAD_TOKEN = "<unk>"

    def __new__(cls, hf_config, server_args, _processor, *args, **kwargs):
        if not is_minicpm_o_hybrid_config(hf_config):
            return MiniCPMMultimodalProcessor(
                hf_config, server_args, _processor, *args, **kwargs
            )
        return super().__new__(cls)

    def __init__(self, hf_config, server_args, _processor, *args, **kwargs):
        super().__init__(hf_config, server_args, _processor, *args, **kwargs)
        self.pad_token_id = self._token_id(self._PAD_TOKEN)
        if self.pad_token_id is None:
            raise ValueError("MiniCPM-o tokenizer is missing the <unk> pad token")
        # The reference processor pads image spans with <unk>; run detection in
        # _build_items keys on the same token.
        self.image_token_id = self.pad_token_id
        self.use_image_id = bool(hf_config.use_image_id)

    def _normalize_image_markers(self, prompt):
        if not isinstance(prompt, str):
            return prompt
        for marker in self._LEGACY_IMAGE_MARKERS:
            prompt = prompt.replace(marker, self._IMAGE_MARKER)
        return prompt

    async def process_mm_data_async(
        self, image_data, audio_data, input_text, request_obj, **kwargs
    ):
        video_data = getattr(request_obj, "video_data", None) or kwargs.get(
            "video_data"
        )
        if video_data:
            raise ValueError(
                "MiniCPM-o 5.5 video input is not supported yet; "
                f"received {len(video_data)} video item(s)."
            )
        if audio_data:
            raise ValueError(
                "MiniCPM-o 5.5 audio input is not supported yet; "
                f"received {len(audio_data)} audio item(s)."
            )
        return await super().process_mm_data_async(
            image_data,
            audio_data,
            self._normalize_image_markers(input_text),
            request_obj,
            **kwargs,
        )

    def _expand_frame(
        self,
        tgt_sizes: List[List[int]],
        grid: List[int],
        pad_divisor: int,
    ) -> str:
        h0, w0 = tgt_sizes[0]
        n_src = (h0 * w0) // pad_divisor
        out = self.image_start_token + self._PAD_TOKEN * n_src + self.image_end_token
        if len(tgt_sizes) > 1 and grid and grid[0] > 0 and grid[1] > 0:
            grid_y, grid_x = int(grid[0]), int(grid[1])
            h_s, w_s = tgt_sizes[1]
            n_slice = (h_s * w_s) // pad_divisor
            slice_chunk = (
                self.slice_start_token
                + self._PAD_TOKEN * n_slice
                + self.slice_end_token
            )
            out += "\n".join(slice_chunk * grid_x for _ in range(grid_y))
        return out

    def _expand_media(
        self,
        index: int,
        frames: Sequence[Tuple[List[List[int]], List[int]]],
        pad_divisor: int,
        image_id: bool = True,
    ) -> str:
        body = "".join(self._expand_frame(ts, grid, pad_divisor) for ts, grid in frames)
        if not (image_id and self.use_image_id):
            return body
        return f"{self.image_id_start_token}{index}{self.image_id_end_token}{body}"

    def _splice_expansions(self, prompt, image_expansions, video_expansions):
        prefix, suffix = self._IMAGE_MARKER.split(self.image_token)
        for expansion in image_expansions:
            pos = prompt.find(self.image_token)
            if pos < 0:
                break
            start, end = pos, pos + len(self.image_token)
            if (
                start >= len(prefix)
                and prompt[start - len(prefix) : start] == prefix
                and prompt[end : end + len(suffix)] == suffix
            ):
                start -= len(prefix)
                end += len(suffix)
            prompt = prompt[:start] + expansion + prompt[end:]
        for expansion in video_expansions:
            if self.video_token not in prompt:
                break
            prompt = prompt.replace(self.video_token, expansion, 1)
        return prompt

    def _find_pad_runs(self, input_ids, pad_token_id):
        """Pad runs inside ``<image>...</image>`` / ``<slice>...</slice>`` only."""
        bounds = []
        for start_id, end_id in (
            (self.image_start_id, self.image_end_id),
            (self.slice_start_id, self.slice_end_id),
        ):
            if start_id is None or end_id is None:
                continue
            bounds.extend(self.get_mm_items_offset_by_pair(input_ids, start_id, end_id))
        runs = []
        for start, end in sorted(bounds):
            if end < start:
                continue
            pad_indices = (
                (input_ids[start : end + 1] == pad_token_id)
                .nonzero()
                .flatten()
                .tolist()
            )
            if not pad_indices:
                continue
            run_start = pad_indices[0]
            prev = pad_indices[0]
            for index in pad_indices[1:]:
                if index == prev + 1:
                    prev = index
                    continue
                runs.append((start + run_start, start + prev))
                run_start = prev = index
            runs.append((start + run_start, start + prev))
        return runs


__all__ = ["MiniCPMOMultimodalProcessor"]
