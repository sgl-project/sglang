# Copyright 2026 The SGLang team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
"""SGLang multimodal processor for MiniCPM-o5 hybrid checkpoints.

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
        out = (
            self.image_start_token
            + self._PAD_TOKEN * n_src
            + self.image_end_token
        )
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
        image_expansions = list(image_expansions)
        index = 0
        while index < len(image_expansions) and self._IMAGE_MARKER in prompt:
            prompt = prompt.replace(self._IMAGE_MARKER, image_expansions[index], 1)
            index += 1
        for expansion in video_expansions:
            if self.video_token not in prompt:
                break
            prompt = prompt.replace(self.video_token, expansion, 1)
        return prompt


__all__ = ["MiniCPMOMultimodalProcessor"]
