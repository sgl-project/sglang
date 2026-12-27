# SPDX-License-Identifier: Apache-2.0
"""Policy wrapper, prompt processor, CoT parser, weight loader, and CUDA graphs for DM1-Flash."""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable
from functools import partial
from pathlib import Path
from time import perf_counter
from typing import Any

import msgspec
import numpy as np
import torch
from safetensors import safe_open
from tokenizers import Tokenizer

from sglang.multimodal_gen.configs.pipeline_configs.dm1_flash import (
    dm1_flash_is_dual_arm as is_dual_arm,
)
from sglang.multimodal_gen.configs.pipeline_configs.dm1_flash import (
    dm1_flash_robot_cameras as robot_cameras,
)
from sglang.multimodal_gen.configs.pipeline_configs.dm1_flash import (
    validate_dm1_flash_checkpoint_dir,
)
from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_core import (
    DM1FlashArchConfig,
    DM1FlashCoreModel,
    StepModulations,
    kv_shard_spec,
    validate_arch_tp_size,
)
from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_decode import (
    compile_fused_decode,
)
from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_expert_hopper import (
    HopperActionExpert,
)
from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_geometry import (
    CONTACT_FRAME,
    RobotObservation,
)
from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_graph import (
    tp_graph_capture_ctx,
    tp_sync_any_failed,
)
from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_prefill import (
    DM1VlmPrefillRunner,
)
from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_vision import (
    DM1VisionRuntime,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

MAX_SEQUENCE = 4096
MAX_HISTORY = 16
HISTORY_HZ = 30
PATCH_MERGE = 32
CURRENT_MIN_PIXELS = 65_536
CURRENT_MAX_PIXELS = 307_200
VIDEO_MIN_PIXELS = 32_768
VIDEO_MAX_PIXELS = 1_048_576
TOKENS_PER_HISTORY_FRAME = 32

IMAGE_PAD = "<|image_pad|>"
VIDEO_PAD = "<|video_pad|>"
VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"
IM_END = "<|im_end|>"
THINK_CLOSE = "</think>"
THINK_OPEN_ID = 248068
THINK_CLOSE_ID = 248069
MESSAGE_END_ID = 248046
ACTION_ROWS = 50
ACTION_DIM = 64

_CHAT_START = (
    "<|im_start|>system\n"
    "You are a robot assistant. Use the task instructions and available observations "
    "to guide your actions.<|im_end|>\n<|im_start|>user\n"
)
_HISTORY_SEPARATOR = "\u2014"
_STRIP_TAIL_CHARS = ".!?。！？…"
_PYTHON_EXTRA_WS = frozenset("\u001c\u001d\u001e\u001f")
_LINE_SPLIT_RE = re.compile(r"[ \t\r\x0c\x0b]+")
_TAG_RE = re.compile(r"<(box|point)\b([^<>]*)>")
_ATTR_RE = re.compile(r"""\b(view|xyxy|xy)\s*=\s*(?:"([^"]*)"|'([^']*)')""")
_LABEL_RE = re.compile(r"\A([^<>]*)</(box|point)\s*>")
_DECIMAL_RE = re.compile(r"\A(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)\Z")
_MARKUP_RE = re.compile(r"</?(?:box|point|think)\b[^<>]*>|<\|im_end\|>")
_GROUNDING_PUNCT = frozenset("\n,.!?，。：" + chr(59) + "\uff1b")
_GROUNDING_LABEL_SPACE = " :："
_CUDA_GRAPH_PREFIX_BUCKETS = (1024, 2048, 3072, 4096)


class DM1IncompleteResponseError(RuntimeError):
    """Raised when CoT decoding fails to close its reasoning block cleanly."""


def _round_ties_even(val: float) -> int:
    return int(round(val))


def _trim_py_ws(text: str) -> str:
    start = 0
    end = len(text)
    while start < end and (text[start].isspace() or text[start] in _PYTHON_EXTRA_WS):
        start += 1
    while end > start and (
        text[end - 1].isspace() or text[end - 1] in _PYTHON_EXTRA_WS
    ):
        end -= 1
    return text[start:end]


def _ltrim_py_ws(text: str) -> str:
    idx = 0
    end = len(text)
    while idx < end and (text[idx].isspace() or text[idx] in _PYTHON_EXTRA_WS):
        idx += 1
    return text[idx:]


def _strip_task_prefix(text: str) -> str | None:
    if len(text) < 4:
        return None
    c0, c1, c2, c3 = text[0], text[1], text[2], text[3]
    if (
        c0 in ("t", "T")
        and c1 in ("a", "A")
        and c2 in ("s", "S", "\u017f")
        and c3 in ("k", "K", "\u212a")
    ):
        rest = _ltrim_py_ws(text[4:])
        if rest.startswith(":"):
            return _ltrim_py_ws(rest[1:])
    return None


def normalize_task_body(instruction: str) -> str:
    """Normalize a task instruction identically to DM1 training and Dexinf."""
    body = _trim_py_ws(instruction)
    while True:
        stripped = _strip_task_prefix(body)
        if stripped is None:
            break
        body = stripped
    lines = []
    for raw_line in body.split("\n"):
        cleaned = " ".join(p for p in _LINE_SPLIT_RE.split(_trim_py_ws(raw_line)) if p)
        if cleaned:
            lines.append(cleaned)
    joined = "\n".join(lines)
    body = _trim_py_ws(joined.rstrip(_STRIP_TAIL_CHARS))
    if not body or body.lower() in ("none", "null", "nan"):
        raise ValueError("DM1 task must contain a nonempty instruction")
    return body


def smart_resize(
    height: int, width: int, frames: int, min_pixels: int, max_pixels: int
) -> tuple[int, int]:
    """Compute Qwen3.5 smart-resized (H, W) divisible by 32 within pixel bounds."""
    if height <= 0 or width <= 0:
        raise ValueError(f"Invalid image dimensions: {(height, width)}")
    if max(height, width) > 200 * min(height, width):
        raise ValueError("Camera aspect ratio exceeds 200:1")
    h_src = float(height) / float(PATCH_MERGE)
    w_src = float(width) / float(PATCH_MERGE)
    h_out = max(PATCH_MERGE, _round_ties_even(h_src) * PATCH_MERGE)
    w_out = max(PATCH_MERGE, _round_ties_even(w_src) * PATCH_MERGE)
    pixels = frames * h_out * w_out
    source_pixels = float(frames * height * width)
    if pixels > max_pixels:
        beta = math.sqrt(source_pixels / float(max_pixels))
        h_out = max(PATCH_MERGE, int(math.floor(h_src / beta)) * PATCH_MERGE)
        w_out = max(PATCH_MERGE, int(math.floor(w_src / beta)) * PATCH_MERGE)
    elif pixels < min_pixels:
        beta = math.sqrt(float(min_pixels) / source_pixels)
        h_out = int(math.ceil(h_src * beta)) * PATCH_MERGE
        w_out = int(math.ceil(w_src * beta)) * PATCH_MERGE
    return h_out, w_out


def camera_label(name: str) -> str:
    """Format a camera role into the prompt prefix (e.g. left_wrist -> Left Wrist image: )."""
    words = [w[0].upper() + w[1:] for w in name.split("_") if w]
    return " ".join(words) + " image: "


def history_timestamps_from_steps(steps: list[int], origin_step: int) -> list[float]:
    """Pair chronological history steps into temporal-2 clip midpoint timestamps."""
    rel = [step - origin_step for step in steps]
    out: list[float] = []
    for idx in range(0, len(rel), 2):
        a = float(rel[idx]) / float(HISTORY_HZ)
        b = float(rel[min(idx + 1, len(rel) - 1)]) / float(HISTORY_HZ)
        mid = _round_ties_even(((a + b) * 0.5) * 10_000.0) / 10_000.0
        out.append(mid)
    return out


class EncodedPrompt(msgspec.Struct):
    ids: list[int]
    positions: list[list[int]]
    img_idx: list[int]
    vid_idx: list[int]
    visible: int
    suffix_pos: int


class PreparedView(msgspec.Struct):
    name: str
    label: str
    current_rgb: np.ndarray
    history_rgbs: list[np.ndarray]
    image_size: tuple[int, int]
    video_size: tuple[int, int]
    timestamps: list[float]


class DM1PromptProcessor:
    """Tokenizer, chat template renderer, and 3-axis M-RoPE position builder."""

    def __init__(self, tokenizer: Tokenizer) -> None:
        self.tokenizer = tokenizer
        self.image_id = self._require_token(IMAGE_PAD)
        self.video_id = self._require_token(VIDEO_PAD)
        self.im_end_id = self._require_token(IM_END)

    @classmethod
    def from_checkpoint(cls, checkpoint_dir: Path) -> DM1PromptProcessor:
        tok_path = checkpoint_dir / "tokenizer.json"
        if not tok_path.is_file():
            raise ValueError(f"Missing DM1 tokenizer at {tok_path}")
        return cls(Tokenizer.from_file(str(tok_path)))

    def _require_token(self, token: str) -> int:
        tid = self.tokenizer.token_to_id(token)
        if tid is None:
            raise ValueError(f"Missing required DM1 tokenizer token: {token}")
        return int(tid)

    def encode_views(
        self, instruction: str, views: list[PreparedView], *, cot: bool
    ) -> EncodedPrompt:
        if "<|" in instruction or "<reference_image_object>" in instruction:
            raise ValueError("Invalid DM1 instruction marker")
        task = normalize_task_body(instruction)
        parts: list[str] = [_CHAT_START, f"Task: {task}.\n"]
        video_grids: list[tuple[int, int]] = []

        for view in views:
            if not view.timestamps:
                continue
            rows = view.video_size[0] // PATCH_MERGE
            cols = view.video_size[1] // PATCH_MERGE
            pads = VIDEO_PAD * (rows * cols)
            parts.append(f"History video {_HISTORY_SEPARATOR} {view.label}")
            for ts in view.timestamps:
                parts.append(f"<{ts:.1f} seconds>{VISION_START}{pads}{VISION_END}")
                video_grids.append((rows, cols))

        if video_grids:
            parts.append("\nCurrent observation:\n")

        image_grids: list[tuple[int, int]] = []
        for view in views:
            rows = view.image_size[0] // PATCH_MERGE
            cols = view.image_size[1] // PATCH_MERGE
            pads = IMAGE_PAD * (rows * cols)
            parts.append(f"{view.label}{VISION_START}{pads}{VISION_END}")
            image_grids.append((rows, cols))

        parts.append("<|im_end|>\n<|im_start|>assistant\n<think>\n")
        if not cot:
            parts.append("\n</think>\n\n")

        rendered = "".join(parts)
        encoding = self.tokenizer.encode(rendered, add_special_tokens=False)
        ids = [int(x) for x in encoding.ids]
        length = len(ids)
        if length > MAX_SEQUENCE or (cot and length >= MAX_SEQUENCE):
            raise ValueError(
                f"DM1 prompt exceeds the available context ({length} tokens)"
            )

        if cot:
            visible = length
        else:
            visible = -1
            for idx in range(length - 1, -1, -1):
                if ids[idx] == self.im_end_id:
                    visible = idx
                    break
            if visible <= 0:
                raise ValueError("Missing DM1 user message end token")

        pos_t = [0] * length
        pos_h = [0] * length
        pos_w = [0] * length
        img_idx: list[int] = []
        vid_idx: list[int] = []
        img_iter = iter(image_grids)
        vid_iter = iter(video_grids)
        index = 0
        pos = 0

        while index < length:
            tid = ids[index]
            if tid == self.image_id:
                grid = next(img_iter, None)
                target_idx = img_idx
            elif tid == self.video_id:
                grid = next(vid_iter, None)
                target_idx = vid_idx
            else:
                pos_t[index] = pos
                pos_h[index] = pos
                pos_w[index] = pos
                pos += 1
                index += 1
                continue

            if grid is None:
                raise ValueError("Unexpected DM1 visual tokens in prompt")
            rows, cols = grid
            end = index + rows * cols
            if end > length or any(ids[k] != tid for k in range(index, end)):
                raise ValueError("DM1 visual tokens do not match the patch grid")
            for offset, i in enumerate(range(index, end)):
                pos_t[i] = pos
                pos_h[i] = pos + (offset // cols)
                pos_w[i] = pos + (offset % cols)
                target_idx.append(i)
            index = end
            pos += max(rows, cols)

        if next(img_iter, None) is not None or next(vid_iter, None) is not None:
            raise ValueError("DM1 visual token counts do not match the observations")

        max_vis = max(max(pos_t[:visible]), max(pos_h[:visible]), max(pos_w[:visible]))
        return EncodedPrompt(
            ids=ids,
            positions=[pos_t, pos_h, pos_w],
            img_idx=img_idx,
            vid_idx=vid_idx,
            visible=visible,
            suffix_pos=max_vis + 1,
        )

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=False)


def _parse_grounding_tag(
    text: str, match: re.Match[str]
) -> tuple[bool, dict[str, Any]] | None:
    kind = match.group(1)
    is_box = kind == "box"
    coord_key = "xyxy" if is_box else "xy"
    view_val = ""
    coords_val = ""
    for attr in _ATTR_RE.finditer(match.group(2)):
        val = attr.group(2) if attr.group(2) is not None else attr.group(3)
        if attr.group(1) == "view":
            view_val = val
        elif attr.group(1) == coord_key:
            coords_val = val
    view_map = {"1": (1, "front"), "2": (2, "left_wrist"), "3": (3, "right_wrist")}
    if view_val not in view_map:
        return None
    view_id, camera = view_map[view_val]
    expected_len = len(coord_key)
    normalized: list[float] = []
    for raw in coords_val.split(","):
        tok = raw.strip()
        if not _DECIMAL_RE.match(tok) or len(normalized) == expected_len:
            return None
        normalized.append(float(tok))
    if len(normalized) != expected_len:
        return None
    max_val = max(normalized)
    if max_val > 1000.0:
        return None
    if max_val > 1.0:
        normalized = [v / 1000.0 for v in normalized]
    if is_box and (normalized[0] >= normalized[2] or normalized[1] >= normalized[3]):
        return None
    sizes = (640, 480, 640, 480)
    pixels = [
        min(sizes[i] - 1, _round_ties_even(normalized[i] * sizes[i]))
        for i in range(expected_len)
    ]

    close = _LABEL_RE.match(text[match.end() :])
    if close is not None and close.group(2) != kind:
        close = None
    end = match.end() + close.end() if close is not None else match.end()
    before = text[max(0, match.start() - 64) : match.start()]
    after = text[end : end + 64]
    label = close.group(1).strip() if close is not None else ""
    if not label:
        cut_before = before
        for idx in range(len(before) - 1, -1, -1):
            if before[idx] == ">" or before[idx] in _GROUNDING_PUNCT:
                cut_before = before[idx + 1 :]
                break
        label = cut_before.strip(_GROUNDING_LABEL_SPACE)
        if not label:
            cut_after = after
            for idx, ch in enumerate(after):
                if ch == "<" or ch in _GROUNDING_PUNCT:
                    cut_after = after[:idx]
                    break
            label = cut_after.strip(_GROUNDING_LABEL_SPACE)

    gt = before.find(">")
    if gt != -1 and "<" not in before[:gt]:
        before = before[gt + 1 :]
    lt = after.rfind("<")
    if lt != -1 and ">" not in after[lt + 1 :]:
        after = after[:lt]
    context = _MARKUP_RE.sub("", f"{before}{text[match.start() : end]}{after}").strip()
    item: dict[str, Any] = {
        "view": view_id,
        "camera": camera,
        "label": label,
        "context": context,
    }
    if is_box:
        item["xyxy_norm"] = normalized
        item["xyxy_px"] = pixels
    else:
        item["xy_norm"] = normalized
        item["xy_px"] = pixels
    return is_box, item


def parse_cot_response(
    enabled: bool, token_ids: list[int], decoded_text: str, prompt_tokens: int
) -> dict[str, Any]:
    """Validate and parse DM1-Flash CoT thinking, plan, and grounding tags."""
    if enabled:
        if THINK_CLOSE_ID not in token_ids:
            raise DM1IncompleteResponseError("DM1 CoT omitted closing </think> token")
        think_end = token_ids.index(THINK_CLOSE_ID)
        if (
            not token_ids
            or token_ids[-1] != MESSAGE_END_ID
            or MESSAGE_END_ID in token_ids[:-1]
            or len(token_ids) - think_end < 4
            or THINK_OPEN_ID in token_ids
        ):
            raise DM1IncompleteResponseError(
                "DM1 CoT structure incomplete before <|im_end|>"
            )
        text = (
            decoded_text
            if decoded_text.lstrip().startswith("<think>")
            else f"<think>\n{decoded_text}"
        )
        trimmed = text.strip()
        if not trimmed.startswith("<think>") or not trimmed.endswith(IM_END):
            raise DM1IncompleteResponseError(
                "DM1 CoT missing <think> or <|im_end|> wrapper"
            )
        body = trimmed[len("<think>") : -len(IM_END)]
        if (
            IM_END in body
            or THINK_CLOSE not in body
            or "<think>" in body
            or "<|im_start|>" in body
        ):
            raise DM1IncompleteResponseError(
                "DM1 CoT contains nested or malformed chat markers"
            )
        thinking_raw, plan_raw = body.split(THINK_CLOSE, 1)
        plan = plan_raw.strip()
        thinking = thinking_raw.strip()
        if not plan or not thinking or THINK_CLOSE in plan:
            raise DM1IncompleteResponseError(
                "DM1 CoT thinking or plan segment is empty"
            )
    else:
        if token_ids:
            raise ValueError("Unexpected DM1 token generation with CoT disabled")
        text = ""
        thinking = ""
        plan = ""

    boxes: list[dict[str, Any]] = []
    points: list[dict[str, Any]] = []
    for segment in (thinking, plan):
        for match in _TAG_RE.finditer(segment):
            parsed = _parse_grounding_tag(segment, match)
            if parsed is not None:
                is_box, item = parsed
                if is_box:
                    boxes.append(item)
                else:
                    points.append(item)

    return {
        "enabled": enabled,
        "text": text,
        "raw_text": text,
        "token_ids": list(token_ids),
        "token_count": len(token_ids),
        "cot_tokens": len(token_ids),
        "prompt_tokens": prompt_tokens,
        "thinking": thinking,
        "answer": plan,
        "plan": plan,
        "stopped": enabled,
        "structure_valid": enabled,
        "reused_cached_cot": False,
        "boxes": boxes,
        "points": points,
    }


class DM1ActionNormalizer:
    """Action min/max bounds from norm_stats.json with arm-masked denormalization."""

    def __init__(self, mins: list[float], maxs: list[float]) -> None:
        if len(mins) != ACTION_DIM or len(maxs) != ACTION_DIM:
            raise ValueError(f"Expected {ACTION_DIM} action bounds")
        for lo, hi in zip(mins, maxs):
            if not (math.isfinite(lo) and math.isfinite(hi) and lo <= hi):
                raise ValueError("Invalid non-finite or inverted DM1 action bounds")
        self.mins = mins
        self.maxs = maxs

    @classmethod
    def from_checkpoint(cls, checkpoint_dir: Path) -> DM1ActionNormalizer:
        norm_path = checkpoint_dir / "norm_stats.json"
        if not norm_path.is_file():
            raise ValueError(f"Missing DM1 normalization stats at {norm_path}")
        payload = json.loads(norm_path.read_bytes())
        action = payload["norm_stats"]["action"]
        return cls(
            [float(x) for x in action["min"]],
            [float(x) for x in action["max"]],
        )

    def denormalize_masked(
        self, raw_actions: np.ndarray, *, dual_arm: bool
    ) -> list[list[float]]:
        arr = np.asarray(raw_actions, dtype=np.float32)
        if arr.shape != (ACTION_ROWS, ACTION_DIM) or not np.isfinite(arr).all():
            raise ValueError("Expected finite [50, 64] float32 DM1 actions")
        active_dims = list(range(7, 14)) + (list(range(21, 28)) if dual_arm else [])
        out: list[list[float]] = []
        for row in arr:
            physical = [0.0] * ACTION_DIM
            for dim in active_dims:
                lo = self.mins[dim]
                hi = self.maxs[dim]
                val = float(row[dim])
                if dim in (13, 27):
                    physical[dim] = max(lo, min(hi, val))
                else:
                    physical[dim] = (val + 1.0) * 0.5 * (hi - lo) + lo
            physical[63] = float(row[63])
            if not all(math.isfinite(v) for v in physical):
                raise ValueError("Invalid denormalized DM1 actions")
            out.append(physical)
        return out


def _map_checkpoint_key(key: str) -> str:
    if key.startswith("model.vlm.model.visual."):
        return "visual." + key[len("model.vlm.model.visual.") :]
    if key.startswith("model.vlm.model.language_model."):
        return "language_model." + key[len("model.vlm.model.language_model.") :]
    if key.startswith("model.action_expert."):
        return "action_expert." + key[len("model.action_expert.") :]
    if key.startswith("model."):
        return key[len("model.") :]
    raise ValueError(f"Unrecognized DM1-Flash checkpoint tensor key: {key}")


def _parameter_should_stay_fp32(mapped_key: str) -> bool:
    if mapped_key.startswith(
        (
            "action_in_proj.",
            "action_out_proj.",
            "time_mlp_in.",
            "time_mlp_out.",
            "visual.pos_embed.",
        )
    ):
        return True
    if "time_modulator" in mapped_key:
        return True
    if mapped_key.endswith((".A_log", ".dt_bias", ".conv1d.weight")):
        return True
    if any(
        token in mapped_key
        for token in (
            ".norm1.",
            ".norm2.",
            ".merger.norm.",
            "layernorm.",
            ".q_norm.",
            ".k_norm.",
            ".linear_attn.norm.",
            "language_model.norm.",
            "action_expert.norm.",
        )
    ):
        return True
    return False


def slice_dm1_flash_tensor(
    mapped_key: str,
    tensor: torch.Tensor,
    arch: DM1FlashArchConfig,
    tp_size: int,
    tp_rank: int,
) -> torch.Tensor:
    """Slice one full DM1-Flash checkpoint tensor for tensor-parallel rank tp_rank."""
    if tp_size <= 1:
        return tensor

    def _chunk_dim(t: torch.Tensor, dim: int) -> torch.Tensor:
        size = t.shape[dim]
        local = size // tp_size
        start = tp_rank * local
        return t.narrow(dim, start, local)

    if mapped_key.startswith("language_model.layers."):
        if ".linear_attn." in mapped_key:
            if mapped_key.endswith((".in_proj_qkv.weight", ".conv1d.weight")):
                full_k = arch.vlm_linear_num_key_heads * arch.vlm_linear_key_head_dim
                full_v = (
                    arch.vlm_linear_num_value_heads * arch.vlm_linear_value_head_dim
                )
                q_part, k_part, v_part = tensor.split([full_k, full_k, full_v], dim=0)
                return torch.cat(
                    (
                        _chunk_dim(q_part, 0),
                        _chunk_dim(k_part, 0),
                        _chunk_dim(v_part, 0),
                    ),
                    dim=0,
                )
            if mapped_key.endswith(
                (
                    ".in_proj_z.weight",
                    ".in_proj_b.weight",
                    ".in_proj_a.weight",
                    ".A_log",
                    ".dt_bias",
                )
            ):
                return _chunk_dim(tensor, 0)
            if mapped_key.endswith(".out_proj.weight"):
                return _chunk_dim(tensor, 1)
            return tensor
        if ".self_attn." in mapped_key:
            if mapped_key.endswith(".q_proj.weight"):
                return _chunk_dim(tensor, 0)
            if mapped_key.endswith((".k_proj.weight", ".v_proj.weight")):
                local_kv, kv0, kv1 = kv_shard_spec(
                    arch.vlm_num_key_value_heads, tp_size, tp_rank
                )
                return tensor.view(
                    arch.vlm_num_key_value_heads,
                    arch.vlm_head_dim,
                    arch.vlm_hidden_size,
                )[kv0:kv1].reshape(local_kv * arch.vlm_head_dim, arch.vlm_hidden_size)
            if mapped_key.endswith(".o_proj.weight"):
                return _chunk_dim(tensor, 1)
            return tensor
        if ".mlp." in mapped_key:
            if mapped_key.endswith((".gate_proj.weight", ".up_proj.weight")):
                return _chunk_dim(tensor, 0)
            if mapped_key.endswith(".down_proj.weight"):
                return _chunk_dim(tensor, 1)
            return tensor

    if mapped_key.startswith("action_expert.layers."):
        if ".self_attn." in mapped_key:
            if mapped_key.endswith(".q_proj.weight"):
                return _chunk_dim(tensor, 0)
            if mapped_key.endswith((".k_proj.weight", ".v_proj.weight")):
                local_kv, kv0, kv1 = kv_shard_spec(
                    arch.action_num_key_value_heads, tp_size, tp_rank
                )
                return tensor.view(
                    arch.action_num_key_value_heads,
                    arch.action_head_dim,
                    arch.action_hidden_size,
                )[kv0:kv1].reshape(
                    local_kv * arch.action_head_dim, arch.action_hidden_size
                )
            if mapped_key.endswith(".o_proj.weight"):
                return _chunk_dim(tensor, 1)
            return tensor
        if ".mlp." in mapped_key:
            if mapped_key.endswith((".gate_proj.weight", ".up_proj.weight")):
                return _chunk_dim(tensor, 0)
            if mapped_key.endswith(".down_proj.weight"):
                return _chunk_dim(tensor, 1)
            return tensor

    return tensor


def load_dm1_flash_weights(
    model: DM1FlashCoreModel,
    checkpoint_path: Path,
    *,
    device: torch.device,
    compute_dtype: torch.dtype,
    tp_size: int | None = None,
    tp_rank: int | None = None,
) -> int:
    """Exhaustively load and validate all tensors from model.safetensors."""
    weights_file = checkpoint_path / "model.safetensors"
    if not weights_file.is_file():
        raise ValueError(f"Missing DM1-Flash weights at {weights_file}")
    resolved_tp_size = model.tp_size if tp_size is None else tp_size
    resolved_tp_rank = model.tp_rank if tp_rank is None else tp_rank
    params = dict(model.named_parameters())
    seen: set[str] = set()
    with safe_open(str(weights_file), framework="pt", device="cpu") as reader:
        raw_keys = list(reader.keys())
        for raw_key in raw_keys:
            mapped = _map_checkpoint_key(raw_key)
            if mapped not in params:
                raise ValueError(
                    f"Unexpected DM1-Flash checkpoint tensor {raw_key!r} (mapped to {mapped!r})"
                )
            if mapped in seen:
                raise ValueError(f"Duplicate DM1-Flash checkpoint tensor {mapped!r}")
            tensor = slice_dm1_flash_tensor(
                mapped,
                reader.get_tensor(raw_key),
                model.cfg,
                resolved_tp_size,
                resolved_tp_rank,
            )
            param = params[mapped]
            if tuple(tensor.shape) != tuple(param.shape):
                raise ValueError(
                    f"Shape mismatch for {raw_key}: expected {tuple(param.shape)}, got {tuple(tensor.shape)}"
                )
            target_dtype = (
                torch.float32 if _parameter_should_stay_fp32(mapped) else compute_dtype
            )
            materialized = tensor.to(device=device, dtype=target_dtype).contiguous()
            parent_path, _, attr_name = mapped.rpartition(".")
            parent = model.get_submodule(parent_path) if parent_path else model
            setattr(
                parent,
                attr_name,
                torch.nn.Parameter(materialized, requires_grad=False),
            )
            seen.add(mapped)

    missing = sorted(set(params.keys()) - seen)
    if missing:
        raise ValueError(
            f"Missing {len(missing)} required DM1-Flash parameter(s): {missing[:10]}"
        )
    model.prepare_fast_weights()
    return len(seen)


def _select_bucket(visible: int, buckets: tuple[int, ...]) -> int:
    for bucket in buckets:
        if visible <= bucket:
            return bucket
    raise ValueError(f"Visible prefix length {visible} exceeds {MAX_SEQUENCE}")


def _builds_on_every_rank(
    what: str, build: Callable[[], bool], core: DM1FlashCoreModel, device: torch.device
) -> bool:
    built = False
    try:
        built = build()
    except Exception as exc:  # the other ranks wait for this rank's vote below
        logger.warning("DM1-Flash %s kernels are unavailable: %s", what, exc)
    return not tp_sync_any_failed(not built, device, core.tp_size, core.tp_group)


def _build_hopper_expert(
    core: DM1FlashCoreModel,
    k_caches: list[torch.Tensor],
    v_caches: list[torch.Tensor],
    default_mods: StepModulations,
    device: torch.device,
) -> HopperActionExpert | None:
    # None on every rank when one rank cannot build the kernels.
    if not _builds_on_every_rank(
        "action expert", partial(HopperActionExpert.build_kernels, core), core, device
    ):
        return None
    return HopperActionExpert(core, k_caches, v_caches, default_mods)


class _ActionExpertGraphRunner:
    def __init__(
        self,
        core: DM1FlashCoreModel,
        k_caches: list[torch.Tensor],
        v_caches: list[torch.Tensor],
        step_mods: StepModulations,
        device: torch.device,
        hopper: HopperActionExpert | None = None,
    ) -> None:
        self.core = core
        self.k_caches = k_caches
        self.v_caches = v_caches
        self.step_mods = step_mods
        self.device = device
        self.hopper = hopper
        self.tp_size = core.tp_size
        self.tp_group = core.tp_group
        self._graphs: dict[int, dict[str, Any]] = {}
        self._failed_buckets: set[int] = set()

    def _capture_bucket(self, bucket: int) -> dict[str, Any]:
        cfg = self.core.cfg
        noise_buf = torch.zeros(
            (cfg.chunk_size, cfg.action_dim), dtype=torch.float32, device=self.device
        )
        invalid_buf = torch.zeros(
            (cfg.action_dim,), dtype=torch.bool, device=self.device
        )
        suffix_pos_buf = torch.zeros((1,), dtype=torch.long, device=self.device)
        entry: dict[str, Any] = {
            "noise": noise_buf,
            "invalid": invalid_buf,
            "suffix_pos": suffix_pos_buf,
        }
        if self.hopper is not None:
            entry["prefix_len"] = torch.zeros(
                (1,), dtype=torch.int32, device=self.device
            )
        else:
            entry["mask"] = torch.ones(
                (1, 1, cfg.chunk_size, bucket + cfg.chunk_size),
                dtype=torch.bool,
                device=self.device,
            )
            entry["positions"] = torch.arange(
                bucket + cfg.chunk_size, device=self.device
            )
        prefix_ks = [k[:, :, :bucket, :] for k in self.k_caches]
        prefix_vs = [v[:, :, :bucket, :] for v in self.v_caches]

        def run_expert() -> torch.Tensor:
            if self.hopper is not None:
                return self.hopper.denoise(
                    noise_buf,
                    invalid_buf,
                    suffix_pos_buf,
                    entry["prefix_len"],
                    self.hopper.default_steps,
                )
            return self.core.action_expert.denoise(
                noise_buf,
                invalid_buf,
                suffix_pos_buf,
                prefix_ks,
                prefix_vs,
                entry["mask"],
                self.core.action_in_proj,
                self.core.action_out_proj,
                self.step_mods,
            )

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            for _ in range(2):
                _ = run_expert()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        if self.tp_size > 1:
            torch.cuda.synchronize(self.device)

        graph = torch.cuda.CUDAGraph()
        with (
            tp_graph_capture_ctx(stream, self.tp_size, self.tp_group),
            torch.cuda.graph(graph, stream=stream),
        ):
            entry["out"] = run_expert()
        torch.cuda.current_stream(self.device).wait_stream(stream)

        entry["graph"] = graph
        self._graphs[bucket] = entry
        return entry

    @property
    def buckets(self) -> tuple[int, ...]:
        """Prefix capacities that need their own graph."""
        if self.hopper is not None:
            return (MAX_SEQUENCE,)
        return _CUDA_GRAPH_PREFIX_BUCKETS

    def ensure_bucket(self, bucket: int) -> bool:
        if bucket in self._failed_buckets:
            return False
        if bucket in self._graphs:
            return True
        failed = False
        try:
            self._capture_bucket(bucket)
        except RuntimeError as exc:
            logger.warning(
                "DM1-Flash action expert CUDA graph capture failed for bucket %d, falling back to eager: %s",
                bucket,
                exc,
            )
            failed = True
        if tp_sync_any_failed(failed, self.device, self.tp_size, self.tp_group):
            self._graphs.pop(bucket, None)
            self._failed_buckets.add(bucket)
            return False
        return True

    def run(
        self,
        noise: torch.Tensor,
        invalid_action: torch.Tensor,
        visible: int,
        suffix_pos: int,
    ) -> torch.Tensor | None:
        bucket = _select_bucket(visible, self.buckets)
        if not self.ensure_bucket(bucket):
            return None
        entry = self._graphs[bucket]
        entry["noise"].copy_(noise)
        entry["invalid"].copy_(invalid_action)
        entry["suffix_pos"].fill_(suffix_pos)
        if self.hopper is not None:
            entry["prefix_len"].fill_(visible)
        else:
            pos = entry["positions"]
            allowed = (pos < visible) | (pos >= bucket)
            entry["mask"].copy_(allowed.view(1, 1, 1, -1).expand_as(entry["mask"]))
        entry["graph"].replay()
        return entry["out"].clone()


class _VlmDecodeGraphRunner:
    def __init__(
        self,
        core: DM1FlashCoreModel,
        k_caches: list[torch.Tensor],
        v_caches: list[torch.Tensor],
        device: torch.device,
        compute_dtype: torch.dtype,
    ) -> None:
        self.core = core
        self.k_caches = k_caches
        self.v_caches = v_caches
        self.device = device
        self.compute_dtype = compute_dtype
        self.tp_size = core.tp_size
        self.tp_group = core.tp_group
        self._captured = False
        self._failed = False
        cfg = core.cfg
        conv_dim = core.local_vlm_linear_conv_dim
        self.token_buf = torch.zeros((1,), dtype=torch.long, device=device)
        self.slot_buf = torch.zeros((1,), dtype=torch.long, device=device)
        self.mrope_pos_buf = torch.zeros((1,), dtype=torch.long, device=device)
        self.recurrent_states: list[torch.Tensor | None] = [
            torch.zeros(
                (
                    1,
                    core.local_vlm_linear_v_heads,
                    cfg.vlm_linear_value_head_dim,
                    cfg.vlm_linear_key_head_dim,
                ),
                dtype=torch.float32,
                device=device,
            )
            if t == "linear_attention"
            else None
            for t in cfg.vlm_layer_types
        ]
        self.conv_tails: list[torch.Tensor | None] = [
            torch.zeros(
                (1, conv_dim, cfg.vlm_linear_conv_kernel_dim - 1),
                dtype=compute_dtype,
                device=device,
            )
            if t == "linear_attention"
            else None
            for t in cfg.vlm_layer_types
        ]
        self.gdn_out_buf = torch.empty(
            (1, 1, core.local_vlm_linear_v_heads, cfg.vlm_linear_value_head_dim),
            dtype=compute_dtype,
            device=device,
        )
        self.ssm_idx_buf = torch.zeros((1,), dtype=torch.long, device=device)
        # Pinned at startup so no host allocation can fail on one TP rank mid-request.
        self._host_tokens = torch.zeros(
            (2, 1), dtype=torch.long, pin_memory=device.type == "cuda"
        )
        self._graph: torch.cuda.CUDAGraph | None = None

    def _capture(self) -> None:
        # Save live KV prefix slice before warmup writes to slot 0 so capture never corrupts active prefix.
        saved_k0 = [k[:, :, :1, :].clone() for k in self.k_caches]
        saved_v0 = [v[:, :, :1, :].clone() for v in self.v_caches]
        self.token_buf.zero_()
        self.slot_buf.zero_()
        self.mrope_pos_buf.zero_()

        def run_step() -> None:
            nxt = self.core.language_model.decode_step_inplace(
                self.token_buf,
                self.slot_buf,
                self.mrope_pos_buf,
                None,
                self.k_caches,
                self.v_caches,
                self.recurrent_states,
                self.conv_tails,
                gdn_out_buf=self.gdn_out_buf,
                ssm_idx_buf=self.ssm_idx_buf,
            )
            self.token_buf.copy_(nxt)
            self.slot_buf.add_(1)
            self.mrope_pos_buf.add_(1)

        stream = torch.cuda.Stream(device=self.device)
        stream.wait_stream(torch.cuda.current_stream(self.device))
        try:
            with torch.cuda.stream(stream):
                for _ in range(2):
                    self.slot_buf.zero_()
                    run_step()
            torch.cuda.current_stream(self.device).wait_stream(stream)
            if self.tp_size > 1:
                torch.cuda.synchronize(self.device)

            self.slot_buf.zero_()
            graph = torch.cuda.CUDAGraph()
            with (
                tp_graph_capture_ctx(stream, self.tp_size, self.tp_group),
                torch.cuda.graph(graph, stream=stream),
            ):
                run_step()
            torch.cuda.current_stream(self.device).wait_stream(stream)
            self._graph = graph
            self._captured = True
        finally:
            for k, sk in zip(self.k_caches, saved_k0):
                k[:, :, :1, :].copy_(sk)
            for v, sv in zip(self.v_caches, saved_v0):
                v[:, :, :1, :].copy_(sv)

    def ensure_captured(self) -> bool:
        if self._failed:
            return False
        if self._captured:
            return True
        failed = False
        try:
            self._capture()
        except RuntimeError as exc:
            logger.warning(
                "DM1-Flash VLM CoT CUDA graph capture failed, falling back to eager: %s",
                exc,
            )
            failed = True
        if tp_sync_any_failed(failed, self.device, self.tp_size, self.tp_group):
            self._graph = None
            self._captured = False
            self._failed = True
            return False
        return True

    def decode(
        self,
        first_token: torch.Tensor,
        init_states: list[torch.Tensor | None],
        init_tails: list[torch.Tensor | None],
        *,
        start_slot: int,
        start_mrope_pos: int,
        limit: int,
        eos_token_id: int,
    ) -> list[int] | None:
        if not self.ensure_captured():
            return None
        assert self._graph is not None
        for live, init in (
            (self.recurrent_states, init_states),
            (self.conv_tails, init_tails),
        ):
            torch._foreach_copy_(
                [t for t in live if t is not None], [t for t in init if t is not None]
            )
        self.slot_buf.fill_(start_slot)
        self.mrope_pos_buf.fill_(start_mrope_pos)
        self.token_buf.copy_(first_token.view(1))

        # Token i is always replayed, EOS included, because the expert reads its KV.
        # Replay i can therefore launch before token i reaches the host, with a launch
        # count that depends on token values alone and so matches on every TP rank.
        host_tokens = self._host_tokens
        copied = (torch.cuda.Event(), torch.cuda.Event())

        def copy_token_to_host(slot: int) -> None:
            host_tokens[slot].copy_(self.token_buf, non_blocking=True)
            copied[slot].record()

        copy_token_to_host(0)
        generated: list[int] = []
        for step in range(limit):
            self._graph.replay()
            copy_token_to_host((step + 1) % 2)
            copied[step % 2].synchronize()
            tok_id = int(host_tokens[step % 2])
            generated.append(tok_id)
            if tok_id == eos_token_id:
                break
        return generated


class DM1FlashPolicy:
    """Loaded DM1-Flash runtime coordinating vision, VLM, expert, TP, and geometry."""

    def __init__(
        self,
        core: DM1FlashCoreModel,
        processor: DM1PromptProcessor,
        normalizer: DM1ActionNormalizer,
        *,
        device: torch.device,
        compute_dtype: torch.dtype,
        enable_action_cuda_graph: bool = True,
        default_num_steps: int = 10,
        vision_feature_cache_bytes: int = 256 << 20,
    ) -> None:
        self.core = core
        self.processor = processor
        self.normalizer = normalizer
        self.device = device
        self.compute_dtype = compute_dtype
        self.tp_size = core.tp_size
        self.tp_rank = core.tp_rank
        self.enable_action_cuda_graph = (
            enable_action_cuda_graph and device.type == "cuda"
        )
        self.default_num_steps = default_num_steps
        self.vision = DM1VisionRuntime(
            core.visual,
            device,
            compute_dtype,
            feature_cache_bytes=vision_feature_cache_bytes,
        )
        cfg = core.cfg
        self.k_caches = [
            torch.zeros(
                (1, core.local_vlm_kv_heads, MAX_SEQUENCE, cfg.vlm_head_dim),
                dtype=compute_dtype,
                device=device,
            )
            for _ in range(len(cfg.prefix_layer_indices))
        ]
        self.v_caches = [torch.zeros_like(k) for k in self.k_caches]
        with torch.no_grad():
            self._step_mods_cache: dict[int, list[Any]] = {
                default_num_steps: core.precompute_step_modulations(default_num_steps)
            }
        self._hopper_expert = _build_hopper_expert(
            core,
            self.k_caches,
            self.v_caches,
            self._step_mods_cache[default_num_steps],
            device,
        )
        self._graph_runner = (
            _ActionExpertGraphRunner(
                core,
                self.k_caches,
                self.v_caches,
                self._step_mods_cache[default_num_steps],
                device,
                self._hopper_expert,
            )
            if self.enable_action_cuda_graph
            else None
        )
        vlm = core.language_model
        vlm.fused_decode = _builds_on_every_rank(
            "decode",
            partial(compile_fused_decode, vlm, self.k_caches, self.v_caches),
            core,
            device,
        )
        self._vlm_decode_graph = (
            _VlmDecodeGraphRunner(
                core,
                self.k_caches,
                self.v_caches,
                device,
                compute_dtype,
            )
            if self.enable_action_cuda_graph
            else None
        )
        self._prefill_runner = DM1VlmPrefillRunner.create(
            core.language_model, self.k_caches, self.v_caches, device
        )

    @torch.no_grad()
    def warmup_cuda_graphs(self) -> None:
        """Pre-compile FLA Triton kernels, collectives, and CUDA graphs at startup."""
        if not self.enable_action_cuda_graph or self.device.type != "cuda":
            return
        cfg = self.core.cfg
        # Trigger one-time cuDNN Conv3d plan selection on the vision patch embedder.
        _ = self.core.visual._encode_local_tubelets(
            torch.zeros(
                (1, cfg.vision_temporal_patch_size, 3, 64, 64),
                dtype=torch.uint8,
                device=self.device,
            )
        )
        # Trigger one-time FLA Triton kernel compilation on the first linear-attention layer.
        for layer in self.core.language_model.layers:
            if layer.layer_type == "linear_attention":
                dummy = torch.zeros(
                    (64, cfg.vlm_hidden_size),
                    dtype=self.compute_dtype,
                    device=self.device,
                )
                layer.linear_attn.prefill(dummy)
                break
        if self.tp_size > 1:
            from sglang.multimodal_gen.runtime.models.vlas.dm1_flash_core import (
                _tp_all_gather,
            )

            _ = _tp_all_gather(
                torch.zeros(
                    (1, cfg.vision_out_hidden_size),
                    dtype=self.compute_dtype,
                    device=self.device,
                ),
                dim=0,
                tp_size=self.tp_size,
                tp_group=self.core.tp_group,
            )
        if self._prefill_runner is not None:
            self._prefill_runner.capture_graphs()
        if self._vlm_decode_graph is not None:
            self._vlm_decode_graph.ensure_captured()
        if self._graph_runner is not None:
            for bucket in self._graph_runner.buckets:
                self._graph_runner.ensure_bucket(bucket)
        for k, v in zip(self.k_caches, self.v_caches):
            k.zero_()
            v.zero_()
        if self._vlm_decode_graph is not None:
            for st in self._vlm_decode_graph.recurrent_states:
                if st is not None:
                    st.zero_()
            for tail in self._vlm_decode_graph.conv_tails:
                if tail is not None:
                    tail.zero_()
        torch.cuda.synchronize(self.device)

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        *,
        device: torch.device,
        dtype: torch.dtype = torch.bfloat16,
        enable_action_cuda_graph: bool = True,
        revision: str | None = None,
        tp_size: int = 1,
        tp_rank: int = 0,
        tp_group: Any = None,
        vision_feature_cache_bytes: int = 256 << 20,
    ) -> DM1FlashPolicy:
        path = Path(model_path).expanduser()
        if not path.is_dir():
            from sglang.multimodal_gen.runtime.loader.weights.hub import (
                maybe_download_model,
            )

            path = Path(maybe_download_model(str(model_path), revision=revision))
        cfg_dict = validate_dm1_flash_checkpoint_dir(path)
        arch = DM1FlashArchConfig.from_config_dict(cfg_dict)
        validate_arch_tp_size(arch, tp_size)
        if dtype not in (torch.bfloat16, torch.float32):
            raise ValueError(f"DM1-Flash supports bfloat16 or float32, got {dtype}")
        with torch.device("meta"):
            core = DM1FlashCoreModel(
                arch, tp_size=tp_size, tp_rank=tp_rank, tp_group=tp_group
            )
        head_dim = arch.vision_hidden_size // arch.vision_num_heads
        core.visual.inv_freq = 1.0 / (
            10000.0
            ** (
                torch.arange(0, head_dim // 2, 2, dtype=torch.float32, device=device)
                / (head_dim // 2)
            )
        )
        vlm_rot = int(arch.vlm_head_dim * arch.vlm_partial_rotary_factor)
        core.language_model.inv_freq = 1.0 / (
            arch.vlm_rope_theta
            ** (
                torch.arange(0, vlm_rot, 2, dtype=torch.float32, device=device)
                / vlm_rot
            )
        )
        act_rot = int(arch.action_head_dim * arch.action_partial_rotary_factor)
        core.action_expert.inv_freq = 1.0 / (
            arch.action_rope_theta
            ** (
                torch.arange(0, act_rot, 2, dtype=torch.float32, device=device)
                / act_rot
            )
        )
        core.action_expert.offsets = torch.arange(
            arch.chunk_size, dtype=torch.long, device=device
        )
        fractions = torch.linspace(
            0.0, 1.0, arch.action_hidden_size // 2, dtype=torch.float32, device=device
        )
        periods = 0.004 * (4.0 / 0.004) ** fractions
        core.time_freq = (2.0 * math.pi) / periods

        load_dm1_flash_weights(
            core,
            path,
            device=device,
            compute_dtype=dtype,
            tp_size=tp_size,
            tp_rank=tp_rank,
        )
        core.eval()
        processor = DM1PromptProcessor.from_checkpoint(path)
        normalizer = DM1ActionNormalizer.from_checkpoint(path)
        return cls(
            core,
            processor,
            normalizer,
            device=device,
            compute_dtype=dtype,
            enable_action_cuda_graph=enable_action_cuda_graph,
            vision_feature_cache_bytes=vision_feature_cache_bytes,
        )

    def _get_step_mods(self, num_steps: int) -> list[Any]:
        if num_steps == 10:
            mods = self._step_mods_cache.get(10)
            if mods is None:
                with torch.no_grad():
                    mods = self.core.precompute_step_modulations(10)
                self._step_mods_cache[10] = mods
            return mods
        with torch.no_grad():
            return self.core.precompute_step_modulations(num_steps)

    def _denoise_eager(
        self,
        noise: torch.Tensor,
        invalid_mask: torch.Tensor,
        visible: int,
        suffix_pos: int,
        num_steps: int,
    ) -> torch.Tensor:
        suffix_t = torch.tensor([suffix_pos], dtype=torch.long, device=self.device)
        if self._hopper_expert is not None:
            steps = (
                self._hopper_expert.default_steps
                if num_steps == self.default_num_steps
                else self._hopper_expert.fuse(self._get_step_mods(num_steps))
            )
            prefix_len = torch.tensor([visible], dtype=torch.int32, device=self.device)
            return self._hopper_expert.denoise(
                noise, invalid_mask, suffix_t, prefix_len, steps
            )
        return self.core.action_expert.denoise(
            noise,
            invalid_mask,
            suffix_t,
            [k[:, :, :visible, :] for k in self.k_caches],
            [v[:, :, :visible, :] for v in self.v_caches],
            None,
            self.core.action_in_proj,
            self.core.action_out_proj,
            self._get_step_mods(num_steps),
        )

    @staticmethod
    def _build_views(
        robot: str,
        images: dict[str, np.ndarray],
        history_frames: dict[str, list[tuple[int, np.ndarray]]],
    ) -> list[PreparedView]:
        cameras = robot_cameras(robot)
        all_steps = [step for cam in cameras for step, _ in history_frames.get(cam, [])]
        origin = min(all_steps) if all_steps else 0
        views: list[PreparedView] = []
        for cam in cameras:
            current = images[cam]
            img_size = smart_resize(
                current.shape[0],
                current.shape[1],
                1,
                CURRENT_MIN_PIXELS,
                CURRENT_MAX_PIXELS,
            )
            cam_hist = history_frames.get(cam, [])
            hist_steps = [step for step, _ in cam_hist]
            hist_rgbs = [frame for _, frame in cam_hist]
            n = len(hist_rgbs)
            if n > 0:
                temporal_frames = n + (n % 2)
                budget = min(
                    VIDEO_MAX_PIXELS,
                    n * TOKENS_PER_HISTORY_FRAME * (PATCH_MERGE**2) * 2,
                )
                last = hist_rgbs[-1]
                vid_size = smart_resize(
                    last.shape[0],
                    last.shape[1],
                    temporal_frames,
                    VIDEO_MIN_PIXELS,
                    budget,
                )
                timestamps = history_timestamps_from_steps(hist_steps, origin)
            else:
                vid_size = (0, 0)
                timestamps = []
            views.append(
                PreparedView(
                    name=cam,
                    label=camera_label(cam),
                    current_rgb=current,
                    history_rgbs=hist_rgbs,
                    image_size=img_size,
                    video_size=vid_size,
                    timestamps=timestamps,
                )
            )
        return views

    @staticmethod
    def _invalid_action_mask(dual_arm: bool, device: torch.device) -> torch.Tensor:
        invalid = [True] * ACTION_DIM
        for d in range(7, 14):
            invalid[d] = False
        if dual_arm:
            for d in range(21, 28):
                invalid[d] = False
        invalid[63] = False
        return torch.tensor(invalid, dtype=torch.bool, device=device)

    @torch.no_grad()
    def predict(
        self,
        *,
        instruction: str,
        images: dict[str, np.ndarray],
        state: np.ndarray | list[float],
        robot: str = "piperx",
        mode: str = "no_cot",
        control: str = "tcp",
        state_space: str = "joint",
        history_frames: dict[str, list[tuple[int, np.ndarray]]] | None = None,
        history_steps: list[int] | None = None,
        current_action_step: int = 0,
        noise: np.ndarray | None = None,
        seed: int = 0,
        num_inference_steps: int = 10,
        max_cot_tokens: int = 1024,
        enable_cuda_graph: bool = True,
        joint_units: str = "radians",
        calibration: dict[str, Any] | None = None,
        franka_rpy: bool = False,
        yam_joint_values: list[float] | None = None,
        include_joint_commands: bool = False,
        include_ik_diagnostics: bool = False,
        include_history_diagnostics: bool = False,
        so101_eef_joint: bool = False,
    ) -> dict[str, Any]:
        """Execute full DM1-Flash inference and return both SGLang and Dexinf fields."""
        t_start = perf_counter()
        cot = mode == "cot"
        dual_arm = is_dual_arm(robot)
        hist = history_frames or {}

        geometry = RobotObservation(
            robot,
            [float(x) for x in state],
            state_space,
            control,
            joint_units=joint_units,
            calibration=calibration,
            franka_rpy=franka_rpy,
            yam_joint_values=yam_joint_values,
        )
        views = self._build_views(robot, images, hist)
        prompt = self.processor.encode_views(instruction, views, cot=cot)

        if noise is not None:
            noise_tensor = torch.from_numpy(
                np.ascontiguousarray(noise, dtype=np.float32)
            ).to(device=self.device)
        else:
            gen = torch.Generator(device="cpu").manual_seed(
                int(seed) & 0xFFFFFFFFFFFFFFFF
            )
            noise_tensor = torch.randn(
                (ACTION_ROWS, ACTION_DIM), generator=gen, dtype=torch.float32
            ).to(device=self.device)

        use_cuda_events = self.device.type == "cuda"
        ev_start = torch.cuda.Event(enable_timing=True) if use_cuda_events else None
        ev_vision = torch.cuda.Event(enable_timing=True) if use_cuda_events else None
        ev_vlm = torch.cuda.Event(enable_timing=True) if use_cuda_events else None
        ev_expert = torch.cuda.Event(enable_timing=True) if use_cuda_events else None
        t_model_start = perf_counter()
        if ev_start is not None:
            ev_start.record()
        image_embeds, video_embeds = self.vision.encode(
            views, use_graph=enable_cuda_graph and self.enable_action_cuda_graph
        )
        if image_embeds.shape[0] != len(prompt.img_idx) or video_embeds.shape[0] != len(
            prompt.vid_idx
        ):
            raise RuntimeError("DM1 vision token count mismatch with prompt")

        if ev_vision is not None:
            ev_vision.record()
        t_after_vision = perf_counter()
        input_ids = torch.tensor(prompt.ids, dtype=torch.long, device=self.device)
        positions = torch.tensor(prompt.positions, dtype=torch.long, device=self.device)
        img_idx = torch.tensor(prompt.img_idx, dtype=torch.long, device=self.device)
        vid_idx = torch.tensor(prompt.vid_idx, dtype=torch.long, device=self.device)

        prefill = (
            self.core.language_model.prefill_only
            if self._prefill_runner is None
            else partial(self._prefill_runner.run, use_graph=enable_cuda_graph)
        )
        use_decode_graph = (
            cot and enable_cuda_graph and self._vlm_decode_graph is not None
        )
        generated_ids: list[int] | None = None
        if use_decode_graph:
            assert self._vlm_decode_graph is not None
            first_token, init_states, init_tails = prefill(
                input_ids,
                positions,
                img_idx,
                vid_idx,
                image_embeds,
                video_embeds,
                cot=True,
                k_caches=self.k_caches,
                v_caches=self.v_caches,
            )
            assert first_token is not None
            generated_ids = self._vlm_decode_graph.decode(
                first_token,
                init_states,
                init_tails,
                start_slot=len(prompt.ids),
                start_mrope_pos=prompt.suffix_pos,
                limit=min(max_cot_tokens, MAX_SEQUENCE - len(prompt.ids)),
                eos_token_id=self.core.cfg.eos_token_id,
            )
        if generated_ids is None:
            generated_ids = self.core.language_model.prefill_and_decode(
                input_ids,
                positions,
                img_idx,
                vid_idx,
                image_embeds,
                video_embeds,
                cot=cot,
                max_cot_tokens=max_cot_tokens,
                k_caches=self.k_caches,
                v_caches=self.v_caches,
                prefill=prefill,
            )
        if ev_vlm is not None:
            ev_vlm.record()
        t_after_vlm = perf_counter()

        cot_parsed: dict[str, Any] | None = None
        if cot:
            if not generated_ids or generated_ids[-1] != MESSAGE_END_ID:
                raise DM1IncompleteResponseError(
                    "DM1 CoT reached token limit before <|im_end|>"
                )
            decoded = self.processor.decode(generated_ids)
            cot_parsed = parse_cot_response(
                True, generated_ids, decoded, len(prompt.ids)
            )

        visible = prompt.visible + len(generated_ids)
        suffix_pos = prompt.suffix_pos + len(generated_ids)
        invalid_mask = self._invalid_action_mask(dual_arm, self.device)

        use_graph = (
            enable_cuda_graph
            and self._graph_runner is not None
            and num_inference_steps == self.default_num_steps
        )
        raw_actions_t: torch.Tensor | None = None
        if use_graph:
            assert self._graph_runner is not None
            raw_actions_t = self._graph_runner.run(
                noise_tensor, invalid_mask, visible, suffix_pos
            )
        if raw_actions_t is None:
            raw_actions_t = self._denoise_eager(
                noise_tensor, invalid_mask, visible, suffix_pos, num_inference_steps
            )
        if ev_expert is not None:
            ev_expert.record()
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)
        t_after_expert = perf_counter()
        if (
            ev_start is not None
            and ev_vision is not None
            and ev_vlm is not None
            and ev_expert is not None
        ):
            vision_ms = float(ev_start.elapsed_time(ev_vision))
            vlm_ms = float(ev_vision.elapsed_time(ev_vlm))
            action_expert_ms = float(ev_vlm.elapsed_time(ev_expert))
            total_model_ms = float(ev_start.elapsed_time(ev_expert))
        else:
            vision_ms = (t_after_vision - t_model_start) * 1000.0
            vlm_ms = (t_after_vlm - t_after_vision) * 1000.0
            action_expert_ms = (t_after_expert - t_after_vlm) * 1000.0
            total_model_ms = (t_after_expert - t_model_start) * 1000.0

        raw_actions = raw_actions_t.cpu().numpy()
        denorm_actions = self.normalizer.denormalize_masked(
            raw_actions, dual_arm=dual_arm
        )
        tcp_targets = geometry.restore_tcp(denorm_actions)

        dexinf_body: dict[str, Any] = {
            "mode": mode,
            "robot": robot,
            "output": control,
            "tcp_frame": CONTACT_FRAME,
            "enable_cot": cot,
            "cot_generated_tokens": len(generated_ids),
            "checkpoint_step": 6000,
            "worker": 0,
            "step": current_action_step,
            "history_steps": list(history_steps or []),
            "history_frames_per_view": {v.name: len(v.history_rgbs) for v in views},
            "timings": {
                "vision_ms": vision_ms,
                "vlm_ms": vlm_ms,
                "action_expert_ms": action_expert_ms,
                "total_ms": total_model_ms,
                "prompt_tokens": len(prompt.ids),
                "generated_tokens": len(generated_ids),
                "memory_video_patches": len(prompt.vid_idx) * 4,
            },
        }

        if cot and cot_parsed is not None:
            dexinf_body["cot_text"] = cot_parsed["thinking"]
            dexinf_body["cot"] = cot_parsed["thinking"]
            dexinf_body["thinking"] = cot_parsed["thinking"]
            dexinf_body["answer"] = cot_parsed["answer"]
            dexinf_body["thinking_truncated"] = False
            dexinf_body["answer_truncated"] = False
            dexinf_body["boxes"] = cot_parsed["boxes"]
            dexinf_body["points"] = cot_parsed["points"]

        if control != "joint":
            rotation = "rpy" if franka_rpy else "rotation_vector"
            dexinf_body["eef_rotation_format"] = rotation
            dexinf_body["eef_action_rotation_format"] = rotation
            dexinf_body["state_space"] = state_space
            if state_space != "joint":
                dexinf_body["eef_state_rotation_format"] = rotation
            if robot == "arx5" and control == "tcp" and state_space == "eef":
                dexinf_body["eef_state_frame"] = ["eef_link", "eef_link"]

        if robot == "so101":
            dexinf_body["image_keys"] = list(robot_cameras(robot))
            dexinf_body["state_space"] = state_space
            dexinf_body["tcp_gripper_unit"] = "fraction"
            if state_space == "joint":
                dexinf_body["joint_units"] = joint_units
                dexinf_body["calibration_sha256"] = geometry.calibration_sha256

        if control == "joint" or include_joint_commands:
            t_ik = perf_counter()
            plan = geometry.plan_joint(tcp_targets)
            dexinf_body["timings"]["ik_ms"] = (perf_counter() - t_ik) * 1000.0
            dexinf_body["ik_hold_steps"] = plan.hold_steps
            dexinf_body["policy_steps"] = plan.policy_steps
            if control == "joint":
                primary_actions = plan.response
                dexinf_body["response"] = plan.response
                dexinf_body["tcp_targets"] = tcp_targets
            else:
                primary_actions = tcp_targets
                dexinf_body["response"] = tcp_targets
                dexinf_body["joint_commands"] = plan.response
            if so101_eef_joint:
                dexinf_body["output_mode"] = "joint"
                dexinf_body["server_side_ik"] = True
                dexinf_body["control_frequency"] = 30
            if include_ik_diagnostics:
                dexinf_body["ik"] = {
                    "hold_steps": plan.hold_steps,
                    "policy_steps": plan.policy_steps,
                    "policy_indices": plan.policy_indices,
                    "verified_errors": plan.verified_errors,
                    "command_tcp": plan.command_tcp,
                }
        elif control == "eef":
            primary_actions = geometry.restore(denorm_actions)
            dexinf_body["response"] = primary_actions
            dexinf_body["eef_frame"] = geometry.eef_frame()
            dexinf_body["reference"] = "each_arm_base"
            if include_ik_diagnostics:
                dexinf_body["tcp_targets"] = tcp_targets
        else:
            primary_actions = tcp_targets
            dexinf_body["response"] = tcp_targets

        if include_ik_diagnostics:
            dexinf_body["tcp_anchor"] = geometry.tcp_anchor()
            dexinf_body["tcp_delta"] = [
                row[7:14] + (row[21:28] if dual_arm else []) for row in denorm_actions
            ]

        if include_history_diagnostics:
            steps_used = list(history_steps or [])
            dexinf_body["history_ages_s"] = [
                float(current_action_step - s) / float(HISTORY_HZ) for s in steps_used
            ]
            dexinf_body["history_pixel_sha256"] = {
                v.name: [
                    hashlib.sha256(np.ascontiguousarray(img).tobytes()).hexdigest()
                    for img in v.history_rgbs
                ]
                for v in views
            }
            if robot == "nexarm":
                dexinf_body["current_pixel_sha256"] = {
                    v.name: hashlib.sha256(
                        np.ascontiguousarray(v.current_rgb).tobytes()
                    ).hexdigest()
                    for v in views
                }

        dexinf_body["timings"]["worker_ms"] = (perf_counter() - t_start) * 1000.0
        actions_arr = np.asarray(primary_actions, dtype=np.float32)

        return {
            "actions": actions_arr,
            "dexinf": dexinf_body,
            "cot": cot_parsed,
            "timings": dexinf_body["timings"],
        }
