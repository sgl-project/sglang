"""The half of a multimodal model an EPD role builds and reads: encoder-only gets the
vision tower and projector, language-only (and language-model-only) the rest."""

from __future__ import annotations

import enum
import json
import logging
import os
import threading
from typing import Iterable, Iterator, List, Optional, Tuple

import msgspec
import torch
from torch import nn

from sglang.srt.utils.log_utils import log_info_on_rank0

logger = logging.getLogger(__name__)


class EncoderSplit(msgspec.Struct, frozen=True):
    """The vision encoder half of a multimodal model, declared as ``encoder_split``."""

    # Raw checkpoint tensor names, before any HF-to-SGLang name mapping.
    checkpoint_prefixes: Tuple[str, ...]
    # Parameter names in the built model.
    module_prefixes: Tuple[str, ...]


class Role(enum.Enum):
    FULL = "colocated"
    ENCODER = "encoder-only"
    LANGUAGE = "language-only"


def server_role(config) -> Role:
    if getattr(config, "encoder_only", False):
        return Role.ENCODER
    if getattr(config, "language_only", False) or getattr(
        config, "language_model_only", False
    ):
        return Role.LANGUAGE
    return Role.FULL


def builds_encoder(config) -> bool:
    return server_role(config) is not Role.LANGUAGE


def builds_language_model(config) -> bool:
    return server_role(config) is not Role.ENCODER


class CheckpointFilter:
    """Selects the checkpoint tensors a role reads, and counts what it skips."""

    def __init__(self, split: EncoderSplit, role: Role):
        self.split = split
        self.role = role
        self.kept = 0
        self.skipped = 0
        self.files_read = 0
        self.files_total = 0
        self._lock = threading.Lock()

    def keeps(self, name: str) -> bool:
        return name.startswith(self.split.checkpoint_prefixes) == (
            self.role is Role.ENCODER
        )

    def __call__(self, name: str) -> bool:
        keep = self.keeps(name)
        # Multi-threaded loaders call this from worker threads.
        with self._lock:
            if keep:
                self.kept += 1
            else:
                self.skipped += 1
        return keep

    def files_to_read(self, index_path: str) -> List[str]:
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]
        return sorted({file for name, file in weight_map.items() if self.keeps(name)})

    def filter_files(
        self, files: List[str], hf_folder: str, index_file: Optional[str]
    ) -> List[str]:
        """Drop checkpoint files that hold no tensor this role reads."""
        self.files_read = self.files_total = len(files)
        index_path = os.path.join(hf_folder, index_file) if index_file else None
        if index_path is None or not os.path.isfile(index_path):
            return files
        with open(index_path) as f:
            weight_map = json.load(f)["weight_map"]
        needed = {file for name, file in weight_map.items() if self.keeps(name)}
        indexed = set(weight_map.values())
        kept = [
            f
            for f in files
            if os.path.relpath(f, hf_folder) in needed
            or os.path.relpath(f, hf_folder) not in indexed
        ]
        self.files_read = len(kept)
        return kept

    def wrap(
        self, weights: Iterable[Tuple[str, torch.Tensor]], *, filtered: bool
    ) -> Iterator[Tuple[str, torch.Tensor]]:
        """Yield the kept tensors; ``filtered`` iterators already applied ``self``."""
        for name, tensor in weights:
            if filtered or self(name):
                yield name, tensor
        other = "language" if self.role is Role.ENCODER else "vision"
        log_info_on_rank0(
            logger,
            f"{self.role.value}: loaded {self.kept} checkpoint tensors and skipped "
            f"{self.skipped} {other} tensors, reading {self.files_read} of "
            f"{self.files_total} checkpoint files",
        )


def checkpoint_filter(model: nn.Module, config) -> Optional[CheckpointFilter]:
    split = getattr(model, "encoder_split", None)
    role = server_role(config)
    if split is None or role is Role.FULL:
        return None
    return CheckpointFilter(split, role)


def check_built_modules(model: nn.Module, config) -> None:
    """Refuse a model that built the half of itself its role does not run."""
    split = getattr(model, "encoder_split", None)
    role = server_role(config)
    if split is None or role is Role.FULL:
        return
    vision, language = [], []
    for name, param in model.named_parameters():
        bucket = vision if name.startswith(split.module_prefixes) else language
        bucket.append((name, param.numel() * param.element_size()))
    wrong = vision if role is Role.LANGUAGE else language
    if wrong:
        raise RuntimeError(
            f"A {role.value} server built {len(wrong)} parameters it does not "
            f"run, e.g. {[name for name, _ in wrong[:3]]}"
        )
    built = language if role is Role.LANGUAGE else vision
    log_info_on_rank0(
        logger,
        f"{role.value}: built {len(built)} parameters "
        f"({sum(size for _, size in built) / (1 << 30):.2f} GiB), "
        f"none of the {'vision encoder' if role is Role.LANGUAGE else 'language model'}",
    )
