# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1 FP8 DSpark draft prefix attention Stage 1 (GQA16, D=128, gfx950)."""

from .gfx950 import _run_compiled, compile_stage1
from .host import VARIANTS, can_serve, choose_splits, draft_prefix_stage1, draft_prefix_stage2
from .reference import reference_draft_prefix_stage1
from .stage2 import compile_stage2_combine

__all__ = [
    "VARIANTS",
    "_run_compiled",
    "can_serve",
    "choose_splits",
    "compile_stage1",
    "compile_stage2_combine",
    "draft_prefix_stage1",
    "draft_prefix_stage2",
    "reference_draft_prefix_stage1",
]
