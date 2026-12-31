"""Fallbacks for symbols absent from the process records."""

from __future__ import annotations

from sglang.srt.live_update.lifecycle import Stage


def default_stage(path: str) -> Stage | None:
    """Try the exact package-relative path, then its parents, nearest first.

    Return None if no rule matches. An unknown stage cannot justify a live swap.
    """
    raise NotImplementedError


def unobserved_stage(path: str, name: str) -> Stage | None:
    """Infer a stage only when no process observed the qualified name.

    Account for initialization and forward methods that differ from their file's
    default. Leave the stage unknown if neither name nor path resolves it.
    """
    raise NotImplementedError
