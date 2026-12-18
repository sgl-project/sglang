"""Shared helpers for base and extra test modules."""

from types import SimpleNamespace


def _model_config(hf_config, stated):
    return SimpleNamespace(
        hf_config=hf_config,
        is_hybrid_swa=True,
        sliding_window_size=stated,
        attention_chunk_size=None,
    )
