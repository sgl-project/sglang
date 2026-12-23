# SPDX-License-Identifier: Apache-2.0
"""Compatibility alias for ``runtime.loader.weights.overlay``.

This module moved to ``runtime/loader/weights/overlay.py``, but the custom
``_overlay/materialize.py`` scripts in pinned Hugging Face overlay repos
(SANA-WM, LTX-2.3, JoyAI-Echo, Hy-Nomas) still import these helpers from
here. Keep it until every pinned overlay revision imports the new path.
"""

from sglang.multimodal_gen.runtime.loader.weights.overlay import (
    _copytree_link_or_copy,
    _ensure_dir,
    _link_or_copy_file,
)

__all__ = ["_copytree_link_or_copy", "_ensure_dir", "_link_or_copy_file"]
