"""The plugin's Kimi K3.1 modules of this server's line.

sgl-nvidia-mega may keep one K3.1 package per line and pick it by the attention DCP size
(its ``kimi_k31/dcp_dispatch.py``); the bindings import the plugin's step types from the
package that built the megakernel.
"""

from __future__ import annotations

import functools
import importlib
from types import ModuleType

_ONE_PACKAGE = "sgl_nvidia_mega.kimi_k31"


@functools.cache
def k31_module(name: str) -> ModuleType:
    """The plugin module ``name`` (relative to its K3.1 package) of this server's line.
    Call after the parallel state is published: the line depends on the DCP size, and the
    first answer is kept for the process."""
    # optional plugin: imported only when the megakernel is installed
    try:
        from sgl_nvidia_mega.kimi_k31.dcp_dispatch import line_package
    except ImportError:  # a plugin with one K3.1 package
        package = _ONE_PACKAGE
    else:
        package = line_package()
    return importlib.import_module(f"{package}.{name}")
