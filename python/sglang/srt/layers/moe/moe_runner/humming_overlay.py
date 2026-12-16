"""Header overlay for humming's JIT GEMM kernels on the DeepSeek-V4.1 SM90 path.

humming JIT-compiles its kernels from the CUDA headers in ``humming/include``. The directory
``humming_overlay_headers/<name>`` holds modified copies of a few of those headers for one
humming-kernels release; installing an overlay puts it in front of humming's include path, so
``#include <humming/...>`` resolves to the copy when one exists, and adds the overlay's content
hash to humming's JIT cache key, so overlay and stock kernels never share a cache entry.

The overlay keeps the GEMM math: outputs are bitwise identical to the release's stock headers.
  * v0_1_18_narrow (every role):
    - mma/wgmma.cuh + kernel/humming.cuh: an indexed-MoE m-block issues the narrowest m64n{8g} k32
      covering its valid rows (block_m 16 / 32, and 48 / 64 tiles with one warpgroup along M), so
      an expert's last, partly filled m-block issues no tensor work for its padding rows;
    - K-tail skip (kernel/humming.cuh + memory/g2s_pipeline.cuh + memory/g2s_loader/loader_b.cuh +
      memory/g2s_loader/loader_bs.cuh): when K is padded past the last k32 slab (TP8 w2: K 288 -> 320),
      that all-padding slab's wgmma is not issued and (on non-TMA, non-warp-spec paths) its weight/scale
      HBM loads are elided too (its activations are zero-filled, its weights zero).
"""

from __future__ import annotations

import glob
import hashlib
import logging
import os
from typing import Optional

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

OVERLAY_ROOT = os.path.join(os.path.dirname(__file__), "humming_overlay_headers")
# humming-kernels version -> overlay directory (copies of that release's headers).
OVERLAY_DIRS = {"0.1.18": "v0_1_18_narrow"}
V25_SURGEON_OVERLAY_DIRS = {"0.1.18": "v0_1_18_h20_v25"}

_installed: Optional[str] = None
_install_attempted = False


def installed_overlay() -> Optional[str]:
    """The installed overlay's directory name under OVERLAY_ROOT, None for stock headers."""
    return _installed


def overlay_dir_for(humming_version: str) -> Optional[str]:
    if envs.SGLANG_OPT_DSV41_H20_HUMMING_SURGEON_V25.get():
        name = V25_SURGEON_OVERLAY_DIRS.get(humming_version)
        if name is not None:
            return os.path.join(OVERLAY_ROOT, name)
    name = OVERLAY_DIRS.get(humming_version)
    return None if name is None else os.path.join(OVERLAY_ROOT, name)


def overlay_is_of_release(name: str, humming_version: str) -> bool:
    """Overlay headers are copies of one release's; another release cannot build them."""
    return name in (
        OVERLAY_DIRS.get(humming_version),
        V25_SURGEON_OVERLAY_DIRS.get(humming_version),
    )


def overlay_digest(path: str) -> str:
    md5 = hashlib.md5()
    for filename in sorted(
        glob.glob(os.path.join(path, "**", "*.cuh"), recursive=True)
    ):
        md5.update(os.path.relpath(filename, path).encode())
        with open(filename, "rb") as f:
            md5.update(f.read())
    return md5.hexdigest()


def install_include_overlay(compiler_cls, path: str) -> None:
    """Prepend ``path`` to ``compiler_cls``'s include dirs and key its JIT cache on the overlay."""
    digest = overlay_digest(path)
    base_include_dirs = compiler_cls.include_dirs
    base_header_stamp = compiler_cls.cuh_last_update_time
    compiler_cls.include_dirs = staticmethod(lambda: [path, *base_include_dirs()])
    compiler_cls.cuh_last_update_time = staticmethod(
        lambda: f"{base_header_stamp()}$$sglang-overlay:{digest}"
    )


def install_sm90_overlay() -> None:
    """Install the overlay once per process.

    Must run before the first humming kernel of the process is built (the MoE weight
    preparation calls it first); kernels built earlier keep the stock headers."""
    global _installed, _install_attempted
    if _install_attempted:
        return
    _install_attempted = True

    import humming
    from humming.jit.compiler import Compiler

    path = overlay_dir_for(humming.__version__)
    if path is None:
        logger.warning(
            f"No humming SM90 header overlay for humming-kernels {humming.__version__} "
            f"(have {sorted(OVERLAY_DIRS)}); stock headers and heuristic tiles"
        )
        return
    install_include_overlay(Compiler, path)
    _installed = os.path.basename(path)
    logger.info(f"humming header overlay installed: {path}")
