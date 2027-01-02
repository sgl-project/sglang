# SPDX-License-Identifier: Apache-2.0
"""Pass order for Pillow's separable image resize."""

from packaging.version import Version
from PIL import __version__ as pillow_version

PILLOW_VERSION = Version(pillow_version).release[:2]


def pillow_vertical_first(in_h: int, in_w: int, out_h: int, out_w: int) -> bool:
    # Each pass rounds to uint8. Match ImagingResampleInner in Pillow 13
    # and Image.resize's tall-image shortcut in Pillow 12.2 and 12.3.
    if out_h >= in_h:
        return False
    if PILLOW_VERSION >= (13, 0):
        return in_h - out_h > 2 * (in_w - out_w)
    return PILLOW_VERSION >= (12, 2) and in_h > 100 * in_w
