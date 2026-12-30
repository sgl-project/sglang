"""Development tools for a compatible SGLang lifecycle contract."""

from pathlib import Path

import sglang
from sglang.srt.live_update.lifecycle import API_VERSION

if API_VERSION != 3:
    raise RuntimeError("sglang-live-update requires SGLang Live Update API version 3")


def package_root() -> Path:
    return Path(sglang.__file__).resolve().parent
