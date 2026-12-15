# SPDX-License-Identifier: Apache-2.0

import torch

from sglang.srt.environ import envs
from sglang.srt.utils import (
    is_gfx95_supported,
    is_gfx942_supported,
    is_gfx1250_supported,
    is_hip,
)


def _any_visible_gfx1201() -> bool:
    return any(
        torch.cuda.get_device_properties(i).gcnArchName.split(":")[0] == "gfx1201"
        for i in range(torch.cuda.device_count())
    )


USE_AITER = envs.SGLANG_USE_AITER.get() and is_hip()
USE_AITER_GFX942 = USE_AITER and is_gfx942_supported()
USE_AITER_GFX95 = USE_AITER and is_gfx95_supported()
# Gates only the FlyDSL import: the attention backend checks each call's query
# device, since workers pick their GPU with set_device and device 0 may differ.
USE_AITER_GFX1201 = USE_AITER and _any_visible_gfx1201()
USE_AITER_GFX1250 = USE_AITER and is_gfx1250_supported()
