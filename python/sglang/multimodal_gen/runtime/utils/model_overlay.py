# SPDX-License-Identifier: Apache-2.0
"""Old name of sglang.multimodal_gen.runtime.loader.weights.overlay.

No caller here; the custom materializers (_overlay/materialize.py) of the overlay
revisions pinned in BUILTIN_MODEL_OVERLAY_REGISTRY import this name.
"""

import sys

from sglang.multimodal_gen.runtime.loader.weights import overlay

sys.modules[__name__] = overlay
