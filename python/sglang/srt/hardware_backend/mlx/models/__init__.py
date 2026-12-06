# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Model implementations vendored into the MLX backend.

mlx-lm builds every model by importing ``mlx_lm.models.<model_type>``.  An
architecture it does not ship yet can still be loaded, without editing
site-packages or taking a ``model_file`` copy of the checkpoint, by
registering this package's module under that import name first — which is
what :func:`install_vendored_model_architectures` does.  The MLX runner
calls it once, right before ``mlx_lm.load``.

Keep the vendored files importable with only ``mlx`` / ``mlx_lm`` imports:
they are ports of the architecture, not SGLang integration points.
"""

from __future__ import annotations

import importlib
import sys

# model_type in config.json -> this package's module implementing it.
VENDORED_MODEL_ARCHITECTURES: dict[str, str] = {
    "minicpm5_moe": "sglang.srt.hardware_backend.mlx.models.minicpm5_moe_mlx",
}

__all__ = [
    "VENDORED_MODEL_ARCHITECTURES",
    "install_vendored_model_architectures",
]


def install_vendored_model_architectures(
    model_type: str | None = None,
) -> tuple[str, ...]:
    """Register vendored architectures under ``mlx_lm.models``.

    ``model_type`` limits the work to the architecture the checkpoint
    declares, so a load never pays for (or depends on) an unrelated port.
    Returns the model types newly registered by this call (empty when
    already registered, skipped, or on repeat calls).  Importing a port is
    deferred until then, so the package stays importable on hosts without
    mlx-lm.
    """
    installed: list[str] = []
    for vendored_type, module_name in VENDORED_MODEL_ARCHITECTURES.items():
        if model_type is not None and vendored_type != model_type:
            continue
        target = f"mlx_lm.models.{vendored_type}"
        if target in sys.modules:
            continue
        module = importlib.import_module(module_name)
        sys.modules[target] = module
        installed.append(vendored_type)
    return tuple(installed)
