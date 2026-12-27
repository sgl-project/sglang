# SPDX-License-Identifier: Apache-2.0

import importlib

_LAZY_EXPORTS = {
    "DM1FlashPolicy": (
        "sglang.multimodal_gen.runtime.models.vlas.dm1_flash_policy",
        "DM1FlashPolicy",
    ),
    "LingbotVlaV2Policy": (
        "sglang.multimodal_gen.runtime.models.vlas.lingbot_vla_v2_policy",
        "LingbotVlaV2Policy",
    ),
    "Pi05PolicyModel": (
        "sglang.multimodal_gen.runtime.models.vlas.pi05_policy",
        "Pi05PolicyModel",
    ),
}

__all__ = list(_LAZY_EXPORTS)


def __getattr__(name: str):
    if name in _LAZY_EXPORTS:
        module_name, attr = _LAZY_EXPORTS[name]
        return importlib.import_module(module_name).__dict__[attr]
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
