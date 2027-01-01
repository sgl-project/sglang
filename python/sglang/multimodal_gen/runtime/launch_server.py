# SPDX-License-Identifier: Apache-2.0
"""Deprecated compatibility shim for ``runtime.entrypoints.launch_server``.

``launch_pool_disagg_server`` was previously documented under
``sglang.multimodal_gen.runtime.launch_server``. Import from
``sglang.multimodal_gen.runtime.entrypoints.launch_server`` instead.
"""

import warnings

__all__ = ["launch_pool_disagg_server"]


def __getattr__(name: str):
    if name == "launch_pool_disagg_server":
        from sglang.multimodal_gen.runtime.entrypoints.launch_server import (
            launch_pool_disagg_server,
        )

        warnings.warn(
            "Importing 'launch_pool_disagg_server' from "
            "'sglang.multimodal_gen.runtime.launch_server' is deprecated; "
            "import it from "
            "'sglang.multimodal_gen.runtime.entrypoints.launch_server' instead.",
            DeprecationWarning,
            stacklevel=2,
        )
        return launch_pool_disagg_server
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return list(__all__)
