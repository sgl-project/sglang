"""SGLang public API."""

import platform as _platform
import sys as _sys
from importlib import import_module as _import_module
from typing import TYPE_CHECKING

from sglang.srt.debug_utils.rocprofiler_register import torch_built_with_hip as _is_hip

# sglang.srt.environ must run before anything imports torch or FlashInfer:
# those claim these cache dirs early, and the first value set is the one that
# sticks. Safe here -- environ has no heavy dependency (no torch).
from sglang.srt.environ import (
    keep_triton_blackwell_ptxas as _keep_triton_blackwell_ptxas,
)
from sglang.srt.environ import (
    redirect_third_party_caches as _redirect_third_party_caches,
)

_redirect_third_party_caches()
_keep_triton_blackwell_ptxas()

from sglang._logging_once import install_logging_once as _install_logging_once

_install_logging_once()

if _is_hip():
    from sglang.srt.debug_utils.rocprofiler_register import (
        clear_inherited_rocprofiler_registration as _clear_inherited_rocprofiler_registration,
    )

    _clear_inherited_rocprofiler_registration()

if _sys.platform == "darwin" and _platform.machine() == "arm64":
    from sglang._platform_stubs import install_platform_stubs as _install_platform_stubs

    _install_platform_stubs()

from sglang._lazy_import import LazyImport
from sglang.version import __version__

if TYPE_CHECKING:
    from sglang.lang.api import (
        Runtime,
        assistant,
        assistant_begin,
        assistant_end,
        flush_cache,
        function,
        gen,
        gen_int,
        gen_string,
        get_server_info,
        image,
        select,
        separate_reasoning,
        set_default_backend,
        system,
        system_begin,
        system_end,
        user,
        user_begin,
        user_end,
        video,
    )
    from sglang.lang.backend.runtime_endpoint import RuntimeEndpoint
    from sglang.lang.choices import (
        greedy_token_selection,
        token_length_normalized,
        unconditional_likelihood_normalized,
    )
    from sglang.lang.global_config import global_config

# Lazy backend clients
Anthropic = LazyImport("sglang.lang.backend.anthropic", "Anthropic")
Crusoe = LazyImport("sglang.lang.backend.crusoe", "Crusoe")
LiteLLM = LazyImport("sglang.lang.backend.litellm", "LiteLLM")
OpenAI = LazyImport("sglang.lang.backend.openai", "OpenAI")
VertexAI = LazyImport("sglang.lang.backend.vertexai", "VertexAI")

# Runtime API
ServerArgs = LazyImport("sglang.srt.server_args", "ServerArgs")
Engine = LazyImport("sglang.srt.entrypoints.engine", "Engine")

__all__ = [
    "Anthropic",
    "Crusoe",
    "Engine",
    "LiteLLM",
    "OpenAI",
    "Runtime",
    "RuntimeEndpoint",
    "ServerArgs",
    "VertexAI",
    "__version__",
    "assistant",
    "assistant_begin",
    "assistant_end",
    "flush_cache",
    "function",
    "gen",
    "gen_int",
    "gen_string",
    "get_server_info",
    "global_config",
    "greedy_token_selection",
    "image",
    "select",
    "separate_reasoning",
    "set_default_backend",
    "system",
    "system_begin",
    "system_end",
    "token_length_normalized",
    "unconditional_likelihood_normalized",
    "user",
    "user_begin",
    "user_end",
    "video",
]


# The modules of the frontend language, other than sglang.lang.api, by public name
_FRONTEND_MODULES = {
    "RuntimeEndpoint": "backend.runtime_endpoint",
    "global_config": "global_config",
    "greedy_token_selection": "choices",
    "token_length_normalized": "choices",
    "unconditional_likelihood_normalized": "choices",
}


def __getattr__(name: str):
    """Import the frontend language on first use, as a server does without it."""
    if name not in __all__ and name not in ("lang", "utils"):
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module = _import_module(f"sglang.lang.{_FRONTEND_MODULES.get(name, 'api')}")
    # sglang.lang.backend.runtime_endpoint works after a plain `import sglang`.
    _import_module("sglang.lang.backend.runtime_endpoint")
    if name in __all__:
        globals()[name] = getattr(module, name)
    return globals()[name]


def __dir__() -> list[str]:
    return sorted({*globals(), *__all__})
