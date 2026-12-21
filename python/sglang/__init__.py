"""SGLang public API."""

import platform as _platform
import sys as _sys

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
_LAZY_LANG_EXPORTS = {
    "Runtime": ("sglang.lang.api", "Runtime"),
    "assistant": ("sglang.lang.api", "assistant"),
    "assistant_begin": ("sglang.lang.api", "assistant_begin"),
    "assistant_end": ("sglang.lang.api", "assistant_end"),
    "flush_cache": ("sglang.lang.api", "flush_cache"),
    "function": ("sglang.lang.api", "function"),
    "gen": ("sglang.lang.api", "gen"),
    "gen_int": ("sglang.lang.api", "gen_int"),
    "gen_string": ("sglang.lang.api", "gen_string"),
    "get_server_info": ("sglang.lang.api", "get_server_info"),
    "image": ("sglang.lang.api", "image"),
    "select": ("sglang.lang.api", "select"),
    "separate_reasoning": ("sglang.lang.api", "separate_reasoning"),
    "set_default_backend": ("sglang.lang.api", "set_default_backend"),
    "system": ("sglang.lang.api", "system"),
    "system_begin": ("sglang.lang.api", "system_begin"),
    "system_end": ("sglang.lang.api", "system_end"),
    "user": ("sglang.lang.api", "user"),
    "user_begin": ("sglang.lang.api", "user_begin"),
    "user_end": ("sglang.lang.api", "user_end"),
    "video": ("sglang.lang.api", "video"),
    "RuntimeEndpoint": ("sglang.lang.backend.runtime_endpoint", "RuntimeEndpoint"),
    "greedy_token_selection": ("sglang.lang.choices", "greedy_token_selection"),
    "token_length_normalized": ("sglang.lang.choices", "token_length_normalized"),
    "unconditional_likelihood_normalized": (
        "sglang.lang.choices",
        "unconditional_likelihood_normalized",
    ),
    "global_config": ("sglang.lang.global_config", "global_config"),
}


def __getattr__(name: str):
    spec = _LAZY_LANG_EXPORTS.get(name)
    if spec is not None:
        import importlib

        mod_name, attr_name = spec
        value = getattr(importlib.import_module(mod_name), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(_LAZY_LANG_EXPORTS))
from sglang.version import __version__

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
