# Copyright 2023-2024 SGLang Team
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
"""Server argument construction, resolution, CLI registration, and network ports."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import functools
import importlib
import logging
import sys
import tempfile
import uuid
from typing import Any, NoReturn

import msgspec

from sglang.srt.arg_groups.arg_utils import (
    add_cli_args_from_dataclass,
    is_record,
    record_fields,
)
from sglang.srt.arg_groups.argparse_actions import (
    DeprecatedAction,
    DeprecatedAliasStoreAction,
    print_deprecated_warning,
)
from sglang.srt.arg_groups.choices import reject_removed_choice
from sglang.srt.arg_groups.model_override_base import (
    ep_joiner_of,
    ep_offset_joiner_of,
    model_config_of,
    resolving_view,
)
from sglang.srt.arg_groups.overrides import (
    resolution_result,
)
from sglang.srt.arg_groups.validation_hook import (
    validate_mps_model_config,
    validate_standard_mps_server_args,
)
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.mlx.runtime import use_mlx
from sglang.srt.hardware_backend.mps.runtime import validate_mps_runtime
from sglang.srt.runtime_context import (
    attn_dp_enabled_of,
    get_platform,
    num_dp_ranks_of,
    publish,
)
from sglang.srt.sampling.watermarking.redaction import (
    WATERMARK_SECRET_FIELD_NAMES,
    redact_watermark_command_line,
    redact_watermark_secrets,
)
from sglang.srt.speculative.decoupled_spec_io import DecoupledSpecIpcConfig
from sglang.srt.utils.common import redact_url_credentials
from sglang.srt.utils.network import (
    NetworkAddress,
    get_free_port_below_ephemeral,
    wait_port_available,
)

logger = logging.getLogger(__name__)


def _reasoning_parser_choices():
    # Importing the registry here costs seconds in every process that parses
    # arguments; a plugin that registered a parser has already imported it.
    module = sys.modules.get("sglang.srt.parser.reasoning_parser")
    if module is not None:
        return list(module.ReasoningParser.DetectorMap)
    from sglang.srt.parser.reasoning_parser_names import REASONING_PARSER_NAMES

    return list(REASONING_PARSER_NAMES)


def _tool_call_parser_choices():
    module = sys.modules.get("sglang.srt.function_call.function_call_parser")
    if module is not None:
        return list(module.FunctionCallParser.ToolCallParserEnum)
    from sglang.srt.function_call.parser_names import TOOL_CALL_PARSER_NAMES

    return list(TOOL_CALL_PARSER_NAMES)


def _real_kv_hash_modes():
    # Lazy: this pulls the whole sglang.kernels package (~2 s) into every
    # process that imports server_args, most of which never use it.
    from sglang.kernels.ops.kv_canary.consts import RealKvHashMode

    return list(RealKvHashMode)


# Public choice lists and plugin registration helpers.
from sglang.srt.arg_groups.choices import (  # noqa: F401
    ATTENTION_BACKEND_CHOICES,
    CHUNKED_PREFIX_CACHE_SUPPORTED_ATTENTION_BACKENDS,
    DETERMINISTIC_ATTENTION_BACKEND_CHOICES,
    DISAGG_TRANSFER_BACKEND_CHOICES,
    DRAFT_ATTENTION_BACKEND_CHOICES,
    FP4_GEMM_RUNNER_BACKEND_CHOICES,
    FP8_GEMM_RUNNER_BACKEND_CHOICES,
    GRAMMAR_BACKEND_CHOICES,
    LINEAR_ATTN_KERNEL_BACKEND_CHOICES,
    LOAD_FORMAT_CHOICES,
    LORA_BACKEND_CHOICES,
    MOE_RUNNER_BACKEND_CHOICES,
    MXFP8_MOE_RUNNER_BACKEND_CHOICES,
    QUANTIZATION_CHOICES,
    RADIX_EVICTION_POLICY_CHOICES,
    RADIX_SUPPORTED_DETERMINISTIC_ATTENTION_BACKEND,
    RL_ON_POLICY_TARGET_CHOICES,
    SAMPLING_BACKEND_CHOICES,
    add_attention_backend_choices,
    add_chunked_prefix_cache_attention_backend,
    add_deterministic_attention_backend_choices,
    add_disagg_transfer_backend_choices,
    add_draft_attention_backend_choices,
    add_fp4_gemm_runner_backend_choices,
    add_fp8_gemm_runner_backend_choices,
    add_grammar_backend_choices,
    add_linear_attn_kernel_backend_choices,
    add_load_format_choices,
    add_moe_runner_backend_choices,
    add_mxfp8_moe_runner_backend_choices,
    add_quantization_method_choices,
    add_radix_eviction_policy_choices,
    add_radix_supported_deterministic_attention_backend_choices,
    add_rl_on_policy_target_choices,
)
from sglang.srt.arg_groups.fields import collect_input_fields
from sglang.srt.arg_groups.fields.device import (
    Device,
)
from sglang.srt.arg_groups.fields.disagg import (
    Disagg,
)
from sglang.srt.arg_groups.fields.exec_ import (
    ExecComm,
    ExecDeterministic,
    ExecDllm,
    ExecFeatures,
    ExecGraph,
    ExecKernel,
    ExecMamba,
    ExecMoe,
    ExecOffload,
    ExecOverlap,
)
from sglang.srt.arg_groups.fields.lora import (
    Lora,
)
from sglang.srt.arg_groups.fields.memory import (
    Memory,
)
from sglang.srt.arg_groups.fields.mm import (
    Mm,
)
from sglang.srt.arg_groups.fields.model import (
    Model,
)
from sglang.srt.arg_groups.fields.observability import (
    Observability,
)
from sglang.srt.arg_groups.fields.parallel import (
    Parallel,
)
from sglang.srt.arg_groups.fields.schedule import (
    Schedule,
)
from sglang.srt.arg_groups.fields.serving import (
    Serving,
)
from sglang.srt.arg_groups.fields.spec import (
    Spec,
)
from sglang.srt.configs.unlimited_ocr_v2 import UocrDocumentConfig

# Re-exported like the imports above, but resolved on first use: importing them
# eagerly is what the choices helpers avoid, and most processes never read them.
_LAZY_REEXPORTS = {
    "FunctionCallParser": "sglang.srt.function_call.function_call_parser",
    "ReasoningParser": "sglang.srt.parser.reasoning_parser",
    "RealKvHashMode": "sglang.kernels.ops.kv_canary.consts",
}


def __getattr__(name: str) -> Any:
    module_name = _LAZY_REEXPORTS.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(importlib.import_module(module_name), name)
    globals()[name] = value
    return value


def _plain(value: Any) -> Any:
    """Convert nested Structs and dataclasses to dicts, copying all values."""
    if not isinstance(value, type) and is_record(value):
        return {
            field.name: _plain(getattr(value, field.name))
            for field in record_fields(type(value))
        }
    if isinstance(value, tuple) and hasattr(value, "_fields"):  # namedtuple
        return type(value)(*(_plain(item) for item in value))
    if isinstance(value, (list, tuple)):
        return type(value)(_plain(item) for item in value)
    if isinstance(value, dict):
        return type(value)((_plain(k), _plain(v)) for k, v in value.items())
    return copy.deepcopy(value)


# CLI flags removed in SGLang 1.0, each with what to pass instead. They stay
# registered only to stop a launch that still passes one with that message.
REMOVED_FLAGS = {
    "--disable-cuda-graph": "use --disable-decode-cuda-graph "
    "--disable-prefill-cuda-graph",
    "--enable-dp-attention": "use --attn-dp-size <N> instead of "
    "--dp-size <N> --enable-dp-attention",
    "--monokernel-backend": "use --enable-amd-monokernel instead of "
    "--monokernel-backend amd, and --enable-megakernel instead of "
    "--monokernel-backend msa",
    "--enable-nvidia-megakernel": "use --enable-megakernel",
    "--enable-flashinfer-allreduce-fusion": "use "
    "--flashinfer-allreduce-fusion-backend auto",
    "--disable-fast-image-processor": "use --image-processor-backend pil",
    "--disable-outlines-disk-cache": "it had no effect, drop it",
    "--show-time-cost": "it had no effect, drop it",
    "--triton-attention-reduce-in-fp32": "it had no effect, drop it",
}


# Keywords renamed with their CLI flags, old -> new. The old CLI flags are
# registered in `add_cli_args`; the old flag and the old keyword both warn until
# they are removed in a future release.
RENAMED_KWARGS = {
    "max_loaded_loras": "max_host_loras",
    "max_loras_per_batch": "max_device_loras",
    "lora_eviction_policy": "device_lora_eviction_policy",
}


def translate_renamed_kwargs(kwargs: dict) -> None:
    """Move each keyword in `RENAMED_KWARGS` to its new name, in place, with a
    deprecation warning worded like the old CLI flag's."""
    for old_key, new_key in RENAMED_KWARGS.items():
        if old_key not in kwargs:
            continue
        if new_key in kwargs:
            raise TypeError(f"Pass only {new_key}; {old_key} is its deprecated name.")
        print_deprecated_warning(
            f"'{old_key}' is deprecated and will be removed in a future release. "
            f"Use '{new_key}' instead."
        )
        kwargs[new_key] = kwargs.pop(old_key)


def reject_removed_kwargs(server_args_class: type, kwargs: dict) -> None:
    """Stop on a keyword for a flag in `REMOVED_FLAGS` that is no longer a
    field, naming what to use, instead of the constructor's generic error."""
    for key in kwargs:
        flag = "--" + key.replace("_", "-")
        if flag in REMOVED_FLAGS and key not in server_args_class.__struct_fields__:
            raise TypeError(f"{key} was removed in SGLang 1.0; {REMOVED_FLAGS[flag]}.")


class ServerArgs:
    """Raw server configuration, sealed when resolution starts.

    Add fields to the matching namespace in ``arg_groups/fields/`` using
    ``A[T, help]`` or ``A[T, Arg(...)]``; see ``arg_utils.Arg`` for CLI metadata.
    Only dynamic choices, removed flags, and ``--config`` need manual
    registration in ``add_cli_args``. ``POSITIONAL_FIELD_ORDER`` preserves
    the positional constructor signature when these namespaces are assembled.
    """

    def __post_init__(self):
        """Leave construction unresolved; launchers and publishers call ``resolve_once``."""

    def resolve_once(self) -> None:
        """Resolve once, preserving declarations across pickling to child processes.

        Handlers are not idempotent over their own output. A failed resolution
        cannot be retried on the same record.
        """
        if getattr(self, "_resolution_finished", False):
            return
        if getattr(self, "_resolution_failed", False):
            raise RuntimeError(
                "resolution already failed on this ServerArgs; the handlers that "
                "ran left their writes on the record, and a second pass would "
                "read that partial output as fresh input. Build a new record "
                "from the corrected arguments."
            )
        from sglang.srt.arg_groups.pipeline import run_resolution_pipeline

        self._input_frozen = True

        try:
            # Validate Torch MPS before model resolution; MLX has its own gate.
            # Platform detection covers the usual omitted --device on macOS.
            if not use_mlx():
                requested_device = getattr(self, "device", None)
                explicitly_mps = (
                    requested_device is not None
                    and str(requested_device).split(":", 1)[0] == "mps"
                )
                if explicitly_mps or (
                    requested_device is None and get_platform().is_mps
                ):
                    validate_mps_runtime()

            run_resolution_pipeline(self)

            # Validate resolved arguments and checkpoint-derived constraints.
            cfg = resolving_view(self)
            if (
                cfg.device == "mps"
                and not use_mlx()
                and str(cfg.model_path).lower() not in ("none", "dummy")
            ):
                validate_standard_mps_server_args(self)
                lora_enabled = bool(cfg.enable_lora) or (
                    cfg.enable_lora is None and bool(cfg.lora_paths)
                )
                validate_mps_model_config(
                    model_config_of(self),
                    lora_enabled=lora_enabled,
                    attention_backend=cfg.attention_backend,
                    prefill_attention_backend=cfg.prefill_attention_backend,
                    decode_attention_backend=cfg.decode_attention_backend,
                )
        except BaseException:
            self._resolution_failed = True
            raise
        finally:
            self._input_frozen = False
        # Also mark the dummy/absent-model path, which returns early from the pipeline.
        self._resolution_finished = True

    @property
    def launch_command(self) -> str | None:
        """Original CLI arguments or Engine call, with secrets redacted."""
        return getattr(self, "_launch_command", None)

    def __repr__(self) -> str:
        hidden = {*WATERMARK_SECRET_FIELD_NAMES, *SERVER_ARGS_SECRET_FIELD_NAMES}

        def _shown(name: str) -> Any:
            value = getattr(self, name)
            if name in SERVER_ARGS_URL_FIELD_NAMES:
                return redact_url_credentials(value)
            return value

        values = ", ".join(
            f"{field.name}={_shown(field.name)!r}"
            for field in record_fields(type(self))
            if field.name not in hidden
        )
        return f"ServerArgs({values})"

    def resolved_dict(self) -> dict[str, Any]:
        """Serialize resolved field values, expanding nested records and excluding bookkeeping.

        One addition: `enable_dp_attention`, no longer a field, reports whether
        an attention-DP width was configured, for clients that still read it
        from `/server_info`. It reports the width rather than `attn_dp_enabled`,
        whose elastic scale-joiner arm is true at width one.
        """

        resolved = {
            field.name: _plain(resolution_result(self, field.name))
            for field in record_fields(type(self))
        }
        resolved["enable_dp_attention"] = resolving_view(self).attn_dp_size > 1
        return resolved

    LANGUAGE_MODEL_ONLY_ARCHITECTURES = (
        "DeepseekV4ForCausalLM",
        "Gemma4ForConditionalGeneration",
        "MuseGlimmerForConditionalGeneration",
        "Cosmos3ForConditionalGeneration",
        "Cosmos3EdgeForConditionalGeneration",
        "HYV4VLForConditionalGeneration",
        "Gemma4ForConditionalGeneration",
        "Qwen4ExpForConditionalGeneration",
        "HYV4FlashForConditionalGeneration",
        "KimiK3ForConditionalGeneration",
        "KimiK31ForConditionalGeneration",
        "MiniMaxM3SparseForConditionalGeneration",
        "Step5ForConditionalGeneration",
    )

    # The attention-backend allow-list is enforced via
    # --enable-page-major-kv-layout (implied by the unified pool in
    # handle_page_major_kv_layout); the model-family gate is enforced at pool
    # construction in mem_cache/kv_cache_configurator.py (_init_pools).

    def _unified_memory_pd_transfer_backends(self) -> set[str]:
        return {"mooncake", "nixl"}

    @staticmethod
    def add_cli_args(parser: argparse.ArgumentParser):

        add_cli_args_from_dataclass(parser, ServerArgs)

        # Keep the positive flag as store_true so existing YAML configs still
        # treat false as omission (auto). Both flags set the same tri-state field.
        parser.add_argument(
            "--no-enable-lean-attention",
            action="store_false",
            dest="enable_lean_attention",
            default=argparse.SUPPRESS,
            help="Always use standard Triton decode.",
        )

        # --- Fields with dynamic choices (computed at add_cli_args time) ---
        sampling_backend_choices = set(SAMPLING_BACKEND_CHOICES)
        if envs.SGLANG_KV_CANARY_ENABLE_TOKEN_ORACLE.get():
            sampling_backend_choices.add("token_oracle")
        parser.add_argument(
            "--sampling-backend",
            type=str,
            choices=sampling_backend_choices,
            default=_declared_default("sampling_backend"),
            help="Choose the kernels for sampling layers.",
        )

        reasoning_parser_choices = _reasoning_parser_choices()
        parser.add_argument(
            "--reasoning-parser",
            type=str,
            choices=["auto"] + reasoning_parser_choices,
            default=_declared_default("reasoning_parser"),
            help=f"Specify the parser for reasoning models. "
            f"Use 'auto' to detect from chat template or checkpoint metadata. "
            f"Options include: {reasoning_parser_choices}.",
        )
        tool_call_parser_choices = _tool_call_parser_choices()
        parser.add_argument(
            "--tool-call-parser",
            type=reject_removed_choice("tool_call_parser"),
            choices=["auto"] + tool_call_parser_choices,
            default=_declared_default("tool_call_parser"),
            help=f"Specify the parser for handling tool-call interactions. "
            f"Use 'auto' to detect from chat template or checkpoint metadata. "
            f"Options include: {tool_call_parser_choices}.",
        )
        parser.add_argument(
            "--kv-canary-real-data",
            type=str,
            default=_declared_default("kv_canary_real_data"),
            choices=[m.name.lower() for m in _real_kv_hash_modes()],
            help=(
                "Check the real KV-cache in the canary. "
                "'none' (default) disables the feature. "
                "'partial' checks the first 16 bytes of each real-KV slot. "
                "'all' checks the full real-KV slot."
            ),
        )

        # --- Configuration file support ---
        parser.add_argument(
            "--config",
            type=str,
            help="Read CLI options from a config file. Must be a YAML file with configuration options.",
        )

        for flag, replacement in REMOVED_FLAGS.items():
            parser.add_argument(
                flag,
                action=DeprecatedAction,
                nargs="?",
                default=argparse.SUPPRESS,
                error_message=f"{flag} was removed in SGLang 1.0; {replacement}.",
                help=argparse.SUPPRESS,
            )
        # `mamba_max_states_per_path` is `no_cli=True`; any cap still applies.
        parser.add_argument(
            "--mamba-max-states-per-path",
            action=DeprecatedAliasStoreAction,
            new_flag="--hybrid-cache-checkpoints-level 2",
            dest="mamba_max_states_per_path",
            type=int,
            default=None,
            help="Deprecated. Use --hybrid-cache-checkpoints-level 2 instead.",
        )
        parser.add_argument(
            "--kda-dwdp-size",
            action=DeprecatedAliasStoreAction,
            new_flag="--dense-dwdp-size",
            dest="dense_dwdp_size",
            type=int,
            default=argparse.SUPPRESS,
            help="Deprecated. Use --dense-dwdp-size instead.",
        )
        parser.add_argument(
            "--max-loaded-loras",
            action=DeprecatedAliasStoreAction,
            new_flag="--max-host-loras",
            dest="max_host_loras",
            type=int,
            default=argparse.SUPPRESS,
            help="Deprecated. Use --max-host-loras instead.",
        )
        parser.add_argument(
            "--max-loras-per-batch",
            action=DeprecatedAliasStoreAction,
            new_flag="--max-device-loras",
            dest="max_device_loras",
            type=int,
            default=argparse.SUPPRESS,
            help="Deprecated. Use --max-device-loras instead.",
        )
        parser.add_argument(
            "--lora-eviction-policy",
            action=DeprecatedAliasStoreAction,
            new_flag="--device-lora-eviction-policy",
            dest="device_lora_eviction_policy",
            type=str,
            choices=["lru", "fifo"],
            default=argparse.SUPPRESS,
            help="Deprecated. Use --device-lora-eviction-policy instead.",
        )

    @classmethod
    def from_cli_args(cls, args: argparse.Namespace):
        # Some dataclass fields (e.g. stat_loggers) intentionally have no CLI
        # surface and won't appear on the argparse Namespace. Skip them so the
        # dataclass default applies.
        attrs = [attr.name for attr in record_fields(cls) if hasattr(args, attr.name)]
        return cls(**{attr: getattr(args, attr) for attr in attrs})

    def get_tokenizer_worker_class(self):
        from sglang.srt.managers.tokenizer_manager import TokenizerManager

        return TokenizerManager

    def url(self, port: int | None = None):
        # With --ssl-port the TLS listener is beside a plaintext --port.
        scheme = "https" if self.ssl_certfile and self.ssl_port is None else "http"
        # When binding to all interfaces, use loopback for internal requests.
        host = self.host
        if not host or host == "0.0.0.0":
            host = "127.0.0.1"
        elif host == "::":
            host = "::1"
        return NetworkAddress(host, port if port is not None else self.port).to_url(
            scheme
        )

    @property
    def engine_info_bootstrap_url(self):
        return self.url(port=self.engine_info_bootstrap_port)

    def __setattr__(self, name, value):
        # Seal configuration fields, including underscore-prefixed ones, but allow bookkeeping.
        if not name.startswith("_") or name in _underscore_field_names():
            if getattr(self, "_input_frozen", False):
                raise AttributeError(
                    f"server_args.{name} assigned during resolution; the record "
                    "is the operator's input and resolution does not write it -- "
                    "declare the decision with declare_resolution(server_args, "
                    "source, **fields) so it carries a source and leaves the "
                    "input intact."
                )
            if getattr(self, "_resolution_finished", False):
                raise AttributeError(
                    f"server_args.{name} assigned after resolution; server_args is "
                    "read-only -- use get_context().override(source, ...) to change "
                    "resolved config; a value one runner owns travels as a "
                    "constructor argument."
                )
        # The Struct's own setter, spelled explicitly: this method is copied
        # into the class `defstruct` builds, so a zero-argument `super()` would
        # still close over the class it was written in. `object.__setattr__`
        # does not reach a Struct's fields at all.
        msgspec.Struct.__setattr__(self, name, value)

    def __reduce__(self):
        """Preserve resolution bookkeeping as well as Struct fields when pickling.

        Restore fields before bookkeeping so the write seal is re-armed last.
        """
        return (
            _rebuild_server_args,
            (type(self), msgspec.structs.asdict(self), dict(self.__dict__)),
        )

    def check_server_args(self):
        from sglang.srt.arg_groups.validation_hook import check_server_args

        check_server_args(self)


# Collect input fields only; field_order.py preserves positional argument order.


_INPUT_NAMESPACES = [
    Model,
    ExecDeterministic,
    ExecDllm,
    ExecOffload,
    ExecOverlap,
    Lora,
    Disagg,
    Spec,
    ExecMoe,
    ExecComm,
    ExecGraph,
    ExecMamba,
    ExecKernel,
    Observability,
    Device,
    Parallel,
    Memory,
    Schedule,
    ExecFeatures,
    Mm,
    UocrDocumentConfig,
    Serving,
]

_annotations, _defaults, _namespaces = collect_input_fields(_INPUT_NAMESPACES)
ServerArgs.__annotations__ = {**_annotations, **ServerArgs.__annotations__}
ServerArgs._NS_BY_FIELD = _namespaces
ServerArgs._NAMESPACES = _INPUT_NAMESPACES
# dict=True retains resolution bookkeeping and memoized values outside the fields.
ServerArgs = msgspec.defstruct(
    "ServerArgs",
    [
        (_name, _ann, _defaults[_name]) if _name in _defaults else (_name, _ann)
        for _name, _ann in ServerArgs.__annotations__.items()
    ],
    namespace={
        _k: _v
        for _k, _v in vars(ServerArgs).items()
        if _k not in ("__dict__", "__weakref__", "__annotations__")
    },
    dict=True,
)


# --------------------------------------------------------------------------
# Module-level ServerArgs helpers and runtime shims.
# --------------------------------------------------------------------------


def resolve_encoder_transfer_backend(
    backend: str, model_arch: str, tp_size: int
) -> str:
    if backend != "auto":
        return backend
    if (
        model_arch
        in ("KimiK3ForConditionalGeneration", "KimiK31ForConditionalGeneration")
        and tp_size > 1
    ):
        return "zmq_to_tokenizer"
    return "zmq_to_scheduler"


def compute_world_size(*, dp_size: int, tp_size: int, pp_size: int) -> int:
    """Total GPU count across all data-parallel replicas.

    Takes the values rather than a config object: the sizes are the widths
    the launch asked for, which the Ray driver needs before any process group
    exists, and passing a context would hand it the live groups instead.
    Attention DP runs inside the TP group, so it adds no GPUs.
    """
    return dp_size * tp_size * pp_size


def m3_fp8_attn_gemm_enabled(args) -> bool:
    """Whether MiniMax-M3 attention GEMMs run in fp8 (no opt-in flag; active
    whenever possible): fp8_e4m3 main + index KV caches, fp8-cast q, fp8
    sparse/MSA kernels, with dense layers on trtllm_mha's fp8-q path. Needs
    kv_cache_dtype fp8_e4m3 (e5m2 would silently mis-dispatch fmha_sm100's
    e4m3 kernel), the trtllm_mha backend (the only dense backend with fp8-q
    GEMMs), and SM100 (MSA fp8 variants and trtllm-gen fp8 dense kernels are
    sm100-only). SGLANG_DISABLE_M3_FP8_ATTN_GEMM=1 is the kill switch:
    it forces bf16 q with the widening sparse/indexer path without having to
    move off trtllm_mha.
    """
    from sglang.srt.environ import envs

    return (
        args.kv_cache_dtype == "fp8_e4m3"
        and args.attention_backend == "trtllm_mha"
        and get_platform().is_sm100
        and not envs.SGLANG_DISABLE_M3_FP8_ATTN_GEMM.get()
    )


@functools.lru_cache(maxsize=1)
def _underscore_field_names() -> frozenset:
    """Configuration fields that must stay sealed despite their underscore prefix."""
    return frozenset(
        field.name for field in record_fields(ServerArgs) if field.name.startswith("_")
    )


# NOTE: The process-wide ServerArgs is owned by the runtime context
# (sglang.srt.runtime_context). The two publish functions below are LEGACY
# shims kept for the existing call-sites; they hand over the same live object
# by reference. Do not add new call-sites. The third function is retired and
# only raises.
# Imports are in-function so the two modules stay cycle-free at import time.
def set_global_server_args_for_scheduler(server_args: ServerArgs):
    """Legacy publish shim (role=scheduler) — prefer
    ``runtime_context.publish(server_args, role=...)`` in new code."""

    publish(server_args, role="scheduler")


def set_global_server_args_for_tokenizer(server_args: ServerArgs):
    """Legacy publish shim (role=tokenizer). Not aliased to the scheduler shim:
    the process role differs."""

    publish(server_args, role="tokenizer")


def get_global_server_args() -> NoReturn:
    """Retired accessor retained to raise a migration error for existing imports."""
    raise RuntimeError(
        "get_global_server_args() is retired. Read the value that is in effect "
        "from its namespace bag -- `get_exec().kernel.attention_backend`, "
        "`get_schedule().max_running_requests`, and so on "
        "(sglang.srt.runtime_context). For the operator's raw input, which is a "
        "different question, `get_server_args()` still answers it."
    )


def _rebuild_server_args(cls, fields, bookkeeping):
    """Rebuild a pickled record: fields through the constructor, the rest after."""
    record = cls(**fields)
    record.__dict__.update(bookkeeping)
    return record


def _declared_default(name: str):
    """Return a field default; Struct class attributes are slot descriptors."""
    return next(
        field.default
        for field in msgspec.structs.fields(ServerArgs)
        if field.name == name
    )


# Credentials -- the access keys, the TLS key's password and the HiCache and
# external-linker storage configs (they can carry storage credentials): no
# display, log or dump of the configuration carries them.
SERVER_ARGS_SECRET_FIELD_NAMES = frozenset(
    {
        "api_key",
        "admin_api_key",
        "ssl_keyfile_password",
        "hicache_storage_backend_extra_config",
        "unified_cache_external_linker_config",
    }
)
# Model-source paths can be connector URLs (``redis://user:pass@host/model``).
# Their userinfo is stripped wherever the configuration is displayed; the raw
# URL still reaches the connector.
SERVER_ARGS_URL_FIELD_NAMES = frozenset(
    {"model_path", "tokenizer_path", "speculative_draft_model_path"}
)
_REDACTED = "<redacted>"


def redact_server_args_secrets(values: dict[str, Any]) -> dict[str, Any]:
    """A copy of a server-args mapping with the credentials and the watermark
    secrets replaced, and the userinfo of model-source URLs stripped. An unset
    credential stays None, so readers can still tell whether one is
    configured."""

    def _redact(name: str, value: Any) -> Any:
        if name in SERVER_ARGS_SECRET_FIELD_NAMES and value is not None:
            return _REDACTED
        if name in SERVER_ARGS_URL_FIELD_NAMES:
            return redact_url_credentials(value)
        return value

    return redact_watermark_secrets(
        {name: _redact(name, value) for name, value in values.items()}
    )


@functools.lru_cache(maxsize=1)
def _default_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="sglang serve")
    ServerArgs.add_cli_args(parser)
    return parser


def redact_secret_cli_args(
    argv: list[str], parser: argparse.ArgumentParser | None = None
) -> list[str]:
    """``argv`` with the value of every credential flag replaced, and the
    userinfo of model-source URL values stripped.

    Options are matched as argparse matches them -- the exact spelling,
    ``--flag=value`` and, since argparse accepts any unambiguous prefix, an
    abbreviation -- so each occurrence is redacted whatever its value contains.
    A prefix that also matches other options is redacted too: argparse rejects
    it, so it cannot have reached a running server.

    A model-source URL keeps its value, minus the userinfo: the model identity
    stays readable in ``launch_command`` while the credentials do not.
    """
    parser = parser or _default_cli_parser()
    option_dests = {
        option: action.dest
        for action in parser._actions
        for option in action.option_strings
        if option.startswith("--")
    }
    secret_options = [
        option
        for option, dest in option_dests.items()
        if dest in SERVER_ARGS_SECRET_FIELD_NAMES
    ]
    url_options = [
        option
        for option, dest in option_dests.items()
        if dest in SERVER_ARGS_URL_FIELD_NAMES
    ]

    def is_secret(name: str) -> bool:
        if name in option_dests:
            return option_dests[name] in SERVER_ARGS_SECRET_FIELD_NAMES
        return parser.allow_abbrev and any(
            option.startswith(name) for option in secret_options
        )

    def is_model_source(name: str) -> bool:
        if name in option_dests:
            return option_dests[name] in SERVER_ARGS_URL_FIELD_NAMES
        return parser.allow_abbrev and any(
            option.startswith(name) for option in url_options
        )

    result: list[str] = []
    redact_next = False
    redact_url_next = False
    for index, argument in enumerate(argv):
        if redact_next:
            result.append(_REDACTED)
            redact_next = False
            continue
        if redact_url_next:
            result.append(redact_url_credentials(argument))
            redact_url_next = False
            continue
        if argument == "--":
            # Everything after "--" is positional; redacting is a no-op
            # unless a value is a URL with userinfo.
            result.append(argument)
            result.extend(redact_url_credentials(arg) for arg in argv[index + 1 :])
            break
        name, separator, value = argument.partition("=")
        if argument.startswith("--") and is_secret(name):
            result.append(f"{name}={_REDACTED}" if separator else name)
            redact_next = not separator
            continue
        if argument.startswith("--") and is_model_source(name):
            result.append(
                f"{name}={redact_url_credentials(value)}" if separator else name
            )
            redact_url_next = not separator
            continue
        if not argument.startswith("--"):
            # A bare argument is a flag value (handled above), a subcommand,
            # or ``sglang serve <model>``'s positional model path -- the crash
            # dump reads this from the original ``sys.argv``. Redacting is a
            # no-op unless the value is a URL with userinfo.
            result.append(redact_url_credentials(argument))
            continue
        result.append(argument)
    return result


def prepare_server_args(argv: list[str]) -> ServerArgs:
    """
    Prepare the server arguments from the command line arguments.

    Args:
        args: The command line arguments. Typically, it should be `sys.argv[1:]`
            to ensure compatibility with `parse_args` when no arguments are passed.

    Returns:
        The server arguments.
    """
    parser = argparse.ArgumentParser(prog="sglang serve")
    ServerArgs.add_cli_args(parser)

    # Check for config file and merge arguments if present
    if "--config" in argv:
        # Import here to avoid circular imports
        from sglang.srt.utils.server_args_config_parser import ConfigArgumentMerger

        # Extract boolean actions from the parser to handle them correctly
        config_merger = ConfigArgumentMerger(parser)
        argv = config_merger.merge_config_with_args(argv)

    radix_eviction_policy_explicitly_set = any(
        arg == "--radix-eviction-policy" or arg.startswith("--radix-eviction-policy=")
        for arg in argv
    )

    raw_args = parser.parse_args(argv)
    raw_args._radix_eviction_policy_explicitly_set = (
        radix_eviction_policy_explicitly_set
    )

    # Set up basic logging before ServerArgs.__post_init__ so that
    # logger.info / logger.warning calls there are properly formatted.
    logging.basicConfig(
        level=getattr(logging, raw_args.log_level.upper()),
        format="[%(asctime)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        force=True,
    )

    server_args = ServerArgs.from_cli_args(raw_args)
    # Not a field: the record's fields are the configuration, and this is how
    # the configuration was asked for. It rides along on the record so a
    # subprocess copy can answer the same question the launcher can.
    server_args._launch_command = redact_watermark_command_line(
        redact_secret_cli_args(argv, parser), raw_args.watermark_config
    )
    return server_args


# --------------------------------------------------------------------------
# Networking constants and PortArgs.
# --------------------------------------------------------------------------


ZMQ_TCP_PORT_DELTA = 233
DP_ATTENTION_HANDSHAKE_PORT_DELTA = 13


@dataclasses.dataclass
class PortArgs:
    # The ipc filename for tokenizer to receive inputs from detokenizer (zmq)
    tokenizer_ipc_name: str
    # The ipc filename for scheduler (rank 0) to receive inputs from tokenizer (zmq)
    scheduler_input_ipc_name: str
    # The ipc filename for detokenizer to receive inputs from scheduler (zmq)
    detokenizer_ipc_name: str

    # The port for nccl initialization (torch.dist)
    nccl_port: int

    # The ipc filename for Scheduler to send metrics
    metrics_ipc_name: str

    # The ipc filename for MultiTokenizerRouter to receive inputs from tokenizer worker processes (zmq)
    tokenizer_worker_ipc_name: str | None

    # The ipc endpoints between verifier scheduler and drafter scheduler
    decoupled_spec_ipc_config: DecoupledSpecIpcConfig | None

    # zmq address for load snapshot PUSH/PULL (dp-attention TCP mode only;
    # empty when IPC mode derives the address from instance_id).
    load_collector_ipc_name: str = ""

    # Stable token shared by all processes in one server instance, used to
    # derive the /dev/shm path for load snapshots.
    instance_id: str = ""

    @staticmethod
    def init_new(
        server_args: ServerArgs,
        dp_rank: int | None = None,
        worker_ports: list[int] | None = None,
    ) -> PortArgs:
        cfg = resolving_view(server_args)
        metrics_server_port = cfg.metrics_server_port if cfg.enable_metrics else None
        if server_args.nccl_port is None:
            # The scheduler child binds this later; keep it out of the ephemeral range.
            # When --metrics-server-port is set, Engine._launch_subprocesses binds it
            # before PortArgs.init_new; get_free_port_below_ephemeral probes without
            # SO_REUSEADDR and skips any bound port.
            nccl_port = get_free_port_below_ephemeral()
        else:
            nccl_port = server_args.nccl_port

        if server_args.tokenizer_worker_num == 1:
            tokenizer_worker_ipc_name = None
        else:
            tokenizer_worker_ipc_name = (
                f"ipc://{tempfile.NamedTemporaryFile(delete=False).name}"
            )

        instance_id = uuid.uuid4().hex[:12]

        decoupled_spec_ipc_config = None
        if server_args.decoupled_spec_role != "null":
            if (
                server_args.decoupled_spec_bind_endpoint is None
                or server_args.decoupled_spec_connect_endpoints is None
                or server_args.decoupled_spec_rank is None
            ):
                raise ValueError(
                    "--decoupled-spec-bind-endpoint, "
                    "--decoupled-spec-connect-endpoints, and "
                    "--decoupled-spec-rank are required for decoupled speculative decoding."
                )
            decoupled_spec_ipc_config = DecoupledSpecIpcConfig(
                bind_endpoint=server_args.decoupled_spec_bind_endpoint,
                connect_endpoints=tuple(server_args.decoupled_spec_connect_endpoints),
                rank=int(server_args.decoupled_spec_rank),
            )

        if not attn_dp_enabled_of(cfg):
            # Normal case, use IPC within a single node
            return PortArgs(
                tokenizer_ipc_name=f"ipc://{tempfile.NamedTemporaryFile(delete=False).name}",
                scheduler_input_ipc_name=f"ipc://{tempfile.NamedTemporaryFile(delete=False).name}",
                detokenizer_ipc_name=f"ipc://{tempfile.NamedTemporaryFile(delete=False).name}",
                nccl_port=nccl_port,
                metrics_ipc_name=f"ipc://{tempfile.NamedTemporaryFile(delete=False).name}",
                tokenizer_worker_ipc_name=tokenizer_worker_ipc_name,
                decoupled_spec_ipc_config=decoupled_spec_ipc_config,
                instance_id=instance_id,
            )
        else:
            # DP attention. Use TCP + port to handle both single-node and multi-node.
            if server_args.nnodes == 1 and server_args.dist_init_addr is None:
                derived_port = server_args.port + ZMQ_TCP_PORT_DELTA
                if derived_port > 65535:
                    derived_port = server_args.port - ZMQ_TCP_PORT_DELTA
                na = NetworkAddress("127.0.0.1", derived_port)
            else:
                na = NetworkAddress.parse(server_args.dist_init_addr)

            dist_init_host = na.host
            dist_init_port = na.port

            # Reserve port_base+0..NUM_DERIVED_PORTS-1 (6 fixed ports + one
            # rust-path slot per DP rank); derive from server_args only (never dp_rank) so
            # every init_new call agrees, decrementing below dist_init_port on
            # overflow.
            is_rust_server = envs.SGLANG_RUST_SERVER.get()
            NUM_DERIVED_PORTS = 6 if not is_rust_server else 6 + num_dp_ranks_of(cfg)
            is_joiner = ep_joiner_of(resolving_view(server_args))
            is_offset_joiner = ep_offset_joiner_of(resolving_view(server_args))
            # An offset-0 recover joiner takes node 0's ports, which it only connects to.
            reuses_primary_ports = is_joiner and not is_offset_joiner
            if is_offset_joiner:
                port_base = server_args.port + ZMQ_TCP_PORT_DELTA
                if port_base + NUM_DERIVED_PORTS > 65535:
                    port_base = server_args.port - ZMQ_TCP_PORT_DELTA
            elif dist_init_port + NUM_DERIVED_PORTS > 65535:
                port_base = dist_init_port - NUM_DERIVED_PORTS - 1
            else:
                port_base = dist_init_port + 1

            detokenizer_port = port_base + 1
            # port_base + 2 is unused; the slot stays so the ports below keep their offsets.
            metrics_port = port_base + 3
            load_collector_port = port_base + 5
            if dp_rank is None:
                # TokenizerManager to DataParallelController
                scheduler_input_port = port_base + 4
            elif is_rust_server:
                # Rust server path (SGLANG_RUST_SERVER + dp attention): there is no
                # DataParallelController allocating worker ports.
                scheduler_input_port = port_base + 6 + dp_rank
            else:
                assert worker_ports is not None
                scheduler_input_port = worker_ports[dp_rank]

            # Under SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE, SGLang never binds
            # dist_init_port / nccl_port (rendezvous uses the externally-managed
            # store; see distributed/bootstrap.py:_resolve_dist_init_method), so
            # their prechecks could only false-positive and are skipped.
            dist_init_overridden = bool(
                envs.SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE.get()
            )
            # Keep this explicit deterministic collision check even though
            # _launch_subprocesses pre-binds --metrics-server-port: Linux allows
            # is_port_available()'s SO_REUSEADDR wildcard bind alongside a
            # specific-IP non-listening SO_REUSEADDR socket, and wait_port_available()
            # would otherwise sleep 30s before failing with a less clear error.
            if metrics_server_port is not None and not reuses_primary_ports:
                internal_ports = [
                    ("port_base", port_base),
                    ("detokenizer_port", detokenizer_port),
                    ("metrics_port", metrics_port),
                    ("scheduler_input_port", scheduler_input_port),
                ]
                if not (is_joiner or dist_init_overridden):
                    internal_ports.append(("dist_init_port", dist_init_port))
                if server_args.nnodes > 1:
                    internal_ports.append(("load_collector_port", load_collector_port))
                for port_name, internal_port in internal_ports:
                    if metrics_server_port == internal_port:
                        raise ValueError(
                            f"--metrics-server-port ({metrics_server_port}) collides with "
                            f"internal {port_name} ({internal_port})"
                        )
            try:
                if dp_rank is None and not reuses_primary_ports:
                    if not (is_joiner or dist_init_overridden):
                        wait_port_available(dist_init_port, "dist_init_port")
                    wait_port_available(port_base, "port_base")
                    wait_port_available(detokenizer_port, "detokenizer_port")
                    if not dist_init_overridden:
                        wait_port_available(nccl_port, "nccl_port")
                    wait_port_available(metrics_port, "metrics_port")
                    if server_args.nnodes > 1:
                        wait_port_available(load_collector_port, "load_collector_port")
                # Check scheduler_input_port only for dp.
                # Skip check when using worker_ports since the port is already bound by our ZMQ socket
                if (
                    dp_rank is None or worker_ports is None
                ) and not reuses_primary_ports:
                    wait_port_available(scheduler_input_port, "scheduler_input_port")
            except ValueError:
                logger.exception(
                    f"Port is already in use. {dist_init_port=} {port_base=} {detokenizer_port=} {nccl_port=} {scheduler_input_port=}"
                )
                raise

            return PortArgs(
                tokenizer_ipc_name=NetworkAddress(dist_init_host, port_base).to_tcp(),
                scheduler_input_ipc_name=NetworkAddress(
                    dist_init_host, scheduler_input_port
                ).to_tcp(),
                detokenizer_ipc_name=NetworkAddress(
                    dist_init_host, detokenizer_port
                ).to_tcp(),
                nccl_port=nccl_port,
                metrics_ipc_name=NetworkAddress(dist_init_host, metrics_port).to_tcp(),
                tokenizer_worker_ipc_name=tokenizer_worker_ipc_name,
                decoupled_spec_ipc_config=decoupled_spec_ipc_config,
                load_collector_ipc_name=NetworkAddress(
                    dist_init_host, load_collector_port
                ).to_tcp(),
                instance_id=instance_id,
            )
