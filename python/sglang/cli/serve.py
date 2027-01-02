# SPDX-License-Identifier: Apache-2.0

import argparse
import logging
import os
import shlex
import sys

from sglang.cli.guide import (
    recipes_for_this_machine,
    run_guide,
    try_resolve_model,
)
from sglang.cli.main import COOKBOOK_EPILOG
from sglang.cli.serve_backends import (
    SERVE_BACKEND_API_VERSION,
    ServeBackend,
    ServeBackendDetection,
    ServeBackendRegistry,
    ServeRequest,
)
from sglang.cli.utils import (
    get_is_diffusion_model,
    get_model_path,
    get_pipeline_class_name,
    is_diffusers_model_on_disk,
    is_registered_native_pipeline,
    start_diffusion_workers,
    try_get_model_path,
)
from sglang.multimodal_gen.runtime.managers.early_workers import (
    stop_early_workers,
    stop_early_workers_on_change,
)
from sglang.multimodal_gen.runtime.utils.process import (
    defer_full_gc_for_imports,
    hold_nvml,
)

logger = logging.getLogger(__name__)


def _extract_model_type_override(extra_argv):
    """Extract and remove the backend selector from argv.

    Validation is deferred to :class:`ServeBackendRegistry` because installed
    out-of-tree entry points dynamically extend the accepted values.
    """

    backend_name = "auto"
    filtered_argv = []
    i = 0
    while i < len(extra_argv):
        arg = extra_argv[i]
        if arg == "--model-type":
            if i + 1 >= len(extra_argv):
                raise ValueError("Error: --model-type requires a value.")
            backend_name = extra_argv[i + 1]
            i += 2
            continue

        if arg.startswith("--model-type="):
            backend_name = arg.split("=", 1)[1]
            i += 1
            continue

        filtered_argv.append(arg)
        i += 1

    if not backend_name:
        raise ValueError("Error: --model-type requires a non-empty value.")
    return backend_name, filtered_argv


def _normalize_positional_model_path(extra_argv):
    """Allow `sglang serve <model>` while preserving existing flag parsing."""
    if extra_argv and not extra_argv[0].startswith("-"):
        return ["--model-path", extra_argv[0], *extra_argv[1:]], True
    return extra_argv, False


def _print_llm_help(_request: ServeRequest) -> None:
    from sglang.srt.server_args import prepare_server_args

    try:
        prepare_server_args(["--help"])
    except SystemExit:
        pass  # argparse --help calls sys.exit


def _print_diffusion_help(_request: ServeRequest) -> None:
    try:
        from sglang.multimodal_gen.runtime.entrypoints.cli.serve import (
            add_multimodal_gen_serve_args,
        )

        parser = argparse.ArgumentParser(
            prog="sglang serve",
            description="SGLang Diffusion Model Serving",
        )
        add_multimodal_gen_serve_args(parser, argv=_request.argv)
        parser.print_help()
    except ImportError:
        print(
            "Diffusion model support is not available. "
            'Install with: pip install "sglang[diffusion]"'
        )


def _run_llm(request: ServeRequest) -> None:
    if any(arg in request.argv for arg in ("-h", "--help")):
        _print_llm_help(request)
        return

    from sglang.launch_server import run_server
    from sglang.srt.server_args import prepare_server_args

    server_args = prepare_server_args(list(request.argv))
    run_server(server_args)


@defer_full_gc_for_imports()
def _detect_diffusion(request: ServeRequest) -> ServeBackendDetection:
    if request.model_path is None:
        return ServeBackendDetection.UNKNOWN
    if get_is_diffusion_model(request.model_path):
        return ServeBackendDetection.MATCH
    # A native diffusion pipeline selected by name (e.g. FLUX.3's package
    # directory, which has no model_index.json) is a diffusion request too.
    if is_registered_native_pipeline(get_pipeline_class_name(list(request.argv))):
        return ServeBackendDetection.MATCH
    return ServeBackendDetection.NO_MATCH


def _run_diffusion(request: ServeRequest) -> None:
    if any(arg in request.argv for arg in ("-h", "--help")):
        _print_diffusion_help(request)
        return

    hold_nvml()
    start_diffusion_workers(request.argv)
    # no full collections while the diffusion runtime imports: they only trace
    # the growing heap of new modules
    with defer_full_gc_for_imports():
        from sglang.multimodal_gen.runtime.platforms.plugins import apply_plugin_hooks

        apply_plugin_hooks()

        from sglang.multimodal_gen.runtime.entrypoints.cli.serve import (
            add_multimodal_gen_serve_args,
            execute_serve_cmd,
        )

        parser = argparse.ArgumentParser(description="SGLang Diffusion Model Serving")
        add_multimodal_gen_serve_args(parser, argv=request.argv)
        parsed_args, remaining_argv = parser.parse_known_args(list(request.argv))
    if request.model_path_is_positional:
        parsed_args._sglang_explicit_arg_names = {"model_path"}

    execute_serve_cmd(parsed_args, remaining_argv)


def _create_backend_registry() -> ServeBackendRegistry:
    return ServeBackendRegistry(
        {
            "llm": ServeBackend(
                api_version=SERVE_BACKEND_API_VERSION,
                run=_run_llm,
            ),
            "diffusion": ServeBackend(
                api_version=SERVE_BACKEND_API_VERSION,
                run=_run_diffusion,
                detect=_detect_diffusion,
            ),
        }
    )


def _print_general_help(registry: ServeBackendRegistry) -> None:
    available = ",".join(("auto", *registry.available_names))
    print(
        "Usage: sglang serve <model-name-or-path> [additional-arguments]\n"
        "   or: sglang serve --model-path <model-name-or-path> "
        "[additional-arguments]\n\n"
        "The serving backend is detected from the model by default. Installed "
        "out-of-tree projects can add more backends.\n"
        f"Optional override: --model-type {{{available}}} "
        "(default: auto, fallback to LLM when no backend matches).\n"
        "Use `sglang serve --model-type BACKEND --help` for backend-specific "
        "help.\n\n"
        "`sglang serve MODEL` with no other arguments (except optional --dry-run) "
        "runs the CLI Guide: MODEL can be a Hugging Face path or a Cookbook short "
        "name such as `qwen4` or `qwen4:fp8` (see `sglang list`). It picks the "
        "Cookbook command for the visible GPUs, prints it, and launches it. "
        "Without a Cookbook command for those GPUs, it launches with the default "
        "flags.\n"
        "--dry-run prints the command without launching it."
    )

    print("\n--- Help for Standard Language Model Server ---")
    _print_llm_help(ServeRequest(argv=("--help",), model_path=None))

    print("\n--- Help for Diffusion Model Server ---")
    _print_diffusion_help(ServeRequest(argv=("--help",), model_path=None))


def serve(args, extra_argv):
    del args  # The top-level parser currently has no serve-owned fields.

    dry_run = "--dry-run" in extra_argv
    extra_argv = [arg for arg in extra_argv if arg != "--dry-run"]
    bare_model = len(extra_argv) == 1 and not extra_argv[0].startswith("-")
    resolved, resolve_error = (
        try_resolve_model(extra_argv[0]) if bare_model else (None, None)
    )
    if resolved is not None:
        extra_argv = [resolved]
    backend_name, dispatch_argv = _extract_model_type_override(extra_argv)
    dispatch_argv, positional_model_path = _normalize_positional_model_path(
        dispatch_argv
    )
    request = ServeRequest(
        argv=tuple(dispatch_argv),
        model_path=try_get_model_path(dispatch_argv),
        model_path_is_positional=positional_model_path,
    )
    registry = _create_backend_registry()
    wants_help = any(h in request.argv for h in ("-h", "--help"))
    starts_workers = not (dry_run or wants_help) and (
        backend_name == "diffusion"
        or (backend_name == "auto" and is_diffusers_model_on_disk(request.model_path))
    )
    if starts_workers:
        # Before torch, whose import takes longer than all of the above.
        start_diffusion_workers(request.argv)

    from sglang.srt.utils import kill_process_tree
    from sglang.srt.utils.log_utils import suppress_noisy_warnings

    suppress_noisy_warnings()

    if wants_help:
        if backend_name == "auto":
            _print_general_help(registry)
        else:
            registry.get(backend_name).backend.run(request)
        # Printed here rather than as a backend parser's epilog so it appears
        # exactly once, after whichever backend help ran.
        print(f"\n{COOKBOOK_EPILOG}")
        return

    from sglang.srt.plugins import load_plugins

    try:
        with stop_early_workers_on_change():
            load_plugins()
        if starts_workers:
            start_diffusion_workers(request.argv)
        if backend_name == "auto":
            registered = registry.auto_detect(request)
            if registered.name != "diffusion":
                stop_early_workers()
            logger.info("Selected serve backend %r", registered.name)
        else:
            registered = registry.get(backend_name)
            logger.info(
                "Dispatch override enabled: --model-type=%s (skip auto detection)",
                backend_name,
            )

        if registered.name == "llm" and bare_model:
            if resolve_error is not None:
                print(resolve_error, file=sys.stderr)
                raise SystemExit(1)
            recipes = recipes_for_this_machine(extra_argv[0])
            if recipes:
                run_guide(model=extra_argv[0], recipes=recipes, dry_run=dry_run)
                return

        if registered.backend.requires_model_path and request.model_path is None:
            get_model_path(request.argv)  # Raise the existing actionable CLI error.

        if dry_run:
            print(shlex.join(["sglang", "serve", *extra_argv]))
            return

        registered.backend.run(request)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
