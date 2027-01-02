# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0

import argparse
import os
from collections.abc import Sequence
from typing import cast

from sglang.multimodal_gen.runtime.entrypoints.cli.cli_types import CLISubcommand
from sglang.multimodal_gen.runtime.entrypoints.cli.utils import (
    add_resolved_pipeline_config_cli_args,
)
from sglang.multimodal_gen.runtime.entrypoints.launch_server import (
    dispatch_launch,
    launch_by_pipeline_name,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.utils.argparse import FlexibleArgumentParser
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.multimodal_gen.runtime.utils.process import defer_full_gc_for_imports

logger = init_logger(__name__)


def add_multimodal_gen_serve_args(
    parser: argparse.ArgumentParser,
    argv: Sequence[str] | None = None,
):
    """Add the arguments for the serve command."""
    parser.add_argument(
        "--config",
        type=str,
        default="",
        required=False,
        help="Read CLI options from a config JSON or YAML file.",
    )
    parser = ServerArgs.add_cli_args(parser)
    add_resolved_pipeline_config_cli_args(parser, argv=argv)
    return parser


def _resolve_server_args(
    args: argparse.Namespace, unknown_args: list[str] | None
) -> ServerArgs:
    # serving default: server-based warmup
    with defer_full_gc_for_imports():
        return ServerArgs.from_cli_args(
            args,
            unknown_args,
            default_args={"warmup_mode": "server"},
        )


def _launch(server_args: ServerArgs) -> None:
    if server_args.webui:
        # The web UI imports most pipeline and model code; only load it on request.
        from sglang.multimodal_gen.apps.webui import (
            require_gradio_json_redirect,
            run_sgl_diffusion_webui,
        )

        # Before anything launches, so an unsafe install never starts serving.
        require_gradio_json_redirect()

    dispatch_launch(server_args)

    if server_args.webui:
        run_sgl_diffusion_webui(server_args)


def execute_serve_cmd(args: argparse.Namespace, unknown_args: list[str] | None = None):
    """The entry point for the serve command."""
    launch_by_pipeline_name(lambda: _resolve_server_args(args, unknown_args), _launch)


class ServeSubcommand(CLISubcommand):
    """The `serve` subcommand for the sglang-diffusion CLI"""

    def __init__(self) -> None:
        self.name = "serve"
        super().__init__()

    def cmd(
        self, args: argparse.Namespace, unknown_args: list[str] | None = None
    ) -> None:
        execute_serve_cmd(args, unknown_args)

    def validate(self, args: argparse.Namespace) -> None:
        """Validate the arguments for this command"""
        if args.config and not os.path.exists(args.config):
            raise ValueError(f"Config file not found: {args.config}")

    def subparser_init(
        self, subparsers: argparse._SubParsersAction
    ) -> FlexibleArgumentParser:
        serve_parser = subparsers.add_parser(
            "serve",
            help="Launch the server and start FastAPI listener.",
            usage="sglang serve --model-path MODEL_PATH_OR_ID [OPTIONS]",
        )

        serve_parser = add_multimodal_gen_serve_args(serve_parser)

        return cast(FlexibleArgumentParser, serve_parser)
