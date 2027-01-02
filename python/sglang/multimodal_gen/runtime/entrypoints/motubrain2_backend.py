# SPDX-License-Identifier: Apache-2.0
"""The explicit `sglang serve --model-type motubrain2` backend."""

from __future__ import annotations

import argparse

from sglang.cli.serve_backends import (
    SERVE_BACKEND_API_VERSION,
    ServeBackend,
    ServeRequest,
)


def make_backend() -> ServeBackend:
    return ServeBackend(api_version=SERVE_BACKEND_API_VERSION, run=_run)


def _run(request: ServeRequest) -> None:
    from sglang.multimodal_gen.runtime.platforms.plugins import apply_plugin_hooks

    apply_plugin_hooks()
    from sglang.multimodal_gen.configs.pipeline_configs.motubrain2 import (
        Motubrain2PipelineConfig,
    )
    from sglang.multimodal_gen.runtime.entrypoints.cli.utils import (
        refresh_cli_destinations,
    )
    from sglang.multimodal_gen.runtime.server_args import ServerArgs

    parser = argparse.ArgumentParser(
        prog="sglang serve --model-type motubrain2",
        description="Motubrain 2.0 action serving",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="",
        required=False,
        help="Read CLI options from a config JSON or YAML file.",
    )
    ServerArgs.add_cli_args(parser)
    Motubrain2PipelineConfig.add_pipeline_cli_args(parser)
    refresh_cli_destinations(parser)
    argv = list(request.argv)
    if "-h" in argv or "--help" in argv:
        parser.print_help()
        return
    args, unknown = parser.parse_known_args(argv)

    def resolve() -> ServerArgs:
        server_args = ServerArgs.from_cli_args(
            args,
            unknown,
            argv=argv,
            default_args={
                "pipeline_class_name": "Motubrain2Pipeline",
                "warmup_mode": "server",
            },
        )
        if server_args.pipeline_class_name != "Motubrain2Pipeline" or not isinstance(
            server_args.pipeline_config, Motubrain2PipelineConfig
        ):
            parser.error("the motubrain2 backend requires Motubrain2Pipeline")
        return server_args

    from sglang.multimodal_gen.runtime.entrypoints.launch_server import (
        dispatch_launch,
        launch_by_pipeline_name,
    )

    launch_by_pipeline_name(resolve, dispatch_launch)
