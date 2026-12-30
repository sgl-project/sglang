import argparse
import dataclasses
import os
import sys
from typing import Optional

from sglang_simulator.compat import (
    apply_simulator_server_args,
    attach_target_execution_config,
    capture_target_execution_config,
    is_cpu_engine_enabled,
    validate_launch_runtime,
)
from sglang_simulator.simulation.manager import ConfigManager
from sglang_simulator.simulation.sglang.hook_bootstrap import (
    install_simulator_hooks,
    install_simulator_runtime_hooks,
    run_simulator_detokenizer_process,
    run_simulator_scheduler_process,
)
from sglang_simulator.utils import get_logger

install_simulator_hooks()


logger = get_logger("sgl_simulator")


@dataclasses.dataclass
class SimulationArgs:
    sim_config_path: Optional[str] = None

    @staticmethod
    def add_cli_args(parser: argparse.ArgumentParser):
        parser.add_argument(
            "--sim-config-path",
            type=str,
            default=None,
            help="Path to simulation JSON config (same as SGLANG_SIMULATOR_CONFIG_PATH).",
        )

    @classmethod
    def from_cli_args(cls, ns: argparse.Namespace) -> "SimulationArgs":
        return SimulationArgs(sim_config_path=ns.sim_config_path)


def _has_cli_option(argv: list[str], option: str) -> bool:
    return any(arg == option or arg.startswith(f"{option}=") for arg in argv)


def apply_simulator_defaults(raw_args: argparse.Namespace, argv: list[str]) -> None:
    """Avoid real model execution while preserving explicit SGLang options."""
    if not _has_cli_option(argv, "--load-format"):
        raw_args.load_format = "dummy"

    if not is_cpu_engine_enabled():
        return

    if not _has_cli_option(argv, "--device"):
        raw_args.device = "cpu"
    if not _has_cli_option(argv, "--attention-backend"):
        raw_args.attention_backend = "torch_native"
    if not _has_cli_option(argv, "--sampling-backend"):
        raw_args.sampling_backend = "pytorch"
    if not (
        _has_cli_option(argv, "--cuda-graph-config")
        or _has_cli_option(argv, "--cuda-graph-backend-decode")
        or _has_cli_option(argv, "--cuda-graph-backend-prefill")
    ):
        raw_args.disable_prefill_cuda_graph = True
        raw_args.disable_decode_cuda_graph = True


def _maybe_load_plugins() -> None:
    """Load upstream SGLang plugins when the installed checkout exposes them."""
    try:
        from sglang.srt.plugins import load_plugins
    except ImportError:
        return
    load_plugins()


def _attach_launch_command(
    server_args,
    argv: list[str],
    parser: argparse.ArgumentParser,
    raw_args: argparse.Namespace,
) -> None:
    """Attach the redacted launch command, matching upstream prepare_server_args."""
    try:
        from sglang.srt.server_args import (
            redact_secret_cli_args,
            redact_watermark_command_line,
        )
    except ImportError:
        return
    redacted = redact_secret_cli_args(argv, parser)
    watermark_config = getattr(raw_args, "watermark_config", None)
    server_args._launch_command = redact_watermark_command_line(
        redacted, watermark_config
    )


def main(argv: Optional[list[str]] = None) -> None:
    install_simulator_runtime_hooks()
    _maybe_load_plugins()
    validate_launch_runtime()

    from sglang_simulator.simulation.sglang.engine import SGLangSimulationEngine
    from sglang_simulator.simulation.sglang.parallel import simulation_server_args

    from sglang.srt.entrypoints import http_server
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.utils import kill_process_tree

    parser = argparse.ArgumentParser()

    g = parser.add_argument_group("sglang")
    ServerArgs.add_cli_args(g)

    g = parser.add_argument_group("simulation")
    SimulationArgs.add_cli_args(g)

    cli_argv = list(sys.argv[1:] if argv is None else argv)
    if "--config" in cli_argv:
        from sglang.srt.utils.server_args_config_parser import ConfigArgumentMerger

        cli_argv = ConfigArgumentMerger(parser).merge_config_with_args(cli_argv)
    radix_eviction_explicit = _has_cli_option(cli_argv, "--radix-eviction-policy")
    raw_args = parser.parse_args(cli_argv)
    raw_args._radix_eviction_policy_explicitly_set = radix_eviction_explicit
    target_execution = capture_target_execution_config(raw_args)
    apply_simulator_defaults(raw_args, cli_argv)
    simulation_args = SimulationArgs.from_cli_args(raw_args)

    config_path = os.getenv("SGLANG_SIMULATOR_CONFIG_PATH")
    if config_path and os.path.exists(config_path):
        logger.info(f"Using config from {config_path}")
    elif simulation_args.sim_config_path:
        os.environ["SGLANG_SIMULATOR_CONFIG_PATH"] = simulation_args.sim_config_path

    ConfigManager.load_config()
    apply_simulator_server_args(raw_args)
    raw_server_args = ServerArgs.from_cli_args(raw_args)
    _attach_launch_command(raw_server_args, cli_argv, parser, raw_args)
    attach_target_execution_config(raw_server_args, target_execution)
    server_args = simulation_server_args(raw_server_args)

    try:
        # Use the same spawn-safe DP controller and TP workers as the Python engine.
        http_server.Engine = SGLangSimulationEngine
        http_server.launch_server(
            server_args,
            run_scheduler_process_func=run_simulator_scheduler_process,
            run_detokenizer_process_func=run_simulator_detokenizer_process,
        )
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
