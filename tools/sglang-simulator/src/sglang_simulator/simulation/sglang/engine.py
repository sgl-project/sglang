"""SGLang engine entry point with simulator-aware worker processes."""

from contextlib import ExitStack
from unittest.mock import patch

from sglang_simulator.simulation.sglang.hook_bootstrap import (
    install_simulator_runtime_hooks,
    run_simulator_data_parallel_controller_process,
    run_simulator_detokenizer_process,
    run_simulator_scheduler_process,
    run_simulator_scheduler_with_init_pipe,
)

install_simulator_runtime_hooks()

# Install hooks before importing Engine so its worker entry points are patched.
from sglang.srt.entrypoints.engine import Engine  # noqa: E402


class SGLangSimulationEngine(Engine):
    """Engine whose spawned workers install SGLang Simulator hooks explicitly."""

    run_scheduler_process_func = staticmethod(run_simulator_scheduler_process)
    run_detokenizer_process_func = staticmethod(run_simulator_detokenizer_process)

    @classmethod
    def _launch_scheduler_processes(cls, *args, **kwargs):
        from sglang.srt.entrypoints import engine

        with ExitStack() as patches:
            for name, target in (
                (
                    "run_data_parallel_controller_process",
                    run_simulator_data_parallel_controller_process,
                ),
                (
                    "run_scheduler_process_with_init_pipe",
                    run_simulator_scheduler_with_init_pipe,
                ),
            ):
                if hasattr(engine, name):
                    patches.enter_context(patch.object(engine, name, target))
            return super()._launch_scheduler_processes(*args, **kwargs)

    def __init__(self, **kwargs):
        from msgspec.structs import asdict
        from sglang_simulator.compat import (
            apply_simulator_server_args,
            attach_target_execution_config,
            capture_target_execution_config,
        )
        from sglang_simulator.simulation.manager import ConfigManager
        from sglang_simulator.simulation.sglang.parallel import simulation_server_args

        from sglang.srt.server_args import ServerArgs

        ConfigManager.load_config()
        raw_server_args = kwargs.get("server_args")
        fields = (
            asdict(raw_server_args) if raw_server_args is not None else dict(kwargs)
        )
        target_execution = (
            getattr(raw_server_args, "_simulator_execution", None)
            if raw_server_args is not None
            else None
        ) or capture_target_execution_config(fields)
        apply_simulator_server_args(fields)
        server_args = ServerArgs(**fields)
        attach_target_execution_config(server_args, target_execution)
        super().__init__(server_args=simulation_server_args(server_args))
