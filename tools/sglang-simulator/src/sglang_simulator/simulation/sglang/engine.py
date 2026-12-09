"""SGLang engine entry point with simulator-aware worker processes."""

from sglang_simulator.simulation.sglang.hook_bootstrap import (
    install_simulator_runtime_hooks,
    run_simulator_detokenizer_process,
    run_simulator_scheduler_process,
)

install_simulator_runtime_hooks()

# Install hooks before importing Engine so its worker entry points are patched.
from sglang.srt.entrypoints.engine import Engine  # noqa: E402


class SGLangSimulationEngine(Engine):
    """Engine whose spawned workers install SGLang Simulator hooks explicitly."""

    run_scheduler_process_func = staticmethod(run_simulator_scheduler_process)
    run_detokenizer_process_func = staticmethod(run_simulator_detokenizer_process)

    def __init__(self, **kwargs):
        from msgspec.structs import asdict
        from sglang_simulator.compat import apply_simulator_server_args
        from sglang_simulator.simulation.manager import ConfigManager
        from sglang_simulator.simulation.sglang.parallel import simulation_server_args

        from sglang.srt.server_args import ServerArgs

        ConfigManager.load_config()
        fields = asdict(kwargs["server_args"]) if "server_args" in kwargs else kwargs
        apply_simulator_server_args(fields)
        super().__init__(server_args=simulation_server_args(ServerArgs(**fields)))
