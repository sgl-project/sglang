"""Early CPU-simulation compatibility for spawned SGLang workers."""

import importlib.abc
import os
import sys


class _AbsentAiter(importlib.abc.MetaPathFinder):
    """AITER as an install without it has it: absent.

    Importing AITER probes the GPU architecture with rocminfo and raises without
    a device. SGLang imports it optionally, so it takes the fallback of an install
    without AITER; no simulated forward runs an AITER kernel.
    """

    def find_spec(self, fullname, path=None, target=None):
        if fullname.partition(".")[0] == "aiter":
            raise ModuleNotFoundError(f"No module named {fullname!r}", name=fullname)
        return None


def configure_cpu_simulation_environment() -> bool:
    enabled = (
        os.environ.get("SGLANG_SIMULATOR_BOOTSTRAP") == "1"
        and os.environ.get("SGLANG_USE_CPU_ENGINE") == "1"
    )
    if enabled:
        # The virtual-time client can spend more than the native five real
        # seconds doing CPU work between requests on a pooled HTTP connection.
        # Keep the transport lifetime finite and preserve explicit user values.
        os.environ.setdefault("SGLANG_TIMEOUT_KEEP_ALIVE", "3600")
        # No model forward runs, so compiled helpers can run eagerly. A CPU
        # compile blocks the scheduler in TorchInductor's ISA probes, each a new
        # interpreter that inherits this environment and imports SGLang again.
        # torch reads it when torch.compile wraps a function, so it has to be
        # set before SGLang is imported.
        os.environ.setdefault("TORCHDYNAMO_DISABLE", "1")
    return enabled


def apply_cpu_simulation_compat() -> None:
    if not configure_cpu_simulation_environment():
        return

    # Before the first SGLang import: its Quark utilities import AITER on load.
    if not any(isinstance(finder, _AbsentAiter) for finder in sys.meta_path):
        sys.meta_path.insert(0, _AbsentAiter())

    import torch

    # Some model-specific import-time checks probe the target GPU even though
    # SGLang Simulator never executes a real model forward. Spawned workers reach those
    # imports before the simulator target wrapper can run. CPU simulation is
    # explicit, so physical GPU visibility must not affect this shim.
    torch.cuda.is_available = lambda: False
    torch.cuda.get_device_capability = lambda *_args, **_kwargs: (10, 0)
    torch.version.hip = None

    # SGLang's helper first gates on ``is_available`` and otherwise returns
    # ``(None, None)``. Some quantization modules compare that tuple during
    # import even for a CPU dummy load, so patch both the defining module and
    # the compatibility re-export before those modules are imported.
    from sglang.srt import utils as sglang_utils
    from sglang.srt.utils import common as sglang_common

    def simulated_capability(*_args, **_kwargs):
        return (10, 0)

    sglang_common.get_device_capability = simulated_capability
    sglang_utils.get_device_capability = simulated_capability

    # Dummy execution needs no accelerator library. Install only the loader
    # shim; preserve SGLang's quantization registry and configuration checks.
    from sglang_simulator.simulation.sglang import sgl_kernel_hook

    sgl_kernel_hook.install_load_utils_stub()


apply_cpu_simulation_compat()

# Register the CPU-only argument adapter before native ServerArgs resolution.
if (
    os.getenv("SGLANG_SIMULATOR_BOOTSTRAP") == "1"
    and os.getenv("SGLANG_USE_CPU_ENGINE") == "1"
):
    from sglang_simulator.simulation.sglang.dspark_args import install_cpu_dspark_args

    install_cpu_dspark_args()
