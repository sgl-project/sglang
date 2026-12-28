"""Install SGLang Simulator hooks in the parent and spawned SGLang worker processes."""

import os
from unittest.mock import patch

# Spawned interpreters inherit this marker before usercustomize runs.
os.environ["SGLANG_SIMULATOR_BOOTSTRAP"] = "1"

import sglang_simulator.hook as sglang_simulator_hook
from sglang_simulator.simulation.sglang import (
    cache_controller,
    disaggregation,
    hicache_storage,
    mem_cache_allocator,
    mem_pool_host,
    model_runner,
    parallel,
    scheduler,
    sgl_kernel_hook,
    speculative,
    unified_radix_cache,
)

# A spawned worker imports this module while unpickling its target. ModelConfig
# can import GPU kernels while later arguments are still being unpickled, before
# the target wrapper executes, so the loader stub must already be present here.
sgl_kernel_hook.install_load_utils_stub()

_HOOKS_INSTALLED = False


def install_simulator_hooks() -> None:
    """Register lazy class hooks without resolving the SGLang runtime."""
    global _HOOKS_INSTALLED
    if _HOOKS_INSTALLED:
        return

    # The package __init__ loads GPU ops before a child-module import hook can
    # run reliably under spawn. Seed the loader module before importing SGLang.
    sgl_kernel_hook.install_load_utils_stub()

    sglang_simulator_hook.install_class_hooks(
        [
            scheduler.C_SchedulerHook,
            speculative.C_SpeculativeTokenizerManagerHook,
            scheduler.C_ScheduleBatchHook,
            scheduler.C_SglangPrefillAdderHook,
            scheduler.C_SchedulerRequestReceiver,
            disaggregation.C_PrefillBootstrapQueueHook,
            disaggregation.C_DecodeRetractionHook,
            disaggregation.C_DecodeReceiverHook,
            disaggregation.C_DecodeTransferQueueHook,
            model_runner.C_ForwardBatchHook,
            model_runner.C_ModelRunnerHook,
            model_runner.C_KVCacheConfiguratorHook,
            model_runner.C_MambaPoolHook,
            model_runner.C_PLEStatePoolHook,
            parallel.C_CPUGroupCoordinatorHook,
            hicache_storage.C_StorageBackendFactory,
            cache_controller.C_HiCacheController,
            cache_controller.C_HybridCacheController,
            unified_radix_cache.C_UnifiedRadixCacheHook,
            mem_cache_allocator.C_PagedTokenToKVPoolAllocatorHook,
            mem_pool_host.C_MHATokenToKVPoolHostHook,
            mem_pool_host.C_HostKVCacheHook,
            mem_pool_host.C_GenericHostKVCacheSubclassHook,
            mem_pool_host.C_L2TransferEngineHook,
        ]
    )
    from sglang_simulator.compat import is_cpu_engine_enabled

    # Repair TensorMetadata.__module__ on all platforms (CPU and CUDA) when
    # parallel_state was pre-imported before lazy class hooks were installed.
    parallel.repair_tensor_metadata_module()

    if is_cpu_engine_enabled():
        # The mock forward never executes a snapshot kernel. Keep the native
        # scheduler's tracking slots and checkpoint placement in CPU simulation.
        from sglang.srt.arg_groups import mamba_hook

        mamba_hook._platform_supports_mamba_cache_extra_buffer = lambda: True
    _HOOKS_INSTALLED = True


def install_simulator_runtime_hooks() -> None:
    """Install transport hooks only when a runtime is actually being started.

    Engine/server startup and spawned schedulers must call this before importing
    SGLang modules that capture the KV class selector. Configuration probes may
    import the launcher without choosing a platform or initializing transport.
    """
    from sglang_simulator.compat import is_cpu_engine_enabled

    if is_cpu_engine_enabled():
        import torch

        # Both the CLI and in-process engine resolve model defaults before
        # spawning workers. Match the capability shim installed by usercustomize.
        torch.cuda.get_device_capability = lambda *_args, **_kwargs: (10, 0)
    install_simulator_hooks()
    disaggregation.install_transport_hooks()


def run_simulator_data_parallel_controller_process(*args, **kwargs):
    # Import the native controller after installing CPU simulation hooks. Its
    # request types import KV-cache kernels even before it launches a scheduler.
    install_simulator_runtime_hooks()
    from sglang.srt.managers.data_parallel_controller import (
        run_data_parallel_controller_process,
    )

    return run_data_parallel_controller_process(*args, **kwargs)


def run_simulator_scheduler_with_init_pipe(callback, pipe):
    # The native pipe target imports Scheduler when unpickled. Install hooks
    # first, then delegate the entire rank handshake and pipe lifecycle.
    install_simulator_runtime_hooks()
    from sglang.srt.managers.data_parallel_controller import (
        run_scheduler_process_with_init_pipe,
    )

    return run_scheduler_process_with_init_pipe(callback, pipe)


def run_simulator_scheduler_process(*args, **kwargs):
    """Spawn-safe scheduler entry point which installs SGLang Simulator before SGLang imports."""
    install_simulator_runtime_hooks()

    # Spawned workers do not inherit parent-process monkey patches, so import
    # the scheduler only after installing hooks in this process.
    from sglang_simulator.compat import is_cpu_engine_enabled

    from sglang.srt.managers.scheduler import run_scheduler_process

    if is_cpu_engine_enabled():
        # Spawn can import GroupCoordinator while unpickling the worker target.
        from sglang.srt.distributed.parallel_state import GroupCoordinator
        from sglang.srt.utils import numa_utils

        parallel.C_CPUGroupCoordinatorHook.hook(GroupCoordinator)
        if "SGLANG_CPU_OMP_THREADS_BIND" not in os.environ:
            bind = numa_utils.init_threads_binding

            def bind_simulator_worker(*, numa_index, world_size):
                # Folded workers can still outnumber the host's NUMA nodes.
                nodes = numa_utils.get_cpu_ids_by_node()
                if nodes and (world_size > len(nodes) or numa_index >= len(nodes)):
                    return nodes[numa_index % len(nodes)]
                return bind(numa_index=numa_index, world_size=world_size)

            with patch.object(
                numa_utils, "init_threads_binding", bind_simulator_worker
            ):
                return run_scheduler_process(*args, **kwargs)
    return run_scheduler_process(*args, **kwargs)


def run_simulator_detokenizer_process(*args, **kwargs):
    """Spawn-safe detokenizer entry point which installs SGLang Simulator before imports."""
    install_simulator_hooks()

    # Install hooks before transitive schedule_batch and memory_pool imports
    # so this CPU-only process does not load real GPU kernels.
    from sglang.srt.managers.detokenizer_manager import run_detokenizer_process

    return run_detokenizer_process(*args, **kwargs)
