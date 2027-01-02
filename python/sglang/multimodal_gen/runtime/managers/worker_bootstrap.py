# SPDX-License-Identifier: Apache-2.0

"""Import-safe specifications and entry points for diffusion child processes.

``multiprocessing`` unpickles a target's arguments before calling the target.
Runtime objects therefore cannot cross this boundary directly: merely passing
``ServerArgs`` used to import the diffusion configuration graph before worker
bootstrap began. ``ServerArgsPayload`` keeps that object graph opaque until the
child reaches the explicit runtime-activation phase.

``spawn`` re-executes the launching script's module scope earlier still, before
any argument is unpickled, so an offline script may bind only the
``DiffGenerator`` proxy and ``_PRE_ACTIVATION_MODULES`` at module scope; every
other diffusion import belongs inside its ``if __name__ == "__main__":`` guard.
A violation is reported rather than silently tolerated.

Keep module scope limited to the standard library and import-neutral types.
"""

from __future__ import annotations

import atexit
import ctypes
import gc
import importlib
import logging
import multiprocessing
import os
import sys
import threading
from concurrent.futures import Future
from contextlib import nullcontext, suppress
from dataclasses import dataclass, field, replace
from datetime import timedelta
from typing import TYPE_CHECKING, NamedTuple

if TYPE_CHECKING:
    from multiprocessing.connection import Connection

    from sglang.multimodal_gen.runtime.server_args import ServerArgs

# A local SDMA failure can leave healthy peers blocked inside RCCL.
SDMA_FAILURE_EXIT_CODE = 72

_DIFFUSION_PREFIX = "sglang.multimodal_gen."
# Exit status of a worker that could not import the pipeline its launcher
# resolved by name (EX_CONFIG).
PIPELINE_IMPORT_FAILED_EXIT_CODE = 78
_RUNTIME_NAMESPACES = (
    "sglang.multimodal_gen.runtime",
    "sglang.multimodal_gen.runtime.managers",
)
# What may legitimately be imported this early: bootstrap's own imports, and the
# platform and plugin modules that every plugin loads and the contract keeps
# import-safe. Listing these rather than their complement keeps the check
# complete as subpackages are added.
_PRE_ACTIVATION_MODULES = (
    "sglang.multimodal_gen.envs",
    "sglang.multimodal_gen.runtime.platforms",
    "sglang.multimodal_gen.runtime.utils",
    "sglang.multimodal_gen.runtime.managers.early_workers",
    "sglang.multimodal_gen.runtime.managers.worker_bootstrap",
)
_MAX_REPORTED_MODULES = 5


def _warn_if_runtime_imported_early() -> None:
    """Name the modules that this child imported ahead of its own lifecycle."""
    early = sorted(
        name
        for name in list(sys.modules)
        if name.startswith(_DIFFUSION_PREFIX)
        and name not in _RUNTIME_NAMESPACES
        and not name.startswith(_PRE_ACTIVATION_MODULES)
    )
    if not early:
        return

    listed = ", ".join(early[:_MAX_REPORTED_MODULES])
    if len(early) > _MAX_REPORTED_MODULES:
        listed += f" (+{len(early) - _MAX_REPORTED_MODULES} more)"
    # In a spawned child __main__ is the re-executed launching script, which is
    # the file whose imports have to move.
    script = vars(sys.modules["__main__"]).get("__file__", "the launching script")
    logging.getLogger(__name__).warning(
        "Diffusion runtime modules were imported before this worker initialized "
        "its platform: %s. spawn re-executes %s at module scope in every child, "
        "so these were built ahead of platform initialization and hook "
        "application, and the classes and registrations they created are "
        'already past reach. Move the import inside if __name__ == "__main__": '
        "or into the function that uses it.",
        listed,
        script,
    )


class GpuSetup(NamedTuple):
    """What a worker needs to set up its GPU before it can read its server args."""

    # None for a single GPU, whose group has no peers to connect
    init_method: str | None
    world_size: int
    timeout: int | None


@dataclass(frozen=True, slots=True)
class ServerArgsPayload:
    """Defer configuration imports until after backend activation."""

    data: bytes = field(repr=False)
    bindings: tuple[tuple[str, str], ...] = field(repr=False)
    config_names: tuple = field(default=(), repr=False)

    @classmethod
    def capture(cls, server_args: ServerArgs) -> ServerArgsPayload:
        from sglang.multimodal_gen import registry
        from sglang.multimodal_gen.runtime.managers.config_wire import ConfigEncoder

        encoder = ConfigEncoder()
        data = encoder.encode(server_args)
        config_names = registry.get_resolved_config_names(
            getattr(server_args, "model_path", None),
            (getattr(server_args, "component_paths", None) or {}).get("transformer"),
        )
        return cls(data, tuple(encoder.bindings), config_names)

    def materialize(self) -> ServerArgs:
        from sglang.multimodal_gen import registry
        from sglang.multimodal_gen.runtime.managers.config_wire import ConfigDecoder
        from sglang.multimodal_gen.runtime.server_args import ServerArgs

        server_args = ConfigDecoder(self.bindings).decode(self.data)
        if not isinstance(server_args, ServerArgs):
            raise TypeError("Bootstrap payload did not contain diffusion ServerArgs")
        registry.use_resolved_config_names(self.config_names)
        return server_args


class WorkerPipelineImportError(RuntimeError):
    """A worker could not import the pipeline its launcher resolved by name."""


@dataclass(frozen=True, slots=True)
class SchedulerProcessSpec:
    """Everything a scheduler child needs, without eagerly importing runtime state."""

    local_rank: int
    rank: int
    server_args: ServerArgsPayload
    # None for a worker that started before its spec and has the pipe already
    pipe_writer: Connection | None
    # The launcher resolved the model under registry.defer_pipeline_import(),
    # so this process resolves it the same way and reports a failed import.
    defer_pipeline_import: bool = False
    # variables that the launcher set after it started this process
    environ: dict[str, str] = field(default_factory=dict)
    # None if the worker sets up its GPU after the imports
    gpu_setup: GpuSetup | None = None


def bootstrap_scheduler_process(spec: SchedulerProcessSpec) -> None:
    """Initialize a child in dependency order, then invoke its worker."""
    known: Future[SchedulerProcessSpec] = Future()
    known.set_result(spec)
    # Every rank re-executes the same script, so one rank reporting is enough.
    _bootstrap_scheduler_process(known, report_early_imports=spec.rank == 0)


def bootstrap_early_scheduler_process(
    spec_reader: Connection, pipe_writer: Connection, report_early_imports: bool
) -> None:
    """Run the worker whose spec arrives while this process imports the runtime.

    Until then the launcher can fail or turn out not to need this worker. It
    reports that itself, so this process ends without a message of its own.
    """
    from sglang.multimodal_gen.runtime.utils.process import init_gpu_drivers

    coming: Future[SchedulerProcessSpec] = Future()

    def receive() -> None:
        try:
            name, spec = spec_reader.recv()
        except BaseException:
            os._exit(1)
        multiprocessing.current_process().name = name
        os.environ.update(spec.environ)
        coming.set_result(replace(spec, pipe_writer=pipe_writer))

    threading.Thread(target=receive, name="worker spec", daemon=True).start()
    threading.Thread(target=init_gpu_drivers, name="gpu-drivers", daemon=True).start()
    try:
        _bootstrap_scheduler_process(coming, report_early_imports)
    except BaseException:
        coming.result()
        raise


def _bootstrap_scheduler_process(
    coming: Future[SchedulerProcessSpec], report_early_imports: bool
) -> None:
    # Arm PDEATHSIG before any vendor code runs: everything below can block,
    # and a child that hangs there would outlive a dead launcher.
    from sglang.multimodal_gen.runtime.utils.process import (
        cache_package_distributions,
        defer_full_gc_for_imports,
        hold_nvml,
        kill_itself_when_parent_died,
        use_thread_lock_for_tqdm,
    )

    kill_itself_when_parent_died()
    use_thread_lock_for_tqdm()
    hold_nvml()

    if report_early_imports:
        _warn_if_runtime_imported_early()

    with cache_package_distributions(), defer_full_gc_for_imports(young=True):
        # Platform initialization is the first extensible runtime action. In
        # particular it precedes plugin callbacks and hook target resolution, both
        # of which may import arbitrary runtime modules.
        from sglang.multimodal_gen.runtime.platforms import initialize_current_platform

        initialize_current_platform()
        gpu_ready = _set_up_gpu_early(coming)

        from sglang.multimodal_gen.runtime.platforms.plugins import (
            apply_plugin_hooks,
            load_plugins,
        )

        load_plugins()
        apply_plugin_hooks()

        from sglang.multimodal_gen.runtime.platforms import current_platform

        # An NPU worker needs its server args before this import, see below.
        if not coming.done() and not current_platform.is_npu():
            importlib.import_module("sglang.multimodal_gen.runtime.managers.gpu_worker")

        spec = coming.result()
        if allocator := spec.environ.get("PYTORCH_CUDA_ALLOC_CONF"):
            import torch

            torch._C._accelerator_setAllocatorSettings(allocator)
        server_args = spec.server_args.materialize()

        # Importing gpu_worker can initialize the NPU via Triton autotuning.
        # CANN 9.2 must see MindIE-SD's custom operators before that happens.
        if current_platform.is_npu():
            _preload_mindiesd(server_args)

        # Resolve the function from its module after hook application. A ``from``
        # binding created earlier would retain the unpatched callable.
        from sglang.multimodal_gen.runtime.managers import gpu_worker

        # Each later full collection would trace the million objects of these
        # imports again. nanobind reports them as leaked if they are still
        # frozen at exit.
        gc.freeze()
        atexit.register(gc.unfreeze)

    _hash_triton_early()
    if spec.gpu_setup is not None:
        gpu_ready.result()

    if not spec.defer_pipeline_import:
        gpu_worker.run_scheduler_process(
            local_rank=spec.local_rank,
            rank=spec.rank,
            server_args=server_args,
            pipe_writer=spec.pipe_writer,
        )
        return

    from sglang.multimodal_gen import registry

    try:
        with registry.defer_pipeline_import():
            gpu_worker.run_scheduler_process(
                local_rank=spec.local_rank,
                rank=spec.rank,
                server_args=server_args,
                pipe_writer=spec.pipe_writer,
            )
    except registry.PipelineImportError as error:
        # The launcher resolves the model again with the pipeline imported
        # there, which falls back to Diffusers or reports the failure.
        logging.getLogger(__name__).warning("Worker %d: %s", spec.rank, error)
        sys.exit(PIPELINE_IMPORT_FAILED_EXIT_CODE)


def _hash_triton_early() -> None:
    # The key of every cached kernel contains a hash of the compiler library, which
    # has 500 MB. Triton computes it once per process, without the GIL, so a thread
    # does it while the model loads, before the first request needs it.
    # Triton 3.2 to 3.4 keep the function elsewhere.
    triton_key = getattr(sys.modules.get("triton.runtime.cache"), "triton_key", None)
    if triton_key is not None:
        threading.Thread(target=triton_key, name="triton-key", daemon=True).start()


def _preload_mindiesd(server_args: ServerArgs) -> None:
    from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
        MiniMaxH3DiTConfig,
    )
    from sglang.multimodal_gen.configs.pipeline_configs.magi2 import (
        Magi2BasePipelineConfig,
    )

    backends = set(server_args.component_attention_backends.values())
    backends.add((server_args.attention_backend or "").lower())
    for roles in server_args.component_attention_backend_roles.values():
        backends.update(roles.values())
    precision = (server_args.attention_backend_config or {}).get("precision")
    if backends & {"ascend_sparse_attn", "laser_attn"} or (
        "fa" in backends and precision not in (None, "bf16")
    ):
        import mindiesd  # noqa: F401

        if "ascend_sparse_attn" in backends and isinstance(
            server_args.pipeline_config, Magi2BasePipelineConfig
        ):
            # Check the plugin and the MAGI-2 options before the MXFP8 load.
            from sglang.multimodal_gen.runtime.models.dits.magi2_npu import (
                magi2_mix_sparsity,
                preflight_mixed_attention,
            )

            magi2_mix_sparsity(server_args.attention_backend_config)
            preflight_mixed_attention()
    elif isinstance(
        getattr(server_args.pipeline_config, "dit_config", None),
        MiniMaxH3DiTConfig,
    ):
        # MiniMax-H3 DiT blocks use MindIE-SD fused modulation ops, which must
        # register their custom OPP library before NPU initialization.
        try:
            import mindiesd  # noqa: F401
        except ImportError:
            pass

    elif isinstance(server_args.pipeline_config, Magi2BasePipelineConfig):
        # Register custom operators before the NPU runtime initializes.
        try:
            import mindiesd  # noqa: F401
        except (ImportError, OSError, RuntimeError, AttributeError) as exc:
            logging.getLogger(__name__).warning(
                "Optional MindIE-SD preload failed: %s", exc
            )


def _set_up_gpu_early(coming: Future[SchedulerProcessSpec]) -> Future[None]:
    # A thread creates the CUDA context and the default process group beside the
    # imports. init_distributed_environment makes the same call for a worker that has
    # no default group yet, so ranks that take either path meet. The thread imports
    # nothing, since two threads that import the same module can see half of it.
    from sglang.multimodal_gen.runtime.platforms import current_platform

    done: Future[None] = Future()

    def set_up() -> None:
        try:
            spec = coming.result()
            if spec.gpu_setup is not None and current_platform.is_cuda():
                _create_cuda_context(spec.local_rank)
                _create_default_group(spec.gpu_setup, spec.local_rank, spec.rank)
        except BaseException as error:
            done.set_exception(error)
        else:
            done.set_result(None)

    threading.Thread(target=set_up, name="gpu-setup", daemon=True).start()
    return done


def _create_default_group(setup: GpuSetup, local_rank: int, rank: int) -> None:
    import torch

    if setup.init_method is None:
        return
    device = torch.device("cuda", local_rank)
    torch.cuda.set_device(device)
    torch.distributed.init_process_group(
        backend="nccl",
        init_method=setup.init_method,
        world_size=setup.world_size,
        rank=rank,
        device_id=device,
        timeout=None if setup.timeout is None else timedelta(seconds=setup.timeout),
    )


def _create_cuda_context(device: int) -> None:
    # torch.cuda.set_device holds the GIL meanwhile, which would stop the imports.
    import torch

    major = str(torch.version.cuda).partition(".")[0]
    with suppress(OSError):
        ctypes.CDLL(f"libcudart.so.{major}").cudaSetDevice(device)


def bootstrap_stage_role(server_args: ServerArgsPayload) -> None:
    from sglang.multimodal_gen.runtime.platforms import initialize_current_platform
    from sglang.multimodal_gen.runtime.utils.process import kill_itself_when_parent_died

    kill_itself_when_parent_died()
    initialize_current_platform()

    from sglang.multimodal_gen.runtime.platforms.plugins import (
        apply_plugin_hooks,
        load_plugins,
    )

    load_plugins()
    apply_plugin_hooks()

    from sglang.multimodal_gen.runtime.disaggregation.deployment.launch import (
        launch_stage_deployment,
    )

    launch_stage_deployment(server_args.materialize())


def bootstrap_http_server_process(
    server_args: ServerArgsPayload,
    worker_pids: tuple[int, ...] = (),
    defer_pipeline_import: bool = False,
) -> None:
    from sglang.multimodal_gen.runtime.utils.process import (
        defer_full_gc_for_imports,
        kill_itself_when_parent_died,
    )

    kill_itself_when_parent_died()

    _warn_if_runtime_imported_early()

    with defer_full_gc_for_imports():
        # No initialize_current_platform() here: this child serves HTTP and never
        # touches the device, so it has no reason to bring up a vendor backend.
        from sglang.multimodal_gen.runtime.platforms.plugins import (
            apply_plugin_hooks,
            load_plugins,
        )

        load_plugins()
        apply_plugin_hooks()

        from sglang.multimodal_gen import registry
        from sglang.multimodal_gen.runtime.entrypoints import launch_server

        materialized = server_args.materialize()

    with registry.defer_pipeline_import() if defer_pipeline_import else nullcontext():
        launch_server.launch_http_server_only(materialized, worker_pids=worker_pids)
