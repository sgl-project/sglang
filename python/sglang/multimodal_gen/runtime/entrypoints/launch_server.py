# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

import atexit
import gc
import importlib
import multiprocessing as mp
import os
import sys
import threading
import time
import traceback
from collections.abc import Callable
from contextlib import ExitStack, suppress
from dataclasses import replace
from functools import partial
from multiprocessing.connection import Connection, wait
from typing import TYPE_CHECKING

import uvicorn

from sglang.multimodal_gen.registry import (
    defer_pipeline_import,
    is_pipeline_import_deferred,
    register_builtin_configs,
)
from sglang.multimodal_gen.runtime.disaggregation.roles import RoleType
from sglang.multimodal_gen.runtime.entrypoints.control_requests import ShutdownReq
from sglang.multimodal_gen.runtime.entrypoints.openai.realtime.registry import (
    get_realtime_model_adapter_cls,
)
from sglang.multimodal_gen.runtime.entrypoints.scheduler_client import SchedulerClient
from sglang.multimodal_gen.runtime.managers.early_workers import take_early_workers
from sglang.multimodal_gen.runtime.managers.worker_bootstrap import (
    PIPELINE_IMPORT_FAILED_EXIT_CODE,
    SDMA_FAILURE_EXIT_CODE,
    GpuSetup,
    SchedulerProcessSpec,
    ServerArgsPayload,
    WorkerPipelineImportError,
    bootstrap_http_server_process,
    bootstrap_scheduler_process,
)
from sglang.multimodal_gen.runtime.observability.logging import configure_logger
from sglang.multimodal_gen.runtime.observability.metrics import (
    configure_metrics,
    start_role_metrics_server,
)
from sglang.multimodal_gen.runtime.observability.trace_wrapper import (
    init_diffusion_tracing,
)
from sglang.multimodal_gen.runtime.platforms.plugins import apply_plugin_hooks
from sglang.multimodal_gen.runtime.server_args import (
    ServerArgs,
    configure_media_url_policy,
    prepare_server_args,
    set_global_server_args,
)
from sglang.multimodal_gen.runtime.utils.common import is_port_available
from sglang.multimodal_gen.runtime.utils.logging_utils import logger
from sglang.multimodal_gen.runtime.utils.process import (
    kill_process_tree,
)
from sglang.srt.utils.network import NetworkAddress
from sglang.srt.utils.numa_utils import spawn_on_gpu_numa_node

if TYPE_CHECKING:
    from sglang.multimodal_gen.runtime.disaggregation.orchestrator import (
        DiffusionServer,
    )

_SCHEDULER_SHUTDOWN_TIMEOUT_MS = 5000
_WORKER_JOIN_TIMEOUT_S = 10
_WORKER_TERMINATE_TIMEOUT_S = 1
_WORKER_KILL_TIMEOUT_S = 1


def _find_available_port(
    start: int = 10000, avoid: set[int] | None = None, max_attempts: int = 100
) -> int:
    """Find an available port starting from *start*, skipping ports in *avoid*."""
    if avoid is None:
        avoid = set()
    port = max(1024, min(start, 65535))
    for _ in range(max_attempts):
        if port not in avoid and is_port_available(port):
            return port
        port += 1
        if port > 65535:
            port = 1024
    raise RuntimeError(
        f"No available port found after {max_attempts} attempts (start={start})"
    )


def _process_names(processes) -> str:
    return ", ".join(p.name for p in processes)


def _join_processes_with_deadline(processes, timeout_s: float) -> None:
    deadline = time.monotonic() + timeout_s
    for process in processes:
        remaining_s = max(0.0, deadline - time.monotonic())
        process.join(timeout=remaining_s)


def _terminate_alive_processes(processes, timeout_s: float) -> list:
    alive = [p for p in processes if p.is_alive()]
    if not alive:
        return []

    logger.warning(
        "Terminating worker process(es): %s",
        _process_names(alive),
    )
    for process in alive:
        process.terminate()
    _join_processes_with_deadline(alive, timeout_s)
    return [p for p in alive if p.is_alive()]


def _kill_alive_processes(processes, timeout_s: float) -> None:
    alive = [p for p in processes if p.is_alive()]
    if not alive:
        return

    logger.warning(
        "Worker process(es) did not terminate in time; killing: %s",
        _process_names(alive),
    )
    for process in alive:
        process.kill()
    _join_processes_with_deadline(alive, timeout_s)


def _raise_if_pipeline_import_failed(process: mp.Process) -> None:
    if process.exitcode == PIPELINE_IMPORT_FAILED_EXIT_CODE:
        raise WorkerPipelineImportError(
            f"{process.name} could not import the model's pipeline. "
            "Check the worker logs."
        )


def _watch_sdma_workers(processes: list[mp.Process]) -> None:
    # A failed non-output rank cannot rely on the scheduler to broadcast shutdown.
    pending = {p.sentinel: p for p in processes}
    while pending:
        for fd in wait(pending):
            worker = pending.pop(fd)
            # The sentinel can close just before the exit status is available.
            worker.join()
            if worker.exitcode == SDMA_FAILURE_EXIT_CODE:
                logger.error("SDMA failed on %s, stopping local workers", worker.name)
                alive = _terminate_alive_processes(
                    processes, _WORKER_TERMINATE_TIMEOUT_S
                )
                _kill_alive_processes(alive, _WORKER_KILL_TIMEOUT_S)
                return


def _request_monolithic_scheduler_shutdown(server_args: ServerArgs) -> None:
    if server_args.disagg_role != RoleType.MONOLITHIC:
        return

    client = SchedulerClient()
    try:
        client.initialize(server_args)
        client.forward(ShutdownReq(), timeout_ms=_SCHEDULER_SHUTDOWN_TIMEOUT_MS)
    except Exception as e:
        logger.warning("Failed to request graceful scheduler shutdown: %s", e)
    finally:
        client.close()


def shutdown_scheduler_processes(
    server_args: ServerArgs | None,
    processes: list,
    *,
    request_shutdown: bool = True,
) -> None:
    if not processes:
        return

    if request_shutdown and server_args is not None:
        _request_monolithic_scheduler_shutdown(server_args)

    _join_processes_with_deadline(processes, _WORKER_JOIN_TIMEOUT_S)
    alive = _terminate_alive_processes(processes, _WORKER_TERMINATE_TIMEOUT_S)
    _kill_alive_processes(alive, _WORKER_KILL_TIMEOUT_S)


def _import_http_server(server_args: ServerArgs) -> None:
    # In sequence: two threads that import at once can see each other's modules
    # half loaded.
    importlib.import_module("sglang.multimodal_gen.runtime.entrypoints.http_server")
    # A realtime adapter imports its pipeline's stages, and they the loaders.
    # Loaded here, the first session does not wait for it.
    get_realtime_model_adapter_cls(server_args)


def _report_preload(preload: Callable[[], None], writer: Connection) -> None:
    # The launch may have failed meanwhile, which closes the other end.
    with writer, suppress(OSError):
        try:
            preload()
        except BaseException:
            writer.send({"status": "error", "error": traceback.format_exc()})
        else:
            writer.send({"status": "ready"})


def _start_scheduler_processes(
    server_args: ServerArgsPayload,
    ranks: list[tuple[int, int]],
    name_prefix: str,
    numa_node: list[int] | None = None,
    preload: Callable[[], None] | None = None,
    gpu_setup: GpuSetup | None = None,
) -> list[mp.Process]:
    """Spawn a worker group, owning its pipes and children until all ranks are ready.

    Each rank starts on its GPU's NUMA node (``numa_node``, or the node NVML
    reports), so its CPU work runs on local cores from the first import.
    """
    context = mp.get_context("spawn")
    processes = []
    pending = {}
    # workers resolve the model the way this process did
    import_deferred = is_pipeline_import_deferred()
    with ExitStack() as pipes:
        try:
            # A worker that start_early_workers has started only gets its spec here,
            # and does gpu_setup during its imports.
            early_workers = take_early_workers([gpu for gpu, _ in ranks], numa_node)
            processes.extend(worker.process for worker in early_workers.values())
            # A rank that waits for rank 0 tries again at growing intervals, so all
            # ranks create the default group at the same point of their start.
            if len(early_workers) < len(ranks) or not all(
                worker.numa_settled for worker in early_workers.values()
            ):
                gpu_setup = None
            # all ranks must start before any waits for NCCL initialization
            for local_rank, rank in ranks:
                name = f"{name_prefix}{rank}"
                spec = SchedulerProcessSpec(
                    local_rank,
                    rank,
                    server_args,
                    None,
                    import_deferred,
                )
                if worker := early_workers.get(local_rank):
                    pipes.enter_context(worker.reader)
                    worker.send_spec(name, replace(spec, gpu_setup=gpu_setup))
                    pending[worker.reader] = worker.process
                    continue
                reader, writer = context.Pipe(duplex=False)
                pipes.enter_context(reader)
                pipes.enter_context(writer)
                process = context.Process(
                    target=bootstrap_scheduler_process,
                    args=(replace(spec, pipe_writer=writer),),
                    name=name,
                    daemon=True,
                )
                with spawn_on_gpu_numa_node(numa_node, local_rank):
                    process.start()
                processes.append(process)
                writer.close()
                pending[reader] = process

            # It counts as one more participant, so its failure stops the launch while
            # the workers load, and nothing is served before it has ended.
            if preload is not None:
                reader, writer = context.Pipe(duplex=False)
                pipes.enter_context(reader)
                pending[reader] = threading.Thread(
                    target=_report_preload,
                    args=(preload, writer),
                    name="HTTP server import",
                    daemon=True,
                )
                pending[reader].start()
            # watch every child, including ready ranks, while its peers initialize
            sentinels = {p.sentinel: p for p in processes}
            while pending:
                ready = wait([*pending, *sentinels])
                for handle in ready:
                    if handle in sentinels:
                        process = sentinels[handle]
                        process.join()
                        if import_deferred:
                            _raise_if_pipeline_import_failed(process)
                        raise RuntimeError(
                            f"{process.name} exited during initialization "
                            f"(exit code {process.exitcode}). Check the worker logs."
                        )
                for reader in ready:
                    process = pending.pop(reader)
                    try:
                        data = reader.recv()
                    except EOFError as error:
                        if import_deferred:
                            # An exiting worker closes its pipe before its sentinel.
                            process.join(_WORKER_JOIN_TIMEOUT_S)
                            _raise_if_pipeline_import_failed(process)
                        raise RuntimeError(
                            f"{process.name} closed its startup pipe before ready. "
                            "Check the worker logs."
                        ) from error
                    if data["status"] != "ready":
                        raise RuntimeError(
                            f"{process.name} failed to initialize: "
                            f"{data.get('error', data)}"
                        )
                    reader.close()
        except BaseException:
            alive = _terminate_alive_processes(processes, _WORKER_TERMINATE_TIMEOUT_S)
            _kill_alive_processes(alive, _WORKER_KILL_TIMEOUT_S)
            raise
    return processes


def launch_server(server_args: ServerArgs, launch_http_server: bool = True):
    """
    Args:
        launch_http_server: False for offline local mode
    """
    apply_plugin_hooks()
    configure_logger(server_args)

    # Start a new server with multiple worker processes
    if server_args.enable_metrics:
        configure_metrics()
    logger.info("Starting server...")

    # num_gpus is the total world size across every node; each node runs
    # its own num_gpus // nnodes local workers, offset by node_rank into the
    # global rank space (mirrors srt's tp_size_per_node convention). With
    # nnodes == 1 this is exactly the prior single-node arithmetic.
    num_gpus = server_args.num_gpus
    nnodes = server_args.nnodes
    node_rank = server_args.node_rank
    local_num_gpus = num_gpus // nnodes
    rank_offset = node_rank * local_num_gpus
    local_gpu_ids = server_args.gpu_ids
    if local_gpu_ids is None:
        local_gpu_ids = [
            server_args.base_gpu_id + i if server_args.stage_role else i
            for i in range(local_num_gpus)
        ]
    if len(local_gpu_ids) != local_num_gpus:
        raise ValueError("--gpu-ids must contain one device per local worker")
    server_args_payload = ServerArgsPayload.capture(server_args)
    processes = _start_scheduler_processes(
        server_args_payload,
        [(gpu_id, rank_offset + i) for i, gpu_id in enumerate(local_gpu_ids)],
        "sglang-diffusionWorker-",
        numa_node=server_args.numa_node,
        preload=(
            partial(_import_http_server, server_args)
            if launch_http_server and node_rank == 0
            else None
        ),
        # The nodes start at times of their own.
        gpu_setup=(
            GpuSetup(
                init_method=(
                    NetworkAddress("127.0.0.1", server_args.master_port).to_tcp()
                    if server_args.num_gpus > 1
                    else None
                ),
                world_size=server_args.num_gpus,
                timeout=server_args.dist_timeout,
            )
            if nnodes == 1
            else None
        ),
    )

    if local_num_gpus > 1:
        from sglang.multimodal_gen.runtime.platforms import current_platform

        if current_platform.is_rocm():
            threading.Thread(
                target=_watch_sdma_workers, args=(processes,), daemon=True
            ).start()

    logger.debug("All workers are ready")
    logger.info("[server-load] workers_ready_monotonic_ns=%d", time.monotonic_ns())

    if node_rank != 0:
        # The TokenizerManager / HTTP surface lives on the node that owns
        # global rank 0; this node only hosts local workers, which tear
        # down together with the distributed group on shutdown.
        logger.info(
            "Node %d ready with %d local worker(s); no local HTTP surface.",
            node_rank,
            local_num_gpus,
        )
        try:
            for p in processes:
                p.join()
        finally:
            shutdown_scheduler_processes(None, processes, request_shutdown=False)
        return processes

    if launch_http_server:
        if server_args.pipeline_config.supports_action_endpoint():
            logger.info(
                "Action generation endpoint ready: model=%s; per-request details are "
                "debug-only (use --log-level debug).",
                server_args.served_model_name,
            )
        logger.info("Starting FastAPI server.")
        if server_args.webui:
            logger.info("Launch FastAPI server in another process because of webui.")
            http_server_process = mp.get_context("spawn").Process(
                target=bootstrap_http_server_process,
                args=(
                    server_args_payload,
                    tuple(p.pid for p in processes),
                    is_pipeline_import_deferred(),
                ),
                name="sglang-diffusion-webui",
                daemon=True,
            )
            http_server_process.start()
        else:
            try:
                launch_http_server_only(
                    server_args, worker_pids=tuple(p.pid for p in processes)
                )
            finally:
                shutdown_scheduler_processes(server_args, processes)

    return processes


def _result_endpoint(host: str, base_port: int, role: RoleType) -> str:
    return f"tcp://{host}:{base_port + ServerArgs.DISAGG_RESULT_PORT_OFFSETS[role]}"


def launch_pool_disagg_server(
    server_args: ServerArgs,
    encoder_gpus: list[list[int]],
    denoiser_gpus: list[list[int]],
    decoder_gpus: list[list[int]],
    launch_http_server: bool = True,
):
    """Launch a pool-based disaggregated server with N:M:K independent role instances.

    DiffusionServer orchestrates the full pipeline, dispatching at every
    role transition (Encoder → Denoiser → Decoder).

    Args:
        server_args: Base server configuration
        encoder_gpus: List of GPU ID lists, one per encoder instance.
            e.g., [[0], [2]] for 2 encoder instances on GPUs 0 and 2.
        denoiser_gpus: List of GPU ID lists, one per denoiser instance.
            e.g., [[1], [3]] for 2 denoiser instances.
        decoder_gpus: List of GPU ID lists, one per decoder instance.
            e.g., [[0], [2]] for 2 decoder instances (can share with encoder).
        launch_http_server: Whether to launch the HTTP server.

    Example:
        launch_pool_disagg_server(server_args,
            encoder_gpus=[[0], [2]],
            denoiser_gpus=[[1], [3]],
            decoder_gpus=[[0], [2]],
        )
    """
    from sglang.multimodal_gen.runtime.disaggregation.orchestrator import (
        DiffusionServer,
    )
    from sglang.multimodal_gen.runtime.entrypoints.openai.utils import (
        resolve_sampling_params_cls,
    )

    configure_logger(server_args)

    num_encoders = len(encoder_gpus)
    if server_args.enable_metrics:
        configure_metrics()
    num_denoisers = len(denoiser_gpus)
    num_decoders = len(decoder_gpus)
    logger.info(
        "Starting pool disagg server: %d encoder(s), %d denoiser(s), %d decoder(s)...",
        num_encoders,
        num_denoisers,
        num_decoders,
    )

    # All role processes run on this machine, regardless of the HTTP host.
    host = "127.0.0.1"

    def find_port(start):
        return _find_available_port(start)

    # Allocate endpoints
    port_cursor = server_args.scheduler_port + 3000

    # Per-instance work endpoints (instance binds PULL, DS connects PUSH)
    encoder_work_endpoints = []
    for i in range(num_encoders):
        p = find_port(port_cursor)
        encoder_work_endpoints.append(f"tcp://{host}:{p}")
        port_cursor = p + 1

    denoiser_work_endpoints = []
    for i in range(num_denoisers):
        p = find_port(port_cursor)
        denoiser_work_endpoints.append(f"tcp://{host}:{p}")
        port_cursor = p + 1

    decoder_work_endpoints = []
    for i in range(num_decoders):
        p = find_port(port_cursor)
        decoder_work_endpoints.append(f"tcp://{host}:{p}")
        port_cursor = p + 1

    # Per-role-type result endpoints (DS binds PULL, instances connect PUSH)
    # Deterministic convention: scheduler_port + DISAGG_RESULT_PORT_OFFSETS[role]
    base_port = server_args.scheduler_port
    encoder_result_ep = _result_endpoint(host, base_port, RoleType.ENCODER)
    denoiser_result_ep = _result_endpoint(host, base_port, RoleType.DENOISER)
    decoder_result_ep = _result_endpoint(host, base_port, RoleType.DECODER)

    logger.info(
        "Pool endpoints allocated: %d work + 3 result endpoints",
        num_encoders + num_denoisers + num_decoders,
    )

    # Launch all role instances
    all_processes = []

    role_configs = [
        (RoleType.ENCODER, encoder_gpus, encoder_work_endpoints, encoder_result_ep),
        (
            RoleType.DENOISER,
            denoiser_gpus,
            denoiser_work_endpoints,
            denoiser_result_ep,
        ),
        (RoleType.DECODER, decoder_gpus, decoder_work_endpoints, decoder_result_ep),
    ]

    with ExitStack() as startup:
        startup.callback(_kill_alive_processes, all_processes, _WORKER_KILL_TIMEOUT_S)
        startup.callback(
            _terminate_alive_processes, all_processes, _WORKER_TERMINATE_TIMEOUT_S
        )
        for role_type, gpu_lists, work_eps, result_ep in role_configs:
            for inst_idx, gpu_ids in enumerate(gpu_lists):
                num_role_gpus = len(gpu_ids)

                role_args = server_args.for_disagg_role(
                    role_type,
                    pool_work_endpoint=work_eps[inst_idx],
                    pool_result_endpoint=result_ep,
                    num_gpus=num_role_gpus,
                    warmup_mode="request" if role_type == RoleType.ENCODER else "off",
                    scheduler_port=find_port(port_cursor),
                    master_port=find_port(port_cursor + 100),
                )
                port_cursor = role_args.master_port + 100
                role_args_payload = ServerArgsPayload.capture(role_args)

                # local_rank is a physical GPU id, independent of visible-device remapping
                all_processes.extend(
                    _start_scheduler_processes(
                        role_args_payload,
                        [(gpu_id, rank) for rank, gpu_id in enumerate(gpu_ids)],
                        f"sglang-pool-{role_type.value}-{inst_idx}-r",
                        numa_node=role_args.numa_node,
                        preload=(
                            partial(_import_http_server, server_args)
                            if launch_http_server and not all_processes
                            else None
                        ),
                    )
                )

                logger.info(
                    "Pool %s[%d] ready on GPU(s) %s (work=%s)",
                    role_type.value.upper(),
                    inst_idx,
                    gpu_ids,
                    work_eps[inst_idx],
                )

        logger.info("All pool role instances ready")

        # Start DiffusionServer
        frontend_endpoint = server_args.scheduler_endpoint

        diffusion_server = DiffusionServer(
            sampling_params_cls=resolve_sampling_params_cls(server_args),
            frontend_endpoint=frontend_endpoint,
            encoder_work_endpoints=encoder_work_endpoints,
            denoiser_work_endpoints=denoiser_work_endpoints,
            decoder_work_endpoints=decoder_work_endpoints,
            encoder_result_endpoint=encoder_result_ep,
            denoiser_result_endpoint=denoiser_result_ep,
            decoder_result_endpoint=decoder_result_ep,
            dispatch_policy_name=server_args.disagg_dispatch_policy,
            timeout_s=float(server_args.disagg_timeout),
            server_args=server_args,
        )
        startup.callback(diffusion_server.stop)
        diffusion_server.start()

        if not diffusion_server.wait_ready(timeout=30.0):
            raise RuntimeError(
                "DiffusionServer failed to bind sockets within 30 seconds"
            )

        startup.pop_all()

    if launch_http_server:
        logger.info(
            "Starting FastAPI server (connected to DiffusionServer at port %d).",
            server_args.scheduler_port,
        )
        try:
            launch_http_server_only(
                server_args,
                worker_pids=tuple(p.pid for p in all_processes),
                disagg_server=diffusion_server,
            )
        finally:
            diffusion_server.stop()
            shutdown_scheduler_processes(
                server_args, all_processes, request_shutdown=False
            )

    return all_processes


def launch_http_server_only(
    server_args,
    *,
    worker_pids: tuple[int, ...] = (),
    disagg_server: "DiffusionServer | None" = None,
):
    # The HTTP stack imports most of the runtime; the launcher loads it after
    # the workers have their spec.
    from sglang.multimodal_gen.runtime.entrypoints.http_server import create_app

    # Registered already unless the model is a single .safetensors file with its
    # pipeline's name, and a request must not wait for it.
    register_builtin_configs()
    init_diffusion_tracing(server_args, "DiffHTTPServer")

    # set for endpoints to access global_server_args
    set_global_server_args(server_args)
    configure_media_url_policy(server_args)
    app = create_app(server_args, worker_pids=worker_pids, disagg_server=disagg_server)
    uvicorn.run(
        app,
        use_colors=True,
        log_level=server_args.log_level,
        host=server_args.host,
        port=server_args.port,
        reload=False,
        ws_per_message_deflate=False,
        timeout_graceful_shutdown=server_args.http_graceful_shutdown_timeout,
    )


def parse_url_string(url_str: str | None) -> list[str]:
    """Parse a semicolon-separated URL string into a list.

    Example: "tcp://10.0.0.1:35000;tcp://10.0.0.2:35000" -> ["tcp://...", "tcp://..."]
    """
    return [u.strip() for u in (url_str or "").split(";") if u.strip()]


def launch_disagg_server(server_args: ServerArgs):
    """Launch DiffusionServer head node + HTTP server (--disagg-role server).

    No GPU workers are spawned. Connects to remote role instances
    specified by --encoder-urls, --denoiser-urls, --decoder-urls.

    Result endpoints use deterministic convention:
        encoder result: scheduler_port + 1
        denoiser result: scheduler_port + 2
        decoder result: scheduler_port + 3
    """
    from sglang.multimodal_gen.runtime.disaggregation.orchestrator import (
        DiffusionServer,
    )
    from sglang.multimodal_gen.runtime.entrypoints.openai.utils import (
        resolve_sampling_params_cls,
    )

    configure_logger(server_args)
    set_global_server_args(server_args)

    if server_args.enable_metrics:
        configure_metrics()

    glm_distributed_mode_enabled = (
        type(server_args.pipeline_config).__name__ == "GlmImagePipelineConfig"
        and server_args.srt_encoder_url is not None
        and server_args.encoder_urls is None
        and server_args.decoder_urls is None
    )
    required_urls = [("--denoiser-urls", server_args.denoiser_urls)]
    split_encoding = bool(
        server_args.prompt_encoder_urls or server_args.image_encoder_urls
    )
    if split_encoding and server_args.encoder_urls is not None:
        raise ValueError(
            "Use either --encoder-urls or split --prompt-encoder-urls/--image-encoder-urls"
        )
    if not glm_distributed_mode_enabled:
        required_urls.append(("--decoder-urls", server_args.decoder_urls))
        if split_encoding:
            required_urls.extend(
                [
                    ("--prompt-encoder-urls", server_args.prompt_encoder_urls),
                    ("--image-encoder-urls", server_args.image_encoder_urls),
                ]
            )
        else:
            required_urls.append(("--encoder-urls", server_args.encoder_urls))
    for name, val in required_urls:
        if not parse_url_string(val):
            raise ValueError(f"{name} is required for --disagg-role server")

    host = server_args.host or "127.0.0.1"
    base_port = server_args.scheduler_port

    encoder_work_endpoints = parse_url_string(server_args.encoder_urls)
    denoiser_work_endpoints = parse_url_string(server_args.denoiser_urls)
    decoder_work_endpoints = parse_url_string(server_args.decoder_urls)

    encoder_result_ep = _result_endpoint(host, base_port, RoleType.ENCODER)
    denoiser_result_ep = _result_endpoint(host, base_port, RoleType.DENOISER)
    decoder_result_ep = _result_endpoint(host, base_port, RoleType.DECODER)

    frontend_endpoint = f"tcp://{host}:{base_port}"

    logger.info("Starting DiffusionServer: frontend=%s", frontend_endpoint)
    for role, endpoints in (
        (RoleType.ENCODER, encoder_work_endpoints),
        (RoleType.PROMPT_ENCODER, parse_url_string(server_args.prompt_encoder_urls)),
        (RoleType.IMAGE_ENCODER, parse_url_string(server_args.image_encoder_urls)),
        (RoleType.DENOISER, denoiser_work_endpoints),
        (RoleType.DECODER, decoder_work_endpoints),
    ):
        if endpoints:
            logger.info(
                "  %s: work=%s result=%s",
                role.value,
                endpoints,
                _result_endpoint(host, base_port, role),
            )

    denoiser_options = (
        {"denoiser_capacity_per_worker": 1} if glm_distributed_mode_enabled else {}
    )
    diffusion_server = DiffusionServer(
        sampling_params_cls=resolve_sampling_params_cls(server_args),
        frontend_endpoint=frontend_endpoint,
        encoder_work_endpoints=encoder_work_endpoints,
        denoiser_work_endpoints=denoiser_work_endpoints,
        decoder_work_endpoints=decoder_work_endpoints,
        encoder_result_endpoint=encoder_result_ep,
        denoiser_result_endpoint=denoiser_result_ep,
        decoder_result_endpoint=decoder_result_ep,
        dispatch_policy_name=server_args.disagg_dispatch_policy,
        timeout_s=float(server_args.disagg_timeout),
        server_args=server_args,
        glm_distributed_mode_enabled=glm_distributed_mode_enabled,
        prompt_encoder_work_endpoints=parse_url_string(server_args.prompt_encoder_urls),
        image_encoder_work_endpoints=parse_url_string(server_args.image_encoder_urls),
        prompt_encoder_result_endpoint=_result_endpoint(
            host, base_port, RoleType.PROMPT_ENCODER
        ),
        image_encoder_result_endpoint=_result_endpoint(
            host, base_port, RoleType.IMAGE_ENCODER
        ),
        **denoiser_options,
    )
    diffusion_server.start()

    if not diffusion_server.wait_ready(timeout=30.0):
        raise RuntimeError("DiffusionServer failed to bind sockets within 30 seconds")

    logger.info(
        "Starting HTTP server (connected to DiffusionServer at port %d).",
        base_port,
    )
    try:
        launch_http_server_only(server_args, disagg_server=diffusion_server)
    finally:
        diffusion_server.stop()


def launch_disagg_role(server_args: ServerArgs):
    """Launch a standalone disaggregated role instance (--disagg-role encoder/denoising/decoder).

    The instance:
    1. Binds its work PULL socket on the configured P2P address and scheduler port
    2. Connects its result PUSH socket to the DiffusionServer head node
       (derived from --disagg-server-addr + role offset)
    3. Spawns GPU worker processes for the assigned role.
    """
    configure_logger(server_args)

    role_type = server_args.disagg_role
    if server_args.enable_metrics:
        configure_metrics()
    if server_args.disagg_server_addr is None:
        raise ValueError(
            f"--disagg-server-addr is required for --disagg-role {role_type.value}"
        )

    # Derive endpoints
    work_endpoint = server_args.derive_pool_work_endpoint()
    result_endpoint = server_args.derive_pool_result_endpoint()

    logger.info(
        "Starting disagg role: %s, num_gpus=%d",
        role_type.value,
        server_args.num_gpus,
    )
    logger.info("  Work endpoint (bind): %s", work_endpoint)
    logger.info("  Result endpoint (connect): %s", result_endpoint)
    logger.info(
        "  P2P: hostname=%s, ib_device=%s, pool_size=%d",
        server_args.disagg_p2p_hostname,
        server_args.disagg_ib_device,
        server_args.disagg_transfer_pool_size,
    )

    # Build role-specific ServerArgs
    # Use a different port for the scheduler's internal ROUTER socket to avoid
    # conflicting with the pool work PULL socket (both bind on scheduler_port).
    internal_scheduler_port = _find_available_port(
        start=server_args.scheduler_port + 100, avoid={server_args.scheduler_port}
    )

    role_args = server_args.for_disagg_role(
        role_type,
        pool_work_endpoint=work_endpoint,
        pool_result_endpoint=result_endpoint,
        warmup_mode="request" if role_type.is_input_encoder else "off",
        scheduler_port=internal_scheduler_port,
    )
    role_args_payload = ServerArgsPayload.capture(role_args)

    num_gpus = server_args.num_gpus
    processes = _start_scheduler_processes(
        role_args_payload,
        [(server_args.base_gpu_id + rank, rank) for rank in range(num_gpus)],
        f"sglang-{role_type.value}-r",
        numa_node=role_args.numa_node,
    )

    logger.info(
        "Role %s ready (%d GPU(s), work=%s)",
        role_type.value.upper(),
        num_gpus,
        work_endpoint,
    )

    # Block until interrupted
    try:
        if server_args.enable_metrics:
            start_role_metrics_server(server_args)
        for p in processes:
            p.join()
    except KeyboardInterrupt:
        logger.info("Role %s shutting down.", role_type.value)
    finally:
        shutdown_scheduler_processes(role_args, processes, request_shutdown=False)


def launch_by_pipeline_name(
    resolve: Callable[[], ServerArgs], launch: Callable[[ServerArgs], None]
) -> None:
    """Launch with the model resolved by its pipeline's name, so that the workers
    start before the pipeline is imported. Only they import it.

    If a worker cannot import it, both callables run again with the pipeline
    imported here, which falls back to Diffusers under ``--backend auto``, or
    reports why the model cannot be served.
    """
    environ = set(os.environ)
    # variables that resolving for the native pipeline set, such as auto-tune's
    # PYTORCH_CUDA_ALLOC_CONF
    resolved_environ: set[str] = set()
    try:
        with defer_pipeline_import():
            server_args = resolve()
            resolved_environ = set(os.environ) - environ
            launch(server_args)
        return
    except WorkerPipelineImportError:
        logger.warning(
            "A worker could not import the model's pipeline. Resolving the model "
            "again with the pipeline imported in the launcher."
        )
    for name in resolved_environ:
        os.environ.pop(name, None)
    launch(resolve())


def dispatch_launch(server_args: ServerArgs):
    """Route to the correct launch function based on --disagg-role."""
    apply_plugin_hooks()
    # The modules imported so far stay. Frozen, they are not traced by the full
    # collection that is due now, nor by those of the HTTP server. nanobind
    # reports them as leaked if they are still frozen at exit.
    gc.freeze()
    atexit.register(gc.unfreeze)

    if "NCCL_NVLS_ENABLE" not in os.environ or server_args.enable_nccl_nvls:
        os.environ["NCCL_NVLS_ENABLE"] = str(int(server_args.enable_nccl_nvls))

    if server_args.stage_deployment:
        from sglang.multimodal_gen.runtime.disaggregation.deployment.launch import (
            launch_stage_deployment,
        )

        launch_stage_deployment(server_args)
        return

    role = server_args.disagg_role
    if role == RoleType.MONOLITHIC:
        launch_server(server_args)
    elif role == RoleType.SERVER:
        launch_disagg_server(server_args)
    elif role.is_input_encoder or role.is_transfer_receiver:
        launch_disagg_role(server_args)
    else:
        raise ValueError(f"Unknown disagg_role: {role}")


if __name__ == "__main__":
    apply_plugin_hooks()

    try:
        launch_by_pipeline_name(
            lambda: prepare_server_args(sys.argv[1:]), dispatch_launch
        )
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
