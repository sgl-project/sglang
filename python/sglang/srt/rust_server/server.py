"""Embedded Rust server lifecycle for the scheduler.

The Rust server replaces the Python api-server + `TokenizerManager` +
`DetokenizerManager` stack, running them as Rust threads inside the scheduler
process. This wrapper keeps all `SGLANG_RUST_SERVER` plumbing — startup,
CPU-core partitioning, the typed `server_args`, and control-response
routing — out of `scheduler.py`. The scheduler holds an `Optional[RustServer]`
and delegates to it.
"""

from __future__ import annotations

import dataclasses
import ipaddress
import json
import logging
import operator
import os
import secrets
import signal
import threading
import time
from array import array
from types import ModuleType
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import meteorjson
import msgspec
import numpy as np
import psutil

from sglang.srt.disaggregation.kv_events import select_kv_publisher_dp_rank
from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import AbortReq, GenerateReqInput, ShutdownReq
from sglang.srt.managers.load_snapshot import IntakeCounter
from sglang.srt.managers.scheduler_components.dp_attn import DRAIN_STATE_NO_LISTENER
from sglang.srt.managers.utils import (
    MsgpackDecodeError,
    msgpack_decode_explained,
)
from sglang.srt.multimodal.cache.identity import build_processor_fingerprint
from sglang.srt.multimodal.modality import Modality
from sglang.srt.observability.request_dump import (
    CRASH_DUMP_GRACE_SECS,
    crash_dump_hostname,
    dumping,
    write_crash_dump,
    write_rust_request_dump,
)
from sglang.srt.observability.startup_time import build_engine_startup_time
from sglang.srt.runtime_context import (
    get_context,
    get_device,
    get_disagg,
    get_exec,
    get_mm,
    get_observability,
    get_parallel,
    get_serving,
)
from sglang.srt.rust_server.config import (
    _build_server_args,
    _frontend_cpu_key,
    _frontend_cpu_share,
    _partition_cores,
    vlm_warmup_image_base64,
)
from sglang.srt.rust_server.multimodal import (
    MM_TRANSPORT_STATS,
    PythonMmFallback,
    RustMmAudioSpec,
    RustMmDeepseekV41Spec,
    RustMmModelDirSpec,
    RustMmModelSpec,
    RustMmProcessor,
    RustMmSpec,
    RustMmVideoSpec,
    settle_shm_buffers,
)
from sglang.srt.rust_server.warmups import (
    check_rust_server_warmups,
    rust_server_warmup_names,
    start_rust_server_warmups,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.utils.flatten import (
    FlatPairColumns,
    NestedRowColumns,
    OptionalArrayColumn,
    RaggedPairColumns,
    is_prompt_column_name,
)
from sglang.srt.utils.json_response import ORJSON_RESPONSE_OPTIONS
from sglang.srt.utils.network import NetworkAddress, get_local_ip_auto

if TYPE_CHECKING:
    from sglang.srt.managers.io_struct import BatchTokenIDOutput
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.req_types import MultimodalProcessorOutput
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.rust_extensions._server import MmSpec, Server
    from sglang.srt.server_args import ServerArgs

logger = logging.getLogger(__name__)

# The extras families' header columns (`BatchHeader.out_lp_lens` through
# `hidden_poslens`). A frame without extras that sends a later column pads
# them empty; `push_generation` asserts the count whenever it sends extras.
_EXTRAS_HEADER_COLS = 12

# `Server.drain_state()` bits (sglang-server `utils/runtime.rs`).
DRAIN_DRAINING = 1
DRAIN_FORCE_REQUESTED = 2
DRAIN_CLOSED = 4


# Preserve the precision of selector-produced values; narrower NumPy types
# use the next lossless wire type. All scheduler buffers are little-endian.
_PROMPT_COLUMN_TYPES = {
    "b": {1: ("bool", "?")},
    "f": {2: ("f32", "<f4"), 4: ("f32", "<f4"), 8: ("f64", "<f8")},
    "i": {1: ("i32", "<i4"), 2: ("i32", "<i4"), 4: ("i32", "<i4"), 8: ("i64", "<i8")},
    "u": {1: ("i32", "<i4"), 2: ("i32", "<i4"), 4: ("i64", "<i8"), 8: ("u64", "<u8")},
}


def _pack_input_logprob_columns(columns, batch_size: int, buffers: list) -> list:
    """Header per request: (name, dtype, scored rows, width), zero width for a scalar."""
    if columns is None:
        return []
    if len(columns) != batch_size:
        raise ValueError("input_logprob_columns must have one entry per request")
    layouts = []
    for request in columns:
        fields = []
        rows = None
        if request and len(request) > 32:
            raise ValueError("at most 32 prompt columns per request")
        for name, values in (request or {}).items():
            if not isinstance(name, str) or not 1 <= len(name.encode("utf-8")) <= 128:
                raise ValueError("prompt column names must be 1 to 128 UTF-8 bytes")
            if not is_prompt_column_name(name):
                continue
            array = np.asarray(values)
            wire_type = _PROMPT_COLUMN_TYPES.get(array.dtype.kind, {}).get(
                array.dtype.itemsize
            )
            if wire_type is None:
                raise ValueError(f"unsupported prompt column dtype {array.dtype}")
            if array.ndim not in (1, 2) or (
                array.ndim == 2 and not 1 <= array.shape[1] <= 1024
            ):
                raise ValueError(
                    "a prompt column must have shape [rows] or [rows, width] (width 1 to 1024)"
                )
            if rows is not None and len(array) != rows:
                raise ValueError(
                    "prompt columns for a request must score the same positions"
                )
            rows = len(array)
            tag, dtype = wire_type
            fields.append((name, tag, rows, 0 if array.ndim == 1 else array.shape[1]))
            buffers.append(array.astype(dtype, copy=False).tobytes())
        layouts.append(fields)
    return layouts if any(layouts) else []


class AdmissionAbortError(Exception):
    """Raised by a subclass's ``_admit_ext`` to end the request on an abort
    frame carrying ``finished_reason`` (a ``FINISH_ABORT`` dict), as the
    scheduler ends one, instead of on a plain error."""

    finished_reason: dict

    def __init__(self, finished_reason: dict):
        super().__init__(finished_reason.get("message"))
        self.finished_reason = finished_reason


class EncoderHandoffPart(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    modality: str
    items: int


class EncoderHandoff(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    """The ``encoder_handoff`` request field. The router has sent this encoder
    one native encode request per part, under request ids
    ``{rid}_local_part_{index}``, with ``num_parts=len(parts)``."""

    encoder_url: str
    parts: list[EncoderHandoffPart]


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]")).is_loopback
    except ValueError:
        return False  # a hostname; assume it resolves beyond this machine


def _rendezvous_is_loopback(dist_init_addr: Optional[str]) -> bool:
    """Whether every node rendezvoused on this machine (nodes emulated locally)."""
    if not dist_init_addr:
        return False
    try:
        return _is_loopback(NetworkAddress.parse(dist_init_addr).host)
    except ValueError:
        return False


def drain_notify_name(instance_id: str) -> str:
    """The abstract Unix socket on which the launching process hears that the
    rank-0 listener's drain ended (``Server.drain_signal_fd``'s ``notify``)."""
    return f"sglang-rust-drain-{instance_id}"


def claim_sigterm_before_compiles() -> None:
    """Own SIGTERM in Python before this process can JIT-compile anything.

    LLVM (inside Triton) registers its crash handlers on the first compile and,
    when one of them fires (SIGUSR2, SIGHUP, SIGINT, ...), restores every
    disposition it saw at registration. A SIGTERM still at SIG_DFL then would
    silently revert the drain handler installed later; a Python handler is
    restored as Python's own C handler, which then runs whichever Python
    handler is current. Until ``install_sigterm_drain``, SIGTERM keeps its
    default effect: the handler restores SIG_DFL and re-raises, so the process
    dies of SIGTERM, once the main thread next runs Python code."""
    if threading.current_thread() is not threading.main_thread():
        return

    def terminate(signum, frame):
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    signal.signal(signal.SIGTERM, terminate)


def _is_plain_dp() -> bool:
    """DP over replicas, each its own TP group, rather than attention DP."""
    parallel = get_parallel()
    return not parallel.attn_dp_enabled and parallel.dp_size > 1


def listener_port_offset(tp_rank: int, dp_rank: Optional[int]) -> int:
    """The offset from ``--port`` of the listener that global TP rank
    ``tp_rank`` (of replica ``dp_rank`` under plain DP) hosts: a node's
    listeners bind consecutive ports, one per DP group led there."""
    if _is_plain_dp():
        # One TP group per replica, every leader on the same node.
        return dp_rank
    parallel = get_parallel()
    if get_exec().moe.is_ep_scale_joiner:
        # The joining TP group is entirely local to this node.
        tp_size_per_node = parallel.tp_size
    else:
        nnodes_per_pp_rank = max(parallel.nnodes // parallel.pp_size, 1)
        tp_size_per_node = parallel.tp_size // nnodes_per_pp_rank
    dp_group_width = parallel.attn_tp_size * parallel.attn_cp_size
    return (tp_rank % tp_size_per_node) // dp_group_width


def node_listener_ports() -> List[int]:
    """The ports this node's Rust listeners bind, ascending, assuming Rust
    mode: one per DP group led on this node, none on a node that leads none.
    Callable from the launching process, before any scheduler starts."""
    from sglang.srt.entrypoints.engine import (
        _calculate_rank_ranges,
        _rank_hosts_rust_listener,
    )

    parallel = get_parallel()
    pp_rank_range, tp_rank_range, _, _ = _calculate_rank_ranges(parallel.node_rank)
    if 0 not in pp_rank_range:
        return []
    if get_exec().moe.is_ep_scale_joiner:
        # Scale joiners launch their full TP group on this node.
        tp_rank_range = range(parallel.tp_size)
    dp_ranks = range(parallel.dp_size) if _is_plain_dp() else [None]
    return sorted(
        get_serving().port + listener_port_offset(tp_rank, dp_rank)
        for tp_rank in tp_rank_range
        if _rank_hosts_rust_listener(0, tp_rank)
        for dp_rank in dp_ranks
    )


class RustServer:
    """Owns the embedded multi-threaded Rust server (``sglang_server.Server``).

    The server owns the api-server, tokenizermanager, tokenizer, and detokenizer
    all implemented as Rust threads in scheduler process.
    """

    def __init__(
        self,
        server: Server,
        http_port: int,
        mm_spec: Optional[RustMmModelSpec] = None,
        max_per_poll: int = 256,
    ):
        self.server = server
        self.http_port = http_port
        self.mm_spec = mm_spec
        self._rust_mm_spec: Optional[MmSpec] = None
        self._multimodal_enabled = mm_spec is not None
        self._python_mm_fallback = False
        self._mm_cache_namespace: Optional[str] = None
        self._external_encoder = False
        self._allowed_encoder_urls: frozenset[str] = frozenset()
        self._max_per_poll = max_per_poll
        # The engine-level startup timings `/server_info` reports, set once
        # the scheduler finishes initializing (see `set_startup_time`).
        self.startup_time: Optional[Dict[str, Any]] = None
        # Set by `launch`: the launch state a crash dump carries.
        self.server_args: Optional[ServerArgs] = None
        # Set by `launch`: the cores `_partition_cores` kept free for the
        # scheduler thread and the ones it gave the server threads (None when
        # the server runs unpinned), from this listener's `(index, count)`
        # share of its CPU mask.
        self.launch_cores: Optional[List[int]] = None
        self.server_cores: Optional[List[int]] = None
        self.frontend_cpu_share: Tuple[int, int] = (0, 1)
        # Once per process: the exception path and a watchdog may both try.
        self._crash_dump_lock = threading.Lock()
        self._crash_dump_performed = False
        # Whether this listener's rank broadcasts to every scheduler rank
        # (global TP rank 0), and so stops them once its drain completes.
        self._broadcasts_shutdown = False
        self._shutdown_sent = False
        self._force_shutdown = False
        # Whether this listener holds its drain's end until every
        # attention-DP listener closed (see `on_drain_rows`), how many listener
        # rows the gather then carries, whether a gathered row set that does
        # not match disabled that wait, and whether the end was released.
        self._holds_drain_end = False
        self._drain_rows = 0
        self._drain_rows_mismatch = False
        self._drain_end_released = False
        # Batches whose customized_info could not be sent (see
        # `_customized_info_json`).
        self._dropped_customized_info = 0
        # The generations taken off the ring, for the load snapshot (see
        # `drain`).
        self.received = IntakeCounter()
        # The `--warmups` thread, if any (see `rust_server.warmups`).
        self.warmup_thread: Optional[threading.Thread] = None
        # Set on the scheduler loop's first `drain`, from when the listener's
        # requests are served; the warmups wait for it.
        self._scheduler_loop_started = threading.Event()
        # The launching process, which `_fail_fatally` signals; looked up now,
        # so a failure after it died cannot signal whoever adopted this one.
        self._launcher = psutil.Process().parent()

    @classmethod
    def _request_input_class(cls) -> type:
        """The request class Python's ``/generate`` admits: the object the
        request log prints and a crash dump holds for each request."""
        return GenerateReqInput

    @classmethod
    def _server_added_custom_params(cls) -> Tuple[str, ...]:
        """``sampling_params.custom_params`` keys this server adds to a request
        itself, which the request log and crash dumps leave out."""
        return ()

    @classmethod
    def _health_generate_headers(cls, scheduler: Scheduler) -> Dict[str, str]:
        """Headers a healthy ``/health_generate`` carries; a deployment's
        router may read its metadata off the deep health probe."""
        return {}

    @classmethod
    def _default_max_new_tokens(cls, scheduler: Scheduler) -> Optional[int]:
        """What a ``/generate`` request that omits ``max_new_tokens`` asks for:
        ``SamplingParams``'s default, as the Python ``TokenizerManager`` leaves
        it. A subclass may return ``None``, no limit, which the scheduler
        clamps to what the context window leaves after the prompt."""
        return SamplingParams().max_new_tokens

    @classmethod
    def _vlm_warmup_image_base64(cls, scheduler: Scheduler) -> Optional[str]:
        """Override to skip VLM image startup warmup when the server warms on text."""
        return vlm_warmup_image_base64(scheduler)

    @classmethod
    def _vlm_warmup_prompt(cls, scheduler: Scheduler) -> Optional[str]:
        """The VLM startup warmup's prompt, for a chat template the Rust
        server cannot render itself; ``None`` lets it render the warmup
        message with the served template."""
        return None

    @classmethod
    def _server_kwargs(cls, scheduler: Scheduler) -> Dict[str, Any]:
        """Keyword arguments a model package's own ``Server`` class takes
        beyond the shared ones (see ``_load_extension``)."""
        return {}

    @classmethod
    def _load_extension(cls) -> ModuleType:
        from sglang.srt.rust_extensions import load_rust_extension

        return load_rust_extension("sglang.srt.rust_extensions._server")

    @classmethod
    def _resolve_multimodal(
        cls, scheduler: Scheduler
    ) -> Optional[Tuple[RustMmModelSpec, MmSpec]]:
        """Resolve the built-in Rust MM pipeline for a multimodal model and its
        extension ``MmSpec``, or ``None`` to serve it with the Python processor
        (no pipeline, a spec the Rust side refuses, a medium the Python
        processor declares that the pipeline lacks, or
        ``SGLANG_FORCE_PYTHON_MM_PROCESSOR``). A model package whose
        ``_start_multimodal`` starts its own pipeline overrides this to return
        ``None``; its server admits no generation request until that
        pipeline starts."""
        if envs.SGLANG_FORCE_PYTHON_MM_PROCESSOR.get():
            logger.info(
                "rust server: SGLANG_FORCE_PYTHON_MM_PROCESSOR is set; "
                "the Rust MM workers run SGLang's Python multimodal processor"
            )
            return None
        mm_spec = RustMmProcessor(
            server_args=scheduler.server_args,
            model_config=scheduler.model_config,
            processor=scheduler.processor,
        ).resolve_spec()
        if mm_spec is None:
            logger.warning(
                "rust server: no Rust MM pipeline for model_type=%r; "
                "the Rust MM workers run SGLang's Python multimodal processor",
                scheduler.model_config.hf_config.model_type,
            )
            return None
        try:
            # A model-dir spec reads the checkpoint's own files here.
            rust_mm_spec = cls._build_mm_spec(mm_spec)
        except ValueError as e:
            logger.warning(
                "rust server: the Rust MM pipeline refuses this checkpoint (%s); "
                "the Rust MM workers run SGLang's Python multimodal processor",
                e,
            )
            return None
        mm_processor = scheduler._mm_processor
        mm_tokens = None if mm_processor is None else mm_processor.mm_tokens
        missing = {
            modality.name.lower()
            for modality in (Modality.IMAGE, Modality.VIDEO, Modality.AUDIO)
            if mm_tokens is not None
            and mm_tokens.get_token_id_by_modality(modality) is not None
        } - set(rust_mm_spec.modalities)
        if isinstance(mm_spec, RustMmSpec):
            # Qwen2/2.5-VL keep the Rust pipeline and refuse video per request.
            missing.discard("video")
        if missing:
            logger.info(
                "rust server: the Rust MM pipeline lacks %s input; "
                "the Rust MM workers run SGLang's Python multimodal processor",
                ", ".join(sorted(missing)),
            )
            return None
        logger.info(
            "rust server: the Rust MM pipeline serves %s input; "
            "SGLANG_FORCE_PYTHON_MM_PROCESSOR=1 serves the model with "
            "SGLang's Python processor instead",
            ", ".join(rust_mm_spec.modalities),
        )
        return mm_spec, rust_mm_spec

    def _start_multimodal(self, scheduler: Scheduler) -> None:
        """Start the MM workers for the pipeline ``launch`` resolved, or for
        the Python processor when it resolved none."""
        workers = get_mm().mm_processor_worker_num or RustMmProcessor.AUTO_MM_WORKERS
        if self.mm_spec is None:
            self._python_mm_fallback = True
            self.server.start_python_mm_workers(
                PythonMmFallback(
                    server_args=scheduler.server_args,
                    model_config=scheduler.model_config,
                    processor=scheduler.processor,
                    max_req_input_len=scheduler.max_req_input_len,
                ),
                workers,
            )
        else:
            self.server.start_mm_workers(self._rust_mm_spec, workers)

    @staticmethod
    def _server_core_budget(allowed_core_count: int, mm_workers: int) -> int:
        """Maximum cores available to the Rust frontend and MM workers."""
        return max(8, mm_workers + 4)

    @classmethod
    def _partition_cores(
        cls, mm_workers: int = 0, cpu_share: Tuple[int, int] = (0, 1)
    ) -> tuple[Optional[List[int]], Optional[List[int]]]:
        return _partition_cores(
            mm_workers=mm_workers,
            server_core_budget=cls._server_core_budget,
            cpu_share=cpu_share,
        )

    @classmethod
    def gather_frontend_cpu_share(cls, hosts_listener: bool) -> Tuple[int, int]:
        """Collective: every rank calls once; returns this listener's
        ``(index, count)`` among the listeners on its node with the same CPU
        affinity mask, for ``_partition_cores``."""
        if get_exec().moe.is_ep_joiner:
            # Stays out for the reason `gather_server_endpoints` does: the
            # serving ranks never enter this collective again. The joiner's
            # listener partitions its whole mask, as before this split.
            return 0, 1
        world_group = get_parallel().world_group
        cpu_keys = world_group.all_gather_object(
            _frontend_cpu_key() if hosts_listener else None
        )
        return _frontend_cpu_share(cpu_keys, rank=world_group.rank_in_group)

    @classmethod
    def _port_offset(cls) -> int:
        """This listener's offset from the base port based on per-node DP rank."""
        dp_rank = get_parallel().dp_rank if _is_plain_dp() else None
        return listener_port_offset(get_parallel().tp_rank, dp_rank)

    @classmethod
    def _advertised_host(cls) -> str:
        """The host this rank's listener is published at: the bound host, else
        the address the interfaces answer on. A deployment whose service
        discovery publishes another of the node's addresses overrides this."""
        host = get_serving().host
        if host in ("", "0.0.0.0", "::"):
            # An unspecified bind address is not reachable from another node.
            detected = get_local_ip_auto(fallback="127.0.0.1")
            if (
                host == "0.0.0.0"
                and NetworkAddress(detected, 0).is_ipv6
                and _is_loopback(detected)
            ):
                # SGLANG_HOST_IP=::1 names this machine, which this IPv4
                # listener serves at 127.0.0.1. It does not serve any other
                # IPv6 address; gather_server_endpoints refuses those.
                detected = "127.0.0.1"
            host = detected
        return host

    @classmethod
    def gather_server_endpoints(cls, hosts_listener: bool) -> List[Dict[str, Any]]:
        """Collective: every rank calls once; returns listener endpoints by DP rank.

        Each listener's entry carries a ``peer_token`` its rank draws here: the
        listener serves relayed control requests only with it, and only the
        ranks of this launch learn it, through this gather."""
        if get_exec().moe.is_ep_joiner:
            # An elastic-EP joiner stays out: the serving ranks gathered at
            # their own startup and never enter this collective again, so a
            # joiner's gather cannot meet them (a scale joiner's returns at
            # once with unset slots, a recover joiner's waits on them; see
            # #47505). With no endpoints the joiner's listener fans nothing
            # out, and the serving ranks' table is untouched.
            return []
        bind_host = get_serving().host
        host = cls._advertised_host()
        # Nodes that rendezvous on loopback share this machine, so a loopback
        # listener reaches them; otherwise it is a likely misconfiguration.
        if get_parallel().nnodes > 1 and _is_loopback(host):
            dist_init_addr = get_parallel().dist_init_addr
            if not _rendezvous_is_loopback(dist_init_addr):
                logger.warning(
                    "SGLANG_RUST_SERVER: this rank listens on loopback %r but the "
                    "%d nodes rendezvous at %r; a node on another machine cannot "
                    "reach this rank's control endpoint",
                    host,
                    get_parallel().nnodes,
                    dist_init_addr,
                )
        config = None
        if hosts_listener:
            port = get_serving().port + cls._port_offset()
            address = NetworkAddress(host, port)
            config = {
                "dp_rank": select_kv_publisher_dp_rank(
                    get_parallel().attn_dp_size,
                    get_parallel().attn_dp_rank,
                    get_parallel().dp_rank,
                ),
                "endpoint": address.to_url(),
                "peer_token": secrets.token_urlsafe(32),
            }
            ssl_port = get_serving().ssl_port
            if ssl_port is not None:
                # The listener's --ssl-port twin, at the same offset.
                config["tls_endpoint"] = NetworkAddress(
                    host, ssl_port + cls._port_offset()
                ).to_url("https")
            if bind_host == "0.0.0.0" and address.is_ipv6:
                config["address_error"] = (
                    f"DP rank {config['dp_rank']} listens on IPv4 at {bind_host} "
                    f"but advertises {address.to_url()}; set --host to :: or "
                    "SGLANG_HOST_IP to an IPv4 address"
                )
        gathered = get_parallel().world_group.all_gather_object(config)
        table = sorted(
            (entry for entry in gathered if entry is not None),
            key=lambda entry: entry["dp_rank"],
        )
        # Validate the collective result so every rank fails together, including
        # ranks that host no listener, instead of leaving peers in the gather.
        errors = [entry["address_error"] for entry in table if "address_error" in entry]
        if errors:
            raise ValueError("SGLANG_RUST_SERVER: " + "; ".join(errors))
        attn_dp_size = get_parallel().attn_dp_size
        if attn_dp_size > 1:
            ranks = [entry["dp_rank"] for entry in table]
            if ranks != list(range(attn_dp_size)):
                raise ValueError(
                    "SGLANG_RUST_SERVER: expected one Rust listener for each of "
                    f"{attn_dp_size} attention-DP ranks, gathered {ranks}"
                )
        return table

    @classmethod
    def launch(
        cls, scheduler: Scheduler, frontend_cpu_share: Tuple[int, int] = (0, 1)
    ) -> RustServer:
        """Start the embedded Rust server threads and bind the listen port.

        The caller gates this (``SGLANG_RUST_SERVER`` + rank 0); this always
        creates. A model the server cannot serve is refused before the port
        is bound.
        """
        # The Rust server has generation routes only, and its /model_info
        # reports every model as generative.
        if not scheduler.model_config.is_generation:
            raise RuntimeError(
                "SGLANG_RUST_SERVER=1 serves generation models only; this is an "
                "embedding or reward model. Unset SGLANG_RUST_SERVER to serve it."
            )

        # Force turn off HF tokenizers rayon's unpinned global thread pool.
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        if get_serving().tokenizer_backend == "fastokens":
            # The frontend already parallelizes across tokenizer workers.
            os.environ.setdefault("FASTOKENS_BPE_THREADS", "1")
        warmup_names = rust_server_warmup_names(get_serving().warmups)
        check_rust_server_warmups(warmup_names)

        # Preserve the DP startup log; ports use node-local offsets.
        dp_rank = (
            get_parallel().attn_dp_rank if get_parallel().num_dp_ranks > 1 else None
        )
        port_offset = cls._port_offset()
        listen_port = get_serving().port + port_offset
        listen_addr = NetworkAddress(get_serving().host, listen_port).to_host_port_str()

        external_encoder = envs.SGLANG_ENABLE_EXTERNAL_ENCODER_HANDOFF.get()
        if external_encoder and (
            get_disagg().encoder_transfer_backend != "zmq_to_scheduler"
        ):
            raise RuntimeError(
                "External encoder handoff requires --encoder-transfer-backend "
                f"zmq_to_scheduler, got {get_disagg().encoder_transfer_backend}."
            )
        # The router's encoder owns the media, so this worker starts no pipeline.
        rust_mm = scheduler.model_config.is_multimodal and not external_encoder

        launch_cores, server_cores = cls._partition_cores(
            mm_workers=(
                (get_mm().mm_processor_worker_num or RustMmProcessor.AUTO_MM_WORKERS)
                if rust_mm
                else 0
            ),
            cpu_share=frontend_cpu_share,
        )

        mm_spec, rust_mm_spec = (
            cls._resolve_multimodal(scheduler) if rust_mm else None
        ) or (None, None)
        mm_cache_namespace = (
            build_processor_fingerprint(
                scheduler.processor,
                scheduler.model_config.hf_config,
                extra={
                    "model_path": scheduler.model_config.model_path,
                    "rust_spec": mm_spec.rust_json() if mm_spec is not None else None,
                },
            )
            if rust_mm
            else None
        )

        warmup_image = cls._vlm_warmup_image_base64(scheduler)
        extension = cls._load_extension()
        server = extension.Server(
            _build_server_args(
                scheduler,
                extension=extension,
                health_generate_headers=cls._health_generate_headers(scheduler),
                default_max_new_tokens=cls._default_max_new_tokens(scheduler),
                request_class=cls._request_input_class(),
                server_added_custom_params=cls._server_added_custom_params(),
                port_offset=port_offset,
                vlm_warmup_image_base64=warmup_image,
                vlm_warmup_prompt=(
                    cls._vlm_warmup_prompt(scheduler) if warmup_image else None
                ),
            ),
            # None runs unpinned; otherwise the list carries the pinning decision.
            cores=server_cores,
            port_offset=port_offset,
            **cls._server_kwargs(scheduler),
        )
        instance = cls(server, http_port=listen_port)
        instance._mm_cache_namespace = mm_cache_namespace
        instance.server_args = scheduler.server_args
        instance.launch_cores = launch_cores
        instance.server_cores = server_cores
        instance.frontend_cpu_share = frontend_cpu_share
        instance._broadcasts_shutdown = get_parallel().tp_rank == 0
        if external_encoder:
            instance._external_encoder = True
            instance._allowed_encoder_urls = frozenset(
                url.rstrip("/") for url in get_disagg().encoder_urls
            )

        if rust_mm:
            # New threads inherit the spawning thread's affinity, and this launch
            # thread holds the full mask. Narrow it while the MM threads are
            # created below (the Rust MM workers, and any a model package's
            # `_start_multimodal` starts) so they stay off the scheduler's
            # reserved cores, where MM preprocessing would preempt the scheduler
            # loop and inflate inter-token latency. Then give it back its own
            # mask: the scheduler thread itself is not pinned, as in the Python
            # frontend, so a busy neighbour on one core never holds it (and every
            # TP rank waiting on it at the next collective) in that core's queue.
            scheduler_cpus = None
            if server_cores is not None:
                try:
                    full_mask = os.sched_getaffinity(0)
                    os.sched_setaffinity(0, set(server_cores))
                    scheduler_cpus = full_mask
                except OSError as e:
                    logger.warning(
                        "rust server: cannot confine mm threads to server cores: %s", e
                    )
            instance.mm_spec = mm_spec
            instance._rust_mm_spec = rust_mm_spec
            instance._start_multimodal(scheduler)
            instance._multimodal_enabled = True
            if scheduler_cpus is not None:
                os.sched_setaffinity(0, scheduler_cpus)

        # Under DP every rank runs its own server on its own port, so the rank is
        # what tells two otherwise identical startup lines apart.
        dp_note = (
            ""
            if dp_rank is None
            else f" (DP rank {dp_rank}/{get_parallel().num_dp_ranks})"
        )
        logger.info(
            "SGLANG_RUST_SERVER enabled, Rust server listen on %s%s",
            listen_addr,
            dp_note,
        )

        instance._watch_fatal_failure()
        instance._write_request_dumps()
        # The base server handle: a package's extension handle may wrap it, and
        # only the base server owns the custom-warmup readiness gate.
        instance.warmup_thread = start_rust_server_warmups(
            instance.server,
            base_url=cls._local_url(listen_port),
            disaggregation_mode=get_disagg().disaggregation_mode,
            warmup_names=warmup_names,
            api_key=get_serving().api_key,
            scheduler_loop_started=instance._scheduler_loop_started,
            # A listener another rank's shutdown closed has not begun draining.
            is_draining=lambda: bool(
                instance.drain_state() & (DRAIN_DRAINING | DRAIN_CLOSED)
            ),
            on_failure=instance._fail_fatally,
        )

        return instance

    def _fail_fatally(self, error: str) -> None:
        """Take the server down after a fatal failure: a failed startup warmup,
        as Python's HTTP server is taken down then (``_execute_server_warmup``,
        or a failed lifespan for ``--warmups``), or the panic of a stage it
        cannot serve without. As a crashed scheduler does
        (``run_scheduler_process``): write the crash dump (bounded by
        ``CRASH_DUMP_GRACE_SECS``), then signal the parent process, which
        kills the process tree."""
        logger.error("Rust server hit a fatal error: %s", error)
        try:
            self.dump_requests_before_crash()
        finally:
            # Even if the dump could not start (no thread left to run it).
            try:
                self._launcher.send_signal(signal.SIGQUIT)
            except psutil.NoSuchProcess:
                # The process tree is already going down.
                logger.error("Rust server failed after the launcher exited")

    def _watch_fatal_failure(self) -> threading.Thread:
        """Take the server down when it fails fatally (``_fail_fatally``). A
        watcher thread, so a hung scheduler loop cannot hold the server up."""

        def watch() -> None:
            error = self.server.wait_fatal_failure()
            if error is None:
                # Shut down without a fatal failure.
                return
            self._fail_fatally(error)

        thread = threading.Thread(
            target=watch, name="rust-server-failure-watch", daemon=True
        )
        thread.start()
        return thread

    def _write_request_dumps(self) -> threading.Thread:
        """Write the request dumps ``/configure_logging`` turns on
        (``dump_requests_folder``), each as it falls due, until the server shuts
        down. The thread stays out of the scheduler loop's way: it waits and
        writes without the GIL, on the server's cores."""

        def write() -> None:
            if self.server_cores is not None:
                try:
                    os.sched_setaffinity(0, self.server_cores)
                except OSError as e:
                    logger.warning(
                        "rust server: cannot confine the request dump thread to "
                        "server cores: %s",
                        e,
                    )
            while (dump := self.server.wait_request_dump()) is not None:
                num_requests = dump.num_requests
                try:
                    filename = write_rust_request_dump(
                        dump, self.server_args, self._resolved_config()
                    )
                    logger.info(f"Dumped {num_requests} requests to {filename}")
                except Exception:
                    logger.exception(
                        f"rust server: failed to dump {num_requests} requests"
                    )

        thread = threading.Thread(target=write, name="request-dump", daemon=True)
        thread.start()
        return thread

    @staticmethod
    def _local_url(port: int) -> str:
        """This process's own listener, reached over loopback for a wildcard bind."""
        host = get_serving().host
        if host in ("", "0.0.0.0"):
            host = "127.0.0.1"
        elif host == "::":
            host = "::1"
        return NetworkAddress(host, port).to_url()

    def install_sigterm_drain(
        self, notify: Optional[str] = None, hold_drain_end: bool = False
    ) -> None:
        """Drain this listener on SIGTERM, which the main process forwards
        (``sglang.srt.rust_server.shutdown``), as Python mode's tokenizer
        manager drains: health answers 503 at once, requests are still
        admitted, the listener closes once none is left in flight, and then
        :meth:`drain` stops the schedulers. ``SGLANG_FORCE_SHUTDOWN`` skips the
        wait for requests, as in Python.

        The drain begins from a Rust thread woken through the signal wakeup
        fd, so it begins at once even while this scheduler thread is blocked
        in a GPU call or collective; a wedged scheduler's listener still closes
        when its last health probe failed. On the rank that stops the
        schedulers, ``notify`` names the main process's socket
        (``drain_notify_name``) that hears when the listener closed.

        With ``hold_drain_end``, that rank's drain ends only once every
        attention-DP listener has closed too (see :meth:`on_drain_rows`), since
        the ``ShutdownReq`` stops every rank.
        """
        force = envs.SGLANG_FORCE_SHUTDOWN.get()
        self._force_shutdown = force
        if hold_drain_end:
            self.server.hold_drain_end()
            self._holds_drain_end = True
            self._drain_rows = get_parallel().attn_dp_size
        if threading.current_thread() is not threading.main_thread():
            logger.warning(
                "rust server: not on the main thread; SIGTERM will not drain"
            )
            return
        if not self._broadcasts_shutdown:
            notify = None

        def on_sigterm(signum=None, frame=None):
            # Already begun by the wakeup fd; repeated in case it was not.
            self.server.begin_drain(force)

        signal.signal(signal.SIGTERM, on_sigterm)
        wakeup_fd = self.server.drain_signal_fd(signal.SIGTERM, force, notify)
        previous = signal.set_wakeup_fd(wakeup_fd, warn_on_full_buffer=False)
        if previous != -1:
            logger.warning(
                "rust server: replaced the signal wakeup fd %d to drain on SIGTERM",
                previous,
            )

    def drain_state(self) -> int:
        """This listener's ``DRAIN_*`` bits, which the MLP-sync gather shares
        with the other attention-DP listeners."""
        return self.server.drain_state()

    def on_drain_rows(self, rows: List[int]) -> None:
        """React to every attention-DP listener's drain state, one row per DP
        group from the MLP-sync gather (``DPDrainColumn``). Runs on the
        scheduler thread after each gather; idempotent, as a step can gather
        twice.

        A drain on any listener begins this one's, forced if any listener's
        was, so a SIGTERM reaching one listener drains them all. A listener
        holding its drain's end releases it once it is draining and every
        listener row reports closed. A gathered row set that is not one
        listener row per attention-DP group disables that wait, with an
        error, rather than hold the drain forever: the end is then released
        once this listener closed, as without the hold.
        """
        state = self.drain_state()
        if any(row & DRAIN_DRAINING for row in rows):
            force = any(row & DRAIN_FORCE_REQUESTED for row in rows)
            if not state & DRAIN_DRAINING or (
                force and not state & DRAIN_FORCE_REQUESTED
            ):
                logger.info(
                    "rust server: a DP listener is draining; draining this one "
                    "(forced=%s)",
                    force or self._force_shutdown,
                )
                self.server.begin_drain(force or self._force_shutdown)
                state = self.drain_state()
        if (
            not self._holds_drain_end
            or self._drain_end_released
            or self._shutdown_sent  # a forced drain skipped the hold
        ):
            return
        if not self._drain_rows_mismatch and (
            len(rows) != self._drain_rows
            or any(row & DRAIN_STATE_NO_LISTENER for row in rows)
        ):
            logger.error(
                "rust server: drain barrier disabled: row count/listener mismatch "
                "(gathered %s for %d attention-DP listeners); the drain ends "
                "once this listener closed, so the other DP listeners' last "
                "requests may be cut",
                rows,
                self._drain_rows,
            )
            self._drain_rows_mismatch = True
        if not state & DRAIN_DRAINING:
            return
        if self._drain_rows_mismatch:
            closed = bool(state & DRAIN_CLOSED)
        else:
            closed = all(row & DRAIN_CLOSED for row in rows)
        if closed and self.server.release_drain_end():
            logger.info("rust server: every DP listener closed; ending the drain")
            self._drain_end_released = True

    def _wrap_mm_result(self, buffers: dict) -> MultimodalProcessorOutput:
        """Wrap one request's ``mm.*`` buffers (``{name: numpy array |
        ShmBuffer}``) into the scheduler's ``MultimodalProcessorOutput``. Model
        packages with an external processor override this for their own
        item layout; the buffer names are the contract (see ``wrap_encoded``).
        A wrapper only translates: it may build ``ShmPointerMMData`` stubs from
        a ``ShmBuffer``'s name, and the segment stays valid for every TP rank
        because ``drain`` settles its ownership after the wrapper returns."""
        if self.mm_spec is None:
            return PythonMmFallback.unwrap(buffers)
        return RustMmProcessor.wrap_encoded(self.mm_spec, buffers)

    def set_startup_time(self, scheduler_startup_time: Dict[str, Any]) -> None:
        """Record the startup timings in the shape of Python's
        ``TokenizerManager.startup_time``. That frontend's end-to-end phase
        (``tokenizer_e2e``) runs from launch until the schedulers are ready;
        this one serves from inside the scheduler process, so it runs from
        the process's spawn until its initialization ends, now."""
        self.startup_time = build_engine_startup_time(
            [scheduler_startup_time],
            tokenizer_e2e=time.time() - psutil.Process().create_time(),
        )

    def dump_requests_before_crash(self) -> None:
        """Write the ``--crash-dump-folder`` file ``TokenizerManager`` writes
        before a crash: the finished requests of the last five minutes and the
        unfinished ones, as the Rust server kept them. Once per process, and it
        never raises: the scheduler calls it on its way down (an exception, a
        watchdog timeout). It returns within ``CRASH_DUMP_GRACE_SECS`` even
        if the dump stalls, so the caller's ``SIGQUIT`` still goes out; the
        main process waits no longer than that for the dump anyway."""
        folder = get_observability().crash_dump_folder
        if not folder:
            return
        with self._crash_dump_lock:
            if self._crash_dump_performed:
                return
            self._crash_dump_performed = True
        dumper = threading.Thread(
            target=self._dump_requests, args=(folder,), name="crash-dump", daemon=True
        )
        dumper.start()
        dumper.join(CRASH_DUMP_GRACE_SECS)

    def _dump_requests(self, folder: str) -> None:
        try:
            # The request lines logged so far reach stdout before the process dies.
            self.server.flush_request_log()
            with dumping(folder, crash_dump_hostname()):
                self._write_crash_dump(folder)
        except BaseException:  # a Rust panic is a BaseException
            logger.exception("rust server: failed to write the crash dump")

    def _write_crash_dump(self, folder: str) -> None:
        logger.error(f"Dumping requests before crash. {folder=}")
        snapshot = json.loads(self.server.crash_dump_snapshot())
        rebuilt = _CrashDumpRequests(self._request_input_class(), snapshot["bodies"])
        finished = [rebuilt.record(r, finished=True) for r in snapshot["finished"]]
        unfinished = [rebuilt.record(r, finished=False) for r in snapshot["unfinished"]]
        if not finished and not unfinished:
            return
        filename = write_crash_dump(
            folder,
            crash_dump_hostname(),
            finished + unfinished,
            server_args=self.server_args,
            resolved_config=self._resolved_config(),
            watermark_config=self.server_args.watermark_config,
            # Every process that hosts a listener dumps its own requests.
            filename_suffix=f"_{os.getpid()}",
        )
        logger.error(
            f"Dumped {len(finished)} finished and {len(unfinished)} unfinished "
            f"requests before crash to {filename}"
        )

    def _resolved_config(self) -> Optional[Dict[str, Any]]:
        """The config in effect for a dump, or None when it cannot be
        serialized: a dump is worth having even without it."""
        try:
            return get_context().resolved_server_args_dict(
                self.server_args.resolved_dict()
            )
        except Exception as e:
            logger.error(f"Failed to snapshot the resolved config for the dump: {e!r}")
            return None

    def mm_transport_stats(self) -> Dict[str, int]:
        """Snapshot of the zero-copy accounting at the multimodal hand-off
        (see :class:`~sglang.srt.rust_server.multimodal.MmTransportStats`);
        surfaced on ``/server_info`` as ``rust_mm_transport``."""
        return MM_TRANSPORT_STATS.snapshot()

    def wait_request(self, timeout_ms: int) -> None:
        """Block until a request is pushed into the in-process ring or the timeout
        elapses. Without --sleep-on-idle, return at once, so the idle loop
        polls the ring without blocking as Python's polls its sockets: a parked
        thread starts each request's step on a cold core. A subclass that
        holds drained requests back still parks on those. The Python MM
        fallback always parks: its processor thread needs the GIL a polling
        loop holds.
        """
        if get_device().sleep_on_idle or self._python_mm_fallback:
            self.server.wait_request(timeout_ms)

    def drain(self, max_recv: int) -> List[Any]:
        """Ingress: non-blocking drain of the in-process ring → list of decoded
        request objects. The scheduler's request receiver calls this instead of
        polling the zmq socket when `rust_server_mode` is set.

        Each request arrives as a scalar msgpack `header` (with `input_ids`
        and `token_ids_logprob` left nil) plus its named **buffers** -- the one
        data plane every non-scalar payload uses. An inline buffer is a shaped
        numpy array that owns the Rust vector (nothing was copied to get here);
        a shm buffer is a `ShmBuffer` naming the segment to map after the TP
        broadcast. The header is `msgpack_decode`d (yielding the same
        `TokenizedGenerateReqInput` / control objects the zmq path produces, so
        the IPC schema is tracked automatically) and each buffer is attached
        under its name: `input_ids` as the `array("q")` the scheduler expects
        (the one copy left, forced by that type), `token_ids_logprob` as a
        list, and the `mm.*` set through :meth:`_wrap_mm_result`.
        `recv_requests` never waits: the ring drain is `try_recv` (returns the
        instant the ring is dry, capped at `max_recv`) -- same contract as
        `zmq.NOBLOCK`. Parking for work is :meth:`wait_request`, which does
        release the GIL.
        """
        if not self._scheduler_loop_started.is_set():
            self._scheduler_loop_started.set()
        limit = max_recv if max_recv > 0 else self._max_per_poll
        out = []
        for req in self.server.recv_requests(limit):
            buffers = dict(req.buffers)
            # Every generation intake pushed counts as received once off the
            # ring (only generations carry `input_ids`), before anything
            # here, or in a subclass, can reject it.
            input_ids = buffers.get("input_ids")
            if input_ids is not None:
                self.received.add(len(input_ids))
            # Rust holds the unlink duty for every shm segment until this loop
            # settles the request: released to the stubs on admission, unlinked
            # on rejection. The wrapper never decides this (see `_wrap_mm_result`).
            try:
                obj = self._admit(req.header, buffers)
            except Exception:
                settle_shm_buffers(buffers, admitted=False)
                continue
            settle_shm_buffers(buffers, admitted=True)
            out.append(obj)
        if (
            self._broadcasts_shutdown
            and not self._shutdown_sent
            and self.server.drain_complete()
        ):
            # Rides the broadcast to every scheduler rank, as Python mode's
            # `sigterm_watchdog` dispatches it once its requests drained. With
            # a held drain end (`on_drain_rows`) every DP listener has closed.
            logger.info("rust server: drain complete; stopping the schedulers")
            self._shutdown_sent = True
            self._before_shutdown_req()
            out.append(ShutdownReq())
        return out

    def _before_shutdown_req(self) -> None:
        """Runs once, on the scheduler thread, just before :meth:`drain`
        returns the ``ShutdownReq`` that stops the schedulers; a subclass stops
        the helpers that must not outlive them here."""

    def _admit(self, header: bytes, buffers: dict):
        """Decode and attach one drained request, or report the rejection to
        its client and raise."""
        try:
            obj = msgpack_decode_explained(header)
        except MsgpackDecodeError as e:
            # Return 400 for malformed request field (e.g. token_ids_logprob=[[0]].
            logger.warning(
                "rust ingress: dropping undecodable request %s: %s", e.rid, e.reason
            )
            if e.rid is not None:
                self.server.push_error(e.rid, f"invalid request: {e.reason}")
            raise
        try:
            self._attach_buffers(obj, buffers)
            ext = buffers.get("ext")
            if ext is not None:
                obj = self._admit_ext(obj, ext.tobytes())
        except Exception as e:
            logger.warning(
                "rust ingress: rejecting request %s: %s: %s",
                obj.rid,
                type(e).__name__,
                e,
            )
            if isinstance(e, AdmissionAbortError):
                self._push_abort_frame(
                    AbortReq(rid=obj.rid, finished_reason=e.finished_reason),
                    prompt_tokens=len(obj.input_ids),
                    cached_tokens=0,
                    reasoning_tokens=0,
                )
            elif "epd.handoff" in buffers and isinstance(
                e, (ValueError, msgspec.DecodeError)
            ):
                # The descriptor is client input, so its faults are the caller's.
                self._push_abort_frame(
                    AbortReq(
                        rid=obj.rid,
                        finished_reason={
                            "type": "abort",
                            "message": f"invalid encoder_handoff: {e}",
                            "status_code": 400,
                        },
                    ),
                    prompt_tokens=len(obj.input_ids),
                    cached_tokens=0,
                    reasoning_tokens=0,
                )
            else:
                self.server.push_error(obj.rid, f"invalid request: {e}")
            raise
        return obj

    def _admit_ext(self, obj, ext: bytes):
        """The request to admit for one with an ``ext`` buffer, once its other
        buffers are attached: the msgpack map an embedding package's HTTP
        layer or body hook set (``sglang-server`` ``GenerateExt``), which only
        that package's subclass reads. Here nothing set it to be read, so the
        request fails."""
        raise RuntimeError(
            "the request carries an ext buffer this server does not read"
        )

    def _attach_buffers(self, obj, buffers: dict) -> None:
        """Attach one drained request's named buffers to its decoded header."""
        ids = buffers.get("input_ids")
        if ids is not None:  # generate request
            obj.input_ids = array("q")
            obj.input_ids.frombytes(memoryview(ids).cast("B"))
        token_ids_logprob = buffers.get("token_ids_logprob")
        if token_ids_logprob is not None:
            obj.token_ids_logprob = token_ids_logprob.tolist()
        if self._multimodal_enabled and "mm.meta" in buffers:
            # Wrapping the worker's buffers into tensors is the only Python
            # step of the Rust pipeline (the fallback decodes MessagePack); a
            # text-only request on a multimodal model carries no `mm.*` buffers.
            obj.mm_inputs = self._processed_mm_inputs(buffers)
        handoff = buffers.get("epd.handoff")
        if handoff is not None:
            self._attach_encoder_handoff(obj, handoff)

    def _processed_mm_inputs(self, buffers: dict):
        """One request's ``mm.*`` buffers as the scheduler's ``mm_inputs``:
        wrapped (``_wrap_mm_result``), each item's identity bound to the
        serving processor, and the padded ids rebuilt from the bound items. A
        package's own request type that carries an in-process multimodal
        processing's buffers takes them here, as a generate request does."""
        mm_inputs = self._wrap_mm_result(buffers)
        if self._mm_cache_namespace is None:
            raise RuntimeError("Rust multimodal cache namespace is not initialized")
        for item in mm_inputs.mm_items:
            if item.identity is None or len(item.identity) != 32:
                raise ValueError(
                    "Rust multimodal workers must return a full 32-byte identity"
                )
            # Bind all wrappers, including external packages. Only the
            # 32-byte worker digest is hashed on the scheduler thread.
            # A Python processor (the fallback) has bound its own items.
            if item.processor_fingerprint is None:
                item.bind_processor_fingerprint(self._mm_cache_namespace)
        if mm_inputs.padded_input_ids is not None:
            mm_inputs.padded_input_ids = mm_inputs.build_padded_input_ids(
                mm_inputs.input_ids, mm_inputs.mm_items
            )
        return mm_inputs

    def _attach_encoder_handoff(self, obj, handoff) -> None:
        """Point the scheduler's receiver at the encoder a router already asked
        to encode this request, as the tokenizer does for a native dispatch."""
        if not self._external_encoder:
            raise ValueError(
                "encoder_handoff requires SGLANG_ENABLE_EXTERNAL_ENCODER_HANDOFF=1"
            )
        selected = msgspec.json.decode(memoryview(handoff), type=EncoderHandoff)
        url = selected.encoder_url.rstrip("/")
        if self._allowed_encoder_urls and url not in self._allowed_encoder_urls:
            raise ValueError("encoder_handoff names an encoder outside --encoder-urls")
        limits = get_mm().limit_mm_data_per_request or {}
        assigned = {}
        for part in selected.parts:
            modality = Modality.from_str(part.modality)
            if part.items <= 0 or modality in assigned:
                raise ValueError("encoder_handoff parts must be nonempty and distinct")
            limit = limits.get(modality.name.lower())
            if limit is not None and part.items > limit:
                raise ValueError(
                    f"{modality.name.lower()} count exceeds --limit-mm-data-per-request"
                )
            # One entry per encoder in encoder_urls, in the order the router
            # numbered its encode parts.
            assigned[modality] = [part.items]
        if not assigned:
            raise ValueError("encoder_handoff names no media")
        obj.need_wait_for_mm_inputs = True
        obj.num_items_assigned = assigned
        obj.encoder_urls = [url]

    def push_control_output(self, recv_req, output) -> None:
        """Push a control-request response through the egress ring to the waiting
        request (routed by rid), encoded as **msgpack** (the ring's message
        format).

        A msgspec struct is converted to a *named map* (``structs.asdict``, since
        the IPC structs are ``array_like`` and would otherwise lose field names)
        so the Rust api_server can shape it per-endpoint (e.g. /server_info)
        before rendering JSON to the client — keeping JSON formatting off the
        scheduler's GIL.
        """

        # Invariant: control requests always carry a rust-minted rid; without
        # one the response is unroutable, so fail loudly rather than drop it.
        assert recv_req.rid is not None, (
            f"control response without rid: {type(output).__name__}"
        )
        # No local try/except: a failed push propagates to run_scheduler_process's
        # outer handler, which logs the full traceback (scheduler-fatal either way).
        payload = (
            msgspec.structs.asdict(output)
            if isinstance(output, msgspec.Struct)
            else output
        )
        # enc_hook stringifies non-native types (paths, enums); JSON
        # rendering happens in Rust.
        encoded = msgspec.msgpack.encode(payload, enc_hook=str)

        self.server.push_control_result(recv_req.rid, encoded)

    def push_abort(self, abort: AbortReq, req: Req) -> None:
        """The terminal frame of a request the scheduler ended outside the output
        stream (aborted while queued, preempted, retracted or rejected), which
        Python's ``TokenizerManager._handle_abort_req`` builds from the same
        ``AbortReq``: a one-request batch carrying no new tokens and the abort
        finish reason. The counts are the request's own, so the frame does not
        reset the ones a stream already reported. The frame is marked as ended
        outside the stream: like ``_handle_abort_req``, the frontend records no
        request metrics for it."""
        self._push_abort_frame(
            abort,
            prompt_tokens=len(req.origin_input_ids),
            cached_tokens=req.cached_tokens,
            reasoning_tokens=req.reasoning_tokens,
        )

    def _push_abort_frame(
        self,
        abort: AbortReq,
        prompt_tokens: int,
        cached_tokens: int,
        reasoning_tokens: int,
    ) -> None:
        finish_reason = abort.finished_reason or {
            "type": "abort",
            "message": abort.abort_message or "Abort in waiting queue",
        }
        header_cols = [
            [abort.rid],
            [finish_reason],
            [prompt_tokens],
            [0],
            [cached_tokens],
            [reasoning_tokens],
        ]
        header_cols += [[]] * _EXTRAS_HEADER_COLS
        header_cols += [
            [abort.weight_versions] if abort.weight_versions is not None else [],
            [],  # image_tokens
            [],  # audio_tokens
            [],  # video_tokens
            [],  # decode_latencies
            # Ended outside the output stream: `_handle_abort_req` records no
            # request metrics for it.
            [True],
        ]
        header = msgspec.msgpack.encode(header_cols)
        if not self.server.push_decode_result_batch(header, [b""]):
            logger.warning(
                "Rust egress closed; dropped abort of %s during shutdown", abort.rid
            )

    def push_health_ack(self) -> None:
        """Acknowledge the health probes skipped while the scheduler was busy."""
        self.server.push_health_ack()

    def push_generation(
        self,
        payload: BatchTokenIDOutput,
        decode_latencies: Dict[int, float],
        cached_tokens_split: Optional[List[Tuple[int, int, int]]] = None,
        storage_backend: Optional[str] = None,
        request_stats: Optional[Dict[int, Dict[str, Any]]] = None,
    ) -> None:
        """Egress redirect for generation output (replaces the zmq detokenizer).

        Push the WHOLE batch into the Rust egress ring as one frame (-> detokenizer
        shards -> client streams), mirroring the ingress ``input_ids`` split so the
        bulk numeric columns never go through msgpack:

          - ``header``: msgpack ``BatchHeader`` positional array — the per-request
            scalar columns (``rids, finish_reasons, prompt_tokens, tok_lens,
            cached_tokens, reasoning_tokens``) plus
            the shape metadata for the optional families (``*_lens`` element counts
            for the flat logprob columns, ``*_reqlens``/``*_poslens`` for the ragged
            and hidden ones), then the finished requests' weight-version
            spans, a multimodal model's media token counts,
            ``decode_latencies`` (by row: a finished non-streaming request's
            decode latency in seconds), the scheduler's ``customized_info``
            (per key, each request's values for its new output tokens) as one
            JSON text, which the frontend accumulates and reports in
            ``meta_info`` as Python's TokenizerManager does,
            ``cached_tokens_split`` (by row: the request's cached tokens per
            cache tier, ``(device, host, storage)``, when the cache has more
            tiers than the device), for the whole frame, the attached
            ``storage_backend``, ``request_stats`` (by row: a finished
            request's ``meta_info`` keys from scheduler state, which the
            frontend reports as they are), the element counts of the
            requests' input candidate weights (``None`` for a request without
            a selector), and each request's ``spec_verify_ct`` so far (empty
            without speculative decoding).
          - ``data``: the raw little-endian numeric buffer: the token ids
            first, as the 8-byte ``array("q")`` bytes the scheduler already
            holds, then every logprob / hidden column as 4-byte elements
            (``f32`` values, ``i32`` indices), concatenated in the order the
            Rust ``for_each_chunk`` reads them.

        Logprobs are columnar: output families are per-step deltas, input
        (prefill) families ride once on the first chunk. Ragged families (top-k,
        token-ids) flatten a per-position ``list[list]`` into flat ``val``/``idx``
        buffers plus a per-position ``lens`` vector (0 = null position). Hidden
        states flatten to rows of floats (one row per output position).
        """
        prompt_tokens = payload.prompt_tokens or []

        # Hot-path guard: almost no decode step wants logprobs / hidden states,
        # so only then pay the per-request flatten + buffer packing below.
        has_extra = bool(
            payload.output_token_logprobs_val
            or payload.input_token_logprobs_val
            or payload.output_top_logprobs_val
            or payload.input_top_logprobs_val
            or payload.output_token_ids_logprobs_val
            or payload.input_token_ids_logprobs_val
            or payload.output_hidden_states
            or payload.input_top_logprobs_val_flat
            or payload.input_top_logprobs_weights
        )

        # Runs on the scheduler's CUDA-launch thread every decode step, so each
        # Python-level pass over the batch costs inter-token latency: `rids` are
        # the plain rid strings (hashed to a routing key on the Rust side with a
        # per-process seed, off the GIL — not parsed; a rid is any string),
        # `finished_reasons` already `dict | None`, and the token ids already
        # one flat `array("q")`, whose bytes go out as-is in one copy, with
        # `tok_lens` taken from its row offsets in a C-level `map`.
        rids = payload.rids
        finish_reasons = payload.finished_reasons
        offsets = payload.output_ids_offsets
        tok_lens = list(map(operator.sub, offsets[1:], offsets[:-1]))
        flat_ids = payload.output_ids_flat.tobytes()

        # Column order here MUST match BatchHeader (header_cols) and
        # for_each_chunk's read order (data_cols); the extras contribution
        # is ordered by the `extras` tuple below.
        header_cols = [
            rids,
            finish_reasons,
            prompt_tokens,
            tok_lens,
            payload.cached_tokens,
            payload.reasoning_tokens,
        ]
        data_cols = [flat_ids]

        if has_extra:
            # The `extras` tuple is the SINGLE source of the extras column
            # order — it must match the Rust ``BatchHeader`` fields and
            # ``for_each_chunk``'s read order.
            #
            # TODO(perf): the per-request flatten assumes the logprob/hidden
            # columns are ragged, non-contiguous nested Python lists — which is
            # only an assumption. The scheduler moves these off the GPU with
            # `tensor.tolist()`, so revisit whether the upstream values are
            # still contiguous tensors; if so, ship raw bytes + a shape
            # descriptor and skip the flatten entirely.
            batch_size = len(rids)
            extras = (
                FlatPairColumns(
                    "output_token_logprobs",
                    payload.output_token_logprobs_val or [],
                    payload.output_token_logprobs_idx or [],
                ),
                FlatPairColumns(
                    "input_token_logprobs",
                    payload.input_token_logprobs_val or [],
                    payload.input_token_logprobs_idx or [],
                    first_none_to_nan=True,
                ),
                RaggedPairColumns(
                    "output_top_logprobs",
                    payload.output_top_logprobs_val or [],
                    payload.output_top_logprobs_idx or [],
                ),
                RaggedPairColumns(
                    "input_top_logprobs",
                    payload.input_top_logprobs_val or [],
                    payload.input_top_logprobs_idx or [],
                    # Rows the scheduler assembled as arrays
                    # (return_flat_raw_top_logprobs) go out as their bytes.
                    flat=(
                        None
                        if payload.input_top_logprobs_val_flat is None
                        else (
                            payload.input_top_logprobs_val_flat,
                            payload.input_top_logprobs_idx_flat,
                            payload.input_top_logprobs_flat_null_prefix,
                        )
                    ),
                ),
                RaggedPairColumns(
                    "output_token_ids_logprobs",
                    payload.output_token_ids_logprobs_val or [],
                    payload.output_token_ids_logprobs_idx or [],
                ),
                RaggedPairColumns(
                    "input_token_ids_logprobs",
                    payload.input_token_ids_logprobs_val or [],
                    payload.input_token_ids_logprobs_idx or [],
                ),
                NestedRowColumns(
                    "output_hidden_states", payload.output_hidden_states or []
                ),
            )

            # Each column has one cell per request or none at all. The
            # accumulator gives a batch with any logprob request a cell per
            # request in all twelve logprob columns, mostly empty, so `fill`
            # visits only the rows whose cell carries data. A family with none
            # stays empty, which the Rust decoder reads as absent (`per_req_ok`
            # admits an empty column, `lens_i` reads 0 for every request), and
            # the `header_cols`/`data_cols` loops below still walk all seven,
            # so column ORDER and arity are unchanged. Visiting every row of
            # every family added Python work on the scheduler thread with the GIL held.
            for extra in extras:
                for name, col in extra.columns():
                    assert len(col) in (
                        0,
                        batch_size,
                    ), (
                        f"extras column {name}: {len(col)} entries for a batch of {batch_size}"
                    )
                extra.fill(batch_size)

            extras_start = len(header_cols)
            for extra in extras:
                header_cols += extra.header_cols()
                data_cols += extra.data_cols()
            # The padding below must line up with these columns.
            assert len(header_cols) - extras_start == _EXTRAS_HEADER_COLS, (
                "_EXTRAS_HEADER_COLS no longer matches the extras families"
            )
            # An input candidate selector's weights: their header column is a
            # trailing one (below), their bytes after the extras'.
            weights = OptionalArrayColumn(
                "input_top_logprobs_weights", payload.input_top_logprobs_weights
            )
            weights.fill(batch_size)
            weights_lens = weights.lens
            data_cols += weights.data_cols()
        else:
            weights_lens = []

        # After the extras: the finished requests' weight-version spans (None
        # for the others), a multimodal model's media token counts, the
        # finished requests' decode latencies, the customized_info columns and
        # the cached tokens by tier, each empty when nothing in the batch
        # carries it, then the frame's storage backend and the finished
        # requests' stats. Only the latency and stats columns are built here,
        # for finished rows; the header stops at its last non-empty column.
        latencies = []
        if decode_latencies:
            latencies = [None] * len(rids)
            for row, latency in decode_latencies.items():
                latencies[row] = latency
        stats = []
        if request_stats:
            stats = [None] * len(rids)
            for row, row_stats in request_stats.items():
                stats[row] = row_stats
        media = self._multimodal_enabled
        trailing = [
            payload.weight_versions or [],
            (payload.image_tokens or []) if media else [],
            (payload.audio_tokens or []) if media else [],
            (payload.video_tokens or []) if media else [],
            latencies,
            [],  # abort_outputs, push_abort's column
            self._customized_info_json(payload.customized_info),
            cached_tokens_split or [],
            storage_backend,
            stats,
            weights_lens,
            payload.spec_verify_ct or [],
            _pack_input_logprob_columns(
                payload.input_logprob_columns, len(rids), data_cols
            ),
        ]
        while trailing and not trailing[-1]:
            trailing.pop()
        if trailing:
            if not has_extra:
                header_cols += [[]] * _EXTRAS_HEADER_COLS
            header_cols += trailing

        header = msgspec.msgpack.encode(header_cols)
        # Pass the raw column list; the Rust side concatenates it into the frame,
        # with the GIL released for a large one.
        if not self.server.push_decode_result_batch(header, data_cols):
            logger.warning(
                "Rust egress closed; dropped batch of %d requests during shutdown",
                len(rids),
            )

    def _customized_info_json(self, customized_info: Optional[dict]) -> bytes:
        """The batch's customized_info as the JSON text Python's responses
        carry it in (meteorjson, with `dumps_json`'s options), a value it has
        no form for as its `str`; empty when there is none. A batch even that
        cannot encode (say, an int past 64 bits) goes without it, logged, so a
        model's values never fail the scheduler step."""
        if not customized_info:
            return b""
        try:
            return meteorjson.dumps(
                customized_info, option=ORJSON_RESPONSE_OPTIONS, default=str
            )
        except meteorjson.JSONEncodeError as error:
            self._dropped_customized_info += 1
            count = self._dropped_customized_info
            if count & (count - 1) == 0:
                logger.warning(
                    "Dropped customized_info the Rust frontend cannot send "
                    "(%d batches so far): %s",
                    count,
                    error,
                )
            return b""

    @classmethod
    def _build_mm_spec(cls, spec: RustMmModelSpec) -> MmSpec:
        """The typed MM configuration for ``Server.start_mm_workers``: the
        :class:`RustMmSpec` fields the Rust pipeline consumes, as the Rust
        extension's own ``MmSpec`` class (same required-keyword contract as
        :func:`_build_server_args`; ``family`` / ``resample`` become the
        extension's ``MmFamily`` / ``MmResample`` enums)."""
        ext = cls._load_extension()
        if isinstance(spec, RustMmAudioSpec):
            return ext.MmSpec.qwen3_asr(
                audio_token_id=spec.audio_token_id,
                audio_start_id=spec.audio_start_id,
                audio_end_id=spec.audio_end_id,
                max_bytes=spec.max_bytes,
                max_frames=spec.max_frames,
            )
        if isinstance(spec, RustMmDeepseekV41Spec):
            return ext.MmSpec.deepseek_v41(
                feature_shm=spec.feature_shm,
                image_token_id=spec.image_token_id,
                vision_patch_size=spec.vision_patch_size,
                vision_downsample_ratio=spec.vision_downsample_ratio,
                vision_min_pixels=spec.vision_min_pixels,
                vision_max_n_token=spec.vision_max_n_token,
                vision_max_wh_ratio=spec.vision_max_wh_ratio,
            )
        resample = {"aten_u8": ext.MmResample.AtenU8, "pil": ext.MmResample.Pil}[
            spec.resample
        ]
        if isinstance(spec, RustMmModelDirSpec):
            nemotron = spec.nemotron
            family_args = (
                {}
                if nemotron is None
                else dict(
                    max_model_len=nemotron.max_model_len,
                    video_target_num_patches=nemotron.video_target_num_patches,
                    video_maintain_aspect_ratio=nemotron.video_maintain_aspect_ratio,
                    video_pruning_rate=nemotron.video_pruning_rate,
                    desired_fps=nemotron.desired_fps,
                    max_frames=nemotron.max_frames,
                )
            )
            return ext.MmSpec.from_model_dir(
                family=spec.family,
                model_path=spec.model_path,
                revision=spec.revision,
                resample=resample,
                feature_shm=spec.feature_shm,
                **family_args,
            )
        return ext.MmSpec(
            family={"qwen_vl": ext.MmFamily.QwenVl}[spec.family],
            feature_shm=spec.feature_shm,
            image_token_id=spec.image_token_id,
            patch_size=spec.patch_size,
            merge_size=spec.merge_size,
            temporal_patch_size=spec.temporal_patch_size,
            min_pixels=spec.min_pixels,
            max_pixels=spec.max_pixels,
            image_mean=spec.image_mean,
            image_std=spec.image_std,
            resample=resample,
            video=cls._build_mm_video_spec(ext, spec.video),
        )

    @staticmethod
    def _build_mm_video_spec(ext, video: Optional[RustMmVideoSpec]):
        """The extension's ``MmVideoSpec`` for ``RustMmVideoSpec``, or ``None``."""
        if video is None:
            return None
        sampling = video.sampling
        return ext.MmVideoSpec(
            video_token_id=video.video_token_id,
            vision_start_token_id=video.vision_start_token_id,
            vision_end_token_id=video.vision_end_token_id,
            patch_size=video.patch_size,
            merge_size=video.merge_size,
            temporal_patch_size=video.temporal_patch_size,
            min_pixels=video.min_pixels,
            max_pixels=video.max_pixels,
            image_mean=video.image_mean,
            image_std=video.image_std,
            config=sampling.config,
            fps=sampling.fps,
            min_frames=sampling.min_frames,
            max_frames=sampling.max_frames,
            frame_factor=sampling.frame_factor,
            factor=sampling.factor,
            sampling_min_pixels=sampling.min_pixels,
            sampling_max_pixels=sampling.max_pixels,
            sampling_total_pixels=sampling.total_pixels,
        )


class _CrashDumpRequests:
    """Rebuilds the request objects ``TokenizerManager`` would hold from the
    Rust server's crash-dump snapshot (``Server.crash_dump_snapshot``): each
    request JSON it received (``bodies``), normalized by Python's own code
    once per body, then the batch item a request was and the rid its client
    sees."""

    def __init__(self, request_class: type, bodies: Dict[str, Dict[str, Any]]):
        self.request_class = request_class
        self.bodies = bodies
        self.names = {f.name for f in dataclasses.fields(request_class) if f.init}
        self.normalized: Dict[str, Any] = {}

    def record(self, record: Dict[str, Any], finished: bool) -> tuple:
        """One ``(request, out, created_time, finished_time)`` tuple."""
        return (
            self.request(
                str(record["body"]), record["batch_index"], record["rid"], finished
            ),
            record["out"],
            record["created_time"],
            record["finished_time"],
        )

    def request(
        self, body_id: str, batch_index: Optional[int], rid: str, finished: bool
    ):
        fields = self.bodies[body_id]
        try:
            if body_id not in self.normalized:
                obj = self._construct(fields)
                obj.normalize_batch_and_arguments()
                self.normalized[body_id] = obj
            obj = self.normalized[body_id]
            if batch_index is not None:
                obj = obj[batch_index]
        except Exception as e:
            logger.warning(f"crash dump: request {rid} kept as received: {e!r}")
            try:
                obj = self._construct(fields)
            except Exception:
                return dict(fields, rid=rid)
        obj.rid = rid
        if finished and isinstance(obj.input_ids, list):
            # As `record_request_for_crash_dump` keeps a finished request's ids.
            obj.input_ids = (
                tuple(tuple(row) for row in obj.input_ids)
                if obj.input_ids and isinstance(obj.input_ids[0], list)
                else tuple(obj.input_ids)
            )
        return obj

    def _construct(self, fields: Dict[str, Any]):
        return self.request_class(
            **{name: value for name, value in fields.items() if name in self.names}
        )
