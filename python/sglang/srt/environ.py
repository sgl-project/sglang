import base64
import functools
import json
import os
import sys
import warnings
from contextlib import contextmanager
from enum import IntEnum
from typing import Any, Callable, Dict, Iterator, Optional


@functools.lru_cache(maxsize=1)
def _default_hip() -> bool:
    """Lazy ROCm/HIP detection for platform-conditional env defaults.

    Avoids importing torch at environ import time (this module is intentionally
    stdlib-only and loaded very early). Resolved on first EnvField.get() that uses
    it as a default, by which point torch is already imported in any real run;
    falls back to False if torch is unavailable.
    """
    try:
        import torch

        return torch.version.hip is not None
    except Exception:
        return False


_NON_UTF8_PREFIX = "base64:"


def _default_cache_subdir(name: str) -> str:
    """A directory under SGLANG_CACHE_DIR, for env defaults that track it.

    Pass as a callable default: SGLANG_CACHE_DIR is declared further down the
    Envs body, and resolving late also lets tests override it.
    """
    return os.path.join(os.path.expanduser(envs.SGLANG_CACHE_DIR.get()), name)


def _default_on_in_ci() -> bool:
    """Enable an expensive self-check by default in CI."""
    return envs.SGLANG_IS_IN_CI.get()


# Parsed values by name once `freeze_env_reads` ran; None reads os.environ every time.
_frozen_reads: Optional[Dict[str, Any]] = None


def freeze_env_reads() -> None:
    """Serve every later ``EnvField.get`` from a per-process memo.

    Gated by SGLANG_OPT_FREEZE_ENV_READS, for a process whose hot loop reads the
    same variables every step, once its startup is over. Writes through ``set`` /
    ``override`` / ``clear`` drop the memo; a raw ``os.environ`` write after this
    call is not seen.
    """
    global _frozen_reads
    if _frozen_reads is None and envs.SGLANG_OPT_FREEZE_ENV_READS.get():
        _frozen_reads = {}


def _drop_frozen_reads() -> None:
    # Callable defaults read other fields, so one write can change several values.
    if _frozen_reads is not None:
        _frozen_reads.clear()


class EnvField:
    _allow_set_name = True
    # An empty value reads as unset for a type where "" cannot parse; a string
    # or list field keeps "" as its value.
    _empty_is_unset = True

    def __init__(self, default: Any, secret: bool = False):
        self.default = default
        # NOTE: environ can only accept str values, so we need a flag to indicate
        # whether the env var is explicitly set to None.
        self._set_to_none = False
        self.secret = secret

    def __set_name__(self, owner, name):
        assert EnvField._allow_set_name, "Usage like `a = envs.A` is not allowed"
        self.name = name

    def parse(self, value: str) -> Any:
        raise NotImplementedError()

    def _resolve_default(self) -> Any:
        # Support a callable default for lazily/platform-computed defaults
        # (e.g. EnvBool(_default_hip)); evaluated only when the env is unset.
        return self.default() if callable(self.default) else self.default

    def get(self) -> Any:
        frozen = _frozen_reads
        if frozen is None:
            return self._read()
        try:
            return frozen[self.name]
        except KeyError:
            value = frozen[self.name] = self._read()
            return value

    def _read(self) -> Any:
        value = os.getenv(self.name)

        # Explicitly set to None
        if self._set_to_none:
            assert value == str(None)
            return None

        if not self.is_set():
            return self._resolve_default()

        try:
            return self.parse(value)
        except ValueError as e:
            raise ValueError(f"Invalid value for {self.name}: {e}") from None

    def is_set(self):
        value = os.environ.get(self.name)
        return value is not None and not (value == "" and self._empty_is_unset)

    def set(self, value: Any):
        self._set_to_none = value is None
        os.environ[self.name] = str(value)
        _drop_frozen_reads()

    @contextmanager
    def override(self, value: Any):
        backup_present = self.name in os.environ
        backup_value = os.environ.get(self.name)
        backup_set_to_none = self._set_to_none
        self.set(value)
        try:
            yield
        finally:
            if backup_present:
                os.environ[self.name] = backup_value
            else:
                os.environ.pop(self.name, None)
            self._set_to_none = backup_set_to_none
            _drop_frozen_reads()

    def clear(self):
        os.environ.pop(self.name, None)
        self._set_to_none = False
        _drop_frozen_reads()

    def __bool__(self):
        raise RuntimeError(
            "Please use `envs.YOUR_FLAG.get()` instead of `envs.YOUR_FLAG`"
        )

    def __len__(self):
        raise RuntimeError(
            "Please use `envs.YOUR_FLAG.get()` instead of `envs.YOUR_FLAG`"
        )


class EnvTuple(EnvField):
    _empty_is_unset = False

    def parse(self, value: str) -> tuple[str, ...]:
        return tuple(s.strip() for s in value.split(",") if s.strip())


class EnvStr(EnvField):
    _empty_is_unset = False

    def parse(self, value: str) -> str:
        return value


class EnvJSON(EnvField):
    def parse(self, value: str) -> list | dict:
        try:
            if os.path.exists(value):
                with open(value) as f:
                    return json.load(f)
            return json.loads(value)
        except json.JSONDecodeError as e:
            raise ValueError(
                f'"{value}" is not valid JSON, inline or in the file it names ({e})'
            )


class EnvBool(EnvField):
    def parse(self, value: str) -> bool:
        value = value.lower()
        if value in ["true", "1", "yes", "y", "on"]:
            return True
        if value in ["false", "0", "no", "n", "off"]:
            return False
        raise ValueError(f'"{value}" is not a valid boolean value')


class EnvInt(EnvField):
    def parse(self, value: str) -> int:
        try:
            return int(value)
        except ValueError:
            raise ValueError(f'"{value}" is not a valid integer value')


class _DeprecatedEnvFallback:
    """Mixin for EnvField subclasses: if the canonical env var is not set,
    check *deprecated_name* and emit a FutureWarning before reading it.

    Usage:
        SGLANG_NEW_NAME = EnvBoolWithAlias(True, deprecated_name="SGLANG_OLD_NAME")
    """

    def __init__(self, default: Any, deprecated_name: str, secret: bool = False):
        super().__init__(default, secret=secret)
        self.deprecated_name = deprecated_name

    def _read(self) -> Any:
        if not self.is_set():
            fallback = os.getenv(self.deprecated_name)
            if fallback is not None:
                warnings.warn(
                    f"Environment variable '{self.deprecated_name}' is deprecated; "
                    f"use '{self.name}' instead. "
                    "The alias will be removed in a future release.",
                    # FutureWarning is shown by default; a DeprecationWarning
                    # raised from library code is hidden from users.
                    FutureWarning,
                    stacklevel=2,
                )
                os.environ[self.name] = fallback
        return super()._read()


class EnvBoolWithAlias(_DeprecatedEnvFallback, EnvBool):
    pass


class EnvIntWithAlias(_DeprecatedEnvFallback, EnvInt):
    pass


class EnvStrWithAlias(_DeprecatedEnvFallback, EnvStr):
    pass


class EnvFloat(EnvField):
    def parse(self, value: str) -> float:
        try:
            return float(value)
        except ValueError:
            raise ValueError(f'"{value}" is not a valid float value')


class GateGemvMode(IntEnum):
    """Small-batch Inkling gate linear implementation.

    OFF: always the cublas GEMM
    PAIR: PDL-chained GEMV and gate JIT kernels
    FUSED: single-launch GEMV + gate epilogue (last-block ticket)
    """

    OFF = 0
    PAIR = 1
    FUSED = 2


class ToolStrictLevel(IntEnum):
    """
    Defines the strictness levels for tool call parsing and validation.

    OFF: No strict validation
    FUNCTION: Enables structural tag constraints for all tools
    PARAMETER: Enforces strict parameter validation for all tools
    """

    OFF = 0
    FUNCTION = 1
    PARAMETER = 2


class InvariantCheckLevel(IntEnum):
    """Signal level for value/index validity checks (see invariants.py).

    OFF: data layer only (sanitize/containment); no detection, no signal.
    WARN: detect + throttled log/count; degrade, never crash (prod on-demand).
    STRICT: detect + crash on GUARD/FATAL violations (CI default).

    The data layer is unconditional and independent of this level; only the
    detection + signal layer is gated here.
    """

    OFF = 0
    WARN = 1
    STRICT = 2


def _k31_gb_best(best: Any, default: Any) -> Callable[[], Any]:
    return lambda: (
        best
        if envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_K31_GB_OPTIMIZATION.get()
        else default
    )


class Envs:
    # Organization principles for this registry:
    # - Put every field in exactly one topical section. Prefer an existing
    #   section; add a new one only when no current section is a clear fit.
    # - Group by the behavior and owning call sites, not by name similarity
    #   alone. Keep closely related lifecycle or feature knobs adjacent.
    # - Keep each section focused and below 30 fields. Split growing sections
    #   by subsystem or lifecycle instead of creating catch-all groups.
    # - Order broad runtime subsystems before shared storage and backends; keep
    #   platform- and model-specific integrations in dedicated later sections.
    # - Use the same three-line section header everywhere; do not add ad hoc
    #   one-line headings or append unrelated fields at the end of a section.
    # - Keep vendor-specific aliases with their owning integration, and keep
    #   test/debug knobs with the feature or test workflow they exercise.
    # - Keep explanatory comments attached to their field when moving it.
    # - For organization-only changes, AST-check that field names, descriptor
    #   types, and defaults are unchanged and that only field order moved.

    # ===================================================================
    # Runtime configuration and process identity
    # ===================================================================
    # Per-role config-namespace bookkeeping: off / record / enforce (value is
    # validated fail-loud in runtime_context, which resolves it once at import
    # so the read stays dynamo-prunable).
    SGLANG_ROLE_NAMESPACES = EnvStr("off")
    # Record mode: append each newly observed (role, namespace) pair to this
    # file so the audit survives signal-killed workers.
    SGLANG_ROLE_NAMESPACES_OUT = EnvStr(None)
    IS_H200 = EnvBool(False)
    SGLANG_ENABLE_TORCH_INFERENCE_MODE = EnvBool(False)
    # Explicit child values override this default for megakernel runtime optimizations.
    SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION = EnvBool(False)
    # Kimi K3.1 GB300 runtime optimizations; explicitly set children win.
    SGLANG_ENABLE_NV_MEGA_RUNTIME_K31_GB_OPTIMIZATION = EnvBool(False)

    # ===================================================================
    # Model configuration, discovery, and weight loading
    # ===================================================================
    SGLANG_USE_MODELSCOPE = EnvBool(False)
    # Controls weight-file ordering for load-time I/O optimization.
    #   -1 : no sorting, no staggering; preserves original file order.
    #    0 : sort files only; maximizes ordering but may reduce cross-rank I/O concurrency.
    #   k>0: sort files and stagger per-rank order with factor k.
    #        Files are processed in groups of (tp_size * k), and rank r starts each
    #        group at offset (r * k), improving multi-rank I/O concurrency while
    #        keeping access relatively ordered.
    SGLANG_SORT_WEIGHT_FILES = EnvInt(0)
    SGLANG_DISABLED_MODEL_ARCHS = EnvTuple(tuple())
    # Shard the Qwen4-Exp PLE n-gram embedding within each attention-TP group
    # instead of gathering DP tokens for a global-TP lookup.
    SGLANG_USE_ATTN_TP_NGRAM = EnvBool(False)
    # Bitwise-exact, shape-guarded Qwen4 PLE decode fusion. Unsupported inputs
    # and phases fall back to the original implementation.
    SGLANG_ENABLE_QWEN4_PLE_FUSION = EnvBool(True)
    # QSA decode / target verify on HIP: split-K sparse attention that reads the
    # selected K/V in place from the pool, instead of packing every row's
    # selection into scratch for a one-program-per-row kernel.
    SGLANG_QSA_HIP_SPLITK_DECODE = EnvBool(True)
    # --ple-offload-backend file: where the sparse, file-backed PLE table lives
    # (deterministic name, reused across restarts), whether prefill-sized
    # gathers hint the page cache first, and an escape hatch for the device
    # attribute check (pageable host memory reachable through host page tables).
    SGLANG_QWEN4_PLE_FILE_DIR = EnvStr(lambda: _default_cache_subdir("ple"))
    SGLANG_QWEN4_PLE_FILE_PREFETCH = EnvBool(True)
    SGLANG_QWEN4_PLE_FILE_SKIP_DEVICE_CHECK = EnvBool(False)
    # Faulting rows in maps whole page-cache folios, so the mapping creeps
    # towards full residency (~45 KB/token) and eats the free memory that
    # sizes the KV pool. Cap its resident set; 0 disables the trim.
    SGLANG_QWEN4_PLE_FILE_RSS_BUDGET_GB = EnvFloat(8.0)
    SGLANG_QWEN4_PLE_FILE_RSS_INTERVAL_S = EnvFloat(30.0)
    SGLANG_PREFETCH_BLOCK_SIZE_MB = EnvInt(16)
    SGLANG_GEMMA_OUT_OF_PLACE_POSITION_MUTATION = EnvBool(False)
    SGLANG_ENABLE_WEIGHT_LOADER_V2 = EnvBool(False)
    # Copy rank-local MoE slices into independent CPU storage before H2D when
    # they reference a larger mmap-backed checkpoint storage.
    SGLANG_MOE_COPY_WEIGHT_VIEWS_BEFORE_H2D = EnvBool(False)
    # Fallback for the expert_pack load format when --model-loader-extra-config
    # carries no pack_path.
    SGLANG_EXPERT_PACK_PATH = EnvStr(None)
    SGLANG_LOAD_SNAPSHOT_USE_ZMQ = EnvBool(False)
    SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN = EnvBool(False)
    HF_HUB_DISABLE_XET = EnvBool(False)
    # In seconds. If a warmup forward batch takes longer than this, the server will crash to prevent hanging.
    # Recommend to increase warmup timeout to 1800 to accommodate some kernel JIT precache e.g. deep gemm
    SGLANG_WARMUP_TIMEOUT = EnvFloat(-1)
    # Largest M the startup bf16 GEMM warmup covers (the prefill chunk; about
    # 13 s of startup on K3.1); 0 disables it. Unset defaults to 16384 for
    # Kimi-K3.1 on non-ROCm CUDA devices and 0 elsewhere.
    SGLANG_WARMUP_BF16_GEMM_MAX_M = EnvInt(None)
    SGLANG_EXTERNAL_MODEL_PACKAGE = EnvStr("")
    SGLANG_EXTERNAL_MM_MODEL_ARCH = EnvStr("")
    SGLANG_EXTERNAL_MM_PROCESSOR_PACKAGE = EnvStr("")

    # ===================================================================
    # HTTP server and health
    # ===================================================================
    # --admin-api-key when the flag is not given; the bundled clients send it as well.
    SGLANG_ADMIN_API_KEY = EnvStr(None, secret=True)
    # Decompress request bodies tagged with `x-body-compressed`.
    SGLANG_ENABLE_REQUEST_DECOMPRESSION = EnvBool(False)
    # Override parsed request fields from headers.
    SGLANG_ENABLE_REQUEST_HEADER_OVERRIDES = EnvBool(False)
    # Name prefix of the usage accounting response headers on the kimi_k3 chat
    # surface (<prefix>-Prompt-Tokens, <prefix>-Cached-Tokens). Empty: not sent.
    SGLANG_USAGE_HEADER_PREFIX = EnvStr("")
    DISABLE_OPENAPI_DOC = EnvBool(False)
    SGLANG_TIMEOUT_KEEP_ALIVE = EnvInt(5)
    # Uvicorn multiprocess supervisor pings each worker on this interval; default 5s is
    # too short when many workers cold-start and load tokenizers in parallel.
    SGLANG_UVICORN_WORKER_HEALTHCHECK_TIMEOUT = EnvInt(10)
    # ASGI import string that multi-worker Uvicorn and Granian processes load;
    # point it at an app that extends `http_server.app` with extra routes.
    SGLANG_HTTP_SERVER_APP_PATH = EnvStr("sglang.srt.entrypoints.http_server:app")
    SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION = EnvBool(True)
    SGLANG_EXPOSE_OWN_ENV_VARS = EnvBool(False)
    SGLANG_DIAG_BYPASS_HEALTH_GENERATE = EnvBool(False)

    # ===================================================================
    # Logging
    # ===================================================================
    SGLANG_LOG_GC = EnvBool(False)
    SGLANG_LOG_FORWARD_ITERS = EnvBool(False)
    SGLANG_LOG_DECODE_GRAPH_KEY = EnvBool(False)
    SGLANG_LOG_MS = EnvBool(False)
    SGLANG_LOG_REQUEST_EXCEEDED_MS = EnvInt(-1)
    SGLANG_LOG_REQUEST_HEADERS = EnvTuple(tuple())
    SGLANG_LOG_SCHEDULER_STATUS_TARGET = EnvStr("")
    SGLANG_LOG_SCHEDULER_STATUS_INTERVAL = EnvFloat(60.0)
    # Read by JIT kernel headers (sgl_kernel/logging.h): DEBUG | INFO | WARNING | ERROR.
    SGLANG_JIT_LOG_LEVEL = EnvStr("WARNING")
    SGLANG_ENABLE_RANK_CONSENSUS_CHECKER = EnvBool(False)

    # ===================================================================
    # IPC, broadcasters, and ports
    # ===================================================================
    SGLANG_USE_PICKLE_IPC = EnvBool(True)
    # Log top-level PickleWrapper frames unwrapped on msgpack IPC decode.
    SGLANG_LOG_PICKLE_IPC_OBJECTS = EnvBool(False)
    # Comma-separated peer IPs admitted by TCP-bound IPC sockets; empty admits all.
    SGLANG_ZMQ_ALLOWED_PEERS = EnvTuple(tuple())
    # Source IP for outgoing TCP IPC connects, so an allowlisting peer sees it.
    SGLANG_ZMQ_SOURCE_IP = EnvStr(None)
    SGLANG_USE_MESSAGE_QUEUE_BROADCASTER = EnvBool(True)
    SGLANG_TCP_STORE_PORT = EnvInt(29600)
    # Base port hint for ephemeral sockets (ZMQ, SHM broadcaster, etc.).
    # When set, get_open_port() and shm_broadcast search upwards from this
    # value instead of asking the OS for a random port.  Useful to keep all
    # SGLang ports in a predictable range behind a firewall.
    SGLANG_PORT = EnvInt(None)
    SGLANG_BACKUP_PORT_BASE = EnvInt(10000)

    # ===================================================================
    # CI and test execution
    # ===================================================================
    SGLANG_IS_IN_CI = EnvBool(False)
    SGLANG_IS_IN_CI_AMD = EnvBool(False)
    SGLANG_TEST_MAX_RETRY = EnvInt(None)
    SGLANG_TEST_TI2I_INPUT_IMAGE = EnvStr(None)
    # Expand jit_kernel test grids to their full parameter ranges (nightly).
    SGLANG_JIT_KERNEL_RUN_FULL_TESTS = EnvBool(False)
    SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK = EnvBool(False)

    # ===================================================================
    # Crash diagnostics and shutdown
    # ===================================================================
    SGLANG_CUDA_COREDUMP = EnvBool(False)
    # None = unset, letting get_dump_dir() resolve the base (RUNNER_TEMP in CI,
    # else /tmp); see debug_utils/cuda_coredump.py.
    SGLANG_CUDA_COREDUMP_DIR = EnvStr(None)
    SGLANG_FORCE_SHUTDOWN = EnvBool(False)
    SGLANG_PYSPY_DUMP_BEFORE_CRASH = EnvBool(True)
    SGLANG_CUDA_COREDUMP_BEFORE_CRASH = EnvBool(True)
    SGLANG_CUDA_COREDUMP_BEFORE_CRASH_WAIT_SECS = EnvFloat(60.0)

    # ===================================================================
    # Constrained decoding and grammar
    # ===================================================================
    SGLANG_GRAMMAR_POLL_INTERVAL = EnvFloat(0.005)
    SGLANG_GRAMMAR_MAX_POLL_ITERATIONS = EnvInt(10000)

    # ===================================================================
    # Fault injection and regression tests
    # ===================================================================
    SGLANG_TEST_STUCK_DETOKENIZER = EnvFloat(0)
    SGLANG_TEST_STUCK_DP_CONTROLLER = EnvFloat(0)
    SGLANG_TEST_STUCK_SCHEDULER_INIT = EnvFloat(0)
    SGLANG_TEST_STUCK_TOKENIZER = EnvFloat(0)
    SGLANG_TEST_CRASH_AFTER_STREAM_OUTPUTS = EnvInt(0)
    SGLANG_TEST_REQUEST_TIME_STATS = EnvBool(False)
    SGLANG_TEST_DISAGG_FAILURE_PROB = EnvFloat(0.0)
    SGLANG_TEST_DISAGG_KV_CHECKSUM_MISMATCH_PROB = EnvFloat(0.0)
    SGLANG_TEST_RETRACT = EnvBool(False)
    SGLANG_TEST_RETRACT_INTERVAL = EnvInt(3)
    SGLANG_TEST_RETRACT_NO_PREFILL_BS = EnvInt(2**31)
    # Scheduler: report the mamba state pool full to lazy tracking-slot alloc, so each boundary evicts first
    SGLANG_TEST_MAMBA_LAZY_POOL_FULL = EnvBool(False)
    # KL tests: skip the cache-hit count assertion (e.g. when eviction reduces hits)
    SGLANG_TEST_SKIP_CACHE_HIT_ASSERT = EnvBool(False)
    # HiCache: GPU sleep cycles before each layer's host-to-device load, so a forward
    # that skips the per-layer load wait reads unloaded layers
    SGLANG_TEST_HICACHE_H2D_DELAY_CYCLES = EnvInt(0)

    # ===================================================================
    # CI reporting: per-model metrics jsonl for nightly XPU dashboard
    # ===================================================================
    # When set, XPU nightly tests append one JSON record per model to this file
    # so xpu-ci-job-monitor.yml can render per-model ref/actual/status/duration
    # tables. Unset (the default) is a full no-op — pre-existing CI unaffected.
    SGLANG_TEST_METRICS_FILE = EnvStr(None)

    # ===================================================================
    # PD and scripted-runtime tests
    # ===================================================================
    SGLANG_TEST_PD_DISAGG_BACKEND = EnvStr("mooncake")
    SGLANG_TEST_PD_DISAGG_DEVICES = EnvStr(None)
    # sgl-router binary the PD fixture launches: a path, or a name looked up on PATH
    SGLANG_TEST_PD_ROUTER_BINARY = EnvStr("sgl-router")
    SGLANG_TEST_FORCE_OPTIMISTIC_PREFILL_RETRY_PROB = EnvFloat(0.0)
    SGLANG_TEST_SCRIPTED_RUNTIME = EnvBool(False)
    SGLANG_TEST_SCRIPTED_RUNTIME_IPC_ADDR = EnvStr(None)
    SGLANG_TEST_SCRIPTED_RUNTIME_OUT_OF_BAND_ERROR_PATH = EnvStr(None)
    SGLANG_TEST_SCRIPTED_RUNTIME_SYS_PATH_ENTRY = EnvStr(None)

    # ===================================================================
    # Profiling, tracing, and metrics
    # ===================================================================
    SGLANG_PROFILE_WITH_STACK = EnvBool(True)
    SGLANG_PROFILE_RECORD_SHAPES = EnvBool(True)
    SGLANG_PROFILE_V2 = EnvBool(False)
    # profile_by_stage: do not start the decode-stage capture until a decode batch
    # reaches this many requests (0 = first decode batch). Lets a batch-size bench
    # capture steady-state full-admission decode steps instead of the ramp-up.
    SGLANG_PROFILE_BY_STAGE_DECODE_MIN_BS = EnvInt(0)
    SGLANG_ENABLE_NVTX_SCHEDULER = EnvBool(False)
    SGLANG_ENABLE_NVTX_OPERATIONS = EnvBool(False)
    SGLANG_ENABLE_NVTX_FORWARD = EnvBool(False)
    SGLANG_RECORD_STEP_TIME = EnvBool(False)
    SGLANG_ENABLE_CUDA_GRAPH_CAPTURE_TRACE = EnvBool(False)
    # Opt-in: emit one CUDA-graph capture trace per captured batch size (per-bs).
    # SGLANG_ENABLE_CUDA_GRAPH_CAPTURE_TRACE (single combined trace) takes
    # precedence when both are set.
    SGLANG_GRAPH_BATCH_CAPTURE = EnvBool(False)
    SGLANG_TORCH_PROFILER_DIR = EnvStr("/tmp")
    # Allocator-history buffer for /start_profile activities=["MEM"]; the
    # default truncates long windows (each entry is one alloc/free event).
    SGLANG_MEM_PROFILE_MAX_ENTRIES = EnvInt(100000)
    SGLANG_OTLP_EXPORTER_SCHEDULE_DELAY_MILLIS = EnvInt(500)
    SGLANG_OTLP_EXPORTER_MAX_EXPORT_BATCH_SIZE = EnvInt(64)
    SGLANG_TRACE_ASYNC = EnvBool(False)
    SGLANG_TRACE_ASYNC_FLUSH_THRESHOLD = EnvInt(100)
    SGLANG_ENABLE_REQUEST_TRACE_LEVEL = EnvBool(False)
    SGLANG_ENABLE_METRICS_DEVICE_TIMER = EnvBool(False)
    SGLANG_ENABLE_METRICS_DP_ATTENTION = EnvBool(False)
    SGLANG_TRACE_LOGITS_E2E = EnvBool(False)
    SGLANG_TRACE_LOGITS_E2E_SYNC = EnvBool(False)
    SGLANG_TRACE_SAMPLER_E2E = EnvBool(False)
    SGLANG_TRACE_QWEN_MOE_DEEPEP_E2E = EnvBool(False)
    SGLANG_DEEPEP_V2_TRACE_CONTIG = EnvBool(False)
    SGLANG_DEEPEP_V2_TRACE_MASKED = EnvBool(False)

    # ===================================================================
    # Debugging and invariant checks
    # ===================================================================
    SGLANG_DETECT_SLOW_RANK = EnvBool(False)
    SGLANG_DEBUG_MEMORY_POOL = EnvBool(False)
    SGLANG_VALIDATE_MAMBA_REPLAY_STATE_INDICES = EnvBool(False)
    SGLANG_GDN_DECODE_FUSION_LOG_LAYER_HITS = EnvBool(False)
    SGLANG_GDN_DECODE_FUSION_VERIFY_REAL_TENSORS = EnvBool(False)
    # NaN-fill the unified memory pool at boot (debug repro switch).
    SGLANG_DEBUG_POISON_POOL = EnvBool(False)
    SGLANG_DEBUG_REVERT_PR = EnvInt(0)
    SGLANG_PHASE_CHECKER_DEBUG = EnvBool(False)
    SGLANG_ENABLE_TP_MEMORY_INBALANCE_CHECK = EnvBool(True)
    # Scheduler state checks. BUSY runs the busy pool check (its value also sets
    # the log verbosity). IDLE runs no check of its own: it picks whether a leak
    # found by the idle pool checks or the KV page check raises or only warns.
    SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_BUSY = EnvInt(0)
    SGLANG_ENABLE_STRICT_MEM_CHECK_DURING_IDLE = EnvBool(True)
    # The explicit environment variable still takes precedence over this CI
    # default, so production remains opt-in and CI remains opt-out if needed.
    SGLANG_ENABLE_TREE_CACHE_SANITY_CHECK = EnvBool(_default_on_in_ci)
    # Check each schedule that the running requests equal the ones batches hold.
    SGLANG_ENABLE_RUNNING_REQS_CHECK = EnvBool(_default_on_in_ci)
    # Physical KV-page checks: committed<=allocated + no page alias. Runs them at
    # every busy iteration, with or without the BUSY flag.
    SGLANG_CHECK_KV_PAGE_INVARIANTS = EnvBool(False)
    SGLANG_TBO_DEBUG = EnvBool(False)
    # Timing probe: run the swap-in fully but skip the host->device KV bytes,
    # measuring the "IO is free" floor. GARBAGE OUTPUT -- benchmarking only.
    SGLANG_DEBUG_HISPARSE_SKIP_IO = EnvBool(False)
    # Master switch for all async-asserted invariant probes (NaN, Inf, OOB,
    # page alignment). Off in prod; tests turn it on to fail-fast on
    # numerical / index violations instead of getting silent NaN cascades.
    SGLANG_ENABLE_ASYNC_ASSERT = EnvBool(False)
    SGLANG_ENABLE_NAN_LOGITS_CHECK = EnvBool(False)
    # Signal level for value/index validity checks (nan/inf/oob/...); see
    # invariants.py. OFF (prod default) runs only the free data layer, WARN
    # adds throttled logging, STRICT (CI default) crashes on violations.
    # Supersedes SGLANG_ENABLE_ASYNC_ASSERT, which is bridged as STRICT until
    # every callsite migrates.
    SGLANG_INVARIANT_CHECK = EnvInt(InvariantCheckLevel.OFF)

    # ===================================================================
    # Runtime simulations
    # ===================================================================
    # Benchmark mode: changes only the accepted length; verify still runs every op real
    # serving runs, at real cost (SGLANG_SIMULATE_ACC_GREEDY is the opt-out).
    SGLANG_SIMULATE_ACC_LEN = EnvFloat(-1)
    SGLANG_SIMULATE_ACC_METHOD = EnvStr("match-expected")
    SGLANG_SIMULATE_ACC_TOKEN_MODE = EnvStr("fixed")
    # DSpark opt-in: with SGLANG_SIMULATE_ACC_LEN set, temperature-only sampling requests
    # run the greedy draft/accept path and only the bonus token is temperature-sampled.
    SGLANG_SIMULATE_ACC_GREEDY = EnvBool(False)
    # DSpark opt-in: apply the simulated correct_len / bonus inside the folded verify epilogue
    # (CUDA/HIP graph) instead of falling back to the eager accept + commit path.
    SGLANG_DSPARK_SIMULATE_FOLD = EnvBool(False)
    SGLANG_SIMULATE_UNIFORM_EXPERTS = EnvBool(False)
    SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS = EnvBool(False)

    # ===================================================================
    # DSpark speculative decoding
    # ===================================================================
    SGLANG_DSPARK_DEBUG_CONFIDENCE_PREFIX_SCHEDULER = EnvBool(False)
    SGLANG_DSPARK_DEBUG_CONFIDENCE_METRICS = EnvBool(False)
    SGLANG_DSPARK_DEBUG_DUMP = EnvTuple(tuple())
    SGLANG_DSPARK_LOG_SPS_PRED_INTERVAL = EnvInt(0)
    SGLANG_DSPARK_STS_COLLECT_PATH = EnvStr("")
    SGLANG_DSPARK_BLOCK_ACCEPT_ESTIMATE_PATH = EnvStr("")
    SGLANG_DSPARK_BLOCK_ACCEPT_ONLINE_INTERVAL = EnvInt(0)
    SGLANG_DSPARK_ENABLE_SPS_RECORD = EnvBool(False)
    SGLANG_DSPARK_FP32_LM_HEAD = EnvBool(False)
    # Argmax every draft row, sampling requests included, accepted as a one-hot
    # draft: no step logits kept, lower acceptance at high temperatures.
    SGLANG_DSPARK_USE_GREEDY_DRAFT = EnvBool(False)
    # Ragged verify takes its confidences from the online acceptance estimator even
    # when the draft checkpoint has a confidence head.
    SGLANG_DSPARK_USE_ONLINE_ESTIMATOR = EnvBool(False)
    SGLANG_DSPARK_FOLDED_PROPOSAL = EnvBool(True)
    SGLANG_DSPARK_STACKED_CTX_KV = EnvBool(True)
    # Non-static, non-compact DSpark verify (eager accept + commit): project the verify's
    # target hidden (fc + hidden_norm + stacked K/V projection) on a side stream right
    # after the verify graph, overlapping the eager sampling/accept chain; the commit
    # then only stores. Same kernels, same inputs: bit-identical results.
    SGLANG_DSPARK_OVERLAP_COMMIT_PROJ = EnvBool(False)
    # With SGLANG_DSPARK_OVERLAP_COMMIT_PROJ: also on static verify steps whose accept and
    # commit run eagerly (sampled with top-p / top-k, grammar; no graph accept), and with
    # the fused K/V-write bundle, project the verify's target hidden (fc + hidden_norm,
    # the replicated fc reads the whole [hidden, K x hidden] weight) on the side stream
    # right after the verify graph; the commit takes the projected rows. Same kernels,
    # same inputs: bit-identical.
    SGLANG_OPT_DSPARK_STATIC_COMMIT_PROJ_OVERLAP = EnvBool(False)
    # The commit-projection side stream of SGLANG_OPT_DSPARK_STATIC_COMMIT_PROJ_OVERLAP
    # on a CUDA green context of SGLANG_DSPARK_COMMIT_PROJ_GREEN_SMS SMs. The replicated
    # fc GEMM (~110 us on GB300, HBM-bound) otherwise holds every SM, so the eager accept
    # chain on the main stream starts only after it. On fewer SMs the fc runs longer but
    # next to the chain; the SM count trades the two (GB300 TP8 c1: 24 SMs -50.7 us per
    # step, 64 SMs ~0, 16 SMs worse). Retune per GPU. Same kernel, same grid, same inputs
    # on fewer SMs: bit-identical. Read per step; falls back to the plain side stream
    # when a green context cannot be created.
    SGLANG_OPT_DSPARK_COMMIT_PROJ_GREEN = EnvBool(False)
    SGLANG_DSPARK_COMMIT_PROJ_GREEN_SMS = EnvInt(24)
    # DSpark drafts: split the context fc (target hidden of the captured layers ->
    # draft hidden; Ergo [8192, 5 x 8192] BF16 = 671 MB, read whole by every TP rank on
    # every verify commit and prefill chunk) over the TP ranks by output columns, as
    # SGLANG_OPT_DFLASH_TP_AUX_FC does for DFLASH, and gather the slices (multicast
    # all-gather or a zero-filled all-reduce up to 512 rows, an all-gather above). With
    # SGLANG_OPT_DSPARK_STATIC_COMMIT_PROJ_OVERLAP only the rank's GEMM runs on the side
    # stream; the gather and hidden_norm run on the main stream at the commit. Turns off
    # the pre-gather (rank-local rows) target-hidden projector. BF16 GEMM with FP32
    # accumulation; a narrower GEMM may take another cuBLAS tactic, so not bit-identical
    # to the replicated fc. Default off.
    SGLANG_OPT_DSPARK_TP_CONTEXT_FC = EnvBool(False)
    # DSpark/DFlash verify target probs under top-p (no top-k): softmax(logits / T) on
    # FlashInfer's softmax and the top-p renorm on FlashInfer's one-launch cluster kernel
    # (#9598), launched from SGLang on compute capability 10.3 / 10.7 with the VR plan
    # (kernels/ops/sampling/top_p_renorm_cluster.py; rows 1..320 x vocab 262144), the
    # deterministic top-p renorm where that kernel does not serve the call. Not bitwise:
    # the probs are within ~4e-6 relative of torch's, and the kept set can differ from
    # AIR's only at the nucleus boundary (AIR's float32 masses vs exact fixed-point ones).
    SGLANG_OPT_SPEC_VERIFY_FAST_PROBS = EnvBool(False)
    # Deterministic AIR top-p renorm (FlashInfer top_p_renorm_probs, is_deterministic):
    # the same init and radix kernels, then its one-CTA-per-row apply kernel split over
    # many CTAs (kernels/ops/sampling/csrc/air_top_p_split_apply.cu, FlashInfer JIT).
    # Bit-identical output; ~-78 us a call at vocab 262144 on GB300.
    SGLANG_OPT_AIR_TOP_P_SPLIT_APPLY = EnvBool(False)
    # The grammar bitmask apply (Triton apply_token_bitmask_inplace; on the Ergo
    # servers here it runs at every verify, over all verify rows): one program per
    # (row, this many tokens) instead of the persistent one-CTA-an-SM loop over
    # 4096-token blocks (2048: -2..-4 us at 32..64 rows on GB300). Same stores.
    # 0 = the persistent launch.
    SGLANG_OPT_GRAMMAR_BITMASK_BLOCK = EnvInt(0)
    # Speculative verify: the grammar bitmask's pinned H2D copy runs on a side stream joined to the
    # sampling stream, so it lands while the target verify forward runs instead of queueing behind
    # it (GB300 TP8 Ergo: 1 MiB at 32 rows, ~11 us + ~20 us of waits before the first sampling kernel).
    # Same bytes, same apply. Default off.
    SGLANG_OPT_GRAMMAR_MASK_SIDE_COPY = EnvBool(False)
    SGLANG_DSPARK_EMBED_IN_GRAPH = EnvBool(True)
    SGLANG_DSPARK_OPT_MARKOV_W2_BF16 = EnvBool(True)
    SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD = EnvBool(True)
    # Walk a vanilla rank-256 markov head with the fused int8 kernel in the folded
    # draft graph (sm_90, graph buckets bs <= 64); near-tie draft tokens can differ
    # from the bf16 walk.
    SGLANG_DSPARK_OPT_INT8_MARKOV_WALK = EnvBool(False)
    # With the TP-sharded markov_w2, run the draft's vocab all-gathers (each
    # step's per-shard token candidates, and the step logits sampling keeps) over
    # the NVLink push collective (CustomAllReduceV2's multicast plane) instead of
    # the NCCL ring. Only taken when the group's communicator has a multicast
    # plane; off, or no such plane, keeps the NCCL all-gather.
    SGLANG_DSPARK_NVLINK_VOCAB_GATHER = EnvBool(True)
    # Vocab-parallel DSpark draft logits for the dense draft (DSparkDraftModel) with
    # a vanilla markov head: base logits stay on the lm_head vocab shards, each step
    # biases and samples its shard (exchanging per-shard token candidates) and the
    # kept step logits are gathered once after the block, not the base logits
    # before it. Same Gumbel noise per global token id; the shard GEMM's sum order
    # may differ from the full-vocab one in the last bf16 bit of the bias.
    SGLANG_OPT_DSPARK_VOCAB_PARALLEL_DRAFT = EnvBool(False)
    # Dense DSpark draft (no attention DP, not the compressed-KV MoE draft): capture
    # the draft graphs at the local batch sizes of the decode bs list instead of only
    # those whose rows (bs * block) divide by attn_tp. The attention-TP gather that
    # imposes that alignment serves a MoE a2a target, whose attention input is
    # scattered; the dense draft runs its layers on all-reduced, replicated rows and
    # never reads the gathered buffer. TP8 block 7 (7 draft rows a request) otherwise
    # captures bs 8 / 16 / 24 / 32 only, so B1-7 run the draft (GEMMs, all-reduces,
    # logits gather) on 56 rows. Same kernels per row; the dense GEMMs may pick another
    # split-K tactic at the smaller m (BF16 GEMM, FP32 accumulate either way).
    SGLANG_OPT_DSPARK_DRAFT_GRAPH_LOCAL_BS = EnvBool(False)
    # The vanilla Markov head's per-step markov_w1 row lookup (one row per request a
    # draft step) through the Triton row-gather embedding kernel (one CTA per row and
    # 1024 columns) instead of nn.Embedding's index_select, whose small-index CUDA
    # kernel runs on 2 CTAs at decode batch sizes. Same values (a row copy).
    SGLANG_OPT_DSPARK_MARKOV_W1_GATHER = EnvBool(False)
    # The DSpark draft sampler's per-step parameters read from the sampling table by
    # slot (clamped temperature, greedy rows, step temperature) in one Triton kernel
    # instead of seven one-CTA torch kernels (two index gathers, clamp, masked_fill,
    # le, logical_or, where) that run serially before the draft LM head in the draft
    # graph. Same values (selects and compares only).
    SGLANG_OPT_DSPARK_DRAFT_PARAMS_FUSED = EnvBool(False)
    # With SGLANG_OPT_DSPARK_VOCAB_PARALLEL_DRAFT on a vanilla markov head: each
    # draft step is one kernel (resolve the previous token from the exchanged
    # candidates, its w1 row, the w2-shard bias GEMV, add, round, keep and select)
    # plus the candidate exchange, instead of five kernels. Changes draft numerics:
    # the in-kernel bias GEMV sums in another order than cuBLAS (last bf16 bit of
    # a bias), which can move a near-tie draft token.
    SGLANG_OPT_DSPARK_FUSED_MARKOV_STEP = EnvBool(False)
    # With SGLANG_OPT_DSPARK_VOCAB_PARALLEL_DRAFT: row capacity of the NVLink pull
    # output of the draft's vocab gather (the kept step logits, bs * gamma rows). 0
    # keeps the default (max_running_requests rows), which sends B >= 3 blocks to the
    # NCCL ring plus a transpose; set it to max_bs * gamma to take the pull path. The
    # pulled rows are copied straight into the step-logits buffer. Same values.
    SGLANG_OPT_ERGO_DRAFT_VOCAB_GATHER_ROWS = EnvInt(0)
    # With SGLANG_OPT_ERGO_DRAFT_VOCAB_GATHER_ROWS > 0: the step-logits buffer is a
    # view of a column-placed symmetric output of those rows, which the multicast
    # column gather fills in place (no push/pull + transposing copy). Same values.
    SGLANG_OPT_ERGO_DRAFT_VOCAB_GATHER_COLS = EnvBool(False)
    # SGLANG_SIMULATE_ACC_LEN with truncating sampling (top-p ...), eager DSpark accept:
    # draw the simulated bonus from the sampling accept's target probs row at the
    # simulated length instead of recomputing that row's softmax + renorm alone, and draw
    # it with torch.multinomial's single-sample steps (exponential_, div, argmax) without
    # its validity asserts. Benchmark path only. Same RNG draws; the probs row can differ
    # from the one-row recompute in the last bits (softmax kernel variant by row count).
    SGLANG_OPT_DSPARK_SIM_BONUS_FROM_ACCEPT_PROBS = EnvBool(False)
    SGLANG_DSPARK_ENABLE_MULTI_STREAM = EnvBool(True)
    SGLANG_DSPARK_CONFIDENCE_RELAY_LAG_STEPS = EnvInt(2)
    # Static verify graphs with bs in [MIN_BS, MAX_BS] (MAX_BS 0: unbounded) run the
    # greedy accept and its bookkeeping as one kernel.
    SGLANG_DSPARK_FUSED_ACCEPT_TAIL = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    SGLANG_DSPARK_ACCEPT_TAIL_MIN_BS = EnvInt(1)
    SGLANG_DSPARK_ACCEPT_TAIL_MAX_BS = EnvInt(0)
    # Static verify graphs stage the draft KV store; the next draft graph
    # writes it on a side stream forked at its head, joined at its first KV store.
    SGLANG_DSPARK_DEFER_CONTEXT_KV = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # DSpark draft graph: its in-graph attention-metadata prep runs on a side stream
    # and joins at the first draft KV store, overlapping the embedding.
    SGLANG_OPT_DSV41_DSPARK_DRAFT_PREP_FORK = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # DSpark static verify: the verify graph scatters new seq lens and the bonus into
    # the FutureMap's slots; the host skips those scatters for folded accepts.
    SGLANG_OPT_DSV41_DSPARK_POST_FOLD = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # DSpark target verify: a pre-planned replay skips re-copying input_ids / positions
    # the plan-time load already copied from the same tensors.
    SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # DSpark: draw the simulated acceptance length (and the sim bonus seed) before the
    # draft launch instead of between the draft and the target verify.
    SGLANG_OPT_DSV41_DSPARK_SIM_DRAW_AHEAD = EnvBool(False)
    # Sampled DSpark verify accepts draw with block-wise rejection (blockwise_rejection.py:
    # exact in law, counter-based draws agree across TP ranks) instead of the classic kernel.
    SGLANG_OPT_DSV41_BLOCKWISE_REJECTION = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # The deferred draft KV store's staging (write locations, positions, state slots,
    # commit lengths) in one Triton launch instead of four copies and a fill.
    SGLANG_OPT_DSV41_DSPARK_ONE_LAUNCH_COMMIT_STAGE = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )

    # ===================================================================
    # Memory pools and KV-cache sizing
    # ===================================================================
    SGLANG_NATIVE_MOVE_KV_CACHE = EnvBool(False)
    # Must stay unset: the unified memory pool compacts only lazily, and
    # startup refuses --enable-unified-memory with it set.
    SGLANG_DISABLE_LAZY_COMPACTION = EnvBool(False)
    # Periodically log lazy-compaction stats per sub-pool (observability only).
    SGLANG_LOG_LAZY_COMPACTION_STATS = EnvBool(False)
    SGLANG_LOG_LAZY_COMPACTION_STATS_INTERVAL_SEC = EnvInt(30)
    # Per-call move cap on a non-urgent lazy-compaction flush, so a large
    # backlog cannot stall the scheduler loop; urgent flushes are uncapped.
    SGLANG_LAZY_COMPACTION_MAX_MOVES_PER_CALL = EnvInt(4096)
    # Max pages one compaction move-kernel launch copies (eager or lazy, urgent
    # or not); a larger move is issued as consecutive launches of this size
    # within the same compaction call.
    SGLANG_COMPACTION_MAX_PAGES_PER_MOVE = EnvInt(4096)
    # HND KV layout folds (page, head) into one paged index for per-kv-head sparse
    # page tables (DP attn); paged backends like trtllm_mha consume it directly.
    SGLANG_USE_HND_KVCACHE = EnvBool(False)
    # --enable-kv-cache-sharding: allocate single-node prefix gather scratch
    # with PyTorch symmetric memory and gather it on copy engines through its
    # CUDA multicast mapping (MulticastAllGather). Without multicast the
    # gather stays an NCCL allgather.
    SGLANG_ENABLE_KV_SHARD_ZERO_SM_GATHER = EnvBool(True)

    # Attention (aiter, ROCm): route NEXTN/EAGLE draft_extend through aiter
    # unified_attention instead of mha_batch_prefill. On by default for non-MLA
    # topk<=1 even when prefill/target verify keep their default kernels; set 0
    # for the CK fallback. Target verify still requires SGLANG_USE_AITER_UNIFIED_ATTN.
    SGLANG_AITER_UNIFIED_DRAFT_EXTEND = EnvBool(True)
    # Use ASM prefill for gfx950 HD128 FP8 KV, including cached prefixes.
    SGLANG_AITER_ASM_PREFILL_HD128 = EnvBool(True)
    # Attention (aiter, ROCm): hand chunked prefill the page-level KV view so
    # gfx950 fp8 hd256 takes aiter's paged-varlen asm kernel. That kernel is
    # compiled for 4D LINEAR [N, 64, H, D], so it serves --page-size 64 and
    # nothing else; at any other page size the view is never built and this
    # flag does nothing whichever way it is set. Where it does apply the win
    # grows with context (~1-2% throughput and 3-7% TTFT at 60k and above) and
    # is flat to marginally negative at moderate ISL, so this is a per-workload
    # switch rather than a pure kill-switch. Off falls back to the contiguous
    # gather path. Default on.
    SGLANG_AITER_PAGED_PREFILL_ASM = EnvBool(True)
    # Bucket aiter paged_attention_ragged decode partitions by sequence length.
    SGLANG_AITER_DECODE_PARTITION_BUCKETS = EnvBool(True)
    # size the KV pool after CUDA-graph capture
    SGLANG_ENABLE_POST_CAPTURE_KV_SIZING = EnvBool(False)
    # Index a compact-window DFLASH draft KV pool by the hybrid-SWA target's
    # sliding-window slots (pool and HiCache host pool sized like the target's
    # SWA pool) instead of its full-attention slots. Needs draft window <= the
    # target's sliding window; ignored (with the reason logged) where it does not apply.
    SGLANG_ROCM_ENABLE_DFLASH_SWA_DRAFT_KV = EnvBool(True)

    # ===================================================================
    # Scheduler token budgeting and admission
    # ===================================================================
    SGLANG_ENABLE_WAITING_PREFIX_REFRESH = EnvBool(True)
    # PD prefill: bootstrap-queued requests each refresh also touches; 0 skips them.
    SGLANG_WAITING_PREFIX_REFRESH_BOOTSTRAP_MAX = EnvInt(512)
    SGLANG_INIT_NEW_TOKEN_RATIO = EnvFloat(0.7)
    SGLANG_MIN_NEW_TOKEN_RATIO_FACTOR = EnvFloat(0.14)
    SGLANG_NEW_TOKEN_RATIO_DECAY_STEPS = EnvInt(600)
    SGLANG_RETRACT_DECODE_STEPS = EnvInt(20)
    SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION = EnvInt(4096)
    # Scales the projected decode peak that admits an ignore_eos request; values
    # below 1 count as 1, which admits by the projection as is.
    SGLANG_DECODE_PROJECTION_HEADROOM = EnvFloat(1.0)
    SGLANG_MAX_NEW_TOKENS_LIMIT = EnvInt(None)
    SGLANG_DYNAMIC_CHUNKING_SMOOTH_FACTOR = EnvFloat(0.75)
    # Window for the token-weighted recent cache-hit rate used to estimate
    # waiting-queue prefill load.
    SGLANG_CACHE_HIT_RATE_WINDOW_SECONDS = EnvFloat(15.0)
    # Compact extend-attention scheduler tile-budget admission (AMD/HIP-only).
    # Budget <= 0 disables; >0 sets the max prefix-extend tiles per batch.
    SGLANG_PREFILL_TILE_BUDGET = EnvInt(0)
    # Tile-budget mode: "compact" (default, counts actual per-request tiles) or
    # "legacy" (rectangular grid, max_extend_len-shaped).
    # Internal/testing only - users should not need to change this.
    SGLANG_PREFILL_TILE_BUDGET_MODE = EnvStr("compact")
    SGLANG_PREFILL_DELAYER_MAX_PREFILL_BS_WINDOW_SIZE = EnvInt(16)
    # UniBoost: estimated prefill cost per uncached prompt token, in microseconds.
    SGLANG_UNIBOOST_ALPHA_US_PER_TOKEN = EnvFloat(64.0)

    # ===================================================================
    # Scheduler polling, timeouts, and output
    # ===================================================================
    SGLANG_SCHEDULER_RECV_SKIPPER_WEIGHT_DEFAULT = EnvInt(1000)
    SGLANG_SCHEDULER_RECV_SKIPPER_WEIGHT_DECODE = EnvInt(1)
    SGLANG_SCHEDULER_RECV_SKIPPER_WEIGHT_TARGET_VERIFY = EnvInt(1)
    SGLANG_SCHEDULER_RECV_SKIPPER_WEIGHT_NONE = EnvInt(1)
    # in seconds. Set if you observe high memory accumulation over a long serving period.
    SGLANG_EMPTY_CACHE_INTERVAL = EnvFloat(-1)
    SGLANG_SCHEDULER_MAX_RECV_PER_POLL = EnvInt(-1)
    SGLANG_SCHEDULER_SKIP_ALL_GATHER = EnvBool(False)
    SGLANG_KILLPG_ON_SCHEDULER_EXCEPTION = EnvBool(False)
    SGLANG_REQ_WAITING_TIMEOUT = EnvFloat(-1)  # in seconds
    SGLANG_REQ_RUNNING_TIMEOUT = EnvFloat(-1)  # in seconds
    # Non-streaming requests flush intermediate outputs every N decoded tokens.
    SGLANG_FORCE_STREAM_INTERVAL = EnvInt(50)
    # Most per-request states the detokenizer keeps; past it, the oldest is
    # evicted. See https://github.com/sgl-project/sglang/issues/2812
    SGLANG_DETOKENIZER_MAX_STATES = EnvInt(1 << 16)

    # ===================================================================
    # Beam search
    # ===================================================================
    # Shared-prompt decode attention for wide beam batches (FlashInfer MHA only).
    SGLANG_ENABLE_BEAM_SHARED_CONTEXT_ATTENTION = EnvBool(False)
    # The shared-context attention kernel: default, split_kv (prompt split across
    # CTAs), variable_width or variable_width_stream_k (one launch for any beam widths).
    SGLANG_BEAM_SHARED_CONTEXT_KERNEL = EnvStr("default")
    # Beam search without a trie: select with the row logsumexp kernel, on the LM
    # head's logits instead of an fp32 copy. False restores torch.logsumexp on fp32.
    SGLANG_USE_BEAM_FAST_VOCAB_SELECTION = EnvBool(True)
    # Replay the trie beam selection step as a CUDA graph.
    SGLANG_ENABLE_BEAM_TRIE_SELECTION_GRAPH = EnvBool(False)
    # Replay decode batches made only of beam requests as CUDA graphs.
    SGLANG_ENABLE_BEAM_DECODE_GRAPH = EnvBool(False)
    # Beam width of the shared-context beam graphs; a variable-width kernel needs none.
    SGLANG_BEAM_DECODE_GRAPH_FIXED_WIDTH = EnvInt(None)
    # Tokens per request the fixed-width beam graphs hold; needed without a trie.
    SGLANG_BEAM_DECODE_GRAPH_NEW_TOKEN_CAPACITY = EnvInt(None)

    # ===================================================================
    # Overlap scheduler and pipeline parallelism
    # ===================================================================
    # Process a prefill step's result before scheduling the next step, for TTFT.
    SGLANG_DISABLE_OVERLAP_AFTER_PREFILL = EnvBool(False)
    # Force-enable the WAR (write-after-read) barrier for the overlap and PP schedulers
    # off CUDA (e.g. ROCm); it is always on on CUDA or with --enable-unified-memory.
    SGLANG_ENABLE_WAR_BARRIER = EnvBool(False)
    # Force the WAR barrier to wait for the whole forward instead of the
    # read-done fastpath event.
    SGLANG_FORCE_COARSE_WAR_BARRIER = EnvBool(False)
    # Enable prefill read-done publication after compliant metadata initialization.
    SGLANG_ENABLE_PREFILL_WAR_READ_DONE = EnvBool(True)
    # Write the forward's small metadata (DP token counts, extend lengths, the
    # non-padded token count) with one kernel launch per array instead of pinned
    # host-to-device copies. Where other host-to-device DMA can be queued ahead of
    # these small copies on the copy engine, they wait behind it and stall the
    # forward; typically KV-cache transfers that use DMA instead of a 2-block SM
    # copy kernel, so as not to disturb persistent kernels.
    SGLANG_ENABLE_MLP_SYNC_METADATA_FILL = EnvBool(False)
    # PP: skip output send/recv when the entire batch consists of non-final chunked prefill requests,
    # since process_batch_result_prefill discards next_token_ids for those anyway.
    SGLANG_PP_SKIP_PURE_CHUNKED_OUTPUT_COMM = EnvBool(False)
    # Run PP tensor communication on a dedicated stream so asynchronous sends
    # do not fence the next forward through the scheduler stream.
    SGLANG_PP_COMM_OVERLAP = EnvBool(False)
    # PP rank 0 posts its output recv only after its own forward. Enable it if PP
    # hangs or stalls on kernels that need every SM (e.g. flashinfer MLA).
    SGLANG_ENABLE_PP_OUTPUT_RECV_AFTER_FORWARD = EnvBool(False)
    SGLANG_NCCL_ALL_GATHER_IN_OVERLAP_SCHEDULER_SYNC_BATCH = EnvBool(False)
    # Opt-in: keep receiving prefill requests while forward results are pending.
    SGLANG_ENABLE_DISAGG_PREFILL_CONTINUOUS_INPUT_POLLING = EnvBool(False)
    # Opt-in: retire finished prefill KV transfers while a forward result is pending.
    SGLANG_DISAGG_PREFILL_POLL_TRANSFERS_WHILE_WAITING = EnvBool(False)
    # Opt-in: drain HiCache L3 events while a prefill forward result is pending.
    SGLANG_DISAGG_PREFILL_POLL_HICACHE_WHILE_WAITING = EnvBool(False)
    # Override NVML Confidential Computing autodetection. None = autodetect.
    SGLANG_FORCE_CONFIDENTIAL_COMPUTE = EnvBool(None)

    # ===================================================================
    # Radix and sparse KV caches
    # ===================================================================
    SGLANG_RADIX_FORCE_MISS = EnvBool(False)
    SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD = EnvInt(8192)
    SGLANG_MAX_KV_CHUNK_CAPACITY = EnvInt(128 * 1024)
    # Kill-switch for the shared-index (IndexShare) swap-in prefetch
    # (auto-enabled for GLM-5.2-style DSA); set True to A/B synchronous swap-in.
    SGLANG_DISABLE_HISPARSE_PREFETCH = EnvBool(False)
    SGLANG_OPT_UNIFIED_CACHE_FREE_OUT_OF_WINDOW_SLOTS = EnvBool(True)
    # Decode batches between SWA out-of-window evictions.
    SGLANG_SWA_EVICTION_INTERVAL = EnvInt(128)
    # The tree-core registry falls back to Python for:
    # - Session-aware caching.
    # - C128 or other unsupported components.
    # - Custom component overrides.
    # - Non-Linux platforms.
    # - Unsupported PyTorch versions.
    # - Devices other than CPU or CUDA.
    # - Installs with neither the Rust extension nor its sources.
    # - Source builds with a missing or unusable Rust toolchain.
    # This also applies when Rust is explicitly selected.
    SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND = EnvStr("rust")
    # Once decode passes the sliding window, drop the SWA part of the prefill's
    # tree lock; its SWA KV becomes evictable rather than freed.
    SGLANG_OPT_RELEASE_PREFILL_SWA = EnvBool(False)

    # ===================================================================
    # PD disaggregation runtime
    # ===================================================================
    # NOTE: For SGLANG_DISAGGREGATION_THREAD_POOL_SIZE, the effective default is
    # computed dynamically at runtime based on cpu_count; see disaggregation backends.
    SGLANG_DISAGGREGATION_THREAD_POOL_SIZE = EnvInt(None)
    SGLANG_DISAGGREGATION_QUEUE_SIZE = EnvInt(4)
    SGLANG_DISAGG_CUSTOMIZED_INFO_MAX_BYTES = EnvInt(0)
    # Enable on both P and D with the same --sampling-mask-max-tokens value.
    SGLANG_ENABLE_DISAGG_SAMPLING_MASK = EnvBool(False)
    SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT = EnvInt(300)
    SGLANG_DISAGGREGATION_BOOTSTRAP_LISTEN_BACKLOG = EnvInt(4096)
    SGLANG_DISAGGREGATION_ZMQ_SEND_TIMEOUT = EnvInt(1)
    SGLANG_DISAGGREGATION_HEARTBEAT_INTERVAL = EnvFloat(5.0)
    SGLANG_DISAGGREGATION_HEARTBEAT_MAX_FAILURE = EnvInt(2)
    SGLANG_DISAGGREGATION_WAITING_TIMEOUT = EnvInt(300)
    # A wedged RDMA stack fails startup here instead of at the scheduler watchdog.
    SGLANG_DISAGGREGATION_ENGINE_INIT_TIMEOUT = EnvInt(60)
    SGLANG_DISAGGREGATION_NIXL_BACKEND = EnvStr("UCX")
    SGLANG_DISAGGREGATION_NIXL_BACKEND_PARAMS = EnvStr("{}")
    SGLANG_DISAGG_PREFILL_EARLY_SEND_CACHED_PREFIX = EnvBool(True)
    # PP PD prefill (Mooncake): each stage sends a request's last KV chunk when its
    # forward ends; only the last stage, which samples the first token, sends the aux.
    # Set to 0 to disable; layouts outside the verified set keep the regular path.
    SGLANG_ENABLE_PP_PD_PREFILL_EARLY_SEND = EnvBool(True)
    SGLANG_DISAGGREGATION_ZMQ_MAX_SOCKETS = EnvInt(16384)
    SGLANG_DISAGGREGATION_ALL_CP_RANKS_TRANSFER = EnvBool(False)
    SGLANG_DISAGGREGATION_FORCE_QUERY_PREFILL_DP_RANK = EnvBool(False)
    SGLANG_DISAGGREGATION_BOOTSTRAP_ENTRY_CLEANUP_INTERVAL = EnvInt(120)
    # Highest PD control-plane header version to advertise and speak; 0 falls
    # back to every backend's legacy frames. Unset: all the backend supports.
    SGLANG_DISAGGREGATION_MAX_HEADER_VER = EnvInt(None)
    # Deferred decode-side KV release: on abort, hold an in-flight request's KV
    # pages/slot until the prefill acks the transfer drained, or the timeout
    # below fires. Only applies to backends that ack the drain
    # (supports_deferred_decode_kv_release).
    SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE = EnvBool(True)
    SGLANG_DISAGGREGATION_DEFERRED_DECODE_KV_RELEASE_TIMEOUT = EnvFloat(30.0)
    # Under overlap, publish decode KV destinations one iteration later instead of
    # reading them back inline; False restores the inline publish.
    SGLANG_ENABLE_DISAGG_DECODE_DEFERRED_PUBLISH = EnvBool(True)

    # ===================================================================
    # Distributed and model-parallel runtime
    # ===================================================================
    SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS = EnvBool(False)
    # Trust the driver's P2P report instead of probing each peer in a subprocess.
    SGLANG_SKIP_P2P_CHECK = EnvBool(False)
    # Launch on node_rank >= 1 blocks until its schedulers exit; False returns
    # instead, for an Engine used as a Python API.
    SGLANG_BLOCK_NONZERO_RANK_CHILDREN = EnvBool(True)
    # Comma-separated bundle indices for Ray Custom PG mode (e.g., "0,1,2,7").
    SGLANG_RAY_BUNDLE_INDICES = EnvStr("")
    # Override the distributed init method used by torch.distributed.init_process_group.
    # Set to "env://" to use an externally-created TCPStore via MASTER_ADDR/MASTER_PORT.
    SGLANG_DISTRIBUTED_INIT_METHOD_OVERRIDE = EnvStr(None)
    SGLANG_IS_FIRST_RANK_ON_NODE = EnvBool(True)
    SGLANG_SYNC_TOKEN_IDS_ACROSS_TP = EnvBool(False)
    SGLANG_ENABLE_COLOCATED_BATCH_GEN = EnvBool(False)
    SGLANG_SHARED_EXPERT_TP1 = EnvBool(False)
    # Replicate the input embedding across TP ranks instead of sharding it
    # along the vocab dimension (saves an all-reduce/all-gather in the embed
    # lookup at the cost of replicated embedding weights). Drives both the
    # target and every draft that shares its embedding (see
    # get_embedding_tp_kwargs); they must stay in lock-step. Currently only
    # applies to the Deepseek-V2 family (Deepseek V3.1, Kimi K2.5) + drafts.
    SGLANG_ENABLE_EMBED_REPLICATION = EnvBool(False)
    # With a prefill graph enabled, a 0-token DP rank keeps SUM_LEN and the
    # step runs eagerly with only the rows that exist, instead of padding the
    # group to the capture bucket with a fabricated dummy request. Off by
    # default (GPU prefill on MoE-TP keeps the MAX_LEN path); turn on for EP
    # prefill (e.g. Ascend ascend_ops).
    SGLANG_ENABLE_PREFILL_GRAPH_IDLE_RANK_EAGER = EnvBool(False)
    # Gated background transfers (distributed/device_communicators/
    # gated_transfer.py): force open a transfer gate whose pause has been held
    # this long, logging an error. A pause that never resumes means work the
    # resume depends on is stuck behind a parked chunk. 0 disables it.
    SGLANG_GATED_TRANSFER_WATCHDOG_MS = EnvInt(1000)

    # ===================================================================
    # Tool calling and native web search
    # ===================================================================
    SGLANG_FORWARD_UNKNOWN_TOOLS = EnvBool(False)
    # Native web search (Exa). EXA_API_KEY is the vendor BYOK credential
    # (kept as-is, not renamed to SGLANG_*); the SGLANG_EXA_* knobs tune the
    # request defaults for the built-in GPT-OSS web_search tool.
    EXA_API_KEY = EnvStr(None, secret=True)
    SGLANG_EXA_NUM_RESULTS = EnvInt(10)
    SGLANG_EXA_SEARCH_TYPE = EnvStr("auto")
    SGLANG_EXA_INCLUDE_HIGHLIGHTS = EnvBool(True)
    SGLANG_TOOL_STRICT_LEVEL = EnvInt(ToolStrictLevel.OFF)
    SGLANG_ENABLE_RESPONSE_TEMPLATE_TURN_GRAMMAR = EnvBool(True)

    # ===================================================================
    # HiCache storage backends and mmap allocation
    # ===================================================================
    # Per-call cudaHostRegister limit in GB.
    SGLANG_HICACHE_HOST_REGISTER_CHUNK_GB = EnvInt(256)
    # Base token count for each MLA/DSA dedup broadcast chunk.
    SGLANG_MLA_DEDUP_CHUNK_TOKENS = EnvInt(2048)
    SGLANG_HICACHE_HF3FS_CONFIG_PATH = EnvStr(None)
    SGLANG_HICACHE_DECODE_OFFLOAD_STRIDE = EnvInt(None)
    SGLANG_HICACHE_SKIP_HOST_DUPLICATE_RECLAIM = EnvBool(False)
    # gfx950: override --hicache-ratio for Mamba states in ratio mode; a cached KV
    # prefix cannot be reused after its host state is evicted.
    SGLANG_HICACHE_MAMBA_HOST_RATIO = EnvFloat(None)
    # Hybrid SWA (full + SWA pools) with a fixed --hicache-size: host window tokens
    # per host full token. Unset splits the size by the device pools' bytes, so the
    # host pools keep --swa-full-tokens-ratio.
    SGLANG_HICACHE_SWA_HOST_RATIO = EnvFloat(None)
    SGLANG_HICACHE_FILE_BACKEND_STORAGE_DIR = EnvStr(None)
    # File-backend LRU eviction (opt-in; sizes accept SI/IEC suffixes, "0" disables).
    SGLANG_HICACHE_FILE_BACKEND_MAX_SIZE = EnvStr(None)
    SGLANG_HICACHE_FILE_BACKEND_EVICTION_RATIO = EnvFloat(0.9)
    SGLANG_HICACHE_FILE_BACKEND_MIN_FREE_SPACE = EnvStr("0")
    # Enable client-side metadata caching to optimize filesystem checks (e.g. for Lustre/NFS/FUSE)
    SGLANG_HICACHE_FILE_BACKEND_ENABLE_METADATA_CACHE = EnvBool(False)
    # Positive cache TTL for filesystem metadata lookups (-1 disables positive expiration)
    SGLANG_HICACHE_FILE_BACKEND_METADATA_TTL = EnvFloat(5.0)
    # Buffer mode: staged prefetches pin their device anchor from IO commit
    # to consumption so eviction cannot waste the fetch. Cap = fraction of
    # the pool the pins may hold; 0 disables pinning.
    SGLANG_HICACHE_BUFFER_ANCHOR_LOCK_CAP = EnvFloat(0.5)
    # Buffer mode: store only the SWA window ending at each node (what a
    # prefetch ending there restores) instead of every SWA page.
    SGLANG_ENABLE_HICACHE_SWA_TAIL_ONLY_BACKUP = EnvBool(False)
    SGLANG_HICACHE_NIXL_BACKEND_STORAGE_DIR = EnvStr(None)
    # NIXL plugin to use when --hicache-storage-backend-extra-config marks none
    # active; "auto" lets NIXL pick by priority and availability.
    SGLANG_HICACHE_NIXL_BACKEND_PLUGIN = EnvStr("auto")
    # Enable O_DIRECT when opening NIXL POSIX backend files (bypasses OS page cache).
    # Disable with SGLANG_HICACHE_NIXL_USE_DIRECT_IO=0 or via the
    # "use_direct_io": false key in --hicache-storage-backend-extra-config.
    SGLANG_HICACHE_NIXL_USE_DIRECT_IO = EnvBool(True)
    SGLANG_HUGEPAGE_SIZE = EnvStr("")
    # off: normal pages; prefer: hugepages with normal-page fallback;
    # required: hugepages only, failing immediately when unavailable.
    # Empty preserves compatibility: off when SIZE is empty, otherwise prefer.
    SGLANG_HUGEPAGE_MODE = EnvStr("")
    # >0: prefault host pools with a private THP mapping using this many threads; 0 disables.
    SGLANG_HICACHE_HOST_PARALLEL_ALLOC_THREADS = EnvInt(0)
    SGLANG_TEST_HICACHE_BACKEND_RANDOM_DELAY = EnvFloat(None)
    SGLANG_TEST_HICACHE_BACKEND_RANDOM_FAILURE = EnvFloat(None)

    # ===================================================================
    # KV-transfer staging and Mooncake transport
    # ===================================================================
    # Staging buffer for heterogeneous TP KV transfer
    SGLANG_DISAGG_STAGING_BUFFER = EnvBool(False)
    SGLANG_DISAGG_STAGING_POOL_SIZE_MB = EnvInt(4096)
    SGLANG_ENABLE_NIXL_KV_PACKING = EnvBool(False)
    SGLANG_NIXL_KV_PACK_BUFFER_SIZE_MB = EnvInt(64)
    # Queue incoming KV scatters between forwards; disabled by default.
    SGLANG_PLB_SCATTER_DEFER = EnvBool(False)
    # Decode stream priority relative to background KV scatters; the CUDA graph
    # capture streams take it too.
    SGLANG_PLB_STREAM_PRIORITY = EnvInt(0)
    # 0: original kernel; >0: persistent CTAs; -1: one CTA per page.
    SGLANG_PLB_SCATTER_CTAS = EnvInt(0)
    # TODO(yangminl): remove SGLANG_STAGING_USE_TORCH and the torch fallback in
    # staging_buffer.py once Triton kernels are fully validated in production.
    SGLANG_STAGING_USE_TORCH = EnvBool(False)
    SGLANG_MOONCAKE_CUSTOM_MEM_POOL = EnvStr(None)
    # Opt-in limit for the number of KV cache indices represented by one
    # synchronous all-layer Mooncake batch. Set to a positive value to split
    # larger transfers; 0 preserves the legacy single-batch behavior.
    SGLANG_MOONCAKE_MAX_TRANSFER_BATCH_INDICES = EnvInt(0)
    ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE = EnvBool(False)
    ASCEND_NPU_PHY_ID = EnvInt(-1)
    SGLANG_MOONCAKE_SEND_AUX_TCP = EnvBool(False)
    # "te" (classic mooncake.engine) or "tent" (native `tent` module).
    SGLANG_MOONCAKE_TRANSFER_ENGINE = EnvStr("te")
    # JSON object deep-merged into the generated TENT config, e.g.
    # '{"transports": {"rdma": {"numa_penalties": [1.0, 1.5, 10.0]}}}'.
    SGLANG_TENT_CONFIG_OVERRIDE = EnvStr(None)
    SGLANG_ENABLE_FAILED_SESSION_PROBE = EnvBool(True)
    SGLANG_FAILED_SESSION_PROBE_INTERVAL_S = EnvFloat(30.0)
    SGLANG_FAILED_SESSION_PROBE_MAX_INTERVAL_S = EnvFloat(300.0)
    SGLANG_FAILED_SESSION_IDLE_TIMEOUT_S = EnvFloat(600.0)

    # ===================================================================
    # Mooncake store
    # ===================================================================
    SGLANG_HICACHE_MOONCAKE_CONFIG_PATH = EnvStr(None)
    SGLANG_HICACHE_MOONCAKE_REUSE_TE = EnvBool(True)
    MOONCAKE_MASTER = EnvStr(None)
    MOONCAKE_CLIENT = EnvStr(None)
    MOONCAKE_LOCAL_HOSTNAME = EnvStr("localhost")
    MOONCAKE_TE_META_DATA_SERVER = EnvStr("P2PHANDSHAKE")
    MOONCAKE_GLOBAL_SEGMENT_SIZE = EnvStr("4gb")
    MOONCAKE_PROTOCOL = EnvStr("rdma")
    MOONCAKE_DEVICE = EnvStr("")
    MOONCAKE_MASTER_METRICS_PORT = EnvInt(9003)
    MOONCAKE_CHECK_SERVER = EnvBool(False)
    MOONCAKE_STANDALONE_STORAGE = EnvBool(False)
    MOONCAKE_ENABLE_SSD_OFFLOAD = EnvBool(False)
    MOONCAKE_OFFLOAD_FILE_STORAGE_PATH = EnvStr(None)
    MOONCAKE_TENANT_ID = EnvStr("default")
    MOONCAKE_ENABLE_EGM_STORE_POOL = EnvBool(False)
    MOONCAKE_EGM_NUMA_NODES = EnvStr(None)
    # HBM each rank lends to the pool when the Mooncake config omits
    # hbm_segment_size: bytes, "<n>gb", or "auto".
    MOONCAKE_HBM_SEGMENT_SIZE = EnvStr(None)

    # ===================================================================
    # Ascend MemCache (HiCache L3); see https://gitcode.com/Ascend/memcache
    # ===================================================================
    SGLANG_HICACHE_MEMCACHE_CONFIG_PATH = EnvStr(None)
    SGLANG_NPU_MEMCACHE_ENABLE_WARMUP = EnvBool(False)

    # ===================================================================
    # MoRI transport and expert dispatch
    # ===================================================================
    SGLANG_DEEPEP_V2_FORCE_MAX_LEN = EnvBool(False)
    # Send CPU-resident AUX data via RDMA instead of ZMQ TCP (default: TCP).
    SGLANG_MORI_SEND_AUX_RDMA = EnvBool(False)
    # Number of RDMA Queue Pairs (QPs) used per transfer operation. Higher
    # values can increase parallelism and bandwidth utilization.
    SGLANG_MORI_QP_PER_TRANSFER = EnvInt(4)
    # Number of RDMA work requests posted in a single batch to each QP. Larger
    # batch sizes reduce per-operation overhead and improve throughput at the
    # cost of higher latency. -1 selects automatic sizing based on the number
    # of merged work requests and available endpoints.
    SGLANG_MORI_POST_BATCH_SIZE = EnvInt(-1)
    # Number of worker threads in the RDMA executor thread pool. More workers
    # can improve parallelism for large batch transfers across multiple QPs,
    # but excessive threads may cause contention.
    SGLANG_MORI_NUM_WORKERS = EnvInt(4)
    # Number of sharded synchronous worker threads that drain KV transfers.
    # Also the bound on outstanding (posted-but-not-completed) transfers, so it
    # is the primary throttle keeping the RDMA send queue from overflowing.
    SGLANG_MORI_TRANSFER_SHARDS = EnvInt(8)
    # Poll cadence (ms) at which a transfer worker wakes to check the SLA while
    # waiting for completion; real completion still wakes it immediately.
    SGLANG_MORI_WAIT_POLL_MS = EnvInt(1000)
    # Per-transfer SLA (ms) before a KV transfer is failed; 0 disables the SLA
    # and relies on the RDMA retry-exceeded timeout only.
    SGLANG_MORI_TRANSFER_TIMEOUT_MS = EnvInt(0)
    SGLANG_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK = EnvInt(4096)
    # Unset: EPv2 where moe_hook finds it supported (DeepSeek-V4 only), else EPv1.
    # true forces EPv2; false forces EPv1.
    SGLANG_MORI_EP_V2 = EnvBool(True)
    SGLANG_MORI_DISPATCH_DTYPE = EnvStr("auto")
    SGLANG_MORI_COMBINE_DTYPE = EnvStr("auto")
    SGLANG_MORI_PREALLOC_MAX_RECV_TOKENS = EnvInt(0)
    # Hand AITER only ceil32(sum of per-rank DP tokens) rows of the MORI EP receive
    # buffer; unproved layouts or metadata keep the full view. Forces DP-synced buckets.
    SGLANG_MORI_RECV_BOUND = EnvBool(False)
    # MXFP4 trtllm-gen MoE: deferred-finalize calls above 32 rows pass the finalized
    # output shape, so they hit FlashInfer's tuned tactics (off: only 97-384 rows do).
    SGLANG_OPT_MXFP4_DEFERRED_FINALIZED_SHAPE = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # MXFP4 trtllm-gen MoE on SM100 / SM103: calls with <= 256 tokens run the JIT
    # routing + persistent FC1 / FC2 kernels (kernels/ops/moe/mxfp4_decode_moe.py) on
    # every layer whose shape, activation (SiTU, or SwiGLU with a limit) and MXFP8
    # activations they cover; anything else runs flashinfer.
    SGLANG_USE_CUDA_MXFP4_DECODE_MOE = EnvBool(False)
    # --moe-runner-backend flashinfer_prims_ts on Rubin (SM107): split every MoE
    # layer's MXFP4 experts two ways (TP-N/TP-N) over the GPU's locality domains,
    # each half in its domain's memory and run on its green context (bitwise
    # equal). Non-gated (ReLU2) experts are sharded in sglang; FlashInfer 0.7.7's
    # runner checks are adapted (flashinfer_prims_ts_partition.py). Off Rubin or
    # on another FlashInfer it logs once and runs unpartitioned.
    SGLANG_PRIMS_TS_PARTITIONED = EnvBool(False)
    # Manual MoE input row limit (EPv1 and EPv2); 0 leaves it to SGLANG_MORI_RECV_BOUND.
    SGLANG_MORI_MOE_MAX_INPUT_TOKENS = EnvInt(0)

    # ===================================================================
    # AMD, ROCm, and AITER
    # ===================================================================
    SGLANG_USE_AITER = EnvBool(False)
    # gfx950: BF16/FP16 unquantized linears without bias run the vendored tlx.ops.mm
    # (sglang.kernels.ops.gemm.tlx) ahead of every other dense GEMM path. Needs TLX (uTLX or fbtriton).
    SGLANG_USE_TLX_GEMM = EnvBool(False)
    # gfx950 ROCm Muse Spark: residual-stream boundaries that need no FP8 or router copy of their output run the
    # vendored tlx.ops.norm_residual_norm (sglang.kernels.ops.layernorm.tlx) instead of the fused Triton kernel,
    # and the fused unpooler + FFN boundary (2-16 rows) runs the TLX mm before it. Needs TLX (uTLX or fbtriton).
    SGLANG_USE_TLX_BOUNDARY_NORM = EnvBool(False)
    # gfx950 ROCm Muse Spark: FP32 MoE router logits outside the shared router + pooler front run the vendored
    # tlx.ops.router_gemm (plain Triton) on an [E, K] copy of each router weight, 8 MiB per MoE layer.
    SGLANG_USE_TLX_ROUTER_GEMM = EnvBool(False)
    # Set by someone bisecting a numerical or performance regression to an
    # online-FP8 linear on gfx1250, to take the Triton tile out of the picture
    # without rebuilding. The tile is on by default because hipBLASLt ships no
    # tuned gfx1250 kernel, so the library GEMM this falls back to is slower
    # than the BF16 path it replaces and, under torch.compile, fails to lower
    # torch._scaled_mm at all. That is the part the code cannot tell you: this
    # is a diagnostic switch, not a supported off-ramp -- to actually stop
    # serving FP8, drop --quantization fp8.
    SGLANG_DISABLE_GFX1250_FP8_GEMM = EnvBool(False)
    # Kill-switch for the gfx115x kernels (Quark int4 W4A16 GEMMs and row pad, target-verify
    # attention, GDN prefill); each also falls back to the generic path where it does not apply.
    SGLANG_DISABLE_GFX115_KERNELS = EnvBool(False)
    # In-tree rows for aiter's GEMM and fused-MoE tuned tables (utils/aiter_tuned_tables.py)
    # and DeepSeek-V4's in-tree Triton GEMM configs. 0 = use aiter as is.
    SGLANG_AITER_INTREE_GEMM_TUNE = EnvBool(True)
    # TODO(aiter#6030): remove once ROCm/aiter#6030 is in the aiter pin
    SGLANG_AITER_INTREE_MHC_TILE_M16 = EnvBool(True)
    # gfx95 quark DeepSeek-V3/R1: keep the kv_b_proj MLA-absorb weights (w_kc /
    # w_vc) in BF16 instead of re-quantizing them to mxfp4, for accuracy at
    # tight gates (MLPerf DeepSeek-R1 99%). Only applies when the checkpoint
    # stores kv_b_proj in BF16; one already stored as mxfp4 stays mxfp4, with
    # a warning.
    SGLANG_USE_MLA_ABSORB_BF16 = EnvBool(False)
    # Qwen4-Exp HC sites with <= 128 rows on gfx950: fold the per-branch norm and the
    # inject GEMV into a FlyDSL mix. Off by default: not bit-exact (~1 bf16 ulp).
    SGLANG_ROCM_OPT_QWEN4_FUSED_HC = EnvBool(False)
    # Fuse MiniMax-M3 main/index QK norm + RoPE with main KV and index-K cache
    # insertion. Requires an AITER build with the fp8_e4m3_unit cache contract.
    # Enabled by default for supported configurations; set to 0 to disable.
    SGLANG_M3_USE_AITER_FUSED_QKNORM = EnvBool(True)
    SGLANG_USE_AITER_AG = EnvBool(True)
    # Kimi-K3 gfx950 prefill: the MoE front on row shards, shared experts TP-sharded
    SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_ROUTED_FRONT = EnvBool(False)
    # Kimi-K3 gfx950 prefill: leave the stream on each rank's rows after the row-sharded tail
    SGLANG_ENABLE_ROCM_K3_ROW_SHARDED_STREAM = EnvBool(False)
    # GiB of gfx950 memory kept out of torch's allocator for HSA queue scratch (0: none)
    SGLANG_ROCM_RUNTIME_RESERVE_GB = EnvFloat(0.0)
    # Run the gfx950 TP4 quick all-reduce on the JIT build (quick_all_reduce_hip) instead of
    # sgl-kernel's; off by default, MiniMax-M3.1 turns it on at TP4 under INT4 or INT8.
    SGLANG_ROCM_QUICK_ALL_REDUCE_JIT = EnvBool(False)
    # Under CUDA-graph capture, stage the aiter custom all-gather / reduce-scatter
    # inputs through the pre-registered IPC pool instead of registering the
    # graph-pool tensors, which lets peers read stale data on replay (NaN in
    # DeepSeek-V4.1 DP attention + TP MoE decode on MI355X). Off by default; the
    # DeepSeek-V4.1 MI355X DP-attention recipe sets it.
    SGLANG_AITER_CAPTURE_COPY_IN = EnvBool(False)
    # MAX_LEN DP gather of the MoE input on HIP: write the local rows straight into the
    # aiter all-gather's registered input pool with the pad rows zeroed (one kernel),
    # in place of masked_fill on the rows plus the all-gather's own copy-in.
    SGLANG_HIP_DP_FUSED_PAD_GATHER = EnvBool(False)
    # MAX_LEN DP gather + aiter MoE runner on HIP: route the gathered pad rows (zero-filled
    # before the gather) to an expert this rank masks off, so the MoE sort drops them
    # instead of piling them (bias-only router logits) onto the same few local experts.
    SGLANG_HIP_DP_MASK_PAD_TOPK = EnvBool(False)
    # MAX_LEN DP decode on HIP with SGLANG_DP_SHARED_EXPERT_LOCAL: route and MXFP8-quantize
    # the local rows before the gather, which then carries [fp8 | e8m0 | topk ids | topk
    # weights] instead of bf16; aiter fused_moe takes the pre-quantized activations.
    SGLANG_HIP_DP_ROUTED_MXFP8_GATHER = EnvBool(False)
    # The same routed MXFP8 gather for SUM_LEN (prefill / extend) steps on the variable-length
    # gatherv path (SGLANG_DP_USE_GATHERV); replaces SGLANG_ENABLE_DP_GATHER_FP8 for routed MoE layers.
    SGLANG_HIP_DP_ROUTED_MXFP8_GATHER_PREFILL = EnvBool(False)
    # gfx950 DeepSeek-V4.1 fused mHC boundary: run each sublayer seam (hc_post, the delayed
    # pre-collapse, the mixing stats + sinkhorn, the RMSNorm and its fp8 operand) as one
    # aiter FlyDSL Mega-mHC launch, for row counts up to MAX_ROWS.
    SGLANG_HIP_DSV41_MEGA_MHC = EnvBool(False)
    SGLANG_HIP_DSV41_MEGA_MHC_MAX_ROWS = EnvInt(2048)
    # The gfx950 TP4 JIT quick all-reduce (quick_all_reduce_hip) runs an INT4 request below this
    # many MiB in INT8, which is as fast at decode sizes with about 1/16 of INT4's error; 0 runs
    # INT4 at every size.
    SGLANG_ROCM_QUICK_REDUCE_INT8_BELOW_MB = EnvInt(64)
    # Use reduce_scatter (instead of all_reduce + dp_scatter) for the equal-chunk
    # MAX_LEN DP-MoE combine. Default ON for ROCm/HIP (uses the aiter custom
    # symmetric-memory kernel), OFF elsewhere (would fall back to RCCL); override
    # explicitly to force on/off on any platform.
    SGLANG_DP_USE_REDUCE_SCATTER = EnvBool(_default_hip)
    # Quantize the variable-length DP-MoE gather payload (SGLANG_DP_USE_GATHERV
    # path, prefill/extend only) to fp8-e4m3 with per-token-group-128 scales:
    # halves the gathered hidden-state bytes over NCCL; the combine
    # (reduce_scatterv) leg stays bf16 (NCCL SUM cannot run on fp8).  Lossy on
    # the wire — same group quantization the MoE expert GEMMs apply to their
    # input anyway, but router/shared-expert reads see rounded values, so this
    # stays accuracy-gated and default OFF.
    SGLANG_ENABLE_DP_GATHER_FP8 = EnvBool(False)
    SGLANG_USE_AITER_UNIFIED_ATTN = EnvBool(False)
    # Select the gate/up tile layout for AITER MoE: True -> interleave
    # (matches FlyDSL `gate_mode="interleave"` kernels), False -> separated
    # (matches `gate_mode="separated"`, the layout used by gptoss_fp4 tuned
    # configs and by Mxfp4MoEMethod's post-fix weight shuffle).
    SGLANG_USE_AITER_MOE_GU_ITLV = EnvBool(True)
    # gfx1250 GPT-OSS W4A8 MoE (aiter moe_gemm_a8w4): backend of both expert
    # GEMMs. "" lets aiter choose (gluon on gfx1250); "triton" or "gluon" forces one.
    SGLANG_GFX1250_W4A8_BACKEND = EnvStr("")
    # gfx1250 GPT-OSS W4A8 MoE: GEMM 1 gathers its fp8 activation rows in-kernel
    # instead of a torch gather of num_tokens * topk bf16 rows. Needs
    # SGLANG_GFX1250_W4A8_BACKEND=triton; expert parallelism keeps the torch gather.
    SGLANG_GFX1250_W4A8_KERNEL_GATHER = EnvBool(False)
    # gfx1250 GPT-OSS W4A8 MoE: one weight copy in FlyDSL's layout (dims padded to 256).
    # Batches of at least SGLANG_GFX1250_W4A8_FLYDSL_MIN_TOKENS tokens run aiter.fused_moe
    # (FlyDSL a8w4, MXFP8 activations); smaller ones run the gluon moe_gemm_a8w4 over a
    # zero-copy view of the same weights (dims rounded up to 128). Off: the path above,
    # unchanged. MIN_TOKENS: decode batches (up to 64) must stay on gluon, prefill chunks
    # on FlyDSL; anything in between serves the same (per-layer crossover ~450 tokens
    # at TP1, flat 320-768), and 16 put decode on FlyDSL (-19% throughput).
    SGLANG_GFX1250_W4A8_FLYDSL = EnvBool(False)
    SGLANG_GFX1250_W4A8_FLYDSL_MIN_TOKENS = EnvInt(384)
    # gfx1250 GPT-OSS W4A8 MoE, torch-gather path: one Triton kernel gathers the
    # expert-sorted rows, zero-pads them to the gluon K and downcasts them to static fp8,
    # in place of pad + index math + gather + downcast (six kernels per layer at decode).
    SGLANG_GFX1250_W4A8_FUSED_GATHER_QUANT = EnvBool(False)
    # gfx1250 GPT-OSS W4A8 MoE routes from the raw router logits itself: bypass the
    # model's TopK (one top-k softmax kernel and its glue per layer that nothing reads).
    SGLANG_GFX1250_W4A8_BYPASS_TOPK = EnvBool(False)
    # aiter opus moe_sorting dispatch policy (0 auto, 1 oneshot, 2 multi-phase). Auto picks
    # oneshot below ~24 tokens, which on gfx950 costs 11-16 us vs 6-7 us for multi-phase at
    # E=385 / 129; outputs are identical and multi-phase is never slower up to 16384 tokens.
    SGLANG_AITER_MOE_SORTING_DISPATCH_POLICY = EnvInt(2)
    # Fold `silu(gate) * up` into the triton MoE up-GEMM epilogue. W13 rows are
    # permuted in place at load so gate/up land in adjacent columns of the same
    # output tile, which removes intermediate_cache1 and the standalone
    # activation launch per MoE layer. Opt-in because the in-place permute is
    # not compatible with runtime weight updates or EPLB expert rearrangement,
    # both of which assume the checkpoint's halves layout.
    SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED = EnvBool(False)
    # Opt in to Beam's SM103 BF16 TP4/EP1 single-token MoE GEMV.
    # Requires SGLANG_OPT_FUSE_SWIGLU_INTERLEAVED.
    SGLANG_OPT_BEAM_DECODE_GEMV = EnvBool(False)
    # Fuse the `residual_add + RMSNorm + zero-pad` triplet that appears
    # before the MoE block for models whose MoE input hidden_size must be
    # padded up to a stride (e.g. GPT-OSS MXFP4 needs pad to multiple of
    # 256). When False (default) the pad runs as a separate
    # torch.nn.functional.pad call inside the MoE method. When True, the
    # aiter Triton kernel `fused_add_rmsnorm_pad` produces a padded
    # post-attention layernorm output in one launch and the MoE method
    # skips the explicit pad. Currently only takes effect on the
    # post_attention_layernorm path with aiter backend and TP=1.
    SGLANG_AITER_FUSE_RMSNORM_PAD = EnvBool(False)
    # Physical layout for MHA KV cache. "nhd" (default) keeps the existing
    # (size, head_num, head_dim) per-token storage that
    # `aiter.mha.mha_batch_prefill_func`/`unified_attention` consume directly.
    # "vectorized_5d" allocates K as (num_blocks, H_kv, head_dim/x, page_size, x)
    # and V as (num_blocks, H_kv, page_size/x, head_dim, x) (x = 16 / dtype_size),
    # matching the SHUFFLE layout that aiter's CK FmhaBatchPrefill kernel and
    # `aiter.ops.triton.gluon.pa_decode_gluon` both consume natively. This is
    # the SHUFFLE KV layout that enables pa_decode_gluon for full-attn
    # decode without runtime permutes.
    SGLANG_AITER_KV_CACHE_LAYOUT = EnvStr("nhd")
    SGLANG_ROCM_FUSED_DECODE_MLA = EnvBool(False)
    # Apply RoPE inside the ROCm fused MLA decode kernel instead of before it.
    SGLANG_FUSED_MLA_ENABLE_ROPE_FUSION = EnvBool(True)
    # Send Qwen3.8's 512-expert softmax router back to aiter `fused_topk`
    # instead of `topk_gating`.
    SGLANG_ROCM_DISABLE_AITER_TOPK_GATING = EnvBool(False)
    # Set this to 1 to stop sglang from clearing an inherited
    # ROCPROFILER_REGISTER_LIBRARY.
    SGLANG_ROCM_KEEP_INHERITED_ROCPROFILER_REGISTER = EnvBool(False)
    SGLANG_ROCM_DISABLE_LINEARQUANT = EnvBool(False)
    USE_ROCM_AITER_ROPE_BACKEND = EnvStr("0")
    # Enable dual-stream MoE (shared experts vs routed experts) on the
    # ROCm/AITER path. Requires GPU_MAX_HW_QUEUES>=5 to avoid HW-queue serialization.
    SGLANG_ROCM_USE_MULTI_STREAM = EnvBool(False)
    SGLANG_ROCM_SMALLM_MOE = EnvBool(True)
    SGLANG_ROCM_SMALLM_FP8_BS = EnvBool(True)
    # Fused Kimi-K3 KDA decode kernel: "gfx950" (SGLang HIP) or "aiter" (FlyDSL);
    # any other value keeps the unfused KDA decode.
    SGLANG_USE_HIP_K3_KDA_FUSED_BACKEND = EnvStr("gfx950")
    # FlyDSL kernel behind the "aiter" fused KDA decode: "sglang" or "aiter" pins one;
    # "auto" prefers the vendored copy, and AITER's for a state dtype only it takes.
    SGLANG_USE_HIP_K3_FLYDSL_SOURCE = EnvStr("auto")
    # Quark MXFP4 dense linear on gfx95: use AITER's preshuffled ASM/CK FP4 GEMM
    # (shared a4w4 tuned CSVs) instead of the Triton gemm_afp4wfp4 path.
    SGLANG_ROCM_USE_AITER_FP4_ASM_GEMM = EnvBool(False)
    # Fold the KDA [f_a|b] tail into the wide [q,k,v,g] projection so the whole
    # in-proj is one GEMM. Decode is bandwidth bound there, so the 144 extra
    # output columns ride along nearly free.
    SGLANG_ROCM_K3_FUSE_KDA_INPROJ = EnvBool(True)
    SGLANG_ROCM_K3_FUSE_KDA_INPROJ_MAX_TOKENS = EnvInt(256)
    # On gfx95x with SGLANG_USE_AITER=1, quantize the BF16 Qwen3.5/3.8 GDN
    # in_proj_qkvz and out_proj to MXFP4 after loading. 0 keeps them BF16.
    SGLANG_ROCM_GDN_ONLINE_MXFP4 = EnvBool(True)
    # ROCm decode attention kernel: auto (aiter_sparse on gfx950, tilelang elsewhere) |
    # aiter_sparse | tilelang | triton | torch | comparison | unified_kv_triton
    SGLANG_HACK_FLASHMLA_BACKEND = EnvStr("auto")
    SGLANG_USE_AITER_FP8_PER_TOKEN = EnvBool(False)
    SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR = EnvInt(8192)
    # Smaller MegaMoEV2 capacity for decode steps; a step with an extend on any
    # DP rank keeps SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR. Must hold one rank's
    # largest decode forward (checked at startup). 0 disables it; otherwise a
    # power of two no larger than SGLANG_AMD_FLYDSL_MEGA_MOE_MTPR.
    SGLANG_AMD_FLYDSL_MEGA_MOE_DECODE_MTPR = EnvInt(0)
    SGLANG_AMD_FLYDSL_MEGA_QUANT = EnvStr("")
    SGLANG_AITER_MEGA_RANK_SYNC = EnvBool(False)
    SGLANG_AITER_MEGA_EPLB_PREFILL_ONLY = EnvBool(False)
    SGLANG_AITER_MEGA_EPLB_FUSED_MAP_RECORD = EnvBool(False)
    # Above 8192 tokens of context, aiter's non-static workspace is large enough
    # that mem_fraction_static is scaled by 0.85 to leave room for it. Set this to
    # honor an explicitly passed --mem-fraction-static instead. Off by default:
    # the reserve is load-bearing, and skipping it OOMs long-context aiter serving
    # that fits comfortably with it (67.32 GiB request against 47.40 GiB free on a
    # 288 GB MI355 in nightly-4-gpu-mi35x-minimax-m3). Worth setting only when the
    # scaled fraction is itself too small to hold the model weights.
    SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION = EnvBool(False)
    # Route Kimi-K3-style h12 + fp8 MLA decode through aiter Triton Gluon when
    # import and Triton cga_layout prerequisites hold. Set to 0 to force the
    # zero-pad mla_decode_fwd fallback (benchmarking / emergency disable).
    SGLANG_AITER_MLA_GLUON = EnvBool(True)
    # Select the AITER MLA kernel for decode: "asm" (aiter.mla.mla_decode_fwd),
    # "gluon" (aiter mla_gluon where prefer_mla_gluon_decode holds, else ASM) or
    # "triton" (aiter.ops.triton.attention.mla.mla_decode_fwd, not sglang's
    # --decode-attention-backend triton; gfx1250 with bf16 activations, no DCP
    # and qk_rope_head_dim > 0, else startup raises). "auto" is "triton" there,
    # else "asm". Explicit values are honored as-is.
    SGLANG_AITER_MLA_DECODE_BACKEND = EnvStr("auto")
    # Select the AITER MLA kernel for target verify, "asm" or "gluon".
    SGLANG_AITER_MLA_VERIFY_BACKEND = EnvStr("asm")
    # Let aiter plan the KV splits for the asm persistent MLA decode.
    SGLANG_AITER_MLA_AUTO_KV_SPLITS = EnvBool(False)
    # Run gfx942 block-FP8 linears with the AITER CK blockscale GEMM instead of Triton.
    SGLANG_AITER_GFX942_BLOCKSCALE_USE_CK = EnvBool(True)

    # DSV4 Aiter flags
    SGLANG_OPT_USE_AITER_SILU_MUL = EnvBool(False)
    # Unified KV wired the fused qk-norm-rope kernel to decode only, so MTP
    # target-verify kept running the norm+RoPE as separate kernels. Set to 0 to
    # go back to the unfused chain on the verify path.
    SGLANG_OPT_FUSED_QK_NORM_ROPE_VERIFY = EnvBool(True)
    # Pooled prefill-logits budget of the HIP FP4 indexer, in MiB.
    SGLANG_DSV4_FP4_LOGITS_BUDGET_MB = EnvInt(2048)
    # Split-K for HCA streams in the HIP unified-KV paged decode; 0 keeps the heuristic.
    SGLANG_MLA_HCA_KV_SPLITS = EnvInt(4)

    # ===================================================================
    # Apple Silicon and MLX
    # ===================================================================
    SGLANG_USE_MLX = EnvBool(False)
    SGLANG_MLX_USE_CUSTOM_ROPE = EnvBool(False)
    SGLANG_MLX_FUSE_SWIGLU = EnvBool(False)
    # Number of decode steps between periodic mx.clear_cache() calls.
    # Set to 0 to disable cache clearing entirely.
    SGLANG_MLX_CLEAR_CACHE_STEPS = EnvInt(256)
    # MLX buffer-cache cap in GB.
    SGLANG_MLX_CACHE_LIMIT_GB = EnvFloat(None)

    # ===================================================================
    # Ascend NPU
    # ===================================================================
    SGLANG_NPU_ENABLE_STATIC_KERNEL = EnvBool(False)
    # True means an unrotated dense DSpark draft needs correction for a GLM DSA
    # ModelSlim QuaRot target: use checkpoint-local vocab and fold Q into the FC
    # weights at load time. False preserves the existing loading behavior.
    SGLANG_NPU_GLM_DSPARK_APPLY_QUAROT_TO_DRAFT = EnvBool(False)
    SGLANG_NPU_DISABLE_ACL_FORMAT_WEIGHT = EnvBool(False)
    # Requantize plain block-FP8 (fp32-scale) checkpoints to MXFP8 at load
    # time for arch35 (Ascend 950) Linear and MoE MXFP8 GEMMs. Disabled keeps
    # supported 128x128 FP32-scale checkpoints on native block-FP8 GEMMs.
    # Requantization is lossy (128x128 FP32 scales -> 1x32 UE8M0): enable
    # explicitly for performance after validating workload accuracy.
    SGLANG_NPU_ARCH35_REQUANT_BLOCK_FP8 = EnvBool(False)
    SGLANG_NPU_USE_MULTI_STREAM = EnvBool(False)
    # Kimi-K3 attention-TP shared experts: overlap AG / MLP / RS with the
    # routed front / DeepEP dispatch / routed GEMMs, respectively.
    SGLANG_NPU_FINE_GRAINED_MOE_DUAL_STREAM = EnvBool(False)
    SGLANG_NPU_USE_MLAPO = EnvBool(False)
    # Fuse grouped Kimi-K3 SiTU with valid-row MXFP8 quantization before GMM2.
    # Set to 0 to restore the separate SiTU + npu_dynamic_mx_quant path.
    SGLANG_NPU_MOE_SITU_MXFP8_FUSED = EnvBool(True)
    SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT = EnvBool(False)
    SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD = EnvBool(False)
    # Resident KV tokens per request (0 defaults to max query width * model TopK).
    SGLANG_NPU_SPARSE_KV_CACHE_SIZE = EnvInt(0)
    SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA = EnvBool(False)
    # Use FIAS V2 for DSpark MLA target verify and MHA draft paths. Graph
    # replay requires torch_npu's V2 handler to update actual_seq_kvlen.
    SGLANG_NPU_USE_FIAS_V2_BSND = EnvBool(False)
    # BF16 wo_a: use F.linear for single-local-group decode (Flash TP8),
    # retaining the original weight layout. Opt-in for A/B.
    SGLANG_OPT_NPU_BF16_WO_A_GEMM = EnvBool(False)
    # Forward native implementation for activation gelu tanh for model Skywork-Reward-Gemma-2-27B-v0.2
    SGLANG_NPU_FORWARD_NATIVE_GELUTANH = EnvBool(False)
    # Forward native implementation for gemma rms norm for model Skywork-Reward-Gemma-2-27B-v0.2
    SGLANG_NPU_FORWARD_NATIVE_GEMMA_RMS_NORM = EnvBool(False)
    # Delay all-gather after qlora for better performance for Deepseek v3.2
    SGLANG_USE_AG_AFTER_QLORA = EnvBool(False)
    # DCP extend on NPU: rows per prefix-gather collective, capping the scratch.
    # <= 0 gathers the whole prefix in one.
    SGLANG_NPU_DCP_EXTEND_GATHER_PIECE_ROWS = EnvInt(1 << 18)
    # DCP extend on NPU: above this many new tokens the prefix KV is gathered
    # whatever the bytes say, as the query path's fp32 merge grows with them.
    SGLANG_NPU_DCP_EXTEND_QUERY_GATHER_MAX_TOKENS = EnvInt(4096)
    # Enable int4x2 weights loading
    SGLANG_NPU_W4A4_NEW_PACKING = EnvBool(False)
    # Opt in to fused MHA KV writes. Disabled by default because ScatterPa
    # can increase memory usage during NPU compiled graph capture.
    SGLANG_NPU_USE_SCATTER_PA_KV_CACHE = EnvBool(False)
    # Use the graph-safe Triton-Ascend kernel for masked speculative KV commits.
    SGLANG_NPU_USE_TRITON_PREFIX_KV_CACHE_STORE = EnvBool(False)
    # Quantize x to int8 in the dispatch operator (vendor alias consumed by the
    # Ascend DeepEP library; the MTP draft-build scopes override it to False).
    DEEP_NORMAL_MODE_USE_INT8_QUANT = EnvBool(False)
    SGLANG_ZBAL_LOCAL_MEM_SIZE = EnvInt(0)
    SGLANG_ZBAL_BOOTSTRAP_URL = EnvStr("")
    # Set to 0 to allow AscendAttnBackend to set needs_cpu_seq_lens to False for dsa models.
    SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS = EnvBool(True)

    # ===================================================================
    # MUSA
    # ===================================================================
    SGLANG_MUSA_FA3_FORCE_UPDATE_METADATA = EnvBool(False)

    # ===================================================================
    # Quantization
    # ===================================================================
    SGLANG_INT4_WEIGHT = EnvBool(False)
    SGLANG_CPU_QUANTIZATION = EnvBool(False)
    SGLANG_FORCE_FP8_MARLIN = EnvBool(False)
    # Cache BF16 expansions of Hopper group32 FP8 weights for larger GEMMs.
    # Disable to save the additional weight memory or allow online updates.
    SGLANG_OPT_HOPPER_BLOCK_FP8_BF16 = EnvBool(True)
    SGLANG_MOE_NVFP4_DISPATCH = EnvBool(False)
    SGLANG_NVFP4_CKPT_FP8_GEMM_IN_ATTN = EnvBool(False)
    SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE = EnvBool(False)
    # Kill switch for fusing dense-MLP SiLU*mul with the NVFP4 down_proj input quant.
    SGLANG_DISABLE_SILU_FP4_QUANT_FUSION = EnvBool(False)
    # GLM NextN (MTP): cast the draft layer's bf16 fused MoE to per-channel FP8
    # on load. Unrelated to the NVFP4 block-FP8 NextN path above.
    SGLANG_GLM_NEXTN_MOE_PTPC = EnvBool(False)
    # Experimental; accuracy is not validated across workloads. GLM-5.3-Flash on Hopper:
    # quantize the checkpoint's BF16 KDA projections to FP8 on load (per-channel weights,
    # per-token activations). Any of o_proj and the fused input projection qkv_proj,
    # f_a_proj, g_a_proj (together; b_proj rides along).
    SGLANG_OPT_GLM53_KDA_PTPC_MODULES = EnvTuple(tuple())
    SGLANG_QUANT_ALLOW_DOWNCASTING = EnvBool(False)
    # HIP: convert only MXFP8 dense linears to block-fp8; fused MoE stays MX 1x32,
    # since the block-scale MoE kernel lacks SwiGLU-OAI
    SGLANG_FORCE_MXFP8_BLOCK_CONVERT_DENSE = EnvBool(False)
    SGLANG_FP8_IGNORED_LAYERS = EnvStr("")
    SGLANG_FP4_IGNORED_LAYERS = EnvStr("")
    # On by default; set SGLANG_ENABLE_FP8_SMALL_M_W8A16=0 as a kill switch.
    # SM10x W8A16 GEMM for the block-FP8 decode projections at M <= 16
    # (kernels/ops/gemm/fused_a_gemm.py). An explicit --fp8-gemm-backend also
    # keeps every layer on that backend.
    SGLANG_ENABLE_FP8_SMALL_M_W8A16 = EnvBool(True)
    SGLANG_NVFP4_ONLINE_DENSE_LINEAR = EnvBool(False)

    # ===================================================================
    # Humming quantization
    # ===================================================================
    SGLANG_HUMMING_ONLINE_QUANT_CONFIG = EnvJSON(None)
    SGLANG_HUMMING_INPUT_QUANT_CONFIG = EnvJSON(None)
    SGLANG_HUMMING_USE_F16_ACCUM = EnvBool(False)
    SGLANG_HUMMING_MOE_GEMM_TYPE = EnvStr("")

    # ===================================================================
    # FlashInfer, FlashMLA, and TRT-LLM
    # ===================================================================
    SGLANG_IS_FLASHINFER_AVAILABLE = EnvBool(True)
    SGLANG_FLASHINFER_USE_PAGED = EnvBool(False)
    # Force FlashInfer decode on (1) or off (0) tensor cores; unset picks from
    # the KV cache dtype and the GQA group size.
    SGLANG_FLASHINFER_USE_TENSOR_CORE = EnvBool(None)
    # Default to the pick from flashinfer
    SGLANG_FLASHINFER_WORKSPACE_SIZE = EnvInt(384 * 1024 * 1024)
    # Per-rank dispatch capacity of the FlashInfer MoE A2A dispatcher. Unset
    # sizes it from the per-rank prefill chunk, with a 4096 floor.
    SGLANG_FLASHINFER_NUM_MAX_DISPATCH_TOKENS_PER_RANK = EnvInt(None)
    # FlashInfer MegaMOE (generic moe_ep.MoEEpMegaLayer backend). Sizes the
    # per-rank symmetric workspace; must be >= the largest padded per-rank batch
    # (derived from cuda_graph_max_bs / chunked_prefill_size when unset).
    SGLANG_FLASHINFER_MEGAMOE_MAX_TOKENS_PER_RANK = EnvInt(0)
    # Opt-in smaller MegaMOE workspace (per-call cost scales with capacity) for
    # decode-only forwards of ModelOpt NVFP4 MoE; 0 is off. Unused when startup
    # autotuning runs, whose profiles already size small batches. A forward that
    # exceeds it on any EP rank, or extends on any DP rank, uses the main one.
    SGLANG_FLASHINFER_MEGAMOE_DECODE_MAX_TOKENS_PER_RANK = EnvInt(0)
    # Opt-in in-kernel FC2 top-k reduce (cross-rank REDG atomic-add) for the
    # cutedsl mega kernels (NVFP4 W4A4 / W4A16 and MXFP8). Permits in-kernel
    # reduction; FlashInfer's tuning profile may still select external reduction.
    # BF16 atomic accumulation is nondeterministic -- keep off for
    # bit-reproducibility.
    # No effect on the DeepGEMM (block-FP8) mega path, which lacks the knob.
    SGLANG_FLASHINFER_MEGAMOE_IN_KERNEL_FC2_REDUCE = EnvBool(False)
    # Cross-rank combine wire format for the FlashInfer NVFP4 cutedsl MegaMOE
    # kernel. "bf16" is exact/default; "mxfp8" and "nvfp4" reduce combine
    # traffic with a small accuracy tradeoff and require FC2 reduce outside the
    # kernel.
    SGLANG_FLASHINFER_MEGAMOE_COMBINE_DTYPE = EnvStr("bf16")
    # Peer transport table of the SM120 MegaMOE kernel (FlashInfer cake config);
    # the default needs a GIN-capable NIC only between GPUs without a peer path.
    SGLANG_FLASHINFER_MEGAMOE_SM120_TRANSPORT_TABLE = EnvStr("lsa_where_reachable")
    # Enable per-token FP32 activation scaling for serialized ModelOpt FP4 with
    # FlashInfer TRT-LLM or CuTe DSL v2 MoE.
    SGLANG_FLASHINFER_NVFP4_PER_TOKEN_ACTIVATION = EnvBool(False)
    # Use BF16 activations with FlashInfer CuTe DSL NVFP4 dense and MoE weights,
    # including the flashinfer_megamoe runner (BF16 combine) and the lora_cutedsl
    # runner's NVFP4 experts.
    SGLANG_FLASHINFER_CUTEDSL_NVFP4_W4A16 = EnvBool(False)
    # Launch the TRT-LLM MoE grouped GEMMs with PDL only at or below this
    # token count.
    SGLANG_TRTLLM_MOE_PDL_MAX_TOKENS = EnvInt(8192)
    SGLANG_TRTLLM_MLA_WORKSPACE_MB = EnvInt(_k31_gb_best(256, 150))
    # Use FlashInfer's fused atomic CUTLASS/CuTe DSL MoE finalize.
    SGLANG_FLASHINFER_MOE_FUSED_FINALIZE = EnvBool(False)
    # Experimental Nemotron small-M NVFP4 path; validated only on SM120.
    SGLANG_OPT_SM120_NVFP4_PHASE_LAYOUT = EnvBool(False)
    # Master switch for the experimental TRT-LLM LoRA fast path; when OFF (default) every
    # fine-grained opt switch reads False, keeping non-experimental paths byte-identical.
    SGLANG_EXPERIMENTAL_LORA_OPTI = EnvBool(False)
    # Small-batch CSGMV split-K changes rounding. Disabled in deterministic mode.
    SGLANG_ENABLE_LORA_CSGMV_SPLIT_K = EnvBool(False)
    # Opt in to the dual decode graph for triton_v2 LoRA: a base-only graph for
    # adapter-free batches next to the adapter graph (two graphs per batch
    # size); off by default.
    SGLANG_ENABLE_LORA_DUAL_GRAPH = EnvBool(False)
    # SGLang needs to know FlashInfer NVFP4 4over6 config to compute the global scale factor.
    FLASHINFER_NVFP4_4OVER6 = EnvBool(False)
    FLASHINFER_NVFP4_4OVER6_E4M3_USE_256 = EnvBool(False)
    # The rest of flashinfer's 4over6 recipe, read by the MoE LoRA NVFP4 quant info.
    FLASHINFER_NVFP4_4OVER6_ERR_MODE = EnvStr("MAE")
    FLASHINFER_NVFP4_4OVER6_ERR_USE_FAST_MATH = EnvBool(False)
    # Skip-softmax threshold scale factor for TRT-LLM attention (prefill and decode separately).
    # None = standard attention. See https://arxiv.org/abs/2512.12087
    SGLANG_SKIP_SOFTMAX_PREFILL_THRESHOLD_SCALE_FACTOR = EnvFloat(None)
    SGLANG_SKIP_SOFTMAX_DECODE_THRESHOLD_SCALE_FACTOR = EnvFloat(None)
    # Split TRTLLM-GEN decode attention into sorted, equal-size request groups.
    # One preserves the default single-call path; values above one are useful
    # for batches whose KV sequence lengths have a large spread. Sliding-window
    # layers always run as one call.
    SGLANG_TRTLLM_MHA_DECODE_SEQ_LEN_SPLITS = EnvInt(1)
    # Split the KV of each (request, KV head) of a full-attention layer across at
    # least this many CTAs in TRTLLM-GEN fixed-q-len decode/verify (not ragged
    # verify), at batch sizes >= MIN_BS. FlashInfer stops splitting once
    # batch * kv_heads exceeds half the SMs. 0 keeps FlashInfer's choice.
    SGLANG_TRTLLM_MHA_FULL_ATTN_KV_SPLITS = EnvInt(0)
    # With SGLANG_TRTLLM_MHA_FULL_ATTN_KV_SPLITS: apply that split count exactly, also
    # when it is below FlashInfer's own sm_count // (batch * kv_heads) (fewer, longer
    # splits: less partial/reduction traffic). VR L0 at batch 1, q_len 8, 1 KV head per
    # rank: 106 splits beat FlashInfer's 212 at 100K-800K context. Off = raise only.
    SGLANG_TRTLLM_MHA_FULL_ATTN_KV_SPLITS_EXACT = EnvBool(False)
    # Measured with 4 KV heads per rank on one GPU type; re-tune elsewhere.
    SGLANG_TRTLLM_MHA_FULL_ATTN_KV_SPLITS_MIN_BS = EnvInt(12)
    # Same KV split for the ENCODER_ONLY target-verify call (the DSPARK/DFLASH draft's
    # full-attention layers: bs*L expanded single-token rows on XQA / native NVFP4,
    # else bs rows with the verify window folded into the GQA group). That call
    # ignores SGLANG_TRTLLM_MHA_FULL_ATTN_KV_SPLITS, and FlashInfer picks only
    # sm_count // (rows * kv_heads) splits. 0 keeps FlashInfer's choice.
    SGLANG_TRTLLM_MHA_ENCODER_VERIFY_KV_SPLITS = EnvInt(0)
    # Run trtllm_mha's fixed-q-len verify attention on FlashInfer's experimental
    # Prims-TS decode (FlashInfer >= 0.7.7, SM100-family) instead of trtllm-gen (the
    # calls it cannot serve, and any plan/validation failure, fall back to trtllm-gen).
    # TARGET: the target's full-attention verify layers (seq_len_q=L, causal). A BF16
    # query over an FP8 global pool is not planned (trtllm-gen's BF16Q/FP8KV
    # generation kernels run it; logged).
    SGLANG_TRTLLM_MHA_PRIMS_TS_TARGET = EnvBool(False)
    # SWA: the target's sliding-window verify layers (causal).
    SGLANG_TRTLLM_MHA_PRIMS_TS_SWA = EnvBool(False)
    # Forced KV splits per (request, KV head) for the TARGET calls
    # (Prims-TS's own choice, SMs / batch, is as slow as trtllm-gen's default on
    # skewed lengths). 0 keeps Prims-TS's choice.
    SGLANG_TRTLLM_MHA_PRIMS_TS_TARGET_SPLITS = EnvInt(32)
    # Run the DSpark/DFlash draft runner's DECODER verify attention (BF16 Q/KV; the
    # Ergo draft: sliding window 32767, causal over the 7-token block, 8 q heads /
    # 1 KV head per TP8 rank) on Prims-TS instead of trtllm-gen, whose kernel for
    # that call stops at 65 CTAs with an in-kernel reduction: 32 forced KV splits,
    # 16-row Q tiles, 6 KV stages, standalone reducer. Any plan/validation failure,
    # or a call it does not cover, falls back to trtllm-gen.
    SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_DRAFT = EnvBool(False)
    # Per-batch plans of the Prims-TS draft family (with ..._PRIMS_TS_DRAFT):
    # "min_bs:tile_q:splits:kv_stages[,...]"; a batch >= min_bs takes the entry with
    # the largest such min_bs (0 keeps the draft default: tile_q 16, 32 splits, 6
    # stages). "" (default): one draft plan at every batch.
    SGLANG_OPT_ERGO_PRIMS_TS_DRAFT_PLAN_BS = EnvStr("")
    # Any Prims-TS verify family that would fall back to trtllm-gen (a plan or run
    # failure, an uncovered call, a CUDA graph captured without a plan, a family
    # that cannot be served here) raises instead: gates and recipes that require
    # the Prims-TS paths set it.
    SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_STRICT = EnvBool(False)
    # Prims-TS verify attention (the TARGET / SWA families and, with
    # SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_DRAFT, the draft's) launched as a PDL dependent of
    # the kernel before it (FmhaDecodeConfig.use_pdl): its CTAs set up their barriers
    # and TMEM while that kernel finishes and acquire it with griddepcontrol.wait
    # before reading anything it writes. Same kernels and bits. Forced-split plans
    # (split PDL needs the standalone GMEM reducer) pin the reducer-valid geometry of
    # the automatic plan; a plan that still rejects it is planned without it
    # (warning; raises under ..._PRIMS_TS_STRICT).
    SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_PDL = EnvBool(False)
    # With SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_PDL: Prims-TS verify attention (same families)
    # and its standalone split reducer release their PDL dependents (the o_proj GEMM,
    # which loads its whole weight slice into its SMEM ring before its
    # griddepcontrol.wait) right after their own acquire instead of at their tails, so
    # the o_proj weights stream during the attention. FlashInfer patch 0004's
    # early_launch_dependents when the installed FlashInfer has it, else applied from
    # sglang at compile time (trtllm_mha_prims_ts_early). The dependents still wait
    # for the attention grid to complete: same bits.
    SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_EARLY_TRIGGER = EnvBool(False)
    # Standalone split-KV reducer of every Prims-TS verify family (target and
    # draft): "" keeps FlashInfer's; "wide[:threads=N][:batch=N][:trigger=0|1]"
    # runs trtllm_mha_prims_ts_reducer's (bit-identical: same per-lane split
    # order and merges, all of a lane's loads in flight, N-thread CTAs, optional
    # PDL trigger at entry so o_proj launches early). Defaults 128 threads, batch 0
    # (= ceil(planned splits / 4): every load of a lane in one round trip), no trigger.
    # Without trigger=1 it triggers after its own griddepcontrol.wait when the family is
    # planned with SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_EARLY_TRIGGER, else at exit. A
    # malformed value raises at backend init (fail fast).
    SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_REDUCER = EnvStr("")
    # Per-batch window splits / plan fields of a BF16 SWA Prims-TS family, as
    # "max_batch:splits[:field=int+field=int],..." in ascending max_batch (splits 0/1
    # = one split; the fields are FmhaDecodeConfig overrides for those batches;
    # batches above the last entry keep the automatic plan); "" or "auto" (no
    # per-GPU table in this port) turn it off; "vt" / "vts": the VR tables measured
    # per KV-head count (trtllm_mha_backend _SWA_BF16_VT_SPLITS: one split, plan fields
    # only; _SWA_BF16_VTS_SPLITS: plus window splits). A split request's window is
    # cut into up to `splits` KV ranges merged in-kernel through cluster SMEM (BF16
    # partials, FP32 merge), PDL kept; that needs FlashInfer patch 0005, so on stock
    # FlashInfer 0.7.7 the split entries run one split with their fields ("vts" runs
    # "vt"; warning).
    SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_BF16_SPLITS = EnvStr("auto")
    # "vt": the batch ranges (per GPU and per-rank KV head count, trtllm_mha_backend
    # _SWA_BF16_VT_TG_BS) whose BF16 SWA verify calls run on trtllm-gen's generation
    # kernels instead of the Prims-TS SWA family ("" off). At large batches the
    # Prims-TS window plan needs a second wave of CTAs while trtllm-gen switches to
    # its persistent Q64/KV256 kernel (VR TP8 L0: B >= 107).
    SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_SWA_TG_BS = EnvStr("")
    # Serve an eager target verify whose Q carries trailing pad rows: the MLP-sync
    # prep (a gathered buffer, e.g. moe-a2a megamoe) pads input_ids to a multiple of
    # attn_tp_size, so at q_len 7 an eager batch not a multiple of 8 (TP8; e.g. MRR
    # 36 above the 32 graph cap) arrives with ceil8(7 * batch) rows. On: Prims-TS
    # runs the batch * q_len real rows (pad rows zero) like trtllm-gen, and the eager
    # verify metadata takes q_len from spec_info instead of rows // batch. Off: such
    # a call is uncovered (falls back, or raises under
    # SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_STRICT).
    SGLANG_OPT_TRTLLM_MHA_PRIMS_TS_PADDED_ROWS = EnvBool(False)
    # CUDA-graph metadata update (update_trtllm_mha_graph_metadata): rebuild each
    # row's page table with one program per 512-page chunk instead of one program
    # looping over the row (identical values; at batch 1 and 100K+ contexts the
    # serial loop of dependent gathers costs tens of us per graph replay).
    SGLANG_OPT_TRTLLM_MHA_META_PAGE_PARALLEL = EnvBool(False)
    # KV cache dtype of a hybrid model's sliding-window sub-pool: "bf16" keeps the
    # SWA layers' K/V in BF16 next to an FP8 full pool. "" / "auto": BF16 for the
    # models that opt into it (Ergo) next to an fp8_e4m3 global KV on trtllm_mha,
    # otherwise --kv-cache-dtype for both sub-pools.
    SGLANG_OPT_SWA_KV_CACHE_DTYPE = EnvStr("")
    # InferenceX Ergo precision policy: the attention query is
    # BF16 only, in decode, verify and prefill/extend, whatever the KV dtype (FP8 E4M3
    # global K/V stays allowed, the sliding window stays BF16). trtllm_mha hands every
    # attention kernel a BF16 Q next to FP8 or BF16 K/V. STRICT (default on): raise if
    # any trtllm_mha attention call would receive a Q that is not in the model dtype,
    # and at start-up if a configuration would plan one (native FP4 KV on trtllm-gen,
    # FP8 fmha_v2 prefill on SM90/SM120).
    SGLANG_ATTN_Q_BF16_STRICT = EnvBool(True)
    # BF16 Q over FP8 K/V on trtllm-gen's generation kernels (decode, verify incl.
    # ragged, the mixed-prefill tail, generation-kernel prefill): "k_only" (default: K
    # converted to BF16 in SMEM for the BF16 BMM1, the softmax P quantized to FP8 E4M3
    # for the FP8 BMM2 with the FP8 V; Q stays BF16; FP8 P is allowed by the policy
    # ruling of 12-11) or "separate_kv" (FlashInfer's own default: K and V converted to
    # BF16 in SMEM, BF16 P).
    SGLANG_ATTN_BF16Q_FP8KV_TRANSFORM = EnvStr("k_only")
    # bqv: trtllm_mha target verify of the global (FP8 K/V) layers with BF16 Q on the
    # CuTe DSL kernel in layers/attention/bf16q_fp8kv_verify (vLLM-derived; SM100/103/107,
    # 64-token pages, 128-dim heads, 8 q heads per KV head, 1-2 KV heads per rank, verify
    # width <= 10, B <= 256). k_only semantics (SGLANG_ATTN_BF16Q_FP8KV_TRANSFORM=k_only):
    # BF16 Q x BF16-widened K, P E4M3 x V E4M3 (tcgen05 kind::f8f6f4), FP32 accumulation
    # and split partials, Q never converted. Any call it does not cover runs as before.
    SGLANG_OPT_BQV_VERIFY = EnvBool(False)
    # xk: trtllm_mha global-layer EXTEND (prefill) with BF16 Q over the FP8 K/V pool on the
    # bqv kernel's extend mode (bf16q_fp8kv_verify/extend_attention.py): 16-token query
    # chunks (128 rows) per work item, k_only semantics (Q BF16 end to end, K widened
    # exactly to BF16 for QK^T kind::f16, P E4M3 x V E4M3 kind::f8f6f4, FP32 softmax,
    # accumulation, partials and merge). Target runner, SM100/103/107, 64-token pages,
    # 128-dim heads, 8 q heads / 1 KV head per rank, batches with >= 256 new tokens;
    # anything else runs as before.
    SGLANG_OPT_XK_EXTEND = EnvBool(False)
    # SM120 FlashMLA decode backend: "flashinfer" (default), "triton", or "torch".
    SGLANG_SM120_FLASHMLA_BACKEND = EnvStr("flashinfer")
    # Store DeepSeek-V4 SWA KV directly in FlashInfer's 64-token SM120 page
    # layout. The scheduler continues to allocate 256-token logical pages.
    SGLANG_OPT_SM120_DIRECT_SWA_KV = EnvBool(False)
    SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE = EnvInt(4096)
    SGLANG_FLASHINFER_DECODE_SPLIT_TILE_SIZE = EnvInt(2048)
    SGLANG_FLASHINFER_AUTOTUNE_CACHE = EnvBool(True)
    SGLANG_FLASHINFER_AUTOTUNE_PROFILE_REPLAYS = EnvInt(None)
    # Also autotune one EXTEND-shaped dummy at max_prefill_tokens during
    # warmup. Opt-in: the extra forward needs transient activation headroom
    # that small-VRAM or tightly-packed configs may not have.
    SGLANG_FLASHINFER_AUTOTUNE_EXTEND = EnvBool(False)
    # Opt-in BF16 GEMM dispatch for measured Cosmos3 GEN shapes on RTX PRO 6000.
    SGLANG_OPT_COSMOS3_SM120_GEMM = EnvBool(False)
    SGLANG_ENABLE_FLUX3_PRIMS_TS_AUTOTUNE = EnvBool(False)
    SGLANG_OPT_FLUX3_PRIMS_TS_TUNING_BUCKETS = EnvTuple(tuple())
    SGLANG_USE_SAGE_ATTENTION_IMPL = EnvStr("")

    # ===================================================================
    # Triton and Torch compilation
    # ===================================================================
    SGLANG_TRITON_DECODE_ATTN_STATIC_KV_SPLITS = EnvBool(False)
    SGLANG_USE_CUSTOM_TRITON_KERNEL_CACHE = EnvBool(False)
    # A-B kill-switch for Work-Centric (Lean) Attention. When True, forces the
    # standard Triton decode kernel even if --enable-lean-attention or the auto-gate
    # would select Lean. Used to isolate the Lean kernel in benchmarks.
    SGLANG_DISABLE_LEAN_ATTENTION = EnvBool(False)
    # Persistent-grid size multiplier for the Lean decode kernel:
    # total_programs = round(device_CU_count * this). Default 1.0 (one CTA per CU), which
    # maximizes KV work-tiles per CTA and minimizes the cross-CTA combine/atomic reduction.
    # Kernel + E2E A/B sweeps found 1.0 beats 2.0 across uniform and ragged configs on both
    # MI300X (gfx942) and MI355X (gfx950) — 2.0 oversubscribed the CUs and regressed high-batch
    # decode. Exposed as a knob (e.g. set 2.0) for grid A/B tuning without a rebuild.
    SGLANG_FORCE_LEAN_GRID_CU_MULT = EnvFloat(1.0)

    # Compact extend-attention query-tile grid (parity with flash-attn's
    # ragged-aware launch). HIP only (ignored elsewhere), and used only when it
    # launches fewer tiles than the legacy grid; 0 turns it off.
    SGLANG_TRITON_COMPACT_EXTEND_ATTENTION = EnvBool(True)
    # Raise if Triton loads a kernel after the engine starts serving. This
    # verifies that startup warmup covers every kernel specialization used at
    # serving time.
    SGLANG_CRASH_ON_TRITON_LOAD_AFTER_READY = EnvBool(False)
    SGLANG_TRITON_SLOW_COMPILE_THRESHOLD_SECS = EnvFloat(1.0)
    SGLANG_TRITON_LOAD_WARNING_THRESHOLD_GB = EnvFloat(1.0)
    # gfx950 MLA decode stage-1: pick the launch geometry and split count per batch.
    # Reorders the fp32 accumulation, so off by default.
    SGLANG_MLA_DECODE_TUNE = EnvBool(False)
    # Native FP8 prefill for exact gfx950 Kimi-K3 zero-prefix and absorbed
    # cached-prefix shapes. Validated at 98% GSM8K accuracy.
    SGLANG_TRITON_FP8_PREFILL_ATTN = EnvBool(True)
    SGLANG_ENABLE_TORCH_COMPILE = EnvBool(False)
    SGLANG_TORCH_COMPILE_MODE = EnvStr("max-autotune-no-cudagraphs")
    SGLANG_TORCH_DYNAMIC_SHAPE = EnvBool(False)
    # torch.compile backend for CPU graphs (defaults to "inductor"; "eager" or "aot_eager" for debugging)
    SGLANG_CPU_GRAPH_COMPILE_BACKEND = EnvStr("inductor")
    SGLANG_TRITON_DECODE_SPLIT_TILE_SIZE = EnvInt(256)

    # ===================================================================
    # Expert parallel load balancing
    # ===================================================================
    SGLANG_EXPERT_LOCATION_UPDATER_LOG_INPUT = EnvBool(False)
    SGLANG_EXPERT_LOCATION_UPDATER_CANARY = EnvBool(False)
    SGLANG_EXPERT_LOCATION_UPDATER_LOG_METRICS = EnvBool(False)
    SGLANG_LOG_EXPERT_LOCATION_METADATA = EnvBool(False)
    SGLANG_EXPERT_DISTRIBUTION_RECORDER_DIR = EnvStr("/tmp")
    SGLANG_EPLB_HEATMAP_COLLECTION_INTERVAL = EnvInt(0)
    # Chunk size for the rebalance expert-weight P2P exchange; set
    # >= num_physical_experts to submit a single batch_isend_irecv.
    SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE = EnvInt(32)
    # Reshuffle experts in the elastic scale finalizer, not the next EPLB tick.
    SGLANG_ENABLE_ELASTIC_SCALE_REBALANCE = EnvBool(True)

    # ===================================================================
    # DeepGEMM
    # ===================================================================
    SGLANG_ENABLE_JIT_DEEPGEMM = EnvBool(True)
    SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_DEEPGEMM = EnvBool(True)
    SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_FALLBACK_VARIANT = EnvBool(False)
    # Debug: cross-check every DeepGEMM matmul against the Triton kernel.
    SGLANG_BATCH_INVARIANT_OPS_ENABLE_MM_COMPARISON_TEST = EnvBool(False)
    SGLANG_SAIL_DEEPGEMM_DENSE = EnvBool(False)
    SGLANG_SAIL_DEEPGEMM_MOE = EnvBool(False)
    # Repack MXFP4 experts into the Marlin layout and run BF16 activations; kept
    # separate from the native W4A4 path.
    SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16 = EnvBool(False)
    # Consume MXFP4 weights and MMA scales directly; mutually exclusive with the
    # Marlin/VALU mode above.
    SGLANG_SAIL_DEEPGEMM_MXFP4_W4A16_MMA = EnvBool(False)
    # Use gather-read for GEMM1 in TP MoE; the physical scatter path stays the default.
    SGLANG_SAIL_DEEPGEMM_MOE_TP_FUSED = EnvBool(False)
    # Let the channel-wise masked DeepGEMM path use the JIT kernel that fuses
    # SiLU+Mul with per-token fp8 quantization; set to 0 to fall back to Triton.
    SGLANG_SAIL_SILU_MUL_MASKED_QUANT_FP8_CHANNEL_CUDA = EnvBool(True)
    SGLANG_DEEPGEMM_STANDARD_LAYOUT = EnvStr("auto")
    SGLANG_DEEPGEMM_MASKED_MEMORY_BUDGET_FRACTION = EnvFloat(0.25)
    # Cap the DeepGEMM masked grouped-GEMM per-expert padded capacity at
    # round_up(max(masked_m), 256) instead of round_up(rank_tokens, 256):
    # shrinks the [num_local_experts, m, *] MoE intermediates ~4x under
    # load imbalance (they otherwise OOM saturated --moe-runner-backend
    # deep_gemm serving).  Costs one D2H sync per MoE layer.
    SGLANG_OPT_DG_MASKED_M_CAP = EnvBool(False)
    # Wide-DP eager prefill uses compact routing storage; masked storage scales
    # with num_local_experts and can OOM on skewed batches.
    SGLANG_OPT_DG_COMPACT_EAGER = EnvBool(False)
    # Drop dp-attention MAX_LEN pad rows from MoE dispatch (StandardDispatcher
    # post-translation topk_ids -> -1): pad rows otherwise run the router on
    # stale hidden values and burn expert compute whose outputs are discarded;
    # colliding pad top-ks also inflate the DeepGEMM masked-GEMM workspace to
    # OOM at saturation.  Capture-safe (reads only global_num_tokens_gpu).
    SGLANG_OPT_MASK_DP_PAD_MOE = EnvBool(False)
    SGLANG_JIT_DEEPGEMM_PRECOMPILE = EnvBool(True)
    SGLANG_JIT_DEEPGEMM_FAST_WARMUP = EnvBool(False)
    SGLANG_IN_DEEPGEMM_PRECOMPILE_STAGE = EnvBool(False)
    # Resolved lazily so it tracks SGLANG_CACHE_DIR, which is defined below.
    SGLANG_DG_CACHE_DIR = EnvStr(lambda: _default_cache_subdir("deep_gemm"))
    SGLANG_DG_USE_NVRTC = EnvBool(False)
    SGLANG_USE_DEEPGEMM_BMM = EnvBool(False)
    SGLANG_DEEPGEMM_SANITY_CHECK = EnvBool(False)
    SGLANG_DEEPGEMM_PDL = EnvBool(True)
    SGLANG_ENABLE_FP8_BLOCK_GEMV = EnvBool(False)
    SGLANG_ENABLE_FUSED_KDA_OUTPUT_QUANT = EnvBool(False)
    SGLANG_PP_PARALLEL_DEEPGEMM_WARMUP = EnvBool(False)

    # ===================================================================
    # Cache directories
    # ===================================================================
    SGLANG_CACHE_DIR = EnvStr(os.path.expanduser("~/.cache/sglang"))
    # Persistent CuTe DSL AOT objects. Resolved lazily so it tracks
    # SGLANG_CACHE_DIR; set to an empty string to keep compilation
    # process-local. Must be trusted: cached objects are loaded into the process.
    SGLANG_CUTE_AOT_CACHE_DIR = EnvStr(lambda: _default_cache_subdir("cute_aot"))

    # ===================================================================
    # Kernel development: JIT build cache, diagnostics and benchmarks
    # ===================================================================
    # Everything here is a developer knob for working ON kernels -- building
    # them, inspecting what the compiler produced, and benchmarking them. Flags
    # that select a kernel in production live with their own feature instead.
    # JIT kernel build cache. None = unset, resolving to ~/.cache/sglang/jit;
    # point it at a persistent mount to share builds across CI jobs.
    SGLANG_JIT_CACHE_DIR = EnvStr(None)
    # The CUDA target of a JIT module whose load_jit names no cuda_arch_policy:
    # "specific" (the local GPU's arch-specific target, e.g. sm_103a) or
    # "family" (its family target, e.g. sm_100f: one build for 10.0 and 10.3).
    SGLANG_JIT_CUDA_ARCH_POLICY = EnvStr("specific")
    # Log, at INFO, which dependency changed whenever a module is rebuilt.
    SGLANG_JIT_CACHE_DEBUG = EnvBool(False)
    # How many builds to keep per module variant. None = unset = keep all, which
    # is what makes reverting an edit an instant hit instead of a rebuild; set
    # it to trade that away for disk (1 keeps only the most recent build).
    SGLANG_JIT_CACHE_KEEP = EnvInt(None)
    # Skip the cache lookup and run the compiler for every module this process
    # loads. The result is still published, so the cost is one rebuild per
    # module, not one per load.
    SGLANG_JIT_FORCE_RECOMPILE = EnvBool(False)
    # Raise instead of compiling when a module misses the cache, so a
    # deployment that expects a pre-seeded cache fails loudly at startup
    # rather than silently eating a cold compile.
    SGLANG_CRASH_ON_JIT_COMPILE = EnvBool(False)
    # Ask the device compiler for per-kernel resource usage (registers, spills,
    # shared memory) and log it at INFO. Changes the build flags, so it compiles
    # into its own cache entry and leaves the normal one alone -- but that entry
    # is a hit on the second run, and a cache hit has nothing to report, so pair
    # this with SGLANG_JIT_FORCE_RECOMPILE to see the report every time.
    SGLANG_JIT_LOG_RESOURCE_USAGE = EnvBool(False)
    # Compile every JIT module with source-line info (nvcc -lineinfo, hipcc
    # -gline-tables-only) for profiler source views. It only adds debug
    # sections, the SASS is unchanged; like the flag above, it gets its own
    # cache entry.
    SGLANG_JIT_ENABLE_LINEINFO = EnvBool(False)
    # In-kernel event tracing (sgl_kernel/debug/trace.cuh), debugging only:
    # "iket" builds every JIT module with NVIDIA IKET placeholders (4-byte
    # records, 30 event names per translation unit), "iket-extended" with
    # 8-byte records; "naive" records %clock cycles into a buffer owned by
    # sglang.kernels.jit.debug.trace, "naive-debug" also detects overwritten
    # records. Like the flags above, it gets its own cache entry.
    SGLANG_JIT_DEBUG_TRACE = EnvStr(None)
    # Drop the GB/s and TFLOPS columns from the benchmark marker's table.
    SGLANG_JIT_BENCHMARK_DISABLE_LOG_BANDWIDTH = EnvBool(False)
    SGLANG_JIT_BENCHMARK_DISABLE_LOG_FLOPS = EnvBool(False)
    # Directory the benchmark marker appends one JSONL record per case to.
    # Unset: no records.
    SGLANG_JIT_BENCHMARK_OUTPUT = EnvStr(None)
    # Run the full `vals` of every parametrize axis even when SGLANG_IS_IN_CI picks `ci_vals`.
    SGLANG_JIT_BENCHMARK_FORCE_FULL = EnvBool(False)
    # Comma-separated case_ids (from the records); when set, only those cases run.
    SGLANG_JIT_BENCHMARK_CASE_FILTER = EnvTuple(tuple())
    # Run kind stamped on the records (nightly / main / pr); default derives from
    # GITHUB_EVENT_NAME, else "local".
    SGLANG_JIT_BENCHMARK_RUN_KIND = EnvStr(None)
    # The hgcc --gpu-architecture target used by JIT builds on SAIL (hgcc
    # cannot read CUDA sources, so they are converted by sailify first).
    # One of: native, all, all-ppu,
    # all-vm, ppu_10, ppu_15, vm_10, vm_15. "native" builds for the local
    # device only, matching how the nvcc path pins -gencode to this GPU.
    SGLANG_SAIL_GPU_ARCH = EnvStr("native")

    # Per-file overrides for packaged MoE LoRA plans, tiles, and base GEMM configs.
    SGLANG_LORA_MOE_CONFIG_DIR = EnvStr(None)
    # Per-file overrides for dense LoRA plan tables.
    SGLANG_LORA_DENSE_CONFIG_DIR = EnvStr(None)
    # Root of the csgmv_configs tuning tables; defaults to the packaged directory.
    SGLANG_LORA_CONFIG_DIR = EnvStr(None)

    # ===================================================================
    # Expert-parallel dispatch and MoE execution
    # ===================================================================
    # Deprecated in favor of '--deepep-dispatcher-output-dtype bf16' but still
    # read by several call sites; do not use in new code.
    SGLANG_DEEPEP_BF16_DISPATCH = EnvBool(False)
    SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK = EnvInt(128)
    # Per-rank buffer capacity, not a model token limit.
    SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK = EnvInt(128)
    # 0 lets ElasticBuffer select its theoretical communication SM/QP counts.
    SGLANG_DEEPEP_V2_NUM_SMS = EnvInt(0)
    SGLANG_DEEPEP_V2_ENABLE_PREFILL_EXPAND = EnvBool(None)
    SGLANG_DEEPEP_LL_COMBINE_SEND_NUM_SMS = EnvInt(32)
    SGLANG_BLACKWELL_OVERLAP_SHARED_EXPERTS_OUTSIDE_SBO = EnvBool(False)
    SGLANG_ENABLE_QWEN_DEEPEP_SHARED_OVERLAP = EnvBool(True)
    # Force dynamic Waterfill with runtime EP all-reduce instead of the default
    # static local-batch path.
    SGLANG_DISABLE_STATIC_WATERFILL = EnvBool(False)
    SGLANG_SAIL_DEEPEP_RECV_HOOK = EnvBool(True)
    # Toggle for MNNVL FABRIC support in SAIL DeepEP.
    SGLANG_SAIL_MNNVL_FABRIC_SUPPORTED = EnvBool(True)
    SGLANG_SAIL_NORMAL_DISPATCH_TIMEOUT = EnvInt(1000)

    # NIXL-EP
    SGLANG_NIXL_EP_BF16_DISPATCH = EnvBool(False)
    # Unset, mooncake sends fp8, which cannot feed a deep_gemm runner on BF16 weights.
    SGLANG_MOONCAKE_EP_BF16_DISPATCH = EnvBool(False)
    SGLANG_NIXL_EP_NUM_MAX_DISPATCH_TOKENS_PER_RANK = EnvInt(128)
    SGLANG_PPLX_NUM_MAX_DISPATCH_TOKENS_PER_RANK = EnvInt(128)
    SGLANG_ENABLE_MOE_DEFERRED_FINALIZE = EnvBool(True)
    # The [M*top_k, hidden] HBM round trip pays only at small M; 0 disables.
    # GLM-5.2 (H=6144): neutral at 192 on B300 TP8, crossover 192-223 on GB300 TP4.
    SGLANG_MOE_DEFERRED_FINALIZE_MAX_TOKENS = EnvInt(192)
    # Let the CuTe DSL fused MoE finalize consume expert-parallel handoffs.
    # Unset follows the NVIDIA runtime master; an explicit value wins.
    SGLANG_OPT_CUTEDSL_EP_DEFERRED_FINALIZE = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # DeepSeek/GLM MoE (deepseek_v2.py): quantize the (dp-gathered) MoE input
    # to per-token-group-128 fp8 ONCE and feed both the fused shared-expert
    # GEMM (cutlass w8a8 linear) and the routed experts' triton fused runner,
    # instead of quantizing the same [T, hidden] tensor twice with different
    # scale layouts. Only engages on CUDA with fp8 block-128 weights, the
    # standard dispatcher, and the triton MoE runner; falls back silently
    # otherwise.
    SGLANG_OPT_MOE_QUANT_ONCE = EnvBool(False)

    # ===================================================================
    # DeepGEMM Mega MoE
    # ===================================================================
    SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK = EnvInt(8192)
    # Blackwell MegaMoE uses a whole-grid software barrier. Keep a small
    # residency margin so every cluster can launch beside other streams.
    SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS = EnvInt(2)
    SGLANG_OPT_DEEPGEMM_MEGA_GATE = EnvBool(False)
    SGLANG_OPT_DEEPGEMM_MEGA_MOE_LOCALIZE = EnvBool(False)
    # Ergo under --moe-a2a-backend megamoe: rows per rank of its symmetric buffer
    # (DeepGEMM rounds up to a multiple of 1920). Larger attention-TP slices, e.g.
    # a 16K prefill chunk over 8 ranks, run as several launches.
    SGLANG_OPT_ERGO_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK = EnvIntWithAlias(
        1920, deprecated_name="SGLANG_ERGO_MEGA_MOE_TOKENS_PER_RANK"
    )
    # Ergo DeepGEMM MegaMoE small-M decode features (docker/ergo/deepgemm/dg-0.2.9
    # patches 0002 / 0003), an OR of: 1 combine in 8 chunks per token with every
    # top-k slot loaded at once (bitwise the same output), 2 last-arriver grid syncs
    # for the combine-ready and output-ready signals, 4 PDL trigger at the combine's
    # start, 16 mailbox dispatch (0003 v5: launches of at most 16
    # rows per rank push their routes and rows into the peers' mailboxes; every
    # rank must launch the same row count, as the Ergo path does). Applies to
    # launches of at most SMALL_M_MAX_ROWS rows per rank; 0 (default) changes
    # nothing. Sets DeepGEMM's DG_MEGA_MOE_SMALL_M / DG_MEGA_MOE_SMALL_M_MAX_TOKENS;
    # a package without 0002 ignores them (warning), one without 0003 rejects 16.
    # Served: 19 = 16 + 3. VR L0, EP8: 3 vs 0 is -3.6 us per MoE layer at 8
    # rows/rank; 19 vs 3 a further -2.3 to -4.3 us at 1-16 rows/rank (dg-0.2.9 README).
    SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M = EnvInt(0)
    SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M_MAX_ROWS = EnvInt(16)
    # GC-MoE-style MegaMoE mechanisms (gcmoe-vr lanes, default 0 = off): DeepGEMM
    # small-M bits ORed into SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M (same row limit, same
    # check against deep_gemm.mega.SMALL_M_FEATURES). 32 = gc_weight_prefetch
    # (dg-0.2.9 patch 0004: the weight TMA warp L2-prefetches its first routed
    # task's next weight k-blocks while the rows are still being dispatched; loads
    # and MMAs unchanged, bitwise the same output). 64 / 256 reserved for the
    # green-context split; 128 = gc_light_output_fence (below).
    SGLANG_OPT_ERGO_GCMOE = EnvInt(0)
    # Per-CTA L2 prefetch budget of bit 32 in 8 KiB units (1-255; 0 = DeepGEMM's
    # default 40 = 320 KiB). Sets DG_MEGA_MOE_GC_PREFETCH_UNITS.
    SGLANG_OPT_ERGO_GCMOE_PREFETCH_UNITS = EnvInt(0)
    # Bit 128 = gc_light_output_fence (patch 0004): the broadcast-y output tail.
    # SGLANG_OPT_ERGO_GCMOE_FENCE_MODE (DG_MEGA_MOE_GC_FENCE_MODE): 1 = one
    # fence.acq_rel.sys per SM before its output-ready arrival instead of
    # fence.sc.sys in every epilogue thread; 2 = LL broadcast: peers get their rows
    # as epoch-tagged LL lines in a 4 MiB region of the MegaMoE buffer and copy them
    # into y themselves (no output fence or output-ready signal; needs bits 1 and 16,
    # else it runs as mode 1); 0 = per-thread fence.acq_rel.sys. Mode 3 (no fence)
    # is a timing diagnosis only and refused here.
    SGLANG_OPT_ERGO_GCMOE_FENCE_MODE = EnvInt(1)
    # Ergo MoE layers on DeepGEMM MegaMoE, decode / target verify with this rank's
    # slice in one launch: the routing front (router, top-k, MegaMoE pre-dispatch
    # quant into the symmetric buffer) on a side stream forked at the MoE input,
    # concurrent with the shared expert, joined right before the MegaMoE launch.
    # Same kernels and inputs, so bit-identical routes and outputs.
    SGLANG_OPT_ERGO_MEGA_MOE_ROUTE_SIDE_STREAM = EnvBool(False)
    # With SGLANG_OPT_ERGO_MEGA_MOE_ROUTE_SIDE_STREAM: CUDA priority of that side stream
    # (0 = the default; negative = higher, clamped to the device's range). The CTA
    # scheduler then dispatches the routing front's kernels (top-k, pre-dispatch) ahead
    # of the shared expert's pending CTAs (its down GEMM, launched early by
    # SGLANG_OPT_ERGO_UP_RELU2_EARLY_TRIGGER), which otherwise hold them back until the
    # up GEMM's CTAs retire. Captured into the CUDA graph's kernel nodes. Same kernels
    # and inputs: bit-identical routes and outputs.
    SGLANG_OPT_ERGO_MEGA_MOE_ROUTE_SIDE_PRIORITY = EnvInt(0)
    # Opt-in: overlap the MegaMoE pre-dispatch with the router top-k. The top-k
    # (route_warp) triggers its PDL dependent right after its own wait, and the
    # pre-dispatch quantizes x (written before the router) and fills the padding
    # rows before its wait; only its topk copy waits for the top-k. Same stores and
    # values (bit-identical buffer); the routing front's chain is ~1.5-2 us a layer
    # shorter where it, not the shared expert, sets the MegaMoE start (GB300 TP8 B1-B4).
    SGLANG_OPT_ERGO_MEGA_MOE_PRE_DISPATCH_OVERLAP = EnvBool(False)

    # ===================================================================
    # Top-k kernels
    # ===================================================================
    SGLANG_OPT_USE_FUSED_HASH_TOPK = EnvBool(True)
    # Opt-in: route DeepSeek-V3 grouped topk through the unified Triton router
    # instead of the flashinfer/AOT grouped kernels. Off by default (flashinfer is
    # the tuned production path); the Triton path is bit-exact on DeepSeek-V3.2 e2e
    # and benchmarks at parity, so this is a consolidation escape hatch, not a perf flip.
    SGLANG_OPT_USE_JIT_KERNEL_GROUPED_TOPK = EnvBool(False)
    SGLANG_OPT_USE_TOPK_V2 = EnvBool(True)
    # Exactness of the top-k v2 kernel, compiled in once per process: 0 fast (an
    # overflowing threshold bin keeps an arbitrary subset; opt-in), 1 exact (values
    # equal torch.topk's; the default on every platform), 2 exact with the same
    # selected set on every run.
    SGLANG_TOPK_V2_MODE = EnvInt(1)
    # DeepSelect bf16 top-k with more rows than any cluster tier runs in one wave:
    # off keeps the one-CTA-per-row kernel, whose time follows the longest row. On
    # runs the cluster tier with the most rows per wave over several waves instead,
    # whose time follows the total row length. It wins on long-tailed row lengths
    # (the DSV4.1 decode indexer at mixed contexts) and loses on uniform long ones.
    # Same values as off; on ties it may pick other columns.
    SGLANG_DEEP_SELECT_MULTIWAVE = EnvBool(False)

    # ===================================================================
    # Kernel selection and fused backends
    # ===================================================================
    # MiniCPM sparse attention developer switches
    SGLANG_MINICPM_FUSE_TOPK = EnvBool(False)
    SGLANG_MINICPM_DENSE_AS_SPARSE = EnvBool(False)
    SGLANG_MINICPM_FORCE_DENSE = EnvBool(False)

    SGLANG_USE_SGL_FA3_KERNEL = EnvBool(True)
    # Opt-in: the launcher reads a local checkpoint into the Linux page cache in the
    # background while the server imports and resolves arguments. Checkpoints over
    # half the free host memory are skipped, so it helps small models; measured on
    # Qwen4-35B only.
    SGLANG_ENABLE_WEIGHT_PAGE_CACHE_PREFETCH = EnvBool(False)
    # Force every sglang.kernels BaseFusedOp onto one backend (a KernelBackend
    # value, e.g. "torch" / "torch_compile" / "triton" / "helion" / "aot"); unset =
    # auto-select by priority. "torch" flips all fused ops to their pure-torch
    # reference implementations for numerical-bug bisection.
    SGLANG_FORCE_FUSED_OP_BACKEND = EnvStr(None)
    # SM120: fuse SiLU-and-mul into unquantized bf16 gate_up GEMMs (quack) through
    # DualGemm, for MLPs built on LlamaMLP or Qwen2MLP.
    SGLANG_USE_QUACK_SWIGLU_GEMM = EnvBool(False)
    USE_TRITON_W8A8_FP8_KERNEL = EnvBool(False)
    SGLANG_MOE_PADDING = EnvBool(False)

    # ===================================================================
    # Logits and log-probability processing
    # ===================================================================
    SGLANG_RETURN_ORIGINAL_LOGPROB = EnvBool(False)
    # Sanitize NaN logits before sampling kernels and log a throttled warning
    # (see sanitize_nan_logits).
    SGLANG_SANITIZE_NAN_LOGITS = EnvBool(False)
    SGLANG_ENABLE_LOGPROB_CHUNK = EnvBool(True)
    SGLANG_LOGPROB_CHUNK_SIZE = EnvInt(2048)
    # Compute input logprobs from logits via per-row logsumexp instead of
    # materializing the full-vocab log-softmax. Escape hatch only; the two
    # paths are mathematically identical.
    SGLANG_ENABLE_FAST_INPUT_LOGPROBS = EnvBool(True)

    # ===================================================================
    # Deterministic inference and all-reduce
    # ===================================================================
    SGLANG_ENABLE_DETERMINISTIC_INFERENCE = EnvBool(False)
    # Use 1-stage all-reduce kernel on AMD (deterministic, fixed accumulation order)
    # If not set: auto (enabled when --enable-deterministic-inference is on)
    # Set to 1: force enable (even without --enable-deterministic-inference)
    # Set to 0: force disable (use default Aiter AR even with --enable-deterministic-inference)
    SGLANG_USE_1STAGE_ALLREDUCE = EnvBool(False)
    # NCCL channel count pinned on CUDA so the all-reduce reduces a token the
    # same way whatever else shares its batch. Raise it to buy back bandwidth
    # on links that can drive more channels.
    SGLANG_DETERMINISTIC_NCCL_NCHANNELS = EnvInt(8)
    # FlashInfer's batch-invariant kernels under the deterministic and
    # batch-invariant modes on SM100/SM103/SM107: the BF16 GEMM, the MXFP8
    # activation quantizer and the dense MXFP8 GEMM. False returns to the
    # previous kernels (DeepGEMM/Triton for BF16; the previous quantizer and the
    # pinned GEMM tactic for MXFP8).
    SGLANG_ENABLE_DETERMINISTIC_FLASHINFER_BI_KERNELS = EnvBool(True)
    # ROCm: only an explicit value is read; unset means on only for single-node
    # gfx1250 SPX TP2/TP4 (_use_custom_all_reduce_v2 in custom_all_reduce.py).
    SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2 = EnvBool(True)
    # FP32 accumulation for chip-to-chip sum reductions
    # (distributed/reduction_policy.py). STRICT (default on): a BF16/
    # FP16 sum handed to NCCL (pynccl or torch.distributed) either runs NVLS
    # (NCCL_NVLS_ENABLE=1 and NCCL_ALGO selecting nvls alone for that function,
    # multimem.ld_reduce .acc::f32) or, with _UPCAST (default on), reduces an FP32
    # copy; else it raises. NCCL ring/tree sum BF16 per hop (__hadd2). 0 restores
    # the earlier behaviour (non-compliant, logged once per path). Every process
    # logs "reduction policy: ..." at start-up. _TRACE counts every reduction per
    # path / dtype / size and logs the table every 30 s.
    SGLANG_REDUCTION_FP32_STRICT = EnvBool(True)
    SGLANG_REDUCTION_NCCL_FP32_UPCAST = EnvBool(True)
    SGLANG_REDUCTION_TRACE = EnvBool(False)
    # Under STRICT: a BF16/FP16 all-reduce above the custom AR v2 cap runs custom
    # AR v2 chunk by chunk (FP32 accumulation) instead of reaching NCCL.
    SGLANG_REDUCTION_CHUNKED_CUSTOM_AR = EnvBool(True)
    # The chunked custom AR also inside CUDA-graph capture
    # on groups whose custom AR v2 stages graph inputs through its pull buffer
    # (multi-node, e.g. VR TP8 verify steps above 1024 rows); off = the FP32
    # copy through NCCL inside graphs.
    SGLANG_REDUCTION_CHUNKED_CUSTOM_AR_GRAPH = EnvBool(True)
    # Ergo block boundaries (models/ergo.py), all off by default.
    # MoE layers: the shared-expert output norm plus the routed sum and the post-FFN
    # norm-blend-norm in one launch (two today); bit-identical (same per-row
    # reductions and roundings).
    SGLANG_OPT_ERGO_FUSE_FFN_OUT_NORMS = EnvBool(False)
    # TP decode and target verify (no DP attention): each layer's two TP all-reduces
    # fused with the norm-blend-norm after them, as one push kernel over the TP group's
    # symmetric workspace (multicast where the plane has it; FP32 rank-order sum
    # rounded to bf16, the custom all-reduce's bits): wo's all-reduce + the
    # post-attention boundary, and (all-reduce EP) the shared + routed all-reduce (no
    # pack kernel) + the MoE output norm and post-FFN boundary. The row norms sum in
    # another order (fp32 residual within ~1 ulp, bf16 next input within a few ulp at
    # rounding ties).
    SGLANG_OPT_ERGO_AR_NORM_FUSION = EnvBool(False)
    # Most rows (decode / verify) that take the fused boundaries: 16 by default (the
    # c1 / c8 tuning); up to 128 (values outside 1..128 clamp). The MoE boundary's
    # 2 * hidden row (32 KiB at hidden 8192) must also fit the push slot, checked per
    # batch: 64 rows on GB300 (2 MiB slot), 128 on VR (4 MiB).
    SGLANG_OPT_ERGO_AR_NORM_FUSION_MAX_TOKENS = EnvInt(16)
    # The attention boundary's 2-shot push from this many rows up (0 = never): each
    # row's owner rank (row % world) sums the ranks' partials in rank order and returns
    # the bf16 sum, so every rank runs the norms on the 1-shot kernel's bits (only the
    # sign of exact zeros may differ, the -0 Lamport remap). Unicast only.
    SGLANG_OPT_ERGO_AR_NORM_TWO_SHOT_MIN_ROWS_ATTN = EnvInt(0)
    # PDL trigger point of the fused boundaries: True triggers the dependent launch
    # right after the push (before the poll and the norms) instead of at the end
    # (1-shot launches; the 2-shot ones take the knob below).
    SGLANG_OPT_ERGO_AR_NORM_TRIGGER_AFTER_PUSH = EnvBool(False)
    # The 2-shot boundaries' PDL trigger right after their first push (partial -> row
    # owner) instead of after the epilogue, so the next GEMM stages its prologue under
    # the exchange. The dependent still waits for the whole grid
    # (griddepcontrol.wait), so only the overlap changes.
    SGLANG_OPT_ERGO_AR_NORM_TWO_SHOT_TRIGGER_AFTER_PUSH = EnvBool(False)
    # The attention boundary's cluster size (CTAs per row) from a row count up,
    # "min_rows:cluster" with cluster 1, 2, 4 or 8 (empty = off: automatic, 8 at hidden
    # 8192): wide verify batches whose cluster-8 grid spills into a second wave take a
    # narrower cluster (VR c56: "96:2"). A size the row does not split into whole warps
    # of at most 1024 threads falls back to automatic.
    SGLANG_OPT_ERGO_AR_NORM_CLUSTER_ATTN_FROM_ROWS = EnvStr("")
    # MegaMoE layers, decode / target verify of 1..160 rows: the shared expert's
    # all-reduce as a split-phase 1-shot push instead of the custom all-reduce between
    # the shared down projection and the router. Right after the down projection a
    # push-only kernel (2 CTAs x 1024 threads, one TPC MegaMoE leaves free:
    # SGLANG_OPT_DEEPGEMM_MEGA_MOE_RESERVED_SMS >= 2, else the split stays off; 20 us
    # start delay, off MegaMoE's dispatch) multicasts this rank's partial into every
    # rank's push slot on a side stream, beside routing and MegaMoE; after MegaMoE one
    # kernel polls the partials, sums them in rank order (fp32, rounded to bf16: the
    # 1-shot all-reduce's bits) and runs the MoE output norm + post-FFN norm-blend-norm,
    # replacing the shared all-reduce and the MoE output norm. Uses the AR-norm lease on
    # the TP group's custom all-reduce workspace (requested also when
    # SGLANG_OPT_ERGO_AR_NORM_FUSION is off). Row norms sum in another order than the
    # Triton norm.
    SGLANG_OPT_ERGO_SHARED_AR_SPLIT_PHASE = EnvBool(False)
    # DFlash / DSpark dense draft layers (models/dflash.py): each o_proj / down_proj
    # TP all-reduce and the residual add + RMSNorm after it as one push kernel
    # (decode-sized blocks, plain pre-norm layers, TP 2/4/8 on CUDA).
    SGLANG_OPT_DFLASH_AR_NORM_FUSION = EnvBool(False)
    # With SGLANG_OPT_DFLASH_AR_NORM_FUSION: the draft's fused boundaries run the 2-shot
    # push (reduce-scatter + all-gather through the push slots) from this many rows,
    # 1-shot below; 0 = always 1-shot (as before). The 2-shot sums each element in the
    # same rank order: same values (only the sign of an exact zero may differ). The
    # generic AR fusion measured GB300 TP8 2-shot from 17 rows (ar_fusion.py).
    SGLANG_OPT_DFLASH_AR_NORM_TWO_SHOT_MIN_ROWS = EnvInt(0)
    # ROCm CustomAllReduceV2 workspace sharing: auto, fabric or posix_fd
    SGLANG_HIP_VMM_HANDLE_TYPE = EnvStr("auto")
    # Default per-direction workspace cap for CustomAllReduceV2; explicit
    # constructor sizes take precedence over this.
    SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB = EnvInt(_k31_gb_best(32 * 1024, 16 * 1024))
    SGLANG_FORCE_CUSTOM_ALL_REDUCE_V2_PULL_SIZE_KB = EnvInt(None)
    SGLANG_FORCE_CUSTOM_ALL_REDUCE_V2_PUSH_SIZE_KB = EnvInt(None)
    # See docs/references/environment_variables.
    SGLANG_ENABLE_PCIE_IPC_ALLREDUCE = EnvBool(False)
    SGLANG_PCIE_IPC_MAX_NUMEL = EnvInt(0)

    # ===================================================================
    # RoPE cache
    # ===================================================================
    SGLANG_SPEC_EXPANSION_SAFETY_FACTOR = EnvInt(2)
    # Tiled fused RoPE + KV-cache write (16 tokens x 8 q heads per program).
    # Only used on gfx1250 (is_gfx1250_supported) for T >= 256, with fp32
    # cos/sin, fp16/bf16/fp32 Q/K and neox layout; a no-op on every other arch.
    # False forces the per-token kernel.
    SGLANG_FUSED_ROPE_KV_TILED = EnvBool(True)
    SGLANG_ROPE_CACHE_FP32 = EnvBool(False)
    SGLANG_ROPE_CACHE_SAFETY_MARGIN = EnvInt(256)
    SGLANG_ROPE_CACHE_ALIGN = EnvInt(128)

    # ===================================================================
    # Speculative decoding
    # ===================================================================
    SGLANG_ENABLE_OVERLAP_PLAN_STREAM = EnvBool(False)
    # Experimental: allow pipeline parallelism x speculative decoding
    # (EAGLE/MTP). Off by default; see the PP+spec RFC for constraints
    # (non-overlap schedule, no DP attention).
    SGLANG_ENABLE_PP_SPEC = EnvBool(False)
    SGLANG_ENABLE_DP_SPEC_PREFILL_COORDINATION = EnvBool(False)
    # Capture the per-replay attention-metadata prep (init_forward_metadata_out_graph)
    # into a small CUDA graph, collapsing its host dispatch cost to one launch.
    # Experimental; auto-falls back to eager if the backend's prep is not capturable.
    SGLANG_ENABLE_METADATA_GLUE_GRAPH = EnvBool(False)
    # Experimental: capture the EAGLE verify's sampling, acceptance and state commit
    # in CUDA graphs (speculative/eagle_post_verify_graphs.py).
    SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # Let an unchanged top-k-1 EAGLE round read the previous round's top-1 and hidden
    # rows where the draft-extend graph left them instead of relaying copies.
    SGLANG_OPT_SPEC_RELAY_IN_PLACE = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # Once the scheduler's event loop starts, serve EnvField reads from a memo
    # (freeze_env_reads). Opt-in: torch.compile traces EnvField.get, so a function
    # compiled before the freeze and called outside graph replay recompiles once at
    # the freeze and again whenever a new variable enters the memo.
    SGLANG_OPT_FREEZE_ENV_READS = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # Runtime optimizations that follow SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.
    # The fused small-field copy gives each field its own blocks and moves aligned fields in 16 B units.
    SGLANG_OPT_SMALL_FIELD_COPY_VECTORIZED = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # Verify input staging, bit-identical: reuse last round's mamba track indices while their
    # inputs are unchanged, and skip the replay-time input_ids / positions copies that the
    # same-stream pre-planned load_batch already made.
    SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # The post-verify graphs' per-round input load as one small_field_copy launch that also
    # reads the injected acceptance length from its pinned host slot (bit-identical); needs
    # SGLANG_ENABLE_EAGLE_POST_VERIFY_CUDA_GRAPH.
    SGLANG_OPT_SPEC_POST_VERIFY_ONE_LAUNCH_LOAD = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # A topk-1 chain against TRT-LLM MHA, which masks the draft window itself, is built
    # with build_chain_tree instead of a full-context tree mask.
    SGLANG_OPT_TRTLLM_MHA_CHAIN_VERIFY = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # A verify whose requests all sample with a finite top-k within the compact limit
    # samples on that support (eagle_sample's compact branch), graphed or eager.
    SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # A sampled verify result (predict, accept_index, num_correct_drafts) is one int32
    # buffer, broadcast to the TP group once.
    SGLANG_OPT_SPEC_PACKED_VERIFY_BCAST = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # The scheduler's per-pass TP syncs (request broadcast size, HiCache ready counts)
    # through a shared-memory table when the group shares a host (shm_tag_exchange.py).
    SGLANG_OPT_SCHEDULER_SHM_SYNC = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # With SGLANG_OPT_SCHEDULER_SHM_SYNC, a group across hosts exchanges per host and only
    # the host leaders meet (HierTagExchange); with two hosts, optionally over one TCP link.
    SGLANG_OPT_SCHEDULER_SHM_SYNC_MULTIHOST = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    SGLANG_OPT_SCHEDULER_SHM_SYNC_LEADER_TCP = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # PD decode optimizations follow the shared switch unless explicitly disabled.
    SGLANG_ENABLE_NV_MEGA_PDDEC_RUNTIME_OPTIMIZATION = EnvBool(True)
    # Reuse the resolved CPU sequence lengths for FlashInfer draft planning,
    # avoiding a second blocking readback after generating the same indptr.
    SGLANG_OPT_FLASHINFER_DRAFT_HOST_INDPTR = EnvBool(False)
    SGLANG_OPT_FLASHINFER_VERIFY_HOST_PLAN = EnvBool(False)
    SGLANG_OPT_FUSED_KDA_VERIFY = EnvBool(False)
    # A/B: keep the DFLASH draft greedy head eager (not folded in-graph).
    SGLANG_DFLASH_EAGER_DRAFT_SAMPLER = EnvBool(False)
    # Kill switch for the DFlash2 fused selection (speculative/dflash_fused_select.py),
    # on by default wherever it is supported.
    SGLANG_DISABLE_DFLASH2_FUSED_SELECT = EnvBool(False)
    # The DFLASH draft KV ring (speculative/dflash_draft_ring.py); resolved at
    # startup to off where it does not fit, unless set explicitly.
    SGLANG_ENABLE_DFLASH_DRAFT_KV_RING = EnvBool(True)
    # DFLASH sampled verify on each row's top-k support, all-gathered from the
    # target's vocab shards instead of the full logits; batches the support
    # cannot reproduce (max top_k > 64, top-p, penalties, ...) keep the dense path.
    SGLANG_OPT_DFLASH_SPARSE_VERIFY = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # Disable the compact-slot SWA window lookup for compact MLA drafts.
    SGLANG_DISABLE_DFLASH_COMPACT_SWA_WINDOW = EnvBool(False)
    # Gather DFLASH candidate top-k in one multicast all-gather.
    SGLANG_OPT_DFLASH_FUSED_CANDIDATE_AG = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_K31_GB_OPTIMIZATION.get
    )
    # Build the DFLASH Mamba commit indices in one kernel on preallocated buffers.
    SGLANG_OPT_DFLASH_COMMIT_METADATA = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_K31_GB_OPTIMIZATION.get
    )
    # Replay the DFLASH aux graph on a side stream over the draft prep.
    SGLANG_OPT_DFLASH_AUX_OVERLAP = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_K31_GB_OPTIMIZATION.get
    )
    # Defer the TP gather of an unsoftcapped target-verify vocab shard. The DFLASH
    # sampled and megakernel accept paths defer it unless this is set to 0.
    SGLANG_OPT_DFLASH_DEFER_PLAIN_GATHER = EnvBool(False)
    # The TP all-gather of decode / verify logits on the NVLink push gather of the TP group's symmetric workspace
    # (NVLinkVocabGather, as SGLANG_OPT_DSPARK_VOCAB_PARALLEL_DRAFT gathers draft logits) instead of the NCCL ring,
    # for logits that fit one push slot (the target model's processors, set up before graph capture). Same values;
    # the push protocol may flip the sign of an exactly-zero logit.
    SGLANG_OPT_LOGITS_NVLINK_GATHER = EnvBool(False)
    # With SGLANG_OPT_LOGITS_NVLINK_GATHER: logits past the push slot (VR c56 verify: 8 rows a request, fp32
    # [rows, 32768] a rank, 1 MB a row) of up to this many rows take a column-placed multicast gather instead of
    # the NCCL ring: every rank multimem-stores its shard into its columns of a symmetric [rows, world * w]
    # output (vocab_gather_cols.cuh), so no [world, rows, w] -> [rows, world * w] transpose copy follows. The ring
    # plus that copy cost 158 / 281 us a target step at 80 / 128 rows (VR, nsys). 0 = off; set it to the
    # largest verify row count (max running requests x verify rows; the symmetric output is rows x 1 MB on Ergo).
    # Same values as the ring (a copy); the output is collective and allocated before graph capture.
    # VR L0 (2 nodes x 4 GPUs, CUDA graph, max over ranks, bitwise equal to NCCL): ring + copy
    # 145 / 178 / 205 / 302 us at 64 / 80 / 96 / 128 rows, this gather 96 / 115 / 135 / 171 (in place 86 / 109 /
    # 117 / 148).
    SGLANG_OPT_LOGITS_NVLINK_GATHER_COLS = EnvInt(0)
    # With _COLS: calls captured into a CUDA graph (the verify / decode graphs) return the symmetric output in
    # place; eager calls (extend, prefill) still copy. A graph's outputs live only until its next replay, and the next
    # write to this output is the next target forward's gather (stream-ordered after this step's readers). VR L0
    # (8 GPUs): the copy is 25-35 us of the 150-190 us gather at 96-128 rows.
    SGLANG_OPT_LOGITS_NVLINK_GATHER_COLS_GRAPH_ALIAS = EnvBool(False)
    # With _COLS_GRAPH_ALIAS: a captured call whose FP32 logits are that in-place gather output returns them as
    # the graph output instead of copying them into the runner's shared next-token logits buffer (same values,
    # same lifetime: both are rewritten by the next target forward). GB300 TP8 Ergo verify: the copy is the
    # target graph's last node, 8 us at 32 rows (33.5 MB) and ~25 us at 96 rows.
    SGLANG_OPT_LOGITS_GRAPH_ALIAS_NO_BUFFER_COPY = EnvBool(False)
    # With _COLS: multi-row logits that fit the column-placed output take it even when they also fit one push slot
    # (GB300 TP8 verify at 8-24 rows, 1-3 MB a rank under SGLANG_OPT_ERGO_AR_NORM_SLOT_KB=4096 or the default slot).
    # The push path stacks the ranks' slices and then needs a transposing [world, rows, w] -> [rows, world * w]
    # copy (5.6 / 9.8 us at 8 / 16 rows); the column gather writes the final layout. Same values (copies).
    SGLANG_OPT_LOGITS_NVLINK_GATHER_COLS_FIRST = EnvBool(False)
    # With _COLS: the target lm_head (a plain bf16 weight, torch.mm with an fp32 output) of a call of at least
    # _MIN_ROWS rows runs as this many column parts of the vocab shard, and each part's column gather runs on a side
    # stream (a _BLOCKS-CTA grid) while the next part's GEMM runs; 0 or 1 = one GEMM, then the gather. The GEMM is
    # bound by the 0.5 GB weight read and the gather by NVLink ingress (~0.55 TB/s with 24 CTAs or 128), so they
    # overlap: GB300 TP8 at B4 x block 8 the head is 85 us and the gather 59 us.
    SGLANG_OPT_LOGITS_LM_HEAD_GATHER_PIPELINE = EnvInt(0)
    SGLANG_OPT_LOGITS_LM_HEAD_GATHER_PIPELINE_BLOCKS = EnvInt(24)
    SGLANG_OPT_LOGITS_LM_HEAD_GATHER_PIPELINE_MIN_ROWS = EnvInt(16)
    # Split the DFLASH draft's context fc across TP by output columns.
    SGLANG_OPT_DFLASH_TP_AUX_FC = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_K31_GB_OPTIMIZATION.get
    )
    # Prefetch the DFLASH draft's small tensors into L2 in its graph.
    SGLANG_OPT_DFLASH_DRAFT_L2_PREFETCH = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_K31_GB_OPTIMIZATION.get
    )
    # Batch DFLASH decode's small device copies into one SM kernel.
    SGLANG_OPT_DFLASH_BATCHED_SMALL_COPY = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_K31_GB_OPTIMIZATION.get
    )
    SGLANG_ENABLE_LILICORR_SAMPLING = EnvBool(False)
    SGLANG_LILICORR_REQUIRE_SAMPLING = EnvBool(False)
    SGLANG_RAGGED_VERIFY_MODE = EnvStr("static")
    SGLANG_TEST_RAGGED_VERIFY_FORCE_UNIFORM_CAPTURE = EnvBool(False)
    # Skip draft_extend while adaptive spec is at steps=0 (drafting disabled).
    # Saves the per-step draft forward, but the draft KV goes stale: an upshift
    # back to steps>0 starts from a cold draft state (low accept until it recovers).
    SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND = EnvBool(False)
    # Which speculative decisions rank 0 broadcasts to its TP group. Comma
    # separated presets ("all", "rng", "init", "off"), or SpecTpSyncSite slugs
    # and numbers, each negatable with a leading "-": "all,-dspark-plan,-dspark-draft".
    # The default syncs only the startup memory probes: ranks compute every per-step
    # decision alike. If TP ranks still diverge or hang, set "all" and report a repro.
    SGLANG_SPEC_TP_SYNC = EnvStr(_k31_gb_best("all,-dflash-accept-greedy", "init"))
    # Kill-switch for the draft-extend cuda graph. Draft extend then always runs
    # eager. Escape hatch for setups where the capture's memory pool costs more
    # than the graph saves (e.g. DeepEP MoE workspace captured at full dispatch
    # capacity).
    SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH = EnvBool(False)

    # ===================================================================
    # Multimodal processing
    # ===================================================================
    SGLANG_VLM_CACHE_SIZE_MB = EnvInt(100)
    # Pinned host MB for copies of the embeddings the VLM cache evicts. 0 = off.
    SGLANG_VLM_HOST_CACHE_SIZE_MB = EnvInt(0)
    SGLANG_IMAGE_MAX_PIXELS = EnvInt(16384 * 28 * 28)
    SGLANG_RESIZE_RESAMPLE = EnvStr("")
    SGLANG_MM_BUFFER_SIZE_MB = EnvInt(0)
    SGLANG_MM_PRECOMPUTE_HASH = EnvBool(False)
    # Read by the Rust preprocessing extension (rust/sglang-mm), not by Python:
    # its CPU pool's thread count. None = unset = min(8, CPU cores).
    SGLANG_MM_RS_THREADS = EnvInt(None)
    # Read by rust/sglang-mm: one request's total media bytes, in MiB.
    # None = unset = 1280; 0 = no total, only the per-source caps.
    SGLANG_MM_RS_MAX_REQUEST_MB = EnvInt(None)
    SGLANG_VIT_ENABLE_CUDA_GRAPH = EnvBool(False)
    # Use the fully-vectorized ViT position-embedding interpolation (no per-image
    # Python loop / CPU<->GPU sync). Bit-exact with the legacy implementation;
    # set False to fall back to the per-image loop.
    SGLANG_VIT_ENABLE_VECTORIZED_POS_EMBED = EnvBool(True)
    SGLANG_MM_SKIP_COMPUTE_HASH = EnvBool(False)
    # Name every media identity of a request in its KV namespace, even those its
    # padded prompt binds; requests then share KV only with identical media lists.
    SGLANG_FORCE_MM_KV_NAMESPACE = EnvBool(False)
    # Supported by Kimi-K2.5 and native diffusion RGB input preprocessing.
    SGLANG_FORCE_CPU_IMAGE_PREPROCESSING = EnvBool(False)
    # For pre-tokenized (list[int]) multimodal prompts,
    # preserve the user's original tokens to avoid retokenization drift.
    SGLANG_MM_AVOID_RETOKENIZE = EnvBool(True)

    # ===================================================================
    # Unlimited-OCR v2
    # ===================================================================
    # Send a split document's next window while the current one decodes.
    SGLANG_ENABLE_UOCR_DOC_PREFETCH = EnvBool(True)
    # GPU memory for early-encoded follow-up pages; past it they encode at prefill.
    SGLANG_UOCR_DOC_PREFETCH_MAX_MB = EnvInt(1024)
    # Stage Unlimited-OCR crops in pinned host memory ahead of the forward.
    SGLANG_ENABLE_UOCR_CROP_PREFETCH = EnvBool(True)
    # Pinned host memory for prefetched crops; past it crops stage inline.
    SGLANG_UOCR_CROP_PREFETCH_MAX_MB = EnvInt(1024)
    # Materialize multimodal SHM segments off the scheduler thread.
    SGLANG_ENABLE_UOCR_ASYNC_SHM_MATERIALIZATION = EnvBool(True)
    # SHM bytes materializing at once; past it a request materializes inline.
    SGLANG_UOCR_ASYNC_SHM_MAX_MB = EnvInt(4096)
    # Send processor-owned model_specific_data tensors (crops) through SHM.
    SGLANG_ENABLE_UOCR_SHM_WRAP_MODEL_DATA = EnvBool(True)

    # ===================================================================
    # Multimodal CUDA IPC transport
    # ===================================================================
    # Reuse the mapping for the already-allocated bounded CUDA IPC pool. This
    # has no effect unless CUDA IPC feature transport is explicitly selected.
    SGLANG_USE_IPC_POOL_HANDLE_CACHE = EnvBool(True)
    SGLANG_MM_FEATURE_CACHE_MB = EnvInt(1 * 1024)
    SGLANG_MM_ITEM_MEM_POOL_RECYCLE_INTERVAL_SEC = EnvFloat(0.05)

    # ===================================================================
    # Mamba state and cache
    # ===================================================================
    SGLANG_MAMBA_CONV_DTYPE = EnvStr("bfloat16")
    SGLANG_MAMBA_SSM_DTYPE = EnvStr(None)
    # Kill-switch for the fused per-slot conv clear/copy kernel (MambaPool);
    # falls back to the per-conv-type Python loop.
    SGLANG_DISABLE_FUSED_MAMBA_SLOT_OPS = EnvBool(False)
    # Opt-in: on the unified radix tree, leave the matched-prefix mamba evictable
    # during decode (it is already COW'd to the request's own slot) and shrink the
    # mamba pool ratio accordingly. Frees one resident slot per running request,
    # raising max_running_requests. Off = original locking + ratio (escape hatch).
    SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK = EnvBool(False)
    # Hybrid-SSM PD decode with --disaggregation-decode-enable-radix-cache: the
    # radix tree keeps FULL KV only, since prefill sends each request's final
    # recurrent state and no tree-held state is ever read. Unset: the model's
    # default (on for Kimi-K3.1); 0 or 1 forces it.
    SGLANG_DECODE_STATE_FREE_RADIX = EnvBool(None)
    # Opt-in: store radix mamba checkpoints only in the hicache host pool.
    # Matched prefixes and donated checkpoints then occupy no GPU mamba slot,
    # so the pool ratio is the live slot plus the ping-pong slots extra-buffer
    # still writes. Requires --enable-hierarchical-cache. Off keeps the
    # donated GPU slot and the previous ratio.
    SGLANG_OPT_MAMBA_HOST_ONLY_CHECKPOINT = EnvBool(False)

    # ===================================================================
    # CUDA graphs and execution buffers
    # ===================================================================
    # Guards CUDA graph executable dedup via cudaGraphExecUpdate.
    SGLANG_ENABLE_CUDA_GRAPH_DEDUP = EnvBool(False)
    SGLANG_MEMORY_SAVER_CUDA_GRAPH = EnvBool(False)
    # Graph-input fill fast paths: skip the padding reset of an unpadded replay and copy
    # one dense integer dtype pair with a single foreach launch.
    SGLANG_OPT_CUDA_GRAPH_FILL_FAST_PATH = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # Reuse wholly-free graph-pool segments for step-local eager allocations.
    SGLANG_ENABLE_GRAPH_POOL_BORROW = EnvBool(False)
    # Mint capture's measured footprint as one span so the graph pool is carved
    # out of a single contiguous region instead of grown segment by segment.
    SGLANG_ENABLE_GRAPH_POOL_PRECARVE = EnvBool(False)
    # Eager forward wraps the ForwardBatch's own tensors instead of copying them
    # into the CUDA graph buffer registry (no per-iter device-to-device copy).
    SGLANG_EAGER_INPUT_NO_COPY = EnvBool(False)
    # Breakable prefill CUDA graphs capture the Triton KDA extend instead of
    # breaking the graph at every KDA layer (layers/attention/linear/
    # kda_prefill_graph.py); this kill-switch restores the eager break.
    SGLANG_DISABLE_KDA_PREFILL_GRAPH_EXTEND = EnvBool(False)
    # Sequences a captured KDA extend bucket accepts; a larger prefill batch on
    # any dp rank runs the step eagerly. Bounds the padded grids and scratch.
    SGLANG_KDA_PREFILL_GRAPH_MAX_SEQS = EnvInt(128)
    # Experimental: breakable prefill CUDA graphs capture the Triton GDN extend
    # instead of breaking at every GDN layer (layers/attention/linear/
    # gdn_prefill_graph.py).
    SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # Sequences a captured GDN extend bucket accepts (at most the request pool); a
    # larger prefill batch runs the step eagerly. Bounds the padded grids and scratch.
    SGLANG_GDN_PREFILL_GRAPH_MAX_SEQS = EnvInt(128)

    # ===================================================================
    # Tokenizer, request state, embeddings, and reasoning controls
    # ===================================================================
    SGLANG_EMBEDDINGS_SPARSE_HEAD = EnvStr(None)
    # Think tokens budget: negative means unlimited, >= 0 caps thinking tokens
    SGLANG_MAX_THINK_TOKENS = EnvInt(-1)
    SGLANG_PATCH_TOKENIZER = EnvBool(True)
    # Group replies by tokenizer worker; disable for per-request delivery.
    SGLANG_BATCH_TOKENIZER_OUTPUTS = EnvBool(True)
    # Encode long rendered chat prompts as chunks on the tokenizers thread pool.
    SGLANG_PARALLEL_PROMPT_ENCODE = EnvBool(True)
    # Shorter prompts use the single-call encode; below this the gain is eaten
    # by rayon dispatch and the id merge.
    SGLANG_PARALLEL_PROMPT_ENCODE_MIN_CHARS = EnvInt(32768)
    # Ergo chat prompt encoder: per-message token cache (message text -> ids),
    # bounded by total cached tokens per process; 0 disables it.
    SGLANG_ERGO_TOKEN_CACHE_MAX_TOKENS = EnvInt(8_000_000)
    SGLANG_REQUEST_STATE_WAIT_TIMEOUT = EnvInt(4)
    SGLANG_DEFAULT_THINKING = EnvBool(False)

    # ===================================================================
    # Encoder pipeline and disaggregation
    # ===================================================================
    SGLANG_ENCODER_GRPC_TIMEOUT_SECS = EnvInt(60)
    # A Rust language worker accepts the encoder an external router selected.
    SGLANG_ENABLE_EXTERNAL_ENCODER_HANDOFF = EnvBool(False)
    # Encoder receiver selection: http|grpc (used by EPD paths).
    SGLANG_ENCODER_MM_RECEIVER_MODE = EnvStr("http")
    SGLANG_ENCODER_RECV_TIMEOUT = EnvFloat(180.0)
    SGLANG_ENCODER_SEND_TIMEOUT = EnvFloat(180.0)
    SGLANG_ENCODER_HTTP_TIMEOUT = EnvFloat(1800.0)
    SGLANG_ENCODER_REQ_TIMEOUT = EnvFloat(180.0)
    SGLANG_ENCODER_DISPATCH_MIN_ITEMS = EnvInt(2)
    SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU = EnvBool(False)
    SGLANG_ENCODER_MAX_BATCH_SIZE = EnvInt(8)
    SGLANG_ENCODER_PREPROC_WORKERS = EnvInt(8)
    SGLANG_ENCODER_MM_LOAD_WORKERS = EnvInt(4)
    # EncoderBootstrapServer health-check tuning.  Interval == 0 disables it.
    SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_INTERVAL = EnvFloat(10.0)
    SGLANG_ENCODER_BOOTSTRAP_HEALTH_CHECK_TIMEOUT = EnvFloat(2.0)
    # Seconds before permanently dropping an unhealthy encoder (0 = keep probing).
    SGLANG_ENCODER_BOOTSTRAP_EVICTED_TTL = EnvFloat(600.0)
    # Persistent receiver-side GPU embedding pool size for mooncake EPD transport.
    # 0 disables (per-request register/deregister). 4096 = 4GB default per TP
    SGLANG_EMBEDDING_POOL_SIZE_MB = EnvInt(4096)
    SGLANG_ENCODER_DP_WORKER_MAX_INFLIGHT = EnvInt(64)

    # ===================================================================
    # Native gRPC server
    # ===================================================================
    # Native gRPC server. SGLANG_GRPC_PORT is the env fallback for the
    # --grpc-port CLI flag; setting either enables the Rust server's native
    # gRPC listener (requires SGLANG_RUST_SERVER).
    SGLANG_GRPC_PORT = EnvInt(None)

    # ===================================================================
    # NUMA and CPU affinity
    # ===================================================================
    SGLANG_SET_CPU_AFFINITY = EnvBool(False)
    SGLANG_DISABLE_THP = EnvBool(False)
    SGLANG_NUMA_BIND_V2 = EnvBool(True)
    SGLANG_AUTO_NUMA_BIND = EnvBool(True)
    SGLANG_CRASH_ON_NUMA_BIND_FAILURE = EnvBool(False)

    # ===================================================================
    # DeepSeek V4
    # ===================================================================

    # Model and Quantization
    # Set False when using FP4-to-FP8 converted DeepSeek V4 checkpoint.
    SGLANG_DSV4_FP4_EXPERTS = EnvBool(True)
    # Set True to dequantize the FP4 experts to FP8 at runtime
    SGLANG_DSV4_FP4_DEQUANT = EnvBool(False)
    # DeepSeek-V4 default when a request carries no reasoning_effort: a
    # deepseek-recipe tier name; unset -> deepseek-recipe's default.
    SGLANG_DSV4_REASONING_EFFORT = EnvStr("")
    # DeepSeek-V4.1 default when a request carries no reasoning_effort: one of
    # a deepseek-recipe tier name or an integer budget in [1, 100]; unset ->
    # deepseek-recipe's default.
    SGLANG_DSV41_REASONING_EFFORT = EnvStr(None)
    # Quantize the SWA fp8 KV cache from bf16-rounded values (matches
    # trainer-side QAT and the DSA-CP path) instead of fp32 registers.
    SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE = EnvBool(False)
    # Decoder SWA bounded replay: eager prefill steps with up to this many tail rows
    # run the tail layers from CUDA graphs (buckets of 128 rows); 0 keeps them eager.
    SGLANG_DSV4_DECODER_TAIL_GRAPH_MAX_ROWS = EnvInt(2048)
    # Prefill-graph shapes of at least this many tokens run the tail from the tail
    # graphs in a break (measured crossover 1536-2048 tokens on GB300 TP4).
    SGLANG_DSV4_DECODER_TAIL_GRAPH_MIN_PREFILL_TOKENS = EnvInt(2048)
    # Paged KV layout of the DeepSeek-V4 family pools: "v4" (584 B/token, every
    # GPU), "v41" (the SM100 FlashMLA V4.1 formats: 528 B fp8 SWA cache, fp8 or
    # fp4 compressed caches), "v41_new" (the same bytes interleaved per token, for
    # FlashMLA's 2026.09.30 kernels) or "auto" (v41 on SM100, v4 elsewhere).
    SGLANG_DSV4_KV_LAYOUT = EnvStr("v4")
    # Compressed-cache layout under "v41": "auto" (fp4 for the fp4-rounded
    # ratio-1 / ratio-2 latents, fp8 for ratios 4 / 128), "fp8" or "fp4" for all.
    SGLANG_DSV4_COMPRESSED_KV_LAYOUT = EnvStr("auto")
    # unified_kv only: split the pool into an fp8 nope pool plus a parallel
    # bf16 rope pool, 640 B/token instead of 1024. The unified pool takes no
    # dtype, so --kv-cache-dtype has no effect there and this switch is the
    # only way to ask; on separate-KV it is the reverse -- --kv-cache-dtype
    # picks the buffer dtype and this switch is inert.
    SGLANG_DSV4_UNIFIED_KV_FP8 = EnvBool(False)
    # ROCm gfx950, DeepSeek-V4 128x128 block-fp8 dense linears: run the GEMM as
    # aiter's e8m0 mxscale bpreshuffle (flydsl) instead of the fp32-scale
    # CK/asm/triton bpreshuffle. The weight bytes are shared; only an e8m0 copy
    # of the (power-of-two) weight scale is added at load, and activations are
    # quantized with power-of-two (ue8m0) scales. Restricted to the (N, K)
    # shapes in SGLANG_DSV4_DENSE_MXSCALE_SHAPES ("N:K,N:K"; empty = built-in
    # whitelist of shapes that win in the microbench, "all" = every shape).
    SGLANG_DSV4_DENSE_MXSCALE = EnvBool(False)
    SGLANG_DSV4_DENSE_MXSCALE_SHAPES = EnvStr("")
    # fp8 unified_kv decode/verify on aiter's FlyDSL v4 nm decode when the
    # installed aiter ships it; 0 keeps the asm kernel.
    SGLANG_DSV4_FLYDSL_DECODE = EnvBool(True)
    # ... which copy: "auto" = aiter's when the installed aiter ships it, else
    # sglang's in-tree copy; "aiter" = aiter's only (asm without it); "intree" =
    # the in-tree copy only.
    # TODO(aiter#5882): remove once ROCm/aiter#5882 is in the aiter pin
    SGLANG_DSV4_FLYDSL_DECODE_SOURCE = EnvStr("auto")
    # ... also with 128 local heads (DP attention). Off: there the asm path
    # below (split plan + HCA persistent, ROCm/aiter#6126) measured the same
    # DP8 DSpark decode step on MI355X without depending on FlyDSL.
    SGLANG_DSV4_FLYDSL_DECODE_H128 = EnvBool(False)
    # fp8 unified_kv asm decode (when FlyDSL is off or absent): pick the KV
    # split count from aiter's v4 nm latency model (ROCm/aiter#6126; ported
    # when aiter predates it) with a constant split_indptr, per stream kind.
    SGLANG_DSV4_FP8_DECODE_SPLIT_MODEL = EnvBool(True)
    # context the HCA split plan is sized for, capped at the server context
    # length (0: the server context length). Sizing for 1M over-splits HCA at
    # AgentX lengths (32k-200k).
    SGLANG_DSV4_FP8_DECODE_SPLIT_CTX = EnvInt(200_000)
    # fp8 unified_kv asm decode: HCA layers with 128 local heads (DP attention)
    # take aiter's persistent mla_decode_fwd_v4_nm_ps (in-kernel split + merge)
    # for MIN_ROWS..32768 rows; needs aiter >= ROCm/aiter#6126.
    SGLANG_DSV4_FP8_HCA_PERSIST = EnvBool(True)
    SGLANG_DSV4_FP8_HCA_PERSIST_MIN_ROWS = EnvInt(15)

    SGLANG_OPT_ENGRAM_EXTEND_HASH = EnvBool(False)
    # Single-pass Mega-mHC prefill. SM100 uses DeepGEMM; gfx950 uses aiter
    # flydsl_mega_mhc (ROCm/aiter#6179). Off by default.
    SGLANG_OPT_DSV41_MEGA_MHC_PREFILL = EnvBool(False)
    # Scheduler-side staging of shared host-table rows on GPUs without ATS
    # (engram_staging.py); pays off for large prefill batches.
    SGLANG_OPT_DSV41_ENGRAM_HOST_STAGING = EnvBool(False)
    # Debug: compare every staged engram layer with the table lookup (one sync a layer).
    SGLANG_DEBUG_ENGRAM_STAGING = EnvBool(False)

    # Kernels and indexer
    SGLANG_OPT_DEEPGEMM_HC_PRENORM = EnvBool(True)
    SGLANG_OPT_USE_TILELANG_MHC_PRE = EnvBool(True)
    SGLANG_OPT_USE_TILELANG_MHC_POST = EnvBool(True)
    SGLANG_OPT_USE_FLASHINFER_MHC = EnvBool(False)
    SGLANG_OPT_FUSE_MHC_POST_PRE = EnvBool(True)
    SGLANG_OPT_USE_TILELANG_INDEXER = EnvBool(False)
    # Shard the ratio-1/2 index sources' dense prefill scores across the
    # attention-TP group and all-gather the selections, instead of every rank
    # scoring every row. Identical to the replicated path under fp32 logits;
    # bf16 logits vary with the tile's row count, so picks near the selection
    # floor can differ there.
    SGLANG_OPT_DSV4_INDEXER_TP_SHARD = EnvBool(False)
    SGLANG_OPT_DSV4_NONPAGED_INDEXER = EnvBool(True)
    # Per-rank local query rows (after DP-attention sharding when enabled),
    # not request ISL.
    SGLANG_OPT_DSV4_NONPAGED_INDEXER_MIN_QUERY_TOKENS = EnvInt(8192)
    SGLANG_OPT_USE_JIT_INDEXER_METADATA = EnvBool(True)
    SGLANG_OPT_USE_ONLINE_COMPRESS = EnvBool(False)
    SGLANG_EXPERIMENTAL_ONLINE_C128_MTP = EnvBool(False)
    SGLANG_DSV4_COMPRESS_STATE_DTYPE = EnvStr("float32")
    # DeepSeek-V4.1 ratio-1/2 index layers: the DeepGEMM fp4 logits kernels store bf16 instead
    # of fp32 (the reference ranks bf16 scores); every consumer of those logits must take bf16.
    # Unset: bf16 on SM100 (with bf16 head weights), fp32 elsewhere.
    SGLANG_OPT_DSV41_BF16_INDEX_LOGITS = EnvBool(None)
    # Use the shared FP8 scorer and ragged top-k for Hopper prefill candidates.
    SGLANG_OPT_DSV41_SM90_DEEPGEMM_PREFILL = EnvBool(False)
    # Prefill index top-k by the sampled-threshold indexers of kernels/ops/attention/dsa/litetopk_prefill
    # (after LiteTopK, https://arxiv.org/abs/2607.11976) instead of dense logits + top-k, on SM100. DSA
    # layers the in-repo kernel does not take (FlashIndexer's 8 heads, MXFP4 index K) use the optional HALOps wheel.
    SGLANG_OPT_USE_PREFILL_LITE_TOPK = EnvBool(False)
    SGLANG_OPT_DSV41_TRITON_PREFILL_SELECTION = EnvBool(False)
    # Raise the per-rank prefill Indexer score tile limit to 2 GiB.
    SGLANG_OPT_DSV41_LARGE_PREFILL_SCORE_BUDGET = EnvBool(False)
    SGLANG_OPT_DSV41_VERIFY_INDEXER_BF16_K_REUSE = EnvBool(False)
    SGLANG_FP8_PAGED_MQA_LOGITS_TORCH = EnvBool(False)
    SGLANG_OPT_FLASHMLA_SPARSE_PREFILL = EnvBool(True)
    # gfx950 DeepSeek-V4.1 prefill: attend with aiter's OPUS sparse kernel over a bf16
    # dequant of the chunk's SWA and compressed history, instead of the decode kernel.
    SGLANG_OPT_HIP_OPUS_SPARSE_PREFILL = EnvBool(False)
    # DSpark draft block on the HIP radix backend: build the attention metadata inside the
    # draft CUDA graph from the raw inputs instead of eagerly before every replay.
    SGLANG_HIP_DSPARK_DRAFT_RAW_METADATA = EnvBool(_default_hip)
    # gfx950 aiter MXFP8 dense route: keep the weight (16, 16)-preshuffled and run aiter's FlyDSL MXFP8
    # GEMM (needs aiter with ROCm/aiter#5896) instead of the Triton group32 GEMM on the plain weight.
    SGLANG_ROCM_MXFP8_AITER_PRESHUFFLE = EnvBool(False)
    # V4.1 low-ratio decode / target-verify indexer: score with aiter's schedule-free row-group
    # FP4 MQA logits kernel, a request's verify rows sharing each key load.
    SGLANG_HIP_FP4_INDEXER_ROWGROUP = EnvBool(_default_hip)
    # V4.1 low-ratio prefill indexer (64-slot pages): score with aiter's OPUS MXFP4 MQA logits
    # kernel (a wave scores several rows of a request on each key tile) instead of the FlyDSL
    # prefill kernel and its schedule; the scale pools are permuted to its layout per layer.
    SGLANG_HIP_FP4_INDEXER_OPUS_PREFILL = EnvBool(False)
    # Debug: also score each OPUS prefill chunk with the FlyDSL kernel and log the max difference
    # (of the row max) and NaN count inside the rows' windows; the top-k still takes OPUS's logits.
    SGLANG_DEBUG_FP4_INDEXER_OPUS = EnvBool(False)
    # V4.1 interleaved aiter_sparse attention, from MIN_TOKENS rows: the query RoPE moves from
    # the K store launch into the attention's q MXFP8 quant (q read once); bit-equal.
    SGLANG_HIP_DSV41_Q_ROPE_QUANT = EnvBool(False)
    SGLANG_HIP_DSV41_Q_ROPE_QUANT_MIN_TOKENS = EnvInt(4096)
    # V4.1 ratio-1 index-K pool in aiter's row-group page-8 layout (8 consecutive 8-slot pages per
    # 64-slot page), so a candidate consumer layer scores only its published blocks.
    SGLANG_HIP_DSV41_INDEX_K_PAGE8 = EnvBool(False)
    # Encoder SWA replay on HIP: fold each hit's replay rows into its extend
    # instead of running a separate replay forward first.
    SGLANG_HIP_FOLD_ENCODER_SWA_REPLAY = EnvBool(True)
    # Encoder SWA replay on HIP: decode and target-verify read and write the
    # per-request SWA ring in place; only prefill/extend stage it in the workspace.
    SGLANG_HIP_REQUEST_WINDOW_DIRECT = EnvBool(True)
    # gfx950 shared-expert SwiGLU + MXFP8 quant (the native / aiter down_proj operand) on the
    # FlyDSL flat-chunk kernel instead of Triton, from MIN_M rows; bit-equal output.
    SGLANG_HIP_SILU_MXFP8_FLYDSL = EnvBool(False)
    SGLANG_HIP_SILU_MXFP8_FLYDSL_MIN_M = EnvInt(0)
    # V4.1 prefill indexer paged top-512, from MIN_ROWS rows of at least MIN_WIDTH scores: aiter's
    # stable one-block radix top-k + a page map instead of top-k v2 (same index set a row, another
    # order). Narrower planes stay on v2, which is faster there.
    SGLANG_HIP_DSV41_RADIX_TOPK = EnvBool(False)
    SGLANG_HIP_DSV41_RADIX_TOPK_MIN_ROWS = EnvInt(2048)
    SGLANG_HIP_DSV41_RADIX_TOPK_MIN_WIDTH = EnvInt(40960)
    # Debug: run both top-k paths on every radix call and log rows whose index sets differ.
    SGLANG_DEBUG_DSV41_RADIX_TOPK = EnvBool(False)

    # cache, GEMM, and distributed
    SGLANG_OPT_FP8_WO_A_GEMM = EnvBool(True)
    # CUDA: fuse inverse RoPE into the UE8M0 FP8 wo_a activation quantization.
    # Off by default; requires the FP8 wo_a path.
    SGLANG_OPT_FP8_WO_A_FUSED_INVROPE = EnvBool(False)
    # ROCm gfx950 TP-only: overlap wo_b's all-reduce with its GEMM through mori
    # cco. Off by default: it reserves a symmetric window outside torch's
    # allocator, so a run that enables it wants a lower --mem-fraction-static.
    # It also substitutes the GEMM, so the output moves. Only where wo_a hands
    # over an Fp8GridActivation -- the gfx950 native mxfp8 route -- do the two
    # quantise identically and agree bit for bit. On --fp8-gemm-backend aiter,
    # which the MI355X recipes pin, wo_b gets a plain bf16 tensor and each path
    # rounds it itself: relative L2 7.5e-3 to 8.2e-3, measured at M=16384 TP4.
    SGLANG_OPT_FUSED_WO_B_AR = EnvBool(False)
    # Send the fused wo_b's all-gather leg as fp8 e4m3 with a per-row scale,
    # halving its bytes. Off by default: it costs accuracy, and that is e4m3's
    # mantissa width rather than a granularity that can be tuned away.
    SGLANG_OPT_FUSED_WO_B_AR_FP8_GATHER = EnvBool(False)
    # Which transport carries the fused wo_b's all-gather leg, "lsa" or "sdma".
    # LSA pulls, so with an fp8 gather it widens on the way in rather than in a
    # second kernel. Only read when the fused path is on.
    SGLANG_OPT_FUSED_WO_B_AR_GATHER_TRANSPORT = EnvStr("lsa")
    # Seconds the fused wo_b's self-test may spend in its device phases. They end
    # in cross-rank barriers with no timeout of their own, so a stack whose SDMA
    # queues exist but never complete wedges every rank there; past this the path
    # is turned off instead. A healthy self-test is well under a second -- the
    # compile already happened in warmup -- so this is a loose upper bound.
    SGLANG_OPT_FUSED_WO_B_AR_SELF_TEST_TIMEOUT_S = EnvFloat(60.0)
    # Debug: log the distribution of M the fused wo_b is offered. M is the token
    # count of one forward, not of one request, so this is the only way to see
    # what the scheduler actually batches.
    SGLANG_OPT_FUSED_WO_B_AR_SHAPE_LOG = EnvBool(False)
    # Debug: run both the fused and the unfused wo_b and log their relative L2.
    SGLANG_DEBUG_FUSED_WO_B_AR = EnvBool(False)
    SGLANG_OPT_BF16_FP32_GEMM_ALGO = EnvStr("cublas")
    SGLANG_OPT_FUSE_WQA_WKV = EnvBool(True)
    # DSpark decode: build the verify window and the draft anchor column in one
    # launch instead of two adds, assign_extend_cache_locs and a copy.
    SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # DSpark folded draft: the draft graph's tail writes [anchor | draft tokens]
    # into the sampler's own buffer, so the step skips its eager concat.
    SGLANG_OPT_DSV41_DSPARK_MID_FOLD = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # DSpark static verify: run the target verify runner's metadata prep through the
    # metadata glue graph where its backend declares the prep host-free.
    SGLANG_OPT_DSV41_TARGET_VERIFY_METADATA_GLUE = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # DSpark static verify: build the target verify metadata on a side stream beside the
    # draft graph (needs the glue switch above).
    SGLANG_OPT_DSV41_TARGET_METADATA_EARLY = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # Decode / verify graph replays whose metadata glue graph is captured skip the
    # replay ForwardBatch view (the graph reads slots and buffers by address).
    SGLANG_OPT_SKIP_GLUED_REPLAY_VIEW = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # Spec decode prep (DFlash family only so far): when a step must allocate KV pages,
    # give every request this many pages of headroom in the same allocation (capped
    # at 8; 0 = off). Skipped when free pages are low and under HiSparse.
    SGLANG_OPT_SPEC_DECODE_HEADROOM_PAGES = EnvInt(2)
    # DSpark static verify: record the post-verify engram history commit in the
    # target-verify CUDA graph (epilogue) instead of launching it after the replay.
    SGLANG_OPT_DSV41_POST_FORWARD_CUDA_GRAPH = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    # DSpark static verify: an all-sampled step (no top-k / top-p) replays its
    # sampling accept and commits as a CUDA graph right after the verify graph.
    SGLANG_OPT_DSV41_SAMPLING_ACCEPT_GRAPH = EnvBool(
        SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get
    )
    SGLANG_OPT_USE_MULTI_STREAM_OVERLAP = EnvBool(True)

    # ===================================================================
    # Inkling
    # ===================================================================
    SGLANG_OPT_USE_FUSED_GATE_TOPK = EnvBool(True)
    # Inside the fused gate: use the CUDA JIT top-k+renorm kernel (v2) instead
    # of the triton kernel when the production Inkling shape applies.
    SGLANG_OPT_USE_GATE_TOPK_JIT = EnvBool(True)
    # Inside the fused gate: replace the cublas gate linear with the
    # expert-per-block GEMV JIT kernel at small token counts (GateGemvMode).
    SGLANG_OPT_GATE_GEMV_MODE = EnvInt(GateGemvMode.PAIR)
    # Capture all multi-layer EAGLE draft-extend steps and the in-graph chain
    # rotation into ONE CUDA graph instead of one captured graph per step.
    SGLANG_ENABLE_SINGLE_CG_DRAFT = EnvBool(True)
    # Draft sampler uses the Gumbel-max trick (argmax(probs / Exp(1))) instead of
    # torch.multinomial, whose device-side validity assert breaks draft-graph replay.
    SGLANG_OPT_USE_GUMBEL_SAMPLE = EnvBool(True)
    # Rejection-sampling draft proposal as one fused kernel (softmax + exponential-race draw on
    # torch's Philox state + greedy argmax). Same distribution as the Gumbel sampler.
    SGLANG_OPT_USE_FUSED_DRAFT_SAMPLE = EnvBool(False)
    # Multi-layer chain-MTP boundary-KV fix: widen the draft-extend window to
    # rewrite rejected-draft KV rows before reuse (acc_len repair; on by default).
    SGLANG_ENABLE_MTP_BOUNDARY_KV_FIX = EnvBool(True)
    SGLANG_OPT_USE_INKLING_MULTI_STREAM_OVERLAP = EnvBool(True)
    SGLANG_OPT_USE_INKLING_SHEARED_BIAS = EnvBool(True)
    # Use feature-stacked GEMMs for the no-LoRA BF16 shared sink. Eligible LoRA
    # serving enables this layout independently of the flag.
    SGLANG_OPT_LINEARIZED_SHARED_SINK = EnvBool(True)
    # Use the autotuned JIT all-reduce, falling back to torch multimem for
    # shapes where it wins.
    SGLANG_OPT_USE_INKLING_CUSTOM_AR = EnvBool(True)
    # Fuse small-batch decode all-reduce, MLP convolution, and attention norm.
    # Requires the custom all-reduce; other shapes use the unfused path.
    SGLANG_OPT_USE_INKLING_FUSED_AR_SCONV_NORM = EnvBool(True)
    # Fuse eligible extend all-reduce, convolution, and cache updates.
    # Supports scattered or full-width state and requires the custom all-reduce.
    SGLANG_OPT_USE_INKLING_FUSED_AR_SCONV = EnvBool(True)
    # Fuse eligible convolution, QK norm, window, and KV-store prologue work.
    # Non-BF16 caches retain the backend KV store.
    SGLANG_OPT_USE_INKLING_FUSED_ATTN_PROLOGUE = EnvBool(True)
    # Override shared-expert selection: true uses grouped GEMM, false uses BMM.
    # When unset, selection follows model, quantization, and LoRA requirements.
    SGLANG_OPT_USE_INKLING_SHARED_FUSED_MOE = EnvBool(True)
    # Fold the MoE shared-expert partials into the custom AR kernels instead
    # of a separate {routed + shared} torch.add per MoE layer; some buckets
    # keep a pre-add during the AR stage-in. torch.add numerics
    # (bit-identical). Requires SGLANG_OPT_USE_INKLING_CUSTOM_AR.
    SGLANG_OPT_USE_INKLING_FUSED_AR_SHARED = EnvBool(True)
    # Fold the conditional long-context log-scaling tau into its producers
    # instead of separate output-sized scale kernels: the fused attn
    # prologue's q path (bit-exact, before MXFP8 quantization there) and the
    # rel_logits projection's r OPERAND (the diagonal scale commutes through
    # the einsum, shrinking the pass by rel_extent/d_rel = 64x; rounding moves
    # before the GEMM). Flag-off keeps the standalone apply_log_scaling_tau
    # on the outputs.
    SGLANG_OPT_USE_INKLING_FUSED_LOG_TAU = EnvBool(True)
    # Dispatch the rel_logits projection around einsum's hidden compaction
    # copy of the strided r operand (a view into the packed qkvr output):
    # zero-copy strided-batched matmul at small t, JIT row-compact + einsum
    # above the band, single-launch tau-folded kernel in the small-t tau
    # band. Bit-identical to the plain einsum; flag-off restores it.
    SGLANG_OPT_USE_INKLING_REL_PROJ_DISPATCH = EnvBool(True)
    # Quantize and store MXFP8 K/V data and scales in one fused kernel.
    SGLANG_OPT_INKLING_MXFP8_FUSED_QUANT_STORE = EnvBool(True)
    # Default reasoning effort in [0.0, 0.99] when omitted by a request.
    # An empty string falls back to the protocol default (0.9); the effort
    # directive is always emitted.
    SGLANG_INKLING_DEFAULT_REASONING_EFFORT = EnvStr("0.9")
    SGLANG_INKLING_RS_MM_PREPROCESS = EnvBool(True)
    # MTP verify attention up to 64 tokens through the split-KV relative-bias
    # decode kernel, all draft tokens of a sequence in one launch; changes the
    # softmax reduction order.
    SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL = EnvBool(False)
    # Decode and MTP verify attention all-reduce through the push all-reduce
    # (rank-order FP32 sum) instead of the multimem one-shot.
    SGLANG_OPT_INKLING2_ATTN_PUSH_ALL_REDUCE = EnvBool(True)
    # EP MoE combine sums each rank's own top-k rows per token, then all-reduces
    # the FP32 token sums.
    SGLANG_OPT_INKLING2_EP_PARTIAL_COMBINE = EnvBool(True)
    # With --moe-a2a-backend megamoe, Inkling2 forwards with fewer tokens (all
    # ranks) keep the routed expert kernels instead of DeepGEMM MegaMoE.
    SGLANG_OPT_INKLING2_MEGA_MOE_MIN_TOKENS = EnvInt(64)
    # Under MegaMoE, prefill computes the MoE input (AttnRes, norm, router) only
    # for the tokens this rank dispatches.
    SGLANG_OPT_INKLING2_MEGA_MOE_LOCAL_INPUT = EnvBool(True)

    # ===================================================================
    # DSA backend (GLM 5 and DeepSeek V3.2)
    # ===================================================================
    SGLANG_DSA_FUSE_TOPK = EnvBool(True)
    SGLANG_DSA_TOPK_FLASHINFER_DETERMINISTIC = EnvBool(False)
    SGLANG_DSA_TOPK_FLASHINFER_TIE_BREAK = EnvStr(None)
    SGLANG_DSA_PREFILL_DENSE_ATTN_KV_LEN_THRESHOLD = EnvInt(2048)
    SGLANG_DSA_HIP_DISABLE_PRESHUFFLE = EnvBool(False)
    SGLANG_DSA_MQA_LOGITS_FREE_MEM_FRACTION = EnvFloat(0.2)
    # Prefill indexer: bf16 instead of fp32 MQA logits, read by a bf16 top-k.
    SGLANG_DSA_INDEXER_BF16_LOGITS = EnvBool(False)
    SGLANG_ENABLE_PCG_DSV2_DUAL_STREAM = EnvBool(False)
    SGLANG_DSA_TOPK_BROADCAST = EnvBool(False)
    # DCP8 decode: the indexer's local top-k, candidate exchange, merge and
    # localization in one kernel (DcpFusedTopK, SM100, multicast).
    SGLANG_ENABLE_DSA_DCP_FUSED_TOPK = EnvBool(False)
    SGLANG_DISABLE_DSA_INDEXER_FUSION = EnvBool(False)
    # HIP analog of CUDA SGLANG_DISABLE_DSA_INDEXER_FUSION (default on).
    # Set 1 for the legacy split writer. Omits Hadamard; pre-quant logits match.
    # Separate from the CUDA flag: that one also packs wk+weights_proj.
    SGLANG_DISABLE_AITER_FUSED_FP8_DSA_INDEXER = EnvBool(False)
    # Opt-in perf path for --dsa-prefill-backend flashmla_sparse_q8: fuse the
    # absorbed q bmm with the nope/rope concat + fp8 cast so q is written
    # directly in fp8 ("born fp8") and the standalone concat-cast kernel
    # disappears.  Not bit-exact vs the default path (same rounding stages,
    # different GEMM accumulation order), hence default OFF until accuracy-
    # gated (oracle + full-set gsm8k).
    SGLANG_ENABLE_DSA_Q8KV8_BORN_FP8_Q = EnvBool(False)
    # Opt-in: run the born-fp8 q-prep (absorbed bmm + concat + fp8 cast,
    # ~173us/layer-call) on alt_stream underneath the DSA indexer — the two
    # chains fork independently from the q_a_layernorm output.  Requires
    # SGLANG_ENABLE_DSA_Q8KV8_BORN_FP8_Q; eager-prefill-only via the born
    # predicate.  Coarse per-layer join keeps the single-slot born-q buffer
    # WAR-safe.
    SGLANG_ENABLE_DSA_Q8KV8_QPREP_OVERLAP = EnvBool(False)
    # Opt-in: fuse the Q8KV8 non-prefix KV prep — cast-concat k/k_rope
    # directly into the persistent fp8 kv buffer and zero the pad band in one
    # Triton kernel (replaces bf16 _cat + copy_ cast + zero_ tail).
    SGLANG_ENABLE_DSA_Q8KV8_KV_CAT_FUSION = EnvBool(False)
    # Q8KV8 born-fp8 q-prep codegen: "auto" = per-K Triton dispatch (default);
    # "cuda" = the hand-written SM90 WGMMA kernel (bitwise identical to the
    # Triton two_dot variant, 1.16-1.38x faster across GLM/DS shapes).
    SGLANG_OPT_Q8KV8_QPREP_VARIANT = EnvStr("auto")

    # ===================================================================
    # Muse Spark
    # ===================================================================
    # Muse Spark Hopper (SM90) kernels; off: the stock paths.
    SGLANG_MUSE_SPARK_HOPPER_KERNELS = EnvBool(True)
    # Fuse the unpooler all-gather into the FFN-boundary norm-residual kernel.
    SGLANG_ENABLE_MUSE_SPARK_AG_NORM_FUSION = EnvBool(True)
    # Muse Spark on MI355X (gfx950): AgentX fast paths, all on by default. Each
    # variable is the off-switch of one optimization; the paths are shape-gated, so
    # they only engage on the Muse Spark shapes they were measured on.
    # aiter attention backend (head_dim 64, GQA 8, page 16, SWA KV pool):
    # extend reuses the page tables / query offsets init_forward_metadata built.
    SGLANG_ROCM_MUSE_REUSE_EXTEND_METADATA = EnvBool(True)
    # target-verify KV lengths once per batch / per graph replay, not per layer.
    SGLANG_ROCM_MUSE_REUSE_VERIFY_LENGTHS = EnvBool(True)
    # FP8 Q (per-tensor dynamic scale) for full-layer extend of >= 256 tokens.
    SGLANG_ROCM_MUSE_EXTEND_FP8_Q = EnvBool(True)
    # That FP8 extend on the gfx950 Gluon kernel (P kept in registers between the two MFMAs) instead of aiter's
    # unified 2D kernel.
    SGLANG_ROCM_MUSE_EXTEND_GLUON = EnvBool(True)
    # Sliding layers on that Gluon kernel too (its 2047-token window variant, FP8 Q), 1.6x the aiter 2D kernel.
    SGLANG_ROCM_MUSE_EXTEND_SWA_GLUON = EnvBool(True)
    # Full-layer FP8 extend on the FlyDSL kernel; =0 keeps the Gluon kernel there.
    SGLANG_ROCM_MUSE_EXTEND_FLYDSL = EnvBool(True)
    # gfx1250: FP8 extend (full and sliding layers) on the Triton port of the Gluon kernel; =0 keeps aiter's
    # unified 2D kernel.
    SGLANG_ROCM_MUSE_GFX1250_EXTEND = EnvBool(True)
    # gfx1250: prefix-free FP8 extends (full and sliding layers) on the FlyDSL m32x8 kernel over this step's K/V
    # gathered from the cache; =0 keeps the Triton kernel.
    SGLANG_ROCM_MUSE_GFX1250_EXTEND_FLY = EnvBool(True)
    # Spec-v2 decode without the per-step seq_lens_cpu D2H (the aiter Muse verify path reads GPU lengths only).
    SGLANG_ROCM_MUSE_SYNC_FREE_VERIFY = EnvBool(True)
    # Target verify: merge the split-KV attention partials inside the output norm-gate kernel (one launch for both).
    SGLANG_ROCM_MUSE_VERIFY_REDUCE_NORM_GATE = EnvBool(True)
    # Target verify full layers on FP8 Q / K MFMA and FP8 P (the prefill FP8 path's numerics); =0 keeps exact BF16.
    SGLANG_ROCM_MUSE_VERIFY_FP8 = EnvBool(True)
    # Target verify full layers on the FlyDSL kernel (exact BF16, 4.75 TB/s at TP4 n8) when flydsl is importable;
    # =0 keeps the Triton pair kernel (SGLANG_ROCM_MUSE_VERIFY_FULL_V2 / _FP8).
    SGLANG_ROCM_MUSE_VERIFY_FLYDSL = EnvBool(True)
    # That FlyDSL full-layer verify with a length-balanced split-KV work list (equal KV chunks per program instead of
    # equal splits per request), from 4 requests at 4 KV heads per rank and 8 at 2.
    SGLANG_ROCM_MUSE_VERIFY_BALANCED = EnvBool(True)
    # Sliding-layer verify on the FlyDSL kernel (fixed splits over the window), from 16 requests at 4 KV heads per
    # rank and 48 at 2; Triton below.
    SGLANG_ROCM_MUSE_VERIFY_SWA_FLYDSL = EnvBool(True)
    # Verify kernels: sliding layers split-KV (<= 8 requests) / GQA-folded
    # (> 8); full layers two-KV-head kernel, else GQA-folded from 8 requests.
    SGLANG_ROCM_MUSE_VERIFY_SWA_SPLITKV = EnvBool(True)
    SGLANG_ROCM_MUSE_VERIFY_SWA_GQA = EnvBool(True)
    SGLANG_ROCM_MUSE_VERIFY_FULL_V2 = EnvBool(True)
    SGLANG_ROCM_MUSE_VERIFY_FULL_GQA = EnvBool(True)
    # Triton extend: DFlash draft block (8 x 8 heads, 1 KV head, HD128) split-KV.
    SGLANG_ROCM_MUSE_DFLASH_SPLITKV = EnvBool(True)
    # DFlash draft grouped conv: kernel projection on the row-major split-K GEMM with its partials summed inside
    # the input conv kernel; the output conv runs inside the next residual add + RMSNorm.
    SGLANG_ROCM_MUSE_DFLASH_FUSED_CONV = EnvBool(True)
    # DFlash draft dense GEMMs up to 128 rows: TP4 QKV / MLP down / gate-up on the row-major split-K GEMM where it
    # is tuned, gate/up from 33 rows on hipBLASLt instead of aiter's tuned table.
    SGLANG_ROCM_MUSE_DFLASH_DENSE = EnvBool(True)
    # DFlash selector candidates under TP: each rank's top-k values and global ids share one FP32 all-gather, and
    # one kernel merges them into the global top-k with the unary-logit transform.
    SGLANG_ROCM_MUSE_DFLASH_FUSED_CANDIDATES = EnvBool(True)
    # Split-K 17..128-row GEMMs (tiled copy or row-major) for the weight shapes the
    # ROCm Muse Spark model registers (O projection, MoE pooler / unpooler, DFlash draft MLP).
    SGLANG_ROCM_MUSE_DENSE_TILED = EnvBool(True)
    # FP8-weight small-M GEMMs (activations quantized in-kernel per row and K group) for the attention QKV / O
    # projections and the MoE unpooler at decode / verify widths; =0 keeps BF16 weights.
    SGLANG_ROCM_MUSE_DENSE_FP8 = EnvBool(True)
    # Prefill widths (plain extend, > 128 rows): the attention QKV / O projections and the MoE pooler / unpooler on
    # those FP8 weight copies through aiter's CK a8w8 GEMM, activations quantized per row by the boundary kernels or
    # one Triton pass; the Ulysses gathered projections are then kept in FP8 only. Needs SGLANG_ROCM_MUSE_DENSE_FP8;
    # =0 keeps BF16 hipBLASLt.
    SGLANG_ROCM_MUSE_PREFILL_DENSE_FP8 = EnvBool(True)
    # Greedy / simulated target verify keeps the logits vocab-sharded: each rank all-gathers its per-row
    # softcapped argmax ([rows, 2]), not the full logits.
    SGLANG_ROCM_MUSE_SHARDED_GREEDY_LOGITS = EnvBool(True)
    # DSpark sampling accept on ROCm: split the vocabulary over CTAs, with the softmax folded in.
    SGLANG_ROCM_DSPARK_SPLIT_ACCEPT = EnvBool(True)
    # ROCm Muse Spark model (sglang.srt.rocm_muse_spark): fused QKV projection /
    # QK norm / RoPE / FP8 cache write, QK norm / RoPE / cache write, unpooler +
    # FFN-boundary fusion, compact A4 verify MoE, a4w4 prefill MoE, sequence-
    # parallel prefill, Ulysses attention, tuned verify-width dense GEMMs, shared
    # and joint router/pooler projections.
    SGLANG_ROCM_MUSE_FUSED_QKV_CACHE = EnvBool(True)
    SGLANG_ROCM_MUSE_QK_ROPE_CACHE = EnvBool(True)
    # Row cap of the fused QK norm / RoPE / cache-write kernel (one program per row and Q head, no limit of its own).
    SGLANG_ROCM_MUSE_QK_ROPE_CACHE_MAX_ROWS = EnvInt(512)
    # Row cap of the joint router + pooler GEMM; above 64 rows only the joint form (BM 128 row-major tile) serves.
    SGLANG_ROCM_MUSE_JOINT_ROUTER_MAX_ROWS = EnvInt(128)
    SGLANG_ROCM_MUSE_FUSED_UNPOOL_BOUNDARY = EnvBool(True)
    SGLANG_ROCM_MUSE_COMPACT_A4_VERIFY = EnvBool(True)
    SGLANG_ROCM_MUSE_A4W4_MOE = EnvBool(True)
    # gfx1250: every Quark MXFP4 expert batch on aiter's A8W4 TDM fused MoE (FP8 activations).
    SGLANG_ROCM_MUSE_GFX1250_A8W4 = EnvBool(True)
    SGLANG_ROCM_MUSE_PREFILL_SP = EnvBool(True)
    SGLANG_ROCM_MUSE_PREFILL_ULYSSES = EnvBool(True)
    # Ulysses keeps the attention output gate on the token shard: the QKV all-to-all carries only q|k|v and the
    # per-head norm-gate runs after the output all-to-all (same kernel, same values); =0 sends the gate along.
    SGLANG_ROCM_MUSE_ULYSSES_LOCAL_GATE = EnvBool(True)
    # Ulysses all-to-alls in row chunks on a side stream, overlapped with the chunks' QKV / O projections
    # (needs SGLANG_ROCM_MUSE_ULYSSES_LOCAL_GATE).
    SGLANG_ROCM_MUSE_ULYSSES_PIPELINE = EnvBool(True)
    # TP4 / TP8 compact A4 verify: one kernel runs the MoE finalize and pushes the all-reduce over xGMI (bitwise the
    # FlyDSL finalize + aiter two-stage all-reduce).
    SGLANG_ROCM_MUSE_FINALIZE_AR_PUSH = EnvBool(True)
    SGLANG_ROCM_MUSE_DENSE_TUNED = EnvBool(True)
    SGLANG_ROCM_MUSE_SHARED_ROUTER_POOLER = EnvBool(True)
    SGLANG_ROCM_MUSE_JOINT_ROUTER_POOLER = EnvBool(True)
    SGLANG_USE_CUSTOM_ROUTER_SUM = EnvBool(False)

    # ===================================================================
    # Ergo MoE: routing and routed-expert kernels
    # ===================================================================
    # The sigmoid router masks the padded rows (ids -1, weights 0) itself when the
    # one-warp / Triton router serves it, instead of a separate mask launch after it.
    SGLANG_ERGO_FUSE_ROUTE_PAD_MASK = EnvBool(False)
    # Ergo MoE router logits of at most 64 rows (decode, target verify) from the bf16
    # router weights with one JIT GEMV launch (exact products, fp32 sums in a fixed
    # order) instead of the cuBLAS bf16 GEMM with fp32 output. Logits differ from the
    # GEMM's in fp32 summation order only. Needs SGLANG_OPT_ERGO_ROUTER_GEMV_FLAT: the
    # clustered build is not in this tree, so without it the GEMM stays.
    SGLANG_OPT_ERGO_ROUTER_GEMV = EnvBool(False)
    # With SGLANG_OPT_ERGO_ROUTER_GEMV: the router GEMV without a thread block cluster
    # (per-CTA partials in a global workspace, the last CTA of an expert tile sums them
    # in slice order) and with shared memory sized for the smallest 8/16/32/64-row
    # bucket that holds the batch. The CTAs fit beside other kernels' CTAs, which the
    # side-stream router needs.
    SGLANG_OPT_ERGO_ROUTER_GEMV_FLAT = EnvBool(False)
    # K slices (of 16) per CTA of that build: 1 = 128 CTAs at 256 experts, 4 = 32 CTAs
    # that each load 4x the weights (same logits). Fewer CTAs leave more SMs to the
    # kernels the side-stream router runs beside.
    SGLANG_OPT_ERGO_ROUTER_GEMV_FLAT_SLICES_PER_CTA = EnvInt(1)
    # That build copies each CTA's weight slab to shared memory with 16-byte cp.async
    # before the PDL wait instead of loading the WMMA fragments from global memory
    # (same fragments, same logits).
    SGLANG_OPT_ERGO_ROUTER_GEMV_FLAT_STAGE_W = EnvBool(False)
    # Ergo MoE layers on the persistent experts kernel (decode / target verify, <= 8
    # rows): the router logits on a side stream forked at the MoE input, concurrent with
    # the shared expert's up / relu2 / down, joined before the experts kernel. Same
    # kernels and logits (bit-identical).
    SGLANG_OPT_ERGO_ROUTER_SIDE_STREAM = EnvBool(False)
    # Ergo MoE layers on the all-reduce EP path (no persistent experts), decode / target
    # verify with the sharded shared expert: the router logits on a side stream forked
    # at the MoE input, concurrent with the shared expert, joined before top-k. Same
    # kernel and inputs (bit-identical).
    SGLANG_OPT_ERGO_ROUTER_SIDE_STREAM_EP = EnvBool(False)
    # With SGLANG_OPT_ERGO_ROUTER_SIDE_STREAM_EP: also run the top-k (sigmoid + bias, the
    # one-warp route kernel) on that side stream right after the logits, so the main
    # stream joins at the routed experts with the routes ready (bit-identical).
    SGLANG_OPT_ERGO_ROUTER_SIDE_STREAM_EP_TOPK = EnvBool(False)
    # Ergo all-reduce EP (flashinfer_mxfp4 expert-sorted rows): the routed-output
    # finalize maps global expert ids to local ones itself (no eager id-map ops), reads
    # only the token's local routes, and with the shared expert's partial sums reduced
    # in the same all-reduce, the shared down projection and the finalize write straight
    # into the all-reduce buffer (no pack kernel). Bit-identical.
    SGLANG_OPT_ERGO_FUSED_MOE_FINALIZE = EnvBool(False)
    # With SGLANG_OPT_ERGO_FUSED_MOE_FINALIZE: launch that finalize with PDL.
    SGLANG_OPT_ERGO_FUSED_MOE_FINALIZE_PDL = EnvBool(False)
    # With SGLANG_OPT_ERGO_FUSED_MOE_FINALIZE: split that finalize's hidden columns over this many programs per
    # token (0/1 = one program per token). Each program still reduces every local route's full row for its rstd
    # (same bits); at c1 (8 tokens) one program per token leaves most SMs idle.
    SGLANG_OPT_ERGO_FUSED_MOE_FINALIZE_COL_SPLITS = EnvInt(0)
    # Ergo under all-reduce EP over 8 ranks on sm_107 (VR) with MXFP4 experts: decode and
    # target-verify steps of at most 8 rows run the routed experts, their output norm, the
    # weighted sum and the all-reduce (with the shared expert's partial) as one persistent
    # launch (layers/moe/ergo_persistent_experts.py). Each rank keeps WINDOWS blocks of 32
    # experts (its own and its ring predecessors') in the kernel's layout besides the
    # regular expert stack: about 1.1 GB per block and MoE layer. Needs
    # SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_FAST (the only build in this tree).
    SGLANG_OPT_ERGO_PERSISTENT_EXPERTS = EnvBool(False)
    SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_WINDOWS = EnvInt(2)
    # The persistent experts kernel's control loop: lane-parallel unit indices, the MMA
    # warp waiting for groups of units and issuing them from one elected lane, a clock64
    # watchdog. Same units, MMAs and results as the regular loop (not in this tree).
    SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_FAST = EnvBool(False)
    # Units of a tile the MMA warp waits for before issuing them (1, 2 or 4).
    SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_FAST_GROUP = EnvInt(4)
    # Units each CTA pulls into L2 ahead of its 8-stage ring on sm_107 (0..248; 0 off).
    SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_L2_AHEAD_SM107 = EnvInt(0)
    # 1: launch the kernel as a programmatic dependent (PDL) of the router GEMV before it
    # (barriers, TMEM and bias set up before its griddepcontrol.wait, dependents triggered
    # once its roles are done, the final units' gains loaded before they wait). 0 off;
    # same results.
    SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_PDL = EnvInt(0)
    # With SGLANG_OPT_ERGO_PERSISTENT_EXPERTS and SGLANG_OPT_ERGO_AR_NORM_FUSION (decode / verify of <= 8 rows): the
    # kernel skips its own exchange and returns this rank's routed partial; the AR_NORM_FUSION push MoE boundary then
    # all-reduces it with the shared expert's partial and runs the norms (one push kernel instead of the kernel's
    # Lamport exchange + the separate norm kernel). Same sums; the norms as the AR_NORM_FUSION MoE boundary.
    SGLANG_OPT_ERGO_PE_PUSH_BOUNDARY = EnvBool(False)
    # with ..._PE_PUSH_BOUNDARY and ..._PERSISTENT_EXPERTS_FAST: the experts kernel ends after its experts (no final
    # units: no y-flag waits, no weighted-sum loads, no routed partial store) and the push MoE boundary's prologue
    # forms the routed partial from the experts' outputs after the experts' grid completes. Same arithmetic and order
    # as the kernel's final units: bit-identical outputs.
    SGLANG_OPT_ERGO_PE_RAW_TAIL = EnvBool(False)

    # ===================================================================
    # MiniMax M3
    # ===================================================================
    SGLANG_OPT_USE_BF16_ROUTER_GEMM = EnvBool(True)
    SGLANG_OPT_USE_MINIMAX_DENSE_SPARSE_DECODE = EnvBool(False)
    SGLANG_DISABLE_MSA = EnvBool(False)
    SGLANG_OPT_USE_MSA_DECODE_UNDER_GRAPH = EnvBool(False)
    # Kill switch for the derived fp8 attention-GEMM mode (m3_fp8_attn_gemm_enabled):
    # forces the pre-fp8 behavior (bf16 indexer + widening sparse path, bf16 q)
    # even when kv_cache_dtype fp8_e4m3 + trtllm_mha + SM100 would activate it.
    SGLANG_DISABLE_M3_FP8_ATTN_GEMM = EnvBool(False)
    # Vision tokens per block in the ViT MLP and projector; <= 0 runs all at once.
    SGLANG_MINIMAX_VIT_TOKEN_BLOCK = EnvInt(32768)
    # MiniMax-M3 sparse decode indexer: single JIT radix-select kernel replaces the 2-stage split-K Triton topk.
    SGLANG_OPT_USE_MINIMAX_DECODE_TOPK_RADIX = EnvBool(True)
    # Fused JIT store (minimax_store_kv_index) of main+index K/V instead of separate
    # set_*_buffer copies; falls back when main/index dtypes differ or non-CUDA.
    SGLANG_OPT_USE_MINIMAX_FUSED_KV_INDEX_STORE = EnvBool(True)
    # MiniMax-M3 MXFP8 MoE experimental fusion toggles (default off; A/B only).
    SGLANG_MINIMAX_M3_FUSED_SWIGLU_MXFP8 = EnvBool(False)
    SGLANG_MINIMAX_M3_FUSED_MOE_COMBINE = EnvBool(False)

    # MiniMax-M3 sparse-attention toggles for ROCm.
    # Share one index top-k across every N sparse layers; 1 (default) disables
    # sharing so every sparse layer computes its own selection. Values > 1 are a
    # lossy opt-in: skip layers attend KV blocks chosen by an earlier layer.
    # Only honored on ROCm gfx95 without two-batch overlap; elsewhere the
    # backend pins 1.
    SGLANG_MINIMAX_M3_INDEX_TOPK_FREQ = EnvInt(1)
    # Opt-in decode indexer context partitioning (gfx950 TP4, SM90 TP4/TP8). Keeps
    # the index cache replicated; gathers Q and exchanges local top-k candidates.
    SGLANG_MINIMAX_M3_INDEXER_CP = EnvBool(False)
    # gfx95: lightning-indexer K cache in fp8_e4m3fn (bf16 q x fp8 k in the scorers);
    # main attention K/V keep kv_cache_dtype.
    SGLANG_OPT_MINIMAX_M3_FP8_INDEX_CACHE = EnvBool(True)
    # Run the sparse prefill main attention through AITER's Gluon paged attention
    # instead of the Triton kernel. Unsupported cases fall back to Triton.
    SGLANG_OPT_USE_MINIMAX_GLUON_PREFILL = EnvBool(True)
    # gfx950 M3.1 main K/V and index-K cache layout: auto (the packed NVFP4 MSA-v1 pool
    # under DSPARK, fp8 otherwise) or fp8 (e4m3) everywhere
    SGLANG_MINIMAX_M3_AMD_KV_FORMAT = EnvStr("auto")
    # gfx950 M3.1 at TP4 sets ROCM_QUICK_REDUCE_QUANTIZATION=INT4 when it is unset, measured
    # faster at equal GSM8K; a level already set (the ROCm images export INT8) stays, and 0
    # leaves an unset level unset
    SGLANG_ENABLE_MINIMAX_M3_AMD_QUICK_REDUCE_INT4 = EnvBool(True)
    # MiniMax M3 NPU prefill MAIN-attention: route the sparse main attention through
    # the native Ascend FA op `torch.ops.npu.npu_fused_infer_attention_score` (FIA)
    # with a per-query CUSTOM block_table
    SGLANG_MINIMAX_NPU_PREFILL_FIA = EnvBool(True)
    # MiniMax-M3 NPU sparse INDEXER (decode + verify topk block selection): route
    # through the native AscendC packed indexer op instead of the Triton indexer.
    SGLANG_MINIMAX_NPU_NATIVE_INDEXER = EnvBool(False)
    # MiniMax-M3 NPU sparse MAIN-attention (decode-main + verify-main): route the
    # sparse main attention through the native AscendC sparse-attention op with the
    # cached block_table override.
    SGLANG_MINIMAX_NPU_NATIVE_ATTN = EnvBool(False)
    # MiniMax-M3 on ROCm force-disables custom all-reduce in its model override
    # when aiter all-reduce fusion is off, except for the checkpoints measured
    # faster with it on gfx950 (quark_mxfp4, the M3.1 NVFP4 and Quark exports; see
    # model_overrides/minimax_m3_hip.py). Set this to opt back in and keep
    # custom/quick all-reduce enabled -- e.g. to run the INT4 quick-reduce path
    # via ROCM_QUICK_REDUCE_QUANTIZATION={INT4,INT6,INT8}.
    SGLANG_M3_ALLOW_CUSTOM_AR = EnvBool(False)

    # ===================================================================
    # Gemma 4
    # ===================================================================
    # Fused TP all-reduce + RMSNorm -> residual add -> RMSNorm -> per-128 FP8
    # quant of the dense layer stack as one NVLS kernel per site, for extend,
    # mixed and decode batches of up to MAX tokens (SM90 with NVLink multicast,
    # block-FP8 weights). MAX also sizes the symmetric buffers; keep it at least
    # the chunked prefill size so every prefill chunk is fused.
    SGLANG_GEMMA4_AR_FUSION = EnvBool(False)
    SGLANG_GEMMA4_AR_FUSION_MAX_TOKENS = EnvInt(8192)

    # ===================================================================
    # Kimi K3
    # ===================================================================
    # MNNVL fused all-reduce (bf16, TP8): zero-copy 1shot multicast-push for
    # small messages and in-place NVLS 2shot on symmetric-memory tensors for
    # large ones, with an optional fused residual add. Covers the KDA o_proj
    # output and the latent|shared MoE reduce; everything else falls back to
    # the regular all-reduce path. Auto-enabled on SM100/SM103/SM107 when
    # CustomAllReduceV2 with multicast is available; set 0/1 to override in
    # either direction. See srt/layers/communication/k3_ar_fusion.py.
    SGLANG_K3_AR_FUSION = EnvBool(SGLANG_ENABLE_NV_MEGA_RUNTIME_K31_GB_OPTIMIZATION.get)
    # K3 SP-MoE fused residual + reduce-scatter and matching all-gather over
    # CustomAllReduceV2's MNNVL push workspace. Auto-probed for checked-in
    # TP4/TP8 GB300 and TP16 GB200/GB300 tuning; set 0/1 to override. See
    # srt/layers/communication/k3_sp_collective.py.
    SGLANG_K3_SP_COLLECTIVE = EnvBool(False)
    # DCP MLA decode: push each peer's head partials straight into its
    # CustomAllReduceV2 push slot and combine by LSE in one kernel, in place of
    # the pack + all-to-all + combine (W_UV-before-reduce path, 128-wide heads).
    # Rows per call up to SGLANG_DCP_PUSH_COMBINE_MAX_ROWS. See
    # kernels/ops/attention/dcp_push_combine.py.
    SGLANG_ENABLE_DCP_PUSH_COMBINE = EnvBool(True)
    SGLANG_DCP_PUSH_COMBINE_MAX_ROWS = EnvInt(_k31_gb_best(1536, 1024))
    # Keep K3's post-MoE residual stream token-sharded between consecutive
    # SP-MoE layers. The next attention-residual aggregation and snapshot
    # bank write run on the local shard, then only the normalized attention
    # input is all-gathered. Works with NCCL or SGLANG_K3_SP_COLLECTIVE.
    SGLANG_K3_SP_ATTN_RES = EnvBool(False)
    # Merge the router gate and routed_expert_down_proj weights so the K3 MoE
    # front reads hidden_states once, and run the top-k plus the bf16 cast in one
    # epilogue kernel. See kernels/ops/moe/moe_front.py. Default on.
    SGLANG_K3_FUSED_FRONT = EnvBool(True)
    # TP-shard the K3 MoE front's router + latent-down rows (KimiK3MoE._front_shard)
    # and the latent up_proj tail above the fused-GEMV range (k3_ar_fusion
    # gemm_ag_up_fits). Online weight updates are rejected while on.
    SGLANG_K3_SHARDED_MOE = EnvBool(True)
    # Use the ROCm radix-4 router for covered K3 top-k workloads.
    SGLANG_K3_RADIX4_TOPK = EnvBool(False)
    SGLANG_KIMI_K3_VIT_CUDA_GRAPH_CACHE_CAPACITY = EnvInt(2)
    SGLANG_KIMI_K3_VIT_CUDA_GRAPH_MIN_HITS = EnvInt(2)
    SGLANG_KIMI_K3_VIT_CUDA_GRAPH_MAX_SEQLEN = EnvInt(6144)

    # ===================================================================
    # ERNIE 5.5
    # ===================================================================
    # Fusions not bit-exact with the eager ops: the input RMSNorm into mhc_pre,
    # and the VHA postmix into the wo_a fp8 quant.
    SGLANG_OPT_ERNIE5_5_FUSE_INEXACT = EnvBool(True)

    # ===================================================================
    # Ergo sequence-parallel extend (layers/communication/ergo_seq_parallel.py)
    # ===================================================================
    # Sequence-parallel extend under attention TP: the fp32 residual stream and
    # its norms stay on each rank's ceil(T / tp) token rows, the attention and
    # shared-expert row-parallel outputs are reduce-scattered onto them instead
    # of all-reduced, the column-parallel inputs are all-gathered from them, and
    # each rank routes its own rows (no routed all-gather; under all-reduce EP
    # the routed partial sums are reduce-scattered). Not bit-exact with the
    # all-reduce path. EXTEND passes of at least ..._MIN_TOKENS tokens only;
    # decode, target verify, mixed batches, DP attention and CUDA graphs are
    # unchanged.
    SGLANG_ERGO_PREFILL_SEQ_PARALLEL = EnvBool(False)
    SGLANG_ERGO_PREFILL_SEQ_PARALLEL_MIN_TOKENS = EnvInt(2048)
    # The sequence-parallel extend above (same MIN_TOKENS) under
    # --moe-a2a-backend megamoe: each rank's MegaMoE launch takes and returns its
    # own rows, with no broadcast of the routed output to every rank. Without it,
    # megamoe extends stay replicated whatever SGLANG_ERGO_PREFILL_SEQ_PARALLEL is.
    SGLANG_ERGO_MEGA_MOE_SEQ_PARALLEL = EnvBool(False)
    # The sequence-parallel extend's reduce-scatters and all-gathers as NVLS
    # multimem kernels on two persistent symmetric buffers (2 x rows x hidden BF16,
    # rows = the largest extend pass) that wo and the down projections write
    # into; NCCL when the attention TP group has no multicast workspace.
    SGLANG_ERGO_SEQ_PARALLEL_MULTIMEM = EnvBool(False)
    # With --enable-shared-experts-attn-tp and one of the sequence-parallel knobs
    # above: every rank also keeps the whole shared expert (2 x hidden x shared
    # intermediate BF16 per MoE layer, 256 MB on Ergo-1) and runs it on its own
    # rows in sequence-parallel extends, which drops the shared expert's
    # all-gather and reduce-scatter. Decode keeps the sharded copy.
    SGLANG_ERGO_PREFILL_REPLICATED_SHARED_EXPERT = EnvBool(False)
    # Head-parallel attention projections in the sequence-parallel extend
    # (Ulysses-style): every rank keeps the whole wqkv and wo (+7/8 x (wqkv +
    # wo) BF16 per layer at TP8, 252 MiB on Ergo-1, 16 GiB over 64 layers) and
    # runs them on its own rows; one Triton kernel stores each rank's piece
    # straight into its peers' symmetric buffers, which moves the heads instead
    # of the all-gather / reduce-scatter of hidden-wide rows (6.4x / 8x fewer
    # bytes). wqkv is bitexact; wo's TP sum becomes the GEMM's own fp32
    # accumulation. "peer" or "" (off).
    SGLANG_OPT_ERGO_SP_HEAD_PARALLEL_ATTN = EnvStr("")
    # Extend embedding without the fp32 all-reduce of [tokens, hidden]: 2 = each
    # rank reads its rows (its sequence-parallel rows, or every row of a
    # replicated extend) from the owning rank's vocab shard over NVLink (the
    # shards move into a symmetric allocation after loading; no collective per
    # pass; bit-identical). 0 = off.
    SGLANG_OPT_ERGO_PREFILL_EMBED_GATHER = EnvInt(0)
    # DSpark prefill: the draft's context fc (5H -> H) + hidden norm on each rank's
    # rows of a sequence-parallel extend, then one NCCL all-gather of the H-wide
    # result, instead of an all-gather of the 5H-wide aux captures and the fc on
    # every token on every rank. 0 = off, 1 = on.
    SGLANG_OPT_ERGO_PREFILL_DRAFT_FC_ROWS = EnvInt(0)
    # In sequence-parallel extends: the MoE output norm (shared-expert norm plus
    # the routed sum) and the post-FFN norm-blend-norm in one launch on each
    # rank's rows (two today); bit-identical (same per-row reductions and
    # roundings).
    SGLANG_OPT_ERGO_PREFILL_FUSE_FFN_OUT_NORMS = EnvBool(False)

    # ===================================================================
    # Symmetric memory
    # ===================================================================
    SGLANG_SYMM_MEM_PREALLOC_GB_SIZE = EnvInt(-1)
    SGLANG_DEBUG_SYMM_MEM = EnvBool(False)

    # Qwen3.5 and GDN
    SGLANG_ENABLE_GDN_DECODE_FUSED_PROJ_CONV = EnvBool(True)
    SGLANG_GDN_REPLAYSSM_VERIFY_NUM_STAGES = EnvInt(2)
    # Run the GDN ReplaySSM target verify in a tcgen05 CUDA kernel on SM100 and
    # SM103; other GPUs and layouts keep the Triton kernel.
    SGLANG_ENABLE_GDN_REPLAYSSM_VERIFY_CUDA = EnvBool(False)

    # ===================================================================
    # Plugin system
    # ===================================================================
    SGLANG_PLATFORM = EnvStr("")
    SGLANG_PLUGINS = EnvStr("")
    # Keep the legacy exact "1" check in sync with the simulator bootstrap.
    SGLANG_USE_CPU_ENGINE = EnvStr("0")
    # Read by the NVIDIA megakernel plugin, not by SGLang: a comma-separated
    # slot list that replaces the plugin's default. Empty runs the stock paths.
    SGLANG_NVIDIA_MEGAKERNEL_SLOTS = EnvTuple(())

    # ===================================================================
    # KV-Canary and Token-Oracle (testing only)
    # ===================================================================
    SGLANG_KV_CANARY_RING_CAPACITY = EnvInt(1024)
    SGLANG_KV_CANARY_ENABLE_INFO = EnvBool(False)
    SGLANG_KV_CANARY_STATS_PRINT_EVERY_N_STEPS = EnvInt(100)
    SGLANG_KV_CANARY_ENABLE_WRITE_INPUT_ASSERT = EnvBool(False)
    SGLANG_KV_CANARY_PERTURB_REQ_TO_TOKEN_PROB = EnvFloat(0.0)
    SGLANG_KV_CANARY_PERTURB_WARMUP_STEPS = EnvInt(50)
    SGLANG_KV_CANARY_PERTURB_REAL_KV_USED_PROB = EnvFloat(0.0)
    SGLANG_KV_CANARY_PERTURB_REAL_KV_UNUSED_CACHE_PROB = EnvFloat(0.0)
    SGLANG_KV_CANARY_PERTURB_REAL_KV_POST_FORWARD_PROB = EnvFloat(0.0)
    SGLANG_KV_CANARY_PERTURB_TARGET_GROUP = EnvStr(None)
    SGLANG_KV_CANARY_PERTURB_NEXT_TOKEN_SWAP_PROB = EnvFloat(0.0)
    SGLANG_KV_CANARY_PERTURB_DETOKENIZER_SWAP_AT_OUTPUT = EnvInt(-1)
    SGLANG_KV_CANARY_ENABLE_TOKEN_ORACLE = EnvBool(False)
    SGLANG_KV_CANARY_ENABLE_VERIFY_TOKEN_ASSERT = EnvBool(False)
    SGLANG_KV_CANARY_SWA_DIVERGENCE_STATS_INTERVAL = EnvInt(0)
    SGLANG_KV_CANARY_ENABLE_MHA_V = EnvBool(False)

    # ===================================================================
    # Rust server
    # ===================================================================
    SGLANG_RUST_SERVER = EnvBool(False)
    # Serve a multimodal model with SGLang's Python processor on the Rust MM
    # workers even when the model has a built-in Rust pipeline.
    SGLANG_FORCE_PYTHON_MM_PROCESSOR = EnvBool(False)
    # Use the native Rust pipeline for supported single-rank audio models.
    SGLANG_ENABLE_EXPERIMENTAL_RUST_AUDIO = EnvBool(False)
    # Build a missing Rust extension from source (auto), require a bundled or
    # cached extension (never), or rebuild the local cache entry (force).
    SGLANG_RUST_BUILD_MODE = EnvStr("auto")
    # Most batched requests one /generate HTTP call may expand into.
    SGLANG_MAX_BATCH_REQS_PER_HTTP_REQ = EnvInt(4096)
    # A request-log line that finds the log writer's buffer full: "wait" holds
    # the request until the sink takes it, as in the Python server; "drop"
    # drops the line (counted in sglang:request_log_dropped_lines_total).
    SGLANG_RUST_REQUEST_LOG_FULL_BUFFER = EnvStr("wait")

    # ===================================================================
    # Ergo attention projection and dense BF16 GEMMs (models/ergo.py)
    # ===================================================================
    # Normalize the q and k heads straight from the strided QKV projection output
    # in one launch (replaces two contiguous copies and two norm launches per
    # attention layer). Bit-identical to the unfused path.
    SGLANG_ERGO_FUSE_QK_NORM = EnvBool(False)
    # Decode and target verify on trtllm_mha: the q/k RMSNorm, RoPE (sliding-window
    # layers) and the K/V cache store (FP8, or the BF16 window sub-pool's BF16) in
    # one launch; Q stays BF16. Bit-identical to the unfused path.
    SGLANG_ERGO_FUSE_QK_NORM_ROPE_KV = EnvBool(False)
    # 1: the fused q/k-norm + RoPE + K/V store Triton kernels and the two block
    # boundary norm kernels (ergo_norm_residual.py) launch with PDL (launch_pdl),
    # wait (griddepcontrol.wait) before their first read and release their
    # dependent right after the wait (early trigger). Same results; 0 = off.
    SGLANG_OPT_ERGO_TRITON_PDL = EnvInt(0)
    # Ergo-1 TP8 on VR (sm_107): FlashInfer cluster / warp split-K for the dense BF16
    # GEMMs of <= 32 decode rows (shared-expert up, wqkv, the dense block's up/down;
    # the DSpark draft's qkv shares wqkv's shape), tactics measured there instead of
    # the TGV / cuBLAS routes. Same math, different fp32 summation order. Needs the
    # cutedsl BF16 GEMM backend (the default on SM10x).
    # EXTEND passes on trtllm_mha (Ergo): the q/k head norm, RoPE (sliding-window
    # layers) and K/V cache store (FP8, or the BF16 SWA window sub-pool) in one
    # token-major launch instead of the norm, RoPE and K/V store launches. 5 (the
    # only build ported): tiles of tokens with the replaced kernels' sum tree written
    # out, bit-identical on VR and ~3x the three-launch chain at 16K tokens; 0 off.
    SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV = EnvInt(0)
    # Tokens per program of that launch (2 is best on VR).
    SGLANG_OPT_ERGO_PREFILL_QK_ROPE_KV_ROWS = EnvInt(2)
    # Decode / target verify (Ergo, SGLANG_ERGO_FUSE_QK_NORM_ROPE_KV): the q/k norm +
    # RoPE + K/V store as the token-major launch above instead of one 4-warp program
    # per head row, from this many token rows up (0 = off; one KV head per rank).
    # Bit-identical. VR L0: the per-row launch is latency-bound once its programs
    # need several waves, 3.34 -> 2.27 us at 208 rows, 5.82 -> 2.42 at 512, 10.70 ->
    # 3.05 at 1008; at <= 144 rows both are ~2 us.
    SGLANG_OPT_ERGO_VERIFY_QK_ROPE_KV_MIN_ROWS = EnvInt(0)
    # Tokens per program of that launch (1 best on VR up to ~900 rows, 2 above).
    SGLANG_OPT_ERGO_VERIFY_QK_ROPE_KV_ROWS = EnvInt(1)
    SGLANG_OPT_ERGO_VR_GEMM_TABLE = EnvBool(False)
    # Ergo-1 TP8 on VR (sm_107), wqkv (and the DSpark draft's qkv, same shape) at 33
    # to SGLANG_OPT_ERGO_VR_QKV_WIDE_SPLITK_MAX_M decode / verify rows: the cluster
    # split-K GEMM (split partials reduced in-kernel over DSMEM, weights loaded before
    # the PDL wait) instead of cuBLAS's split-K tile and its separate splitKreduce
    # launch. Same math, another fp32 summation order (not bitwise to cuBLAS).
    SGLANG_OPT_ERGO_VR_QKV_WIDE_SPLITK = EnvBool(False)
    # Largest row count the knob above serves (33..128). Above 64 rows cuBLAS measured
    # faster on VR, so the default keeps them on cuBLAS.
    SGLANG_OPT_ERGO_VR_QKV_WIDE_SPLITK_MAX_M = EnvInt(64)
    # With SGLANG_ERGO_FUSE_QK_NORM_ROPE_KV and SGLANG_OPT_ERGO_VR_GEMM_TABLE on VR
    # (sm_107), decode / verify of 8 or 16 rows: the attention QKV projection runs
    # as a warp split-K GEMM launched in clusters of one head whose epilogue gathers
    # each head's rows over DSMEM and runs the q/k RMSNorm, RoPE and K/V cache store
    # of `_fused_qk_rmsnorm_rope_kv_kernel` op for op (same Q and cache bytes); the
    # separate launch goes away. Elsewhere a no-op.
    # The Ergo MoE shared expert's relu2(up(x)) as one GEMM with the squared ReLU in
    # its epilogue (bf16 round, max(x, 0)^2 in fp32, bf16 round: the separate
    # activation kernel's bits) instead of a separate activation launch. Tuned
    # tactics for sm_107 (VR) with SGLANG_OPT_ERGO_VR_GEMM_TABLE, where the epilogue
    # runs in that table's cluster split-K kernel (same split_k, same bits) for the
    # TP8 shared-expert up at <= 16 rows (models/ergo.py); elsewhere a no-op.
    SGLANG_OPT_ERGO_UP_RELU2_EPILOGUE = EnvBool(False)
    # With SGLANG_OPT_ERGO_UP_RELU2_EPILOGUE, the shared expert's up+relu2 kernel
    # would trigger its PDL dependent (the shared down GEMM) at its start: warp
    # split-K (sm_103) tactics only, so a no-op on VR (sm_107), whose rows are
    # cluster split-K (which keeps its trigger at exit). Kept so the configs that
    # set it resolve; no VR code path reads it.
    SGLANG_OPT_ERGO_UP_RELU2_EARLY_TRIGGER = EnvBool(False)
    SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE = EnvBool(False)
    # With SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE, the QKV GEMM triggers its PDL dependents
    # (the attention) when its main loop ends instead of at its exit. Every such
    # dependent reads Q and the K/V cache only after its griddepcontrol.wait, which
    # waits for the QKV grid to complete: same bits.
    SGLANG_OPT_ERGO_QKV_GEMM_EARLY_TRIGGER = EnvBool(False)
    # With SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE: also a tactic for the TP4 / TEP4
    # per-rank wqkv (16 q + 2 k + 2 v heads of 128, hidden 8192: n 2560) at m <= 8.
    # Off keeps the table TP8-only.
    SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE_TP4 = EnvBool(False)
    # With SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE on VR (sm_107): the last m (verify rows) that
    # take the fused QKV epilogue at TP8. 16 (default) keeps the table (m 8 and 16:
    # DSpark block 7, 1-2 requests). 17..32 also run m 17..max (3-4 requests) through it
    # with the m-16 tactic (same compiled kernel, more token tiles) instead of the plain
    # GEMM + the separate q/k norm / RoPE / K/V kernel. Not the plain path's bits at
    # those m (other GEMM tactic): BF16-class Q / K / V, gate before use. Capped at 32,
    # the warp split-K kernel's largest m.
    SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE_MAX_M = EnvInt(16)

    # ===================================================================
    # Weight Cache Daemon
    # ===================================================================
    # Paths the daemon and the engine ranks it serves must agree on. Both are
    # format templates and must keep the {device_uuid} placeholder: each daemon
    # is keyed by the physical GPU it runs on, so a GPU-independent path would
    # let one job's client discover another job's daemon.
    SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE = EnvStr(
        "/tmp/sglang_weight_cache_{device_uuid}.sock"
    )
    SGLANG_WEIGHT_CACHE_READY_TEMPLATE = EnvStr(
        "/tmp/sglang_weight_cache_{device_uuid}.ready"
    )


envs = Envs()
EnvField._allow_set_name = False


def _registered_fields() -> Iterator[EnvField]:
    return (value for value in vars(Envs).values() if isinstance(value, EnvField))


def exportable_env_vars() -> dict[str, str]:
    return {
        field.name: _exportable_value(os.environ[field.name])
        for field in sorted(_registered_fields(), key=lambda field: field.name)
        if not field.secret and field.name in os.environ
    }


def validate_env_values() -> None:
    """Parse every registered variable that is set, so a malformed value stops
    startup instead of failing at its first read, which may be mid-serving."""
    for field in _registered_fields():
        if field.is_set():
            field.get()


def _exportable_value(value: str) -> str:
    try:
        value.encode()
    except UnicodeEncodeError:
        return (
            _NON_UTF8_PREFIX
            + base64.b64encode(value.encode(errors="surrogateescape")).decode()
        )
    return value


class _DeprecatedEnv:
    """One deprecated env var: warn if it is set, and optionally forward its
    (possibly transformed) value to a replacement env var."""

    def __init__(
        self,
        replacement: Optional[str] = None,
        transform: Optional[Callable[[str], str]] = None,
        note: Optional[str] = None,
    ):
        self.replacement = replacement
        self.transform = transform
        self.note = note

    def apply(self, old_name: str):
        if old_name not in os.environ:
            return
        message = f"Environment variable {old_name} is deprecated."
        if self.replacement is not None:
            message += f" Please use {self.replacement} instead."
        if self.note is not None:
            message += f" {self.note}"
        warnings.warn(message)
        if self.replacement is not None:
            value = os.environ[old_name]
            if self.transform is not None:
                value = self.transform(value)
            os.environ[self.replacement] = value


# The single registry for deprecated environment variables, processed once at
# import by _handle_deprecated_envs(). Add new deprecations here instead of
# ad-hoc warnings. For a rename where the old name must keep working through a
# descriptor, use EnvBoolWithAlias / EnvIntWithAlias instead. Once the
# deprecation period ends, move the entry to REMOVED_ENVS.
_DEPRECATED_ENVS: Dict[str, _DeprecatedEnv] = {
    "SGLANG_GRPC_WORKER_THREADS": _DeprecatedEnv(
        note="The Python gRPC bridge was removed; the Rust server sizes its own "
        "thread pools."
    ),
    "SGLANG_ENABLE_DELAY_SAMPLE": _DeprecatedEnv(
        note="Delayed sampling was removed; it has no replacement."
    ),
    "SGLANG_DISAGGREGATION_PAGE_MOVE_WAIT_TIMEOUT": _DeprecatedEnv(
        note="A unified-memory page move waits for its transfers' own timeouts; "
        "it has no deadline of its own."
    ),
}


def _handle_deprecated_envs():
    for old_name, deprecation in _DEPRECATED_ENVS.items():
        deprecation.apply(old_name)


# Environment variables that no longer work, each with what to do instead.
# Server startup stops when one is set (`validate_removed_options`), and also when
# a legacy `SGL_<X>` is set for a registered `SGLANG_<X>`.
REMOVED_ENVS: Dict[str, str] = {
    # Replaced by CLI flags.
    "SGLANG_FLASHINFER_MNNVL_CUTEDSL_AR_FUSION": "pass "
    "--flashinfer-allreduce-fusion-backend cutedsl",
    "SGLANG_SCHEDULER_DECREASE_PREFILL_IDLE": "pass --enable-prefill-delayer",
    "SGLANG_PREFILL_DELAYER_MAX_DELAY_PASSES": "pass "
    "--prefill-delayer-max-delay-passes",
    "SGLANG_PREFILL_DELAYER_TOKEN_USAGE_LOW_WATERMARK": "pass "
    "--prefill-delayer-token-usage-low-watermark",
    "SGLANG_ROCM_OPT_DSPARK_FP8_LM_HEAD": "pass --speculative-dspark-lm-head-dtype fp8",
    "SGLANG_USE_CUDA_IPC_TRANSPORT": "pass --mm-feature-transport cuda_ipc (or cpu)",
    "SGLANG_ENABLE_DSV41_ENGRAM_HOST_TABLE": """pass --engram-config '{"placement": "cpu"}'""",
    "SGLANG_DSV41_ENGRAM_HOST_TABLE_LAYOUT": """pass --engram-config '{"placement": "cpu"}', """
    """adding "replication": "per_node" for the shared layout""",
    "SGLANG_OPT_DSV41_ENGRAM_PEER_SHARDS": """pass --engram-config '{"lookup": "peer_read"}'""",
    "SGLANG_DISAGGREGATION_SAMPLING_MASK_MAX_TOKENS": "to enable sampling masks "
    "for disaggregated serving, set SGLANG_ENABLE_DISAGG_SAMPLING_MASK=1 and use "
    "the same positive --sampling-mask-max-tokens value on both prefill and "
    "decode servers",
    # Removed without replacement.
    "SGLANG_ENABLE_CP_V2": "strategy-based prefill context parallelism is now "
    "the only generic implementation; unset it",
    "SGLANG_TRACE_QWEN35_FINAL_NORM": "it had no effect; unset it",
    "SGLANG_OPT_SM120_MTP_ROUTER_TOP22": "the default MoE router is faster for "
    "this shape; unset it",
    "SGLANG_DSPARK_FAST_SAMPLING": "DSpark draft sampling always uses "
    "Gumbel-max; unset it",
    "SGLANG_DSPARK_FOLDED_SAMPLING": "a folded DSpark draft proposal samples; "
    "set SGLANG_DSPARK_USE_GREEDY_DRAFT=1 for an argmax-only draft, or "
    "SGLANG_DSPARK_FOLDED_PROPOSAL=0 to keep the proposal out of the graph",
    "SGLANG_USE_SGL_XPU": "Intel XPU always uses the sgl-kernel MoE kernels; "
    "pass --moe-runner-backend triton for the Triton path",
    # Renamed.
    "SGLANG_DISABLE_CONSECUTIVE_PREFILL_OVERLAP": "use SGLANG_DISABLE_OVERLAP_AFTER_PREFILL",
    "SGLANG_OPT_SWA_RELEASE_LEAF_LOCK_AFTER_WINDOW": "use SGLANG_OPT_RELEASE_PREFILL_SWA",
    "SYNC_TOKEN_IDS_ACROSS_TP": "use SGLANG_SYNC_TOKEN_IDS_ACROSS_TP",
    "SGLANG_K31_DECODE_MOE": "use SGLANG_USE_CUDA_MXFP4_DECODE_MOE",
    "SGLANG_ROCM_K3_KDA_FUSED_BACKEND": "use SGLANG_USE_HIP_K3_KDA_FUSED_BACKEND",
    "SGLANG_K3_FLYDSL_SOURCE": "use SGLANG_USE_HIP_K3_FLYDSL_SOURCE",
    "SGLANG_AITER_MLA_DCP_DECODE_BACKEND": "use SGLANG_AITER_MLA_DECODE_BACKEND",
    "SGLANG_EPLB_ROCM_P2P_BATCH_CHUNK_SIZE": "use SGLANG_EPLB_P2P_BATCH_CHUNK_SIZE",
    "SGLANG_Q35MF_BK_VEC_COPY": "use SGLANG_OPT_SMALL_FIELD_COPY_VECTORIZED",
    "SGLANG_Q35MF_MKH_N3B": "use SGLANG_OPT_SPEC_VERIFY_REUSE_STAGED_INPUTS",
    "SGLANG_Q35MF_MKH_N3C": "use SGLANG_OPT_SPEC_POST_VERIFY_ONE_LAUNCH_LOAD",
    "SGLANG_Q35MF_EDGE_CHAIN_TREE": "use SGLANG_OPT_TRTLLM_MHA_CHAIN_VERIFY",
    "SGLANG_Q35MF_EDGE_SPARSE_VERIFY_SAMPLING": "use SGLANG_OPT_SPEC_COMPACT_VERIFY_SAMPLING",
    "SGLANG_Q35MF_EDGE_PACKED_VERIFY_BCAST": "use SGLANG_OPT_SPEC_PACKED_VERIFY_BCAST",
    "SGLANG_Q35MF_EDGE_SHM_SYNC": "use SGLANG_OPT_SCHEDULER_SHM_SYNC",
    "SGLANG_Q35MF_EDGE_SHM_SYNC_MULTIHOST": "use SGLANG_OPT_SCHEDULER_SHM_SYNC_MULTIHOST",
    "SGLANG_Q35MF_EDGE_MULTIHOST_TCP": "use SGLANG_OPT_SCHEDULER_SHM_SYNC_LEADER_TCP",
    "SGLANG_USE_TRITON_ROUTER_SUM": "use SGLANG_USE_CUSTOM_ROUTER_SUM",
    "SGL_DSA_TOPK_ROW_SPLIT": "use SGLANG_DSA_TOPK_ROW_SPLIT",
}


def third_party_cache_defaults() -> Dict[str, str]:
    base = os.path.expanduser(envs.SGLANG_CACHE_DIR.get())
    return {
        "TRITON_CACHE_DIR": os.path.join(base, "triton"),
        "TORCHINDUCTOR_CACHE_DIR": os.path.join(base, "inductor"),
        "CUDA_CACHE_PATH": os.path.join(base, "nv"),
        # TileLang compiles the DeepSeek-V4 MHC prenorm kernels; left at its own
        # default the burst is invisible to anyone warming, mounting or baking
        # SGLANG_CACHE_DIR, and gets paid again on every cold container.
        "TILELANG_CACHE_DIR": os.path.join(base, "tilelang"),
        "HUMMING_CACHE_DIR": os.path.join(base, "humming", "cache"),
        "HUMMING_TMP_DIR": os.path.join(base, "humming", "tmp"),
        # FlashInfer appends ".cache/flashinfer" to this base itself, so this
        # is the base dir rather than the final cache dir.
        "FLASHINFER_WORKSPACE_BASE": base,
    }


def redirect_third_party_caches():
    """Point third-party JIT caches at SGLANG_CACHE_DIR, so a run's compiled
    kernels can be cleaned, warmed or volume-mounted as one directory.

    Must be called early. The redirect silently does nothing if either of
    these has already happened:

    - FlashInfer was imported. It resolves its workspace at import time.
    - Inductor made its first ``cache_dir()`` call. That call setdefaults
      TORCHINDUCTOR_CACHE_DIR itself.
    - Humming resolved its cache or temporary directory for the first time.
    """
    for key, value in third_party_cache_defaults().items():
        os.environ.setdefault(key, value)


_handle_deprecated_envs()

# Trigger auto-injection of CUDA coredump env vars when SGLANG_CUDA_COREDUMP=1.
# Best-effort; for strict guarantees, set CUDA_* env vars in the shell before
# launching Python. Imported conditionally to keep the default import of this
# module free of non-stdlib side effects.
if envs.SGLANG_CUDA_COREDUMP.get():
    import sglang.srt.debug_utils.cuda_coredump  # noqa: F401, E402  # isort: skip


def disable_thp_if_requested() -> None:
    """prctl(PR_SET_THP_DISABLE) when SGLANG_DISABLE_THP is set; no torch import.

    Runs at import time, below. sglang/__init__.py imports this module first,
    so the call happens in the launcher before it starts any process, and
    PR_SET_THP_DISABLE is inherited across fork and exec: the DP controller,
    schedulers and detokenizer all get THP off too. Setting it only in the
    scheduler left the launcher and the DP controller with khugepaged-collapsed
    huge pages, and on GB300 a node whose processes hold them reads pinned host
    memory several times slower from every GPU, which stalls host-memory-heavy
    paths such as HiSparse decode.
    """
    if sys.platform != "linux" or not envs.SGLANG_DISABLE_THP.get():
        return
    import ctypes

    PR_SET_THP_DISABLE = 41
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        args = [ctypes.c_ulong(value) for value in (PR_SET_THP_DISABLE, 1, 0, 0, 0)]
        libc.prctl(*args)
    except (OSError, AttributeError):
        pass


disable_thp_if_requested()
