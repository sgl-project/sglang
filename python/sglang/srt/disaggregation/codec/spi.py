"""Heterogeneous PD codec SPI: backend registry, wire descriptors, contracts.

The codec converts native KV/state blocks into wire envelopes (and back).
Backends register per (codec_id, direction, device, name); the P worker loads
entry-point factories at startup and binds one backend per session. Interface
follows the unified codec design (CodecBackend, 8 methods). Export/import must
run off the caller's compute stream; function return never means done.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from enum import IntEnum
from importlib.metadata import entry_points
from typing import Optional

import msgspec
import torch

RAW_CODEC_ID = 0
# Unified design: vendors ship a factory under this entry-point group; the
# framework probes the factory, derives the registry key from its caps and
# registers it. The legacy group stays accepted during migration.
ENTRY_POINT_GROUP = "sglang.pd_codec"
LEGACY_ENTRY_POINT_GROUPS = ("sglang_pd_codec_backends",)


class Direction(IntEnum):
    EXPORT = 0  # native (P, H200) -> wire
    IMPORT = 1  # wire -> native (D, TX82)


class ExecutionDevice(IntEnum):
    CPU = 0
    CUDA = 1
    NPU = 2  # Ascend and other NPU backends


class ShardRoute(IntEnum):
    """How a component's payload reaches the target TP ranks."""

    REPLICATE = 0
    SPLIT = 1


class ScalarType(IntEnum):
    """Element type of a component's payload on one side of the wire."""

    FP32 = 0
    FP16 = 1
    BF16 = 2
    FP8_E4M3 = 3
    FP8_E5M2 = 4
    INT8 = 5


class ComponentId(IntEnum):
    """What the D model reads at its first decode step; the handoff set is
    registered per model adapter, never inferred. OPAQUE marks state blobs
    (no valid token range semantics). The numeric ids travel in the wire
    header's component field, so they are part of the P/D contract: the
    values below are the D-side table (2026-12-02 protocol freeze)."""

    MLA_KV = 0      # contract name c_KV
    IDX_K = 1
    IDX_TAIL = 2
    KDA_CONV = 3
    KDA_RECURRENT = 4  # contract name kda_state
    PLAIN_K = 5     # contract name plain_k (standard GQA attention K)
    PLAIN_V = 6     # contract name plain_v (standard GQA attention V)
    OPAQUE = 255


# Wire comp_family field, per the D receiver's table (hetero_pd_e2e_transfer
# frame_bytes): 0 = c_KV/idx_k, 1 = idx_tail/kda_conv/kda_state. The indexer
# tail travels as STATE even though it rides on DSA layers.
_KV_FAMILY_COMPONENTS = frozenset((
    ComponentId.MLA_KV,
    ComponentId.IDX_K,
    ComponentId.PLAIN_K,
    ComponentId.PLAIN_V,
))


def component_family(component: ComponentId) -> int:
    """Wire comp_family for one component id."""
    return 0 if component in _KV_FAMILY_COMPONENTS else 1


# Wire dst_rank for replicated components: the receiver uses dst_rank as its
# ring selector and 0xFF means "replicated, ring 0" (hetero_pd reference).
REPLICATED_DST_RANK = 0xFF


class BlockDescriptor(msgspec.Struct):
    """One wire block. Travels to D via the metadata sideband (T5); positions
    are absolute token coordinates, not page-local rows. The header-only
    fields carry the PDW2 wire context: contract hash, staging seq,
    request id, source/target ranks, and the wire page granularity used to
    derive page_first/n_pages."""

    layer_id: int
    component: ComponentId
    position_start: int
    position_end: int
    valid_len: int
    epoch: int
    codec_id: int
    contract_hash: bytes = b"\x00" * 16
    seq: int = 0
    request_id: int = 0
    src_rank: int = 0
    dst_rank: int = 0
    page_tokens: int = 1536
    # Message-level overrides stamped by the planner (D receiver semantics):
    # a chunk-local page_first (D restarts page numbering per chunk) with a
    # span-derived n_pages. -1 = derive from the absolute coordinates.
    page_first: int = -1
    n_pages: int = -1
    # Number of consecutive layers this block carries (1 for a single layer;
    # 0 is only used by LAYER_ALL's chunk-scope envelope).
    layer_count: int = 1


class BlockPlan(msgspec.Struct):
    block: BlockDescriptor
    # logical head -> target TP rank shards (P TP4 -> D TP8 remap)
    dst_rank_shards: list[int]
    payload_bytes: int


class ExportPlan(msgspec.Struct):
    blocks: list[BlockPlan]
    scratch_bytes: int
    # negotiated at bootstrap; DSA models run page_size=256 on 0.5.23
    page_granularity: int
    # upper bound the export may produce; the framework sizes staging before
    # the backend runs, and checks the reported actual bytes after completion
    payload_bytes_upper: int = 0


class DTypePair(msgspec.Struct):
    """One supported conversion for one component: src type/format -> dst
    type/format. quant_* names the quantization scheme applied on that side
    ("none" for unquantized); the vocabulary is advisory until the protocol
    task freezes it, so unknown strings never silently match."""

    src: ScalarType
    dst: ScalarType
    quant_src: str = "none"
    quant_dst: str = "none"


class ComponentCaps(msgspec.Struct):
    """What a backend can do for one component."""

    component: ComponentId
    conversions: list[DTypePair]
    routes: list[ShardRoute]


class WorkerContext(msgspec.Struct):
    """Device/rank context handed to vendor factories at load time
    (unified 11-27 design A.1). Built-ins ignore it; factories that need
    per-rank state key off rank/tp_size."""

    device: ExecutionDevice = ExecutionDevice.CPU
    rank: int = 0
    tp_size: int = 1
    model_profile: str = ""
    wire_profile: str = ""
    backend_name: str = ""


class CodecCaps(msgspec.Struct):
    backend_name: str
    direction: Direction
    device: ExecutionDevice
    codec_ids: list[int]
    # Wire profiles this backend implements (per-component RepresentationSpec
    # sets). Empty means the backend does not constrain the profile; a
    # configured wire_profile must otherwise be listed.
    wire_profiles: list[str] = msgspec.field(default_factory=list)
    # Per-component conversion matrix; a component absent here is not
    # supported at all by this backend.
    components: list[ComponentCaps] = msgspec.field(default_factory=list)
    # Largest payload this backend produces/consumes in one frame.
    max_frame_bytes: int = 0


class CapabilityQuery(msgspec.Struct):
    """A requirement the D side (or the session contract) places on a
    backend: component, conversion and shard route."""

    component: ComponentId
    src: ScalarType
    dst: ScalarType
    quant_src: str = "none"
    quant_dst: str = "none"
    route: ShardRoute = ShardRoute.REPLICATE


def backend_name_from_config(
    model_profile: str = "",
    backend_name: str = "",
    wire_profile: str = "",
    device: ExecutionDevice = ExecutionDevice.CPU,
    rank: int = 0,
    tp_size: int = 1,
) -> WorkerContext:
    """Build the WorkerContext from the startup YAML's pd.* keys."""
    return WorkerContext(
        device=device, rank=rank, tp_size=tp_size,
        model_profile=model_profile, wire_profile=wire_profile,
        backend_name=backend_name,
    )


def builtin_component_caps() -> list[ComponentCaps]:
    """Capability matrix for byte-level pass-through backends (RAW_V0,
    TEST_CODEC_V0): identity conversions for every component, both shard
    routes. Real conversion backends declare their own matrices."""
    identity = {
        ComponentId.MLA_KV: ScalarType.BF16,
        ComponentId.IDX_K: ScalarType.BF16,
        ComponentId.IDX_TAIL: ScalarType.BF16,
        ComponentId.KDA_CONV: ScalarType.BF16,
        ComponentId.KDA_RECURRENT: ScalarType.FP32,
        ComponentId.PLAIN_K: ScalarType.BF16,
        ComponentId.PLAIN_V: ScalarType.BF16,
    }
    return [
        ComponentCaps(
            component=component,
            conversions=[DTypePair(src=dtype, dst=dtype)],
            routes=[ShardRoute.REPLICATE, ShardRoute.SPLIT],
        )
        for component, dtype in identity.items()
    ]


def check_capability(caps: CodecCaps, query: CapabilityQuery) -> bool:
    """True when the backend declares exactly this conversion and route for
    the component. Unknown components/formats are unsupported, never
    assumed."""
    for comp in caps.components:
        if comp.component != query.component:
            continue
        if query.route not in comp.routes:
            return False
        return any(
            conv.src == query.src
            and conv.dst == query.dst
            and conv.quant_src == query.quant_src
            and conv.quant_dst == query.quant_dst
            for conv in comp.conversions
        )
    return False


def describe_capability(caps: CodecCaps, query: CapabilityQuery) -> str:
    """Human-readable support matrix entry for error messages and logs."""
    for comp in caps.components:
        if comp.component == query.component:
            pairs = ", ".join(
                f"{ScalarType(c.src).name}({c.quant_src})->"
                f"{ScalarType(c.dst).name}({c.quant_dst})"
                for c in comp.conversions
            ) or "<none>"
            routes = ", ".join(ShardRoute(r).name for r in comp.routes) or "<none>"
            return f"{caps.backend_name}/{comp.component.name}: {pairs}; routes {routes}"
    return f"{caps.backend_name}: component {query.component.name} unsupported"


class SelfCheckReport(msgspec.Struct):
    ok: bool
    detail: str


class CodecHandle:
    """Completion token for one async export/import. Backends complete off the
    caller's stream; poll via done(), block via wait(). Function return of
    export_async/import_async never means done."""

    def __init__(self, desc: str):
        self._desc = desc
        import threading

        self._event = threading.Event()
        self._lock = threading.Lock()
        self._error: Optional[BaseException] = None
        self._cancelled = False
        # Actual bytes the backend produced (export) or consumed (import);
        # report it in set_done so the framework can check it against the
        # plan's payload_bytes_upper and the header's declared length.
        self.payload_bytes: Optional[int] = None

    def done(self) -> bool:
        return self._event.is_set()

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self._event.wait(timeout)

    def set_done(
        self,
        error: Optional[BaseException] = None,
        payload_bytes: Optional[int] = None,
    ) -> None:
        with self._lock:
            self._error = error
            self.payload_bytes = payload_bytes
        self._event.set()

    def cancel(self) -> None:
        with self._lock:
            self._cancelled = True

    def cancelled(self) -> bool:
        with self._lock:
            return self._cancelled

    def error(self) -> Optional[BaseException]:
        return self._error


class ImportBuffer:
    """Receive-side unit passed to ``CodecBackend.import_async``.

    ``payload`` is the wire payload view (header stripped); ``dst`` is the
    destination view or target object resolved by the receiver's
    ``ImportTarget``. Existing backends that ignore ``dst`` keep receiving a
    plain payload view when the caller passes one directly.
    """

    __slots__ = ("payload", "dst", "descriptor")

    def __init__(self, payload, dst=None, descriptor: Optional[BlockDescriptor] = None):
        self.payload = payload
        self.dst = dst
        self.descriptor = descriptor


class CodecBackend(ABC):
    """One implementation for one (codec_id, direction, device)."""

    @abstractmethod
    def describe(self) -> CodecCaps: ...

    @abstractmethod
    def codec_ids(self) -> set[int]: ...

    @abstractmethod
    def supports(self, spec, direction: Direction, device: ExecutionDevice) -> bool: ...

    @abstractmethod
    def plan_export(
        self, src_spec, descriptor: BlockDescriptor, target_caps
    ) -> ExportPlan: ...

    @abstractmethod
    def export_async(
        self, src, plan: ExportPlan, payload_view, dependency: Optional[torch.cuda.Event]
    ) -> CodecHandle: ...

    def plan_import(
        self, descriptor: BlockDescriptor, payload_bytes: int
    ) -> ExportPlan:
        """Plan a receive-side import. Default matches the wire payload size."""
        return ExportPlan(
            blocks=[
                BlockPlan(
                    block=descriptor,
                    dst_rank_shards=[],
                    payload_bytes=int(payload_bytes),
                )
            ],
            scratch_bytes=0,
            page_granularity=max(1, int(descriptor.page_tokens or 1)),
            payload_bytes_upper=int(payload_bytes),
        )

    @abstractmethod
    def import_async(
        self, block, descriptor: BlockDescriptor, plan: ExportPlan,
        dependency,
    ) -> CodecHandle: ...

    @abstractmethod
    def cancel(self, handle: CodecHandle) -> None: ...

    @abstractmethod
    def selfcheck(self) -> SelfCheckReport: ...


# (codec_id, direction, device, name) -> (factory, worker context); instances
# are created lazily per process (each scheduler worker is one process, so
# this is also the per-rank scope) and cached.
_REGISTRY: dict[tuple[int, int, int, str], tuple] = {}
_INSTANCES: dict[tuple[int, int, int, str], CodecBackend] = {}


def register_codec_backend(
    factory,
    codec_id: int,
    direction: Direction,
    device: ExecutionDevice,
    backend_name: str,
    context: Optional[WorkerContext] = None,
) -> None:
    """Bind a backend factory under the full registry key. The factory is
    probed once at registration so a mismatched name/capability fails here,
    not on the first request. The worker context is kept and replayed when
    the per-process instance is created."""
    ctx = context or WorkerContext(device=device)
    caps_probe = _probe_factory(factory, ctx)
    caps = caps_probe.describe()
    if caps.backend_name != backend_name:
        raise ValueError(
            f"codec backend name mismatch: registered {backend_name!r}, "
            f"describe() returned {caps.backend_name!r}"
        )
    if codec_id not in caps.codec_ids or caps.direction != direction or (
        caps.device != device
    ):
        raise ValueError(f"codec caps do not match registration key: {caps}")
    key = (codec_id, int(direction), int(device), backend_name)
    if key in _REGISTRY:
        raise ValueError(f"duplicate codec backend registration: {key}")
    _REGISTRY[key] = (factory, ctx)


def _register_if_absent(factory, codec_id, direction, device, backend_name):
    key = (codec_id, int(direction), int(device), backend_name)
    if key not in _REGISTRY:
        register_codec_backend(factory, codec_id, direction, device, backend_name)


def register_builtin_backends() -> None:
    """Register the framework built-ins (RAW_V0, TEST_CODEC_V0) for both
    directions. Idempotent; lazily imports the backend modules to avoid an
    import cycle."""
    from sglang.srt.disaggregation.codec.backends.mock import (
        TEST_CODEC_ID,
        TestCodecBackend,
    )
    from sglang.srt.disaggregation.codec.backends.raw import RawBackend

    for direction in (Direction.EXPORT, Direction.IMPORT):
        # Built-in factories take the worker context positionally, like
        # vendor factories; they ignore it and pin their direction.
        _register_if_absent(
            lambda context=None, d=direction: RawBackend(d),
            RAW_CODEC_ID, direction, ExecutionDevice.CPU, "RAW_V0",
        )
        _register_if_absent(
            lambda context=None, d=direction: TestCodecBackend(d),
            TEST_CODEC_ID, direction, ExecutionDevice.CPU, "TEST_CODEC_V0",
        )
    # The H200 fp8->bf16 backend registers only when CUDA is present; its
    # kernels need a GPU. Export direction only - the D-side import is the
    # receiver's own adapter, not this backend.
    try:
        import torch

        if torch.cuda.is_available():
            from sglang.srt.disaggregation.codec.operators.backend import (
                OperatorBackend,
            )
            from sglang.srt.disaggregation.codec.operators.cuda import (
                CUDA_E4M3_CODEC_ID,
                cuda_e4m3_operators,
            )

            def _cuda_backend(context=None):
                ops = {
                    op.describe().component: op
                    for op in cuda_e4m3_operators()
                    if Direction.EXPORT in op.describe().directions
                }
                return OperatorBackend(
                    backend_name="cuda_e4m3",
                    direction=Direction.EXPORT,
                    device=ExecutionDevice.CUDA,
                    operators=ops,
                    codec_ids=[CUDA_E4M3_CODEC_ID],
                    vendor="cuda",
                )

            _register_if_absent(
                _cuda_backend,
                CUDA_E4M3_CODEC_ID, Direction.EXPORT, ExecutionDevice.CUDA,
                "cuda_e4m3",
            )
    except Exception:  # noqa: BLE001 - no CUDA env: CPU built-ins still work
        pass


def resolve_codec_backend(
    codec_id: int,
    direction: Direction,
    device: ExecutionDevice,
    backend_name: Optional[str] = None,
) -> CodecBackend:
    """Exact-name lookup, else the unique implementation of this codec_id.
    Ambiguity with no explicit name is a configuration error, not a guess.
    Built-ins are registered on first use, so RAW_V0 resolves without any
    explicit setup."""
    register_builtin_backends()
    if backend_name is not None:
        key = (codec_id, int(direction), int(device), backend_name)
        if key not in _REGISTRY:
            raise KeyError(f"no codec backend registered under {key}")
    else:
        matches = [
            k for k in _REGISTRY
            if k[0] == codec_id and k[1] == int(direction) and k[2] == int(device)
        ]
        if len(matches) != 1:
            raise KeyError(
                f"expected exactly one codec backend for "
                f"(codec_id={codec_id}, {direction=}, {device=}), "
                f"found {len(matches)}"
            )
        key = matches[0]
    if key not in _INSTANCES:
        factory, ctx = _REGISTRY[key]
        _INSTANCES[key] = _probe_factory(factory, ctx)
    return _INSTANCES[key]


def _probe_factory(factory, context: WorkerContext):
    """Call the vendor factory with the worker context. Factories written
    against the 11-27 contract take ``create_backend(worker_context)``; a
    zero-argument factory stays accepted during migration."""
    try:
        return factory(context)
    except TypeError:
        return factory()


def register_codec_backend_from_factory(
    factory, context: Optional[WorkerContext] = None
) -> int:
    """Unified entry-point contract: a vendor factory declares its caps and
    is registered under every (codec_id, direction, device, name) it claims.
    Existing keys are left untouched (built-ins win), so loading is
    idempotent. Returns the number of new keys."""
    ctx = context or WorkerContext()
    probe = _probe_factory(factory, ctx)
    caps = probe.describe()
    if ctx.backend_name and caps.backend_name != ctx.backend_name:
        raise ValueError(
            f"configured backend {ctx.backend_name!r} does not match the "
            f"entry point's declared name {caps.backend_name!r}"
        )
    if ctx.wire_profile and caps.wire_profiles and (
        ctx.wire_profile not in caps.wire_profiles
    ):
        raise ValueError(
            f"backend {caps.backend_name!r} does not implement wire profile "
            f"{ctx.wire_profile!r} (declares {caps.wire_profiles})"
        )
    added = 0
    for codec_id in caps.codec_ids:
        key = (codec_id, int(caps.direction), int(caps.device), caps.backend_name)
        if key in _REGISTRY:
            continue
        _REGISTRY[key] = (factory, ctx)
        added += 1
    return added


def find_backend_by_name(
    backend_name: str,
    direction: Direction,
    device: ExecutionDevice,
) -> CodecBackend:
    """Resolve a backend by its declared name across every codec_id it
    registered under. Ambiguity (same name, different implementations) is a
    wiring error."""
    register_builtin_backends()
    keys = [
        k for k in _REGISTRY
        if k[3] == backend_name and k[1] == int(direction) and k[2] == int(device)
    ]
    if not keys:
        raise KeyError(
            f"no codec backend named {backend_name!r} for "
            f"{direction=}, {device=}"
        )
    return resolve_codec_backend(keys[0][0], direction, device, backend_name)


def negotiate_backend(
    codec_id: int,
    direction: Direction,
    device: ExecutionDevice,
    required: tuple[CapabilityQuery, ...],
    backend_name: Optional[str] = None,
    wire_profile: str = "",
) -> CodecBackend:
    """Resolve a backend and verify it satisfies every required capability.
    Failure names the backend and the exact unsupported entry, so a session
    is refused with an actionable message instead of failing mid-transfer."""
    backend = resolve_codec_backend(codec_id, direction, device, backend_name)
    caps = backend.describe()
    if wire_profile and caps.wire_profiles and wire_profile not in caps.wire_profiles:
        raise ValueError(
            f"codec backend {caps.backend_name!r} does not implement wire "
            f"profile {wire_profile!r} (declares {caps.wire_profiles})"
        )
    missing = [q for q in required if not check_capability(caps, q)]
    if missing:
        details = "; ".join(describe_capability(caps, q) for q in missing)
        raise ValueError(
            f"codec backend {caps.backend_name!r} lacks "
            f"{len(missing)} required capability(ies): {details}"
        )
    return backend


def load_entry_point_backends(
    context: Optional[WorkerContext] = None,
    names: Optional[tuple[str, ...]] = None,
) -> int:
    """Register built-ins, then load vendor backends. Entry points are read
    from the unified group sglang.pd_codec and the legacy group. With
    ``names`` (the configured pd.conversion.backend), only the matching
    entry points load - the 11-27 contract requires config name, entry point
    name and declared backend name to coincide. An entry may resolve either
    to a callable factory (unified: called with the WorkerContext, registered
    under every cap key it claims) or to an object/module exposing
    register(registrar) (legacy explicit style; a bare function is treated as
    a factory). Returns the number of new registrations; malformed entries
    raise."""
    register_builtin_backends()
    ctx = context or WorkerContext()
    wanted = set(names) if names else None
    added = 0
    for group in (ENTRY_POINT_GROUP,) + LEGACY_ENTRY_POINT_GROUPS:
        for ep in entry_points(group=group):
            if wanted is not None and ep.name not in wanted:
                continue
            obj = ep.load()
            if hasattr(obj, "register") and callable(obj.register):
                before = len(_REGISTRY)
                obj.register(register_codec_backend)
                added += len(_REGISTRY) - before
            elif callable(obj):
                added += register_codec_backend_from_factory(obj, ctx)
            else:
                raise TypeError(
                    f"codec backend entry point {ep.name!r} ({ep.value!r}) must "
                    f"resolve to a factory or an object with "
                    f"register(registrar), got {obj!r}"
                )
    return added


def reset_registry_for_tests() -> None:
    """Drop all registrations and cached instances. Test-only."""
    _REGISTRY.clear()
    _INSTANCES.clear()
